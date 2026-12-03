"""Explicit interlayer potential E_inter (2026-12-03): ILP/Kolmogorov-Crespi-style pair term between atoms in DIFFERENT layers.

Target: the bare-PBE interlayer energy (D3 stays analytic and separate, as in explicit_dispersion/). For a pair
(i in bottom layer, j in top layer) with r = |r_ij| and in-plane (transverse) distance rho, layer normals = z:

    V(r) = Tap(r) * [ exp(-(r - R0)/lam) * (eps + f(rho))  -  D * exp(-(r - R0)/mu) ]
    f(rho) = exp(-rho^2/gam^2) * (C + C2 (rho/gam)^2 + C4 (rho/gam)^4)        (Kolmogorov-Crespi transverse term)

  * exp * (eps + f(rho)) : Pauli repulsion, stronger when atoms sit on top of each other (KC/ILP transverse term;
    this is what makes the energy depend on stacking registry beyond an isotropic pair sum). C2 = C4 = 0 is ILP.
  * -D exp(-(r - R0)/mu), mu > lam : the weak longer-ranged bare-PBE attraction seen in the scan (no dispersion: D3 is
    added separately)
  * Tap: ILP's 7th-order taper, smooth to 3rd derivative at RC.
Parameters per unordered element pair (Mo, W, S, Se, Te -> 15 pairs), stored as unconstrained raw values.

Limitation (by design, for the go/no-go check): normals are the global z axis, so rho does not follow layer bending.
That is exact for the rigid-slide stiffness and for flat layers; local normals are needed before using this for
flexural phonons.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from ase.neighborlist import neighbor_list

from jax.experimental import enable_x64

# 64-bit is scoped to this module's public entry points (decorator below), NOT set globally: a global
# jax_enable_x64 breaks loading the float32 Nequix checkpoints in the same process (split model).


def _x64(fn):
    import functools

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        with enable_x64():
            return fn(*args, **kwargs)
    return wrapped

ELEMENTS = (42, 74, 16, 34, 52)  # Mo, W, S, Se, Te
EL_INDEX = {z: i for i, z in enumerate(ELEMENTS)}
N_EL = len(ELEMENTS)
PAIR_INDEX = np.full((N_EL, N_EL), -1, int)
_k = 0
for _a in range(N_EL):
    for _b in range(_a, N_EL):
        PAIR_INDEX[_a, _b] = PAIR_INDEX[_b, _a] = _k
        _k += 1
N_PAIR = _k
PARAM_NAMES = ("lam", "eps", "C", "gam", "D", "mu_minus_lam", "C2", "C4")
R0 = 3.5  # Å, reference distance (conditioning only)
RC = 10.0  # Å, taper cutoff


def tap(r):
    x = jnp.clip(r / RC, 0.0, 1.0)
    return 20 * x**7 - 70 * x**6 + 84 * x**5 - 35 * x**4 + 1.0


def constrain(raw):
    """raw (N_PAIR, 8) unconstrained -> dict of physical parameters (all positive except the KC C2, C4)."""
    sp = jax.nn.softplus
    return {"lam": 0.05 + sp(raw[:, 0]), "eps": sp(raw[:, 1]), "C": sp(raw[:, 2]), "gam": 0.3 + sp(raw[:, 3]),
            "D": sp(raw[:, 4]), "mu": 0.05 + sp(raw[:, 0]) + 0.05 + sp(raw[:, 5]),
            "C2": 0.05 * raw[:, 6], "C4": 0.05 * raw[:, 7]}


def init_raw(seed=0):
    """Generic starting point: lam 0.35 Å, eps 0.02 eV, C 0.05 eV, gam 1.5 Å, D 0.005 eV, mu 0.9 Å."""
    inv = lambda y: np.log(np.expm1(y))  # softplus^-1
    row = [inv(0.30), inv(0.02), inv(0.05), inv(1.2), inv(0.005), inv(0.5), 0.0, 0.0]
    rng = np.random.default_rng(seed)
    return jnp.asarray(np.tile(row, (N_PAIR, 1)) + 0.01 * rng.standard_normal((N_PAIR, len(row))))


def pair_energy(raw, dvec, ptype):
    """Energy of each interlayer pair. dvec (P,3) = r_j - r_i, ptype (P,) pair-type index."""
    p = constrain(raw)
    lam, eps, C, gam, D, mu, C2, C4 = (p[k][ptype] for k in ("lam", "eps", "C", "gam", "D", "mu", "C2", "C4"))
    r = jnp.sqrt(jnp.sum(dvec**2, axis=-1))
    t = (dvec[:, 0] ** 2 + dvec[:, 1] ** 2) / gam**2  # (rho/gam)^2
    rep = jnp.exp(-(r - R0) / lam) * (eps + jnp.exp(-t) * (C + C2 * t + C4 * t**2))
    att = D * jnp.exp(-(r - R0) / mu)
    return jnp.where(r < RC, tap(r) * (rep - att), 0.0)


def layer_mask(positions, cell):
    """True = top layer. Split at the largest gap in fractional z (robust to the vacuum wrapping)."""
    z = np.linalg.solve(cell.T, positions.T).T[:, 2] % 1.0
    order = np.argsort(z)
    zs = z[order]
    gaps = np.diff(np.concatenate([zs, [zs[0] + 1.0]]))
    vac = int(np.argmax(gaps))  # vacuum gap is the largest; the interlayer gap is the second largest
    zr = (z - zs[(vac + 1) % len(zs)]) % 1.0  # rotate so the bilayer is contiguous starting at 0
    o = np.argsort(zr)
    d = np.diff(zr[o])
    k = int(np.argmax(d))  # interlayer gap
    top = np.zeros(len(z), bool)
    top[o[k + 1:]] = True
    return top


def top_layer(positions, cell):
    return layer_mask(np.asarray(positions), np.asarray(cell))


@dataclass
class Pairs:
    i: np.ndarray       # bottom-layer atom
    j: np.ndarray       # top-layer atom
    shift: np.ndarray   # (P,3) Cartesian image shift: r_ij = x_j + shift - x_i
    ptype: np.ndarray   # (P,)


def build_pairs(numbers, positions, cell, top, cutoff=RC + 0.5):
    """All bottom->top pairs within `cutoff` (each interlayer pair once). Skin of 0.5 Å so small displacements
    (rigid slides <= ~0.5 Å, Hessians) stay inside the list; the taper makes the energy exactly zero beyond RC."""
    from ase import Atoms
    a = Atoms(numbers=numbers, positions=positions, cell=cell, pbc=(True, True, False))
    i, j, S = neighbor_list("ijS", a, cutoff)
    keep = (~top[i]) & top[j]
    i, j, S = i[keep], j[keep], S[keep]
    el = np.array([EL_INDEX[z] for z in numbers])
    return Pairs(i=i, j=j, shift=S @ np.asarray(cell), ptype=PAIR_INDEX[el[i], el[j]])


def energy(raw, positions, pairs: Pairs):
    d = positions[pairs.j] - positions[pairs.i] + pairs.shift
    return jnp.sum(pair_energy(raw, d, pairs.ptype))


forces_fn = jax.jit(lambda raw, x, i, j, sh, pt: -jax.grad(
    lambda y: jnp.sum(pair_energy(raw, y[j] - y[i] + sh, pt)))(x))


@_x64
def hessian(raw, positions, pairs: Pairs):
    """(n, n, 3, 3) eV/Å² — phonopy force-constant layout."""
    f = lambda x: energy(raw, x.reshape(-1, 3), pairs)
    n = len(positions)
    H = jax.hessian(f)(jnp.asarray(positions, dtype=jnp.float64).ravel())
    return np.asarray(H).reshape(n, 3, n, 3).transpose(0, 2, 1, 3)


def cross_blocks(raw, positions, pairs: Pairs, bottom_rank, top_rank, nb, nt):
    """Cross-layer force-constant blocks Φ(i in bottom, j in top), shape (nb, nt, 3, 3), summed over periodic images
    exactly as a finite-displacement supercell FC does. For r_ij = x_j + shift - x_i: d²E/dx_i dx_j = -∂²V/∂d∂d.
    bottom_rank/top_rank map a supercell atom index to its rank within its layer. Differentiable in raw (for fitting)."""
    d = positions[pairs.j] - positions[pairs.i] + pairs.shift
    hv = jax.vmap(jax.hessian(lambda dd, t: pair_energy(raw, dd[None, :], t[None])[0]), in_axes=(0, 0))(
        d, pairs.ptype)
    flat = bottom_rank[pairs.i] * nt + top_rank[pairs.j]
    out = jax.ops.segment_sum(-hv, flat, num_segments=nb * nt)
    return out.reshape(nb, nt, 3, 3)


@_x64
def rigid_stiffness(raw, numbers, positions, cell, top=None):
    """d²E/ds² for a rigid in-plane/out-of-plane shift s of the top layer (eV/Å² per cell), 3x3 — direct, no Hessian."""
    top = top_layer(positions, cell) if top is None else top
    pairs = build_pairs(numbers, positions, cell, top)
    x0 = jnp.asarray(positions)
    m = jnp.asarray(top, dtype=jnp.float64)[:, None]
    f = lambda s: energy(raw, x0 + m * s[None, :], pairs)
    return np.asarray(jax.hessian(f)(jnp.zeros(3)))


class InterlayerCalculator:
    """Minimal ASE-style calculator: energy, forces, and get_hessian (same interface the stiffness script uses)."""

    def __init__(self, raw):
        self.raw = np.asarray(raw, dtype=np.float64)  # converted to jax arrays inside the x64 scope

    def _pairs(self, atoms):
        top = top_layer(atoms.positions, atoms.cell[:])
        return build_pairs(atoms.numbers, atoms.positions, atoms.cell[:], top)

    @_x64
    def get_potential_energy(self, atoms):
        return float(energy(self.raw, jnp.asarray(atoms.positions), self._pairs(atoms)))

    @_x64
    def get_forces(self, atoms):
        p = self._pairs(atoms)
        return np.asarray(forces_fn(self.raw, jnp.asarray(atoms.positions), p.i, p.j, p.shift, p.ptype))

    @_x64
    def get_hessian(self, atoms):
        return hessian(self.raw, atoms.positions, self._pairs(atoms))
