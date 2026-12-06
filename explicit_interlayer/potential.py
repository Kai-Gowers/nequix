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

Atom typing (2026-12-05): "element" (15 pair types, the 2026-12-03 fits) or "sublayer" (36 pair types): each chalcogen
is typed by element AND by whether it faces the gap (inner) or the vacuum (outer); metals by element. Roles are a
purely local, per-layer geometric fact, so the potential stays a pair sum that knows nothing about stacking or twist
angle (transfers to rotated interfaces exactly like the element form). Purpose: let the outer chalcogen and the metal
carry their own interlayer coupling (the element form puts ~0 on the outer chalcogen where DFT cross-layer FCs have
±17 meV/Å², and overloads metal / inner chalcogen) -> per-atom force pattern -> in-layer softening of the twisted
Γ shear. The typing is inferred from raw.shape[0] (15 or 36), so saved raw.npy files are self-describing.

Local normals (2026-12-05, ILP-style): with normals != "z", every atom i gets a normal n_i built from its in-layer
neighbour ring (oriented +z), and the transverse term becomes ILP's symmetrised
½[f(rho_ij) + f(rho_ji)] with rho_ij² = r² - (r·n_i)². The neighbours of a chalcogen that define n_i then feel
registry-dependent forces when the OTHER layer slides — a 3-body, intralayer-mediated coupling that no pair sum has
(DFT: MoS2 metal cross-FC row sum −71 in 2H vs −24 in 3R; every pair fit gives ≈ −45 for both). Modes:
  * "z"     : global z (the 2026-12-03 form; identical energies)
  * "chalc" : ILP-like — the 6 nearest same-layer, same-sublayer atoms (hexagonal ring)
  * "metal" : chalcogens use their 3 nearest same-layer metals; metals their 6 nearest same-layer metals
  * "bond_m": inner chalcogens: n ∝ x_i − centroid(3 nearest same-layer metals); all other atoms as "chalc".
              Unlike a ring normal (which only tilts under OUT-of-plane motion of a flat ring), this tilts when a
              metal moves IN-plane -> couples the metals' in-plane motion to the other layer's slide (the xx metal
              load that DFT has and pair sums miss).
  * "bond_x": inner chalcogens: n ∝ x_i − x(partner outer chalcogen of the same layer, nearest); others as "chalc".
  Ring normal = ILP ring formula n ∝ Σ_k d_k × d_{k+1} over the azimuth-ordered ring (cyclic -> rotation invariant;
  a 3-ring is stored as [a,a,b,b,c,c], which gives the same sum).
Still built only from local geometry -> stacking/twist agnostic. The mode is NOT in raw.npy: it is stored in the
fit's fit.json (args.normals) and read by load_fit().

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
# sublayer typing: metals by element; chalcogens by (element, inner/outer)
METALS = (42, 74)
CHALC = (16, 34, 52)
SUB_TYPES = [(z, "M") for z in METALS] + [(z, r) for z in CHALC for r in ("in", "out")]
SUB_INDEX = {t: i for i, t in enumerate(SUB_TYPES)}
N_SUB = len(SUB_TYPES)
SUB_PAIR_INDEX = np.full((N_SUB, N_SUB), -1, int)
_k = 0
for _a in range(N_SUB):
    for _b in range(_a, N_SUB):
        SUB_PAIR_INDEX[_a, _b] = SUB_PAIR_INDEX[_b, _a] = _k
        _k += 1
N_SUB_PAIR = _k
N_PAIRS = {"element": N_PAIR, "sublayer": N_SUB_PAIR}


def typing_of(raw):
    n = int(np.shape(raw)[0])
    return {N_PAIR: "element", N_SUB_PAIR: "sublayer"}[n]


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


def init_raw(seed=0, typing="element"):
    """Generic starting point: lam 0.35 Å, eps 0.02 eV, C 0.05 eV, gam 1.5 Å, D 0.005 eV, mu 0.9 Å."""
    inv = lambda y: np.log(np.expm1(y))  # softplus^-1
    row = [inv(0.30), inv(0.02), inv(0.05), inv(1.2), inv(0.005), inv(0.5), 0.0, 0.0]
    rng = np.random.default_rng(seed)
    n = N_PAIRS[typing]
    return jnp.asarray(np.tile(row, (n, 1)) + 0.01 * rng.standard_normal((n, len(row))))


def element_to_sublayer(raw_el):
    """Lift an element-typed raw (15, 8) to sublayer typing (36, 8): every sublayer pair starts from its element
    pair's parameters, so the lifted potential is IDENTICAL to the element one (warm start)."""
    raw_el = np.asarray(raw_el)
    out = np.zeros((N_SUB_PAIR, raw_el.shape[1]))
    for a, (za, _) in enumerate(SUB_TYPES):
        for b, (zb, _) in enumerate(SUB_TYPES):
            out[SUB_PAIR_INDEX[a, b]] = raw_el[PAIR_INDEX[EL_INDEX[za], EL_INDEX[zb]]]
    return out


def pair_energy(raw, dvec, ptype, ni=None, nj=None):
    """Energy of each interlayer pair. dvec (P,3) = r_j - r_i, ptype (P,) pair-type index.
    ni, nj (P,3): unit normals of atoms i and j (None = global z, the original form)."""
    p = constrain(raw)
    lam, eps, C, gam, D, mu, C2, C4 = (p[k][ptype] for k in ("lam", "eps", "C", "gam", "D", "mu", "C2", "C4"))
    r2 = jnp.sum(dvec**2, axis=-1)
    r = jnp.sqrt(r2)
    kc = lambda t: jnp.exp(-t) * (C + C2 * t + C4 * t**2)
    if ni is None:
        f = kc((dvec[:, 0] ** 2 + dvec[:, 1] ** 2) / gam**2)  # (rho/gam)^2
    else:
        f = 0.5 * (kc((r2 - jnp.sum(dvec * ni, -1) ** 2) / gam**2) + kc((r2 - jnp.sum(dvec * nj, -1) ** 2) / gam**2))
    rep = jnp.exp(-(r - R0) / lam) * (eps + f)
    att = D * jnp.exp(-(r - R0) / mu)
    return jnp.where(r < RC, tap(r) * (rep - att), 0.0)


def _contiguous_z(positions, cell):
    """Fractional z rotated so the slab is contiguous starting at 0 (robust to wrapping through the vacuum)."""
    z = np.linalg.solve(cell.T, positions.T).T[:, 2] % 1.0
    order = np.argsort(z)
    zs = z[order]
    gaps = np.diff(np.concatenate([zs, [zs[0] + 1.0]]))
    vac = int(np.argmax(gaps))  # vacuum gap is the largest; the interlayer gap is the second largest
    return (z - zs[(vac + 1) % len(zs)]) % 1.0


def layer_mask(positions, cell):
    """True = top layer. Split at the largest gap in fractional z (robust to the vacuum wrapping)."""
    zr = _contiguous_z(positions, cell)
    o = np.argsort(zr)
    d = np.diff(zr[o])
    k = int(np.argmax(d))  # interlayer gap
    top = np.zeros(len(zr), bool)
    top[o[k + 1:]] = True
    return top


def top_layer(positions, cell):
    return layer_mask(np.asarray(positions), np.asarray(cell))


def atom_types(numbers, positions, cell, top, typing="element"):
    """Per-atom type index for the given typing. sublayer: a chalcogen is 'in' if it lies on the gap side of its
    layer's mean metal height (top layer: below; bottom layer: above), else 'out'."""
    numbers = np.asarray(numbers)
    if typing == "element":
        return np.array([EL_INDEX[z] for z in numbers])
    zc = _contiguous_z(np.asarray(positions), np.asarray(cell)) * float(np.linalg.norm(np.asarray(cell)[2]))
    out = np.empty(len(numbers), int)
    for layer_top in (False, True):
        m = (top == layer_top)
        metal = m & np.isin(numbers, METALS)
        assert metal.any(), "sublayer typing needs a metal in each layer"
        zm = zc[metal].mean()
        for i in np.where(m)[0]:
            z = int(numbers[i])
            if z in METALS:
                out[i] = SUB_INDEX[(z, "M")]
            else:
                inner = zc[i] < zm if layer_top else zc[i] > zm
                out[i] = SUB_INDEX[(z, "in" if inner else "out")]
    return out


NORMAL_MODES = ("z", "chalc", "metal", "bond_m", "bond_x")


def normal_neighbours(numbers, positions, cell, top, mode, sub=None):
    """Per atom: 6 neighbour indices (n,6), Cartesian image shifts (n,6,3), a sign (n,) so that the reference normal
    points along +z, and a kind (n,): 0 = ring normal (azimuth-ordered ring, 3-rings doubled), 1 = bond normal
    (x_i − mean of the listed neighbours)."""
    from ase import Atoms
    numbers = np.asarray(numbers)
    positions = np.asarray(positions)
    cell = np.asarray(cell)
    if sub is None:
        sub = atom_types(numbers, positions, cell, top, "sublayer")
    role = np.array([SUB_TYPES[k][1] for k in sub])
    a = Atoms(numbers=numbers, positions=positions, cell=cell, pbc=(True, True, False))
    ii, jj, S = neighbor_list("ijS", a, 5.0)
    shifts = S @ cell
    n = len(numbers)
    nbr, nsh, kind = np.zeros((n, 6), int), np.zeros((n, 6, 3)), np.zeros(n, int)
    metal = np.isin(numbers, METALS)
    for i in range(n):
        m = (ii == i) & (top[jj] == top[i])
        if mode in ("bond_m", "bond_x") and role[i] == "in":
            m &= metal[jj] if mode == "bond_m" else (role[jj] == "out")
            cand, csh = jj[m], shifts[m]
            d = positions[cand] + csh - positions[i]
            o = np.argsort(np.linalg.norm(d, axis=1))[: (3 if mode == "bond_m" else 1)]
            sel = np.resize(o, 6)  # 3 metals twice / the partner six times: mean unchanged
            nbr[i], nsh[i], kind[i] = cand[sel], csh[sel], 1
            continue
        if mode == "metal":
            m &= metal[jj]
        else:  # chalc: same sublayer role (M with M, in with in, out with out)
            m &= role[jj] == role[i]
        cand, csh = jj[m], shifts[m]
        d = positions[cand] + csh - positions[i]
        o = np.argsort(np.linalg.norm(d, axis=1))
        if mode == "metal" and not metal[i]:
            k = 3  # chalcogen above the hollow of 3 metals
        else:
            k = 6  # hexagonal ring of same-type neighbours; every other one -> triangle
        assert len(o) >= k, (i, numbers[i], len(o))
        sel = o[:k]
        az = np.arctan2(d[sel, 1], d[sel, 0])
        sel = sel[np.argsort(az)]
        if k == 3:
            sel = np.repeat(sel, 2)
        nbr[i], nsh[i] = cand[sel], csh[sel]
    c = np.asarray(_normal_raw(positions[nbr] + nsh - positions[:, None, :], kind, np))
    assert (np.abs(c[:, 2]) / np.linalg.norm(c, axis=1) > 0.9).all(), "reference normals far from z"
    return nbr, nsh, np.sign(c[:, 2]), kind


@dataclass
class Pairs:
    i: np.ndarray       # bottom-layer atom
    j: np.ndarray       # top-layer atom
    shift: np.ndarray   # (P,3) Cartesian image shift: r_ij = x_j + shift - x_i
    ptype: np.ndarray   # (P,)
    nbr: np.ndarray = None    # (n,3) normal-defining neighbours (None = global z normals)
    nbr_shift: np.ndarray = None  # (n,3,3)
    nsign: np.ndarray = None  # (n,)
    nkind: np.ndarray = None  # (n,) 0 ring / 1 bond normal


def _ring_normal(d, xp):
    """Σ_k d_k × d_{k+1} (cyclic) for azimuth-ordered ring vectors d (n,K,3)."""
    return xp.sum(xp.cross(d, xp.roll(d, -1, axis=1)), axis=1)


def _normal_raw(d, kind, xp):
    return xp.where(kind[:, None] == 1, -xp.mean(d, axis=1), _ring_normal(d, xp))


def normals_of(x, nbr, nbr_shift, nsign, nkind=None):
    """Unit normals (n,3) from the current positions (ring or bond normal per atom)."""
    d = x[nbr] + nbr_shift - x[:, None, :]
    kind = jnp.zeros(len(nsign), int) if nkind is None else nkind
    c = _normal_raw(d, kind, jnp) * nsign[:, None]
    return c / jnp.linalg.norm(c, axis=-1, keepdims=True)


def _energy_arrays(raw, x, i, j, sh, pt, nbr=None, nsh=None, nsg=None, nkd=None):
    d = x[j] - x[i] + sh
    if nbr is None:
        return jnp.sum(pair_energy(raw, d, pt))
    n = normals_of(x, nbr, nsh, nsg, nkd)
    return jnp.sum(pair_energy(raw, d, pt, n[i], n[j]))


def build_pairs(numbers, positions, cell, top, cutoff=RC + 0.5, typing="element", normals="z"):
    """All bottom->top pairs within `cutoff` (each interlayer pair once). Skin of 0.5 Å so small displacements
    (rigid slides <= ~0.5 Å, Hessians) stay inside the list; the taper makes the energy exactly zero beyond RC."""
    from ase import Atoms
    a = Atoms(numbers=numbers, positions=positions, cell=cell, pbc=(True, True, False))
    i, j, S = neighbor_list("ijS", a, cutoff)
    keep = (~top[i]) & top[j]
    i, j, S = i[keep], j[keep], S[keep]
    t = atom_types(numbers, positions, cell, top, typing)
    table = PAIR_INDEX if typing == "element" else SUB_PAIR_INDEX
    p = Pairs(i=i, j=j, shift=S @ np.asarray(cell), ptype=table[t[i], t[j]])
    if normals != "z":
        p.nbr, p.nbr_shift, p.nsign, p.nkind = normal_neighbours(numbers, positions, cell, top, normals)
    return p


def energy(raw, positions, pairs: Pairs):
    return _energy_arrays(raw, positions, pairs.i, pairs.j, pairs.shift, pairs.ptype, pairs.nbr, pairs.nbr_shift,
                          pairs.nsign, pairs.nkind)


forces_fn = jax.jit(lambda raw, x, i, j, sh, pt, nbr=None, nsh=None, nsg=None, nkd=None: -jax.grad(
    lambda y: _energy_arrays(raw, y, i, j, sh, pt, nbr, nsh, nsg, nkd))(x))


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
    bottom_rank/top_rank map a supercell atom index to its rank within its layer. Differentiable in raw (for fitting).
    Pair form only (global z normals): with local normals the cross blocks are not a sum of pair Hessians."""
    assert pairs.nbr is None, "cross_blocks is the pair-only analytic path; use hessian() with local normals"
    d = positions[pairs.j] - positions[pairs.i] + pairs.shift
    hv = jax.vmap(jax.hessian(lambda dd, t: pair_energy(raw, dd[None, :], t[None])[0]), in_axes=(0, 0))(
        d, pairs.ptype)
    flat = bottom_rank[pairs.i] * nt + top_rank[pairs.j]
    out = jax.ops.segment_sum(-hv, flat, num_segments=nb * nt)
    return out.reshape(nb, nt, 3, 3)


@_x64
def rigid_stiffness(raw, numbers, positions, cell, top=None, normals="z"):
    """d²E/ds² for a rigid in-plane/out-of-plane shift s of the top layer (eV/Å² per cell), 3x3 — direct, no Hessian."""
    top = top_layer(positions, cell) if top is None else top
    pairs = build_pairs(numbers, positions, cell, top, typing=typing_of(raw), normals=normals)
    x0 = jnp.asarray(positions)
    m = jnp.asarray(top, dtype=jnp.float64)[:, None]
    f = lambda s: energy(raw, x0 + m * s[None, :], pairs)
    return np.asarray(jax.hessian(f)(jnp.zeros(3)))


class InterlayerCalculator:
    """Minimal ASE-style calculator: energy, forces, and get_hessian (same interface the stiffness script uses)."""

    def __init__(self, raw, normals="z"):
        self.raw = np.asarray(raw, dtype=np.float64)  # converted to jax arrays inside the x64 scope
        self.typing = typing_of(self.raw)
        assert normals in NORMAL_MODES, normals
        self.normals = normals

    def _pairs(self, atoms):
        top = top_layer(atoms.positions, atoms.cell[:])
        return build_pairs(atoms.numbers, atoms.positions, atoms.cell[:], top, typing=self.typing,
                           normals=self.normals)

    @_x64
    def get_potential_energy(self, atoms):
        return float(energy(self.raw, jnp.asarray(atoms.positions), self._pairs(atoms)))

    @_x64
    def get_forces(self, atoms):
        p = self._pairs(atoms)
        return np.asarray(forces_fn(self.raw, jnp.asarray(atoms.positions), p.i, p.j, p.shift, p.ptype, p.nbr,
                                    p.nbr_shift, p.nsign, p.nkind))

    @_x64
    def get_hessian(self, atoms):
        return hessian(self.raw, atoms.positions, self._pairs(atoms))


def load_fit(fit_dir):
    """(raw, normals) of a saved fit; normals from fit.json args (default "z" for fits made before 2026-12-05)."""
    import json
    from pathlib import Path
    fit_dir = Path(fit_dir)
    raw = np.load(fit_dir / "raw.npy")
    normals = "z"
    fj = fit_dir / "fit.json"
    if fj.exists():
        normals = json.load(open(fj))["args"].get("normals", "z")
    return raw, normals
