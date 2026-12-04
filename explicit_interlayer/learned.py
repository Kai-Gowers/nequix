"""Learned interlayer correction (2026-12-03): E_inter = E_pair (fitted KC term, potential.py) + E_NN.

E_NN is a small E(3)-equivariant message-passing network (e3nn-jax, same building blocks as Nequix) that only learns
what the pair form cannot: how the other layer's presence loads the metal and far-side chalcogen (cross-layer force
constants plateaued at 39 % relative error for any pair fit).

Graph, per structure:
  * cross edges: atoms in DIFFERENT layers, r < R_CROSS — the only place the network senses the other layer.
  * intra edges: atoms in the SAME layer, r < R_INTRA — pass that information to the metal / far-side chalcogen.
Layer sequence (default "XIXI"): X = cross convolution, I = intra convolution.

Exact separation property (tested): every feature originates in the first cross convolution, which has NO
self/skip term, and every later operation maps zero features to zero (bias-free linears, silu/tanh gates with
f(0) = 0, bias-free readout). Hence E_NN = 0 exactly when no atom has a cross neighbour within R_CROSS, so isolated
layers belong entirely to the intralayer model (Nequix per layer) and E_inter -> 0 smoothly as layers separate.
"""
import math
from dataclasses import dataclass

import e3nn_jax as e3nn
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list

from nequix.model import MLP, bessel_basis, polynomial_cutoff

import potential as P

R_CROSS = 7.0
R_INTRA = 4.0
N_SPECIES = len(P.ELEMENTS)


# ----------------------------------------------------------------------------------------------------- graph
@dataclass
class Graph:
    species: np.ndarray  # (n,) index into P.ELEMENTS
    top: np.ndarray      # (n,) bool
    xs: np.ndarray       # cross edges: sender
    xr: np.ndarray       # cross edges: receiver
    xsh: np.ndarray      # (Ex, 3) Cartesian shift: vec = x[s] + sh - x[r]
    is_: np.ndarray      # intra edges
    ir: np.ndarray
    ish: np.ndarray


def build_graph(numbers, positions, cell, top, skin=0.3) -> Graph:
    a = Atoms(numbers=numbers, positions=positions, cell=cell, pbc=(True, True, False))
    r, s, S = neighbor_list("ijS", a, R_CROSS + skin)
    cross = top[r] != top[s]
    sh = S @ np.asarray(cell)
    r2, s2, S2 = neighbor_list("ijS", a, R_INTRA + skin)
    intra = top[r2] == top[s2]
    sh2 = S2 @ np.asarray(cell)
    return Graph(species=np.array([P.EL_INDEX[z] for z in numbers]), top=np.asarray(top),
                 xs=s[cross], xr=r[cross], xsh=sh[cross], is_=s2[intra], ir=r2[intra], ish=sh2[intra])


def concat_graphs(gs, natoms):
    """Disjoint union (one big graph); natoms[k] = atoms of graph k."""
    off = np.concatenate([[0], np.cumsum(natoms)[:-1]])
    cat = np.concatenate
    return Graph(species=cat([g.species for g in gs]), top=cat([g.top for g in gs]),
                 xs=cat([g.xs + o for g, o in zip(gs, off)]), xr=cat([g.xr + o for g, o in zip(gs, off)]),
                 xsh=cat([g.xsh for g in gs]), is_=cat([g.is_ + o for g, o in zip(gs, off)]),
                 ir=cat([g.ir + o for g, o in zip(gs, off)]), ish=cat([g.ish for g in gs]))


def graph_arrays(g: Graph):
    return {k: jnp.asarray(v) for k, v in g.__dict__.items()}


# ----------------------------------------------------------------------------------------------------- model
class Conv(eqx.Module):
    """Equivariant convolution (Nequix-style: linear, TP with Y_l(r̂) weighted by a radial MLP, linear, gate).
    skip=False for the first cross layer so that features exist only where a cross edge exists."""
    tp_irreps: e3nn.Irreps = eqx.field(static=True)
    avg_n: float = eqx.field(static=True)
    lin1: e3nn.equinox.Linear
    radial: MLP
    lin2: e3nn.equinox.Linear
    skip: object

    def __init__(self, key, irreps_in, irreps_out, sh_irreps, n_basis, avg_n, use_skip):
        # TP output layout taken from an actual (dummy) product, so the radial weights match it exactly
        self.tp_irreps = e3nn.tensor_product(e3nn.zeros(irreps_in, ()), e3nn.zeros(sh_irreps, ()),
                                             filter_ir_out=irreps_out).irreps
        self.avg_n = avg_n
        k1, k2, k3, k4 = jax.random.split(key, 4)
        self.lin1 = e3nn.equinox.Linear(irreps_in=irreps_in, irreps_out=irreps_in, key=k1)
        self.radial = MLP([n_basis, 32, 32, self.tp_irreps.num_irreps], use_bias=False, key=k2)
        gates = e3nn.Irreps(f"{irreps_out.num_irreps - irreps_out.count('0e')}x0e")
        full_out = (irreps_out + gates).regroup()
        self.lin2 = e3nn.equinox.Linear(irreps_in=self.tp_irreps, irreps_out=full_out, force_irreps_out=True, key=k3)
        self.skip = (e3nn.equinox.Linear(irreps_in=irreps_in, irreps_out=full_out, linear_type="indexed",
                                         num_indexed_weights=N_SPECIES, force_irreps_out=True, key=k4)
                     if use_skip else None)

    def __call__(self, feats, species, sh, basis, senders, receivers, n):
        m = self.lin1(feats)[senders]
        m = e3nn.tensor_product(m, sh, filter_ir_out=self.tp_irreps)
        w = jax.vmap(self.radial)(basis)  # (E, num_irreps): one learned radial weight per TP path
        m = m * w
        agg = e3nn.scatter_sum(m, dst=receivers, output_size=n) / math.sqrt(self.avg_n)
        out = self.lin2(agg)
        if self.skip is not None:
            out = out + self.skip(species, feats)
        return e3nn.gate(out, even_act=jax.nn.silu, odd_act=jax.nn.tanh, even_gate_act=jax.nn.silu)


class InterlayerNN(eqx.Module):
    seq: str = eqx.field(static=True)
    hidden: e3nn.Irreps = eqx.field(static=True)
    lmax: int = eqx.field(static=True)
    n_basis: int = eqx.field(static=True)
    embed: jax.Array
    convs: list
    readout: MLP
    scale: float = eqx.field(static=True)

    def __init__(self, key, seq="XIXI", hidden="16x0e+8x1o+8x1e+4x2e+4x2o", lmax=2, n_basis=8, n_embed=16,
                 scale=1e-3):
        self.seq, self.hidden, self.lmax, self.n_basis, self.scale = seq, e3nn.Irreps(hidden), lmax, n_basis, scale
        keys = jax.random.split(key, len(seq) + 2)
        self.embed = jax.random.normal(keys[0], (N_SPECIES, n_embed)) / math.sqrt(N_SPECIES)
        sh_irreps = e3nn.Irreps.spherical_harmonics(lmax)
        convs, irr = [], e3nn.Irreps(f"{n_embed}x0e")
        for k, c in enumerate(seq):
            avg = 30.0 if c == "X" else 8.0
            # declare only the hidden irreps this layer can actually produce from its input (the first layer sees
            # scalars only, so e.g. 1e/2o appear from the second layer on)
            tp = e3nn.tensor_product(e3nn.zeros(irr, ()), e3nn.zeros(sh_irreps, ()), filter_ir_out=self.hidden).irreps
            reach = {ir for _, ir in tp}
            if k > 0:
                reach |= {ir for _, ir in irr}  # skip connection carries the input irreps through
            out = e3nn.Irreps([(mul, ir) for mul, ir in self.hidden if ir in reach])
            convs.append(Conv(keys[k + 1], irr, out, sh_irreps, n_basis, avg, use_skip=k > 0))
            irr = out
        self.convs = convs
        self.readout = MLP([self.hidden.count("0e"), 16, 1], use_bias=False, key=keys[-1])

    def atom_energies(self, x, g):
        """x (n,3) positions; g dict from graph_arrays. Returns (n,) per-atom correction energies (eV)."""
        n = x.shape[0]
        feats = e3nn.IrrepsArray(f"{self.embed.shape[1]}x0e", self.embed[g["species"]])

        def edges(s, r, sh, rmax):
            v = x[s] + sh - x[r]
            d = jnp.linalg.norm(v, axis=-1)
            Y = e3nn.spherical_harmonics(e3nn.Irreps.spherical_harmonics(self.lmax), v, normalize=True,
                                         normalization="component")
            basis = bessel_basis(d, self.n_basis, rmax) * polynomial_cutoff(d, rmax, 6.0)[:, None]
            return Y, basis

        Yx, Bx = edges(g["xs"], g["xr"], g["xsh"], R_CROSS)
        Yi, Bi = edges(g["is_"], g["ir"], g["ish"], R_INTRA)
        for c, conv in zip(self.seq, self.convs):
            if c == "X":
                feats = conv(feats, g["species"], Yx, Bx, g["xs"], g["xr"], n)
            else:
                feats = conv(feats, g["species"], Yi, Bi, g["is_"], g["ir"], n)
        return self.scale * jax.vmap(self.readout)(feats.filter("0e").array)[:, 0]

    def energy(self, x, g):
        return jnp.sum(self.atom_energies(x, g))


# ------------------------------------------------------------------------------------------------ calculator
class LearnedInterlayerCalculator:
    """E_inter = pair (float64, potential.py) + NN (float32). Same interface as potential.InterlayerCalculator."""

    def __init__(self, raw, nn: InterlayerNN):
        self.pair = P.InterlayerCalculator(raw)
        self.raw = raw
        self.nn = nn
        self._e = eqx.filter_jit(lambda nn, x, g: nn.energy(x, g))
        self._f = eqx.filter_jit(lambda nn, x, g: -jax.grad(nn.energy)(x, g))

    def _g(self, atoms):
        top = P.top_layer(atoms.positions, atoms.cell[:])
        return graph_arrays(build_graph(atoms.numbers, atoms.positions, atoms.cell[:], top))

    def nn_energy(self, atoms):
        return float(self._e(self.nn, jnp.asarray(atoms.positions, self.nn.embed.dtype), self._g(atoms)))

    def get_potential_energy(self, atoms):
        return self.pair.get_potential_energy(atoms) + self.nn_energy(atoms)

    def get_forces(self, atoms):
        f = self._f(self.nn, jnp.asarray(atoms.positions, self.nn.embed.dtype), self._g(atoms))
        return self.pair.get_forces(atoms) + np.asarray(f, dtype=np.float64)

    def nn_hessian(self, atoms, chunk=48):
        n = len(atoms)
        g = self._g(atoms)
        dt = self.nn.embed.dtype
        x0 = jnp.asarray(atoms.positions, dt).ravel()
        # column blocks via Hessian-vector products (a full jax.hessian OOMs on 216-atom supercells)
        hvp = eqx.filter_jit(jax.vmap(lambda nn, x, g, v: jax.jvp(
            jax.grad(lambda xf: nn.energy(xf.reshape(n, 3), g)), (x,), (v,))[1], in_axes=(None, None, None, 0)))
        eye = np.eye(3 * n, dtype=np.float64)
        cols = [np.asarray(hvp(self.nn, x0, g, jnp.asarray(eye[i:i + chunk], dt)), dtype=np.float64)
                for i in range(0, 3 * n, chunk)]
        H = np.concatenate(cols, 0).T  # symmetric; rows of the stacked HVPs are columns
        return H.reshape(n, 3, n, 3).transpose(0, 2, 1, 3)

    def get_hessian(self, atoms):
        return self.pair.get_hessian(atoms) + self.nn_hessian(atoms)

    def rigid_stiffness(self, numbers, positions, cell):
        top = P.top_layer(positions, cell)
        K = P.rigid_stiffness(self.raw, numbers, positions, cell, top)
        g = graph_arrays(build_graph(numbers, positions, cell, top))
        dt = self.nn.embed.dtype
        x0 = jnp.asarray(positions, dt)
        m = jnp.asarray(top, dt)[:, None]
        Kn = jax.hessian(lambda s: self.nn.energy(x0 + m * s[None, :], g))(jnp.zeros(3, dt))
        return K + np.asarray(Kn, dtype=np.float64)


def save(path, nn: InterlayerNN, hyper: dict):
    import json
    with open(path, "wb") as f:
        f.write((json.dumps(hyper) + "\n").encode())
        eqx.tree_serialise_leaves(f, nn)


def load(path) -> InterlayerNN:
    import json
    with open(path, "rb") as f:
        hyper = json.loads(f.readline().decode())
        like = InterlayerNN(jax.random.PRNGKey(0), **hyper)
        return eqx.tree_deserialise_leaves(f, like)
