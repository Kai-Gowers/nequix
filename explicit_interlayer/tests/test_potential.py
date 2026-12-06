"""Correctness tests for explicit_interlayer/potential.py (run: uv run pytest explicit_interlayer/tests -q).

Uses real geometries (a registry-scan MoS2 2H cell, the twisted MoS2 m1 cell, a heterobilayer) and deliberately
perturbed, non-default parameters so every term (repulsion, transverse, attraction) contributes.
"""
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from ase.build import make_supercell
from ase.io import read

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import potential as P  # noqa: E402

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)  # tests run without Nequix in the process

WF = HERE.parent.parent / "workflow"
SCAN_2H = WF / "bilayer_examples_registry_scan6" / "MoS2_bilayer_2H" / "u0.000_v0.000_dz+0.00" / "POSCAR"
SCAN_HET = WF / "bilayer_examples_registry_scan6" / "MoS2_WTe2_3R" / "u0.167_v0.333_dz-0.10" / "POSCAR"
TWIST_M1 = WF / "FINAL_RESULTS_TWISTED" / "MoS2_twist_m1_near0" / "POSCAR"


@pytest.fixture(scope="module", params=["element", "sublayer"])
def raw(request):
    r = np.array(P.init_raw(seed=1, typing=request.param))
    rng = np.random.default_rng(7)
    r += 0.3 * rng.standard_normal(r.shape)  # non-default, pair-dependent parameters
    r[:, 4] += 1.5  # make the attraction clearly non-negligible
    return jnp.asarray(r)


@pytest.fixture(scope="module", params=["2H", "het", "m1"])
def atoms(request):
    return read({"2H": SCAN_2H, "het": SCAN_HET, "m1": TWIST_M1}[request.param])


def E(raw, a):
    return P.InterlayerCalculator(raw).get_potential_energy(a)


def test_layer_split(atoms):
    top = P.top_layer(atoms.positions, atoms.cell[:])
    assert 0 < top.sum() < len(atoms)
    z = atoms.positions[:, 2]
    assert z[top].min() > z[~top].max()  # these cells are not wrapped through the vacuum


def test_pairs_match_bruteforce():
    a = read(SCAN_HET)
    top = P.top_layer(a.positions, a.cell[:])
    p = P.build_pairs(a.numbers, a.positions, a.cell[:], top)
    got = sorted((int(i), int(j), *np.round(s, 6)) for i, j, s in zip(p.i, p.j, p.shift))
    exp = []
    cell = a.cell[:]
    for i in np.where(~top)[0]:
        for j in np.where(top)[0]:
            for n1 in range(-6, 7):
                for n2 in range(-6, 7):
                    s = n1 * cell[0] + n2 * cell[1]
                    if np.linalg.norm(a.positions[j] + s - a.positions[i]) < P.RC + 0.5:
                        exp.append((int(i), int(j), *np.round(s, 6)))
    assert got == sorted(exp)


def test_forces_match_finite_difference(raw, atoms):
    calc = P.InterlayerCalculator(raw)
    F = calc.get_forces(atoms)
    rng = np.random.default_rng(0)
    h = 1e-4
    for _ in range(6):
        k, c = rng.integers(len(atoms)), rng.integers(3)
        ap, am = atoms.copy(), atoms.copy()
        ap.positions[k, c] += h
        am.positions[k, c] -= h
        fd = -(E(raw, ap) - E(raw, am)) / (2 * h)
        assert abs(fd - F[k, c]) < 1e-6 + 1e-5 * abs(F[k, c]), (k, c, fd, F[k, c])


def test_newton_third_law(raw, atoms):
    F = P.InterlayerCalculator(raw).get_forces(atoms)
    top = P.top_layer(atoms.positions, atoms.cell[:])
    assert np.allclose(F.sum(0), 0, atol=1e-10)
    assert np.allclose(F[top].sum(0), -F[~top].sum(0), atol=1e-10)


def test_invariances(raw, atoms):
    e0 = E(raw, atoms)
    a = atoms.copy()
    a.positions += np.array([0.37, -1.21, 0.43])  # global translation (incl. z)
    assert abs(E(raw, a) - e0) < 1e-10
    a = atoms.copy()
    a.rotate(37.0, "z", rotate_cell=True)  # rotation about the layer normal
    assert abs(E(raw, a) - e0) < 1e-9
    a = atoms.copy()  # flip upside down (z -> -z): pair terms depend on r and rho only
    a.positions[:, 2] *= -1
    assert abs(E(raw, a) - e0) < 1e-9
    a = atoms.copy()  # top layer by a full lattice vector = same structure
    top = P.top_layer(atoms.positions, atoms.cell[:])
    a.positions[top] += atoms.cell[0]
    assert abs(E(raw, a) - e0) < 1e-9


def test_supercell_extensive(raw):
    a = read(SCAN_HET)
    sc = make_supercell(a, np.diag([3, 2, 1]))
    assert abs(E(raw, sc) - 6 * E(raw, a)) < 1e-8 * max(1, abs(E(raw, a)))


def test_cutoff_and_separation(raw):
    a = read(SCAN_2H)
    top = P.top_layer(a.positions, a.cell[:])
    b = a.copy()
    b.cell[2, 2] = 60.0
    b.positions[top, 2] += P.RC + 5  # no interlayer pair within RC
    assert E(raw, b) == 0.0


def test_taper_smooth_at_cutoff(raw):
    """Pair energy and its first two r-derivatives vanish continuously at RC, for every pair type and direction."""
    import jax
    for t in range(raw.shape[0]):
        for direction in (np.array([0.0, 0.0, 1.0]), np.array([0.6, 0.0, 0.8])):
            f = lambda r: P.pair_energy(raw, (r * direction)[None, :], jnp.array([t]))[0]
            d1, d2 = jax.grad(f), jax.grad(jax.grad(f))
            for r in (P.RC - 1e-4, P.RC, P.RC + 1e-3):
                assert abs(f(r)) < 1e-12 and abs(d1(r)) < 1e-9 and abs(d2(r)) < 1e-6, (t, r, f(r), d1(r), d2(r))
            assert f(P.RC - 1.0) != 0.0  # but not identically zero inside the cutoff


def test_hessian_fd_symmetry_asr(raw):
    a = read(SCAN_HET)
    sc = make_supercell(a, np.diag([2, 2, 1]))
    calc = P.InterlayerCalculator(raw)
    H = calc.get_hessian(sc)  # (n, n, 3, 3)
    n = len(sc)
    Hm = H.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    assert np.allclose(Hm, Hm.T, atol=1e-10)
    assert np.allclose(H.sum(axis=1), 0, atol=1e-9)  # acoustic sum rule (translation invariance)
    h = 1e-4
    for k, c in [(0, 0), (3, 2), (n - 1, 1)]:
        ap, am = sc.copy(), sc.copy()
        ap.positions[k, c] += h
        am.positions[k, c] -= h
        col = -(calc.get_forces(ap) - calc.get_forces(am)) / (2 * h)  # dF/dx_kc = -H[:, k, :, c]
        assert np.allclose(col, H[:, k, :, c], atol=1e-6), np.abs(col - H[:, k, :, c]).max()


def test_rigid_stiffness_direct_vs_fd(raw, atoms):
    K = P.rigid_stiffness(raw, atoms.numbers, atoms.positions, atoms.cell[:])
    top = P.top_layer(atoms.positions, atoms.cell[:])
    h = 2e-3
    for c in range(3):
        e = []
        for s in (-h, 0.0, h):
            b = atoms.copy()
            b.positions[top, c] += s
            e.append(E(raw, b))
        fd = (e[0] - 2 * e[1] + e[2]) / h**2
        assert abs(fd - K[c, c]) < 1e-5 + 1e-4 * abs(K[c, c]), (c, fd, K[c, c])


def test_rigid_stiffness_matches_hessian_projection(raw):
    """Independent path: Γ force constants of the primitive (Σ_R Φ(0,R) from a supercell Hessian) projected onto the
    ±½ rigid-layer pattern, exactly as scripts/rigid_layer_stiffness.py does for the DFT labels."""
    for path in (SCAN_HET, TWIST_M1):
        a = read(path)
        n = len(a)
        N = 3 if n < 20 else 2
        sc = make_supercell(a, np.diag([N, N, 1]))
        H = P.InterlayerCalculator(raw).get_hessian(sc)
        # supercell atom k maps to primitive atom k % n (ase make_supercell keeps the primitive order per image)
        assert np.allclose(sc.positions[:n], a.positions) and (sc.numbers == np.tile(a.numbers, N * N)).all()
        phi0 = np.zeros((n, n, 3, 3))
        for k in range(len(sc)):
            phi0[:, k % n] += H[:n, k]
        top = P.top_layer(a.positions, a.cell[:])
        s = np.where(top, 0.5, -0.5)
        K = P.rigid_stiffness(raw, a.numbers, a.positions, a.cell[:])
        for c in range(3):
            kr = np.einsum("i,j,ij->", s, s, phi0[:, :, c, c])
            # x + λu with u = ±½ per layer is a relative shift λ, so u·Φ·u = d²E/ds² of a top-layer-only shift s
            assert abs(kr - K[c, c]) < 1e-8 + 1e-6 * abs(K[c, c]), (path.name, c, kr, K[c, c])


def test_cross_blocks_match_full_hessian(raw):
    """Fitting path (pairwise analytic blocks) == autodiff Hessian of the total energy, cross-layer part."""
    a = read(SCAN_HET)
    sc = make_supercell(a, np.diag([3, 3, 1]))
    top = P.top_layer(sc.positions, sc.cell[:])
    H = P.InterlayerCalculator(raw).get_hessian(sc)
    pairs = P.build_pairs(sc.numbers, sc.positions, sc.cell[:], top, typing=P.typing_of(raw))
    rank = np.zeros(len(sc), int)
    rank[~top] = np.arange((~top).sum())
    rank[top] = np.arange(top.sum())
    from jax.experimental import enable_x64
    with enable_x64():
        cb = np.asarray(P.cross_blocks(jnp.asarray(raw, dtype=jnp.float64), jnp.asarray(sc.positions), pairs,
                                       jnp.asarray(rank), jnp.asarray(rank), int((~top).sum()), int(top.sum())))
    ref = H[np.ix_(np.where(~top)[0], np.where(top)[0])]
    assert np.abs(ref).max() > 1e-3  # non-trivial
    assert np.allclose(cb, ref, atol=1e-10), np.abs(cb - ref).max()


# ---------------------------------------------------------------- sublayer typing (2026-12-05)
@pytest.mark.parametrize("path", [SCAN_2H, SCAN_HET, TWIST_M1])
def test_sublayer_roles(path):
    """Each layer: every chalcogen is inner or outer, half each; inner ones are the ones facing the gap."""
    a = read(path)
    top = P.top_layer(a.positions, a.cell[:])
    t = P.atom_types(a.numbers, a.positions, a.cell[:], top, "sublayer")
    roles = np.array([P.SUB_TYPES[k][1] for k in t])
    z = a.positions[:, 2]
    for layer_top in (False, True):
        m = top == layer_top
        ch = m & np.isin(a.numbers, P.CHALC)
        assert (roles[m & np.isin(a.numbers, P.METALS)] == "M").all()
        assert (roles[ch] == "in").sum() == (roles[ch] == "out").sum() == ch.sum() // 2
        zin, zout = z[ch & (roles == "in")], z[ch & (roles == "out")]
        assert (zin.min() > zout.max()) if not layer_top else (zin.max() < zout.min())


@pytest.mark.parametrize("path", [SCAN_HET, TWIST_M1])
def test_sublayer_lift_is_exact(path):
    """element_to_sublayer reproduces the element potential exactly (energy, forces, rigid stiffness)."""
    r = np.array(P.init_raw(seed=3)) + 0.2 * np.random.default_rng(1).standard_normal((P.N_PAIR, 8))
    rs = P.element_to_sublayer(r)
    assert P.typing_of(rs) == "sublayer"
    a = read(path)
    ce, cs = P.InterlayerCalculator(r), P.InterlayerCalculator(rs)
    assert abs(ce.get_potential_energy(a) - cs.get_potential_energy(a)) < 1e-12
    assert np.allclose(ce.get_forces(a), cs.get_forces(a), atol=1e-12)
    assert np.allclose(P.rigid_stiffness(r, a.numbers, a.positions, a.cell[:]),
                       P.rigid_stiffness(rs, a.numbers, a.positions, a.cell[:]), atol=1e-12)


def test_sublayer_outer_parameters_matter():
    """Changing only an outer-chalcogen pair type changes the energy (outer atoms really get their own terms)."""
    a = read(SCAN_2H)
    rs = P.element_to_sublayer(np.array(P.init_raw(seed=2)))
    S = 16
    k = P.SUB_PAIR_INDEX[P.SUB_INDEX[(S, "out")], P.SUB_INDEX[(S, "in")]]
    rs2 = rs.copy()
    rs2[k, 2] += 1.0  # transverse strength C of S_out-S_in
    e1 = P.InterlayerCalculator(rs).get_potential_energy(a)
    e2 = P.InterlayerCalculator(rs2).get_potential_energy(a)
    assert abs(e2 - e1) > 1e-8
