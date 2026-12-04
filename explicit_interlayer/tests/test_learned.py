"""Correctness tests for the learned interlayer correction (explicit_interlayer/learned.py).

Random-initialised network with scale 1 (so the correction is O(eV) and every check is non-trivial), float64.
"""
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from ase.build import make_supercell  # noqa: E402
from ase.io import read  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import learned as Lm  # noqa: E402
import potential as P  # noqa: E402

WF = HERE.parent.parent / "workflow"
SCAN_HET = WF / "bilayer_examples_registry_scan6" / "MoS2_WTe2_3R" / "u0.167_v0.333_dz-0.10" / "POSCAR"
TWIST_M1 = WF / "FINAL_RESULTS_TWISTED" / "MoS2_twist_m1_near0" / "POSCAR"


@pytest.fixture(scope="module")
def nn():
    return Lm.InterlayerNN(jax.random.PRNGKey(3), scale=1.0)


def e_nn(nn, a, top=None):
    top = P.top_layer(a.positions, a.cell[:]) if top is None else top
    g = Lm.graph_arrays(Lm.build_graph(a.numbers, a.positions, a.cell[:], top))
    return float(nn.energy(jnp.asarray(a.positions), g))


@pytest.fixture(scope="module", params=["het", "m1"])
def atoms(request):
    return read({"het": SCAN_HET, "m1": TWIST_M1}[request.param])


def test_params_float64(nn):
    assert nn.embed.dtype == jnp.float64


def test_nonzero_and_zero_when_separated(nn, atoms):
    assert abs(e_nn(nn, atoms)) > 1e-4
    a = atoms.copy()
    top = P.top_layer(a.positions, a.cell[:])
    a.cell[2, 2] = 80.0
    a.positions[top, 2] += Lm.R_CROSS + 1.0  # every cross distance now > R_CROSS
    assert e_nn(nn, a, top) == 0.0


def test_smooth_through_cross_cutoff(nn):
    """Separate the layers so the closest cross pair crosses R_CROSS: energy -> 0 continuously."""
    a = read(SCAN_HET)
    a.cell[2, 2] = 80.0
    top = P.top_layer(a.positions, a.cell[:])

    def dmin(b):  # closest 3D cross-layer distance (incl. periodic images)
        g = Lm.build_graph(b.numbers, b.positions, b.cell[:], top, skin=3.0)
        return np.linalg.norm(b.positions[g.xs] + g.xsh - b.positions[g.xr], axis=1).min()

    es = []
    for target in (Lm.R_CROSS - 0.02, Lm.R_CROSS - 0.01, Lm.R_CROSS - 0.001):
        b = a.copy()
        for _ in range(50):  # move the top layer along z until the closest cross pair sits at `target`
            b.positions[top, 2] += target - dmin(b)
        assert abs(dmin(b) - target) < 1e-9
        es.append(abs(e_nn(nn, b, top)))
    assert es[0] > es[1] > es[2] and es[2] < 1e-12  # polynomial envelope (p=6): vanishes like (R-r)^6


def test_invariances(nn, atoms):
    e0 = e_nn(nn, atoms)
    a = atoms.copy()
    a.positions += np.array([0.31, -2.2, 0.7])
    assert abs(e_nn(nn, a) - e0) < 1e-10
    perm = np.random.default_rng(0).permutation(len(atoms))
    assert abs(e_nn(nn, atoms[perm]) - e0) < 1e-10
    a = atoms.copy()
    a.rotate(41.0, "z", rotate_cell=True)
    assert abs(e_nn(nn, a) - e0) < 1e-9
    R = Rotation.from_euler("xyz", [23, -51, 77], degrees=True).as_matrix()  # general 3D rotation
    a = atoms.copy()
    top = P.top_layer(a.positions, a.cell[:])
    a.positions = a.positions @ R.T
    a.cell = a.cell[:] @ R.T
    assert abs(e_nn(nn, a, top) - e0) < 1e-9
    a = atoms.copy()  # mirror z -> -z (improper; parity-aware irreps => invariant)
    a.positions[:, 2] *= -1
    assert abs(e_nn(nn, a, top) - e0) < 1e-9


def test_extensive(nn):
    a = read(SCAN_HET)
    sc = make_supercell(a, np.diag([2, 3, 1]))
    assert abs(e_nn(nn, sc) - 6 * e_nn(nn, a)) < 1e-9 * max(1, abs(e_nn(nn, a)))


def test_forces_hessian(nn):
    a = read(SCAN_HET)
    sc = make_supercell(a, np.diag([2, 2, 1]))
    calc = Lm.LearnedInterlayerCalculator(P.init_raw(0), nn)
    F = calc.get_forces(sc) - calc.pair.get_forces(sc)
    h = 1e-4
    for k, c in [(0, 0), (5, 2), (17, 1)]:
        ap, am = sc.copy(), sc.copy()
        ap.positions[k, c] += h
        am.positions[k, c] -= h
        fd = -(calc.nn_energy(ap) - calc.nn_energy(am)) / (2 * h)
        assert abs(fd - F[k, c]) < 1e-6 + 1e-5 * abs(F[k, c]), (k, c, fd, F[k, c])
    H = calc.nn_hessian(sc)
    n = len(sc)
    Hm = H.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    assert np.allclose(Hm, Hm.T, atol=1e-8)
    assert np.allclose(H.sum(axis=1), 0, atol=1e-8)
    for k, c in [(1, 0), (9, 2)]:
        ap, am = sc.copy(), sc.copy()
        ap.positions[k, c] += h
        am.positions[k, c] -= h
        col = -(calc.get_forces(ap) - calc.pair.get_forces(ap) - calc.get_forces(am) + calc.pair.get_forces(am)) / (2 * h)
        assert np.allclose(col, H[:, k, :, c], atol=1e-6), np.abs(col - H[:, k, :, c]).max()


def test_rigid_stiffness(nn, atoms):
    calc = Lm.LearnedInterlayerCalculator(P.init_raw(0), nn)
    K = calc.rigid_stiffness(atoms.numbers, atoms.positions, atoms.cell[:])
    top = P.top_layer(atoms.positions, atoms.cell[:])
    h = 2e-3
    for c in range(3):
        e = []
        for s in (-h, 0.0, h):
            b = atoms.copy()
            b.positions[top, c] += s
            e.append(calc.get_potential_energy(b))
        fd = (e[0] - 2 * e[1] + e[2]) / h**2
        assert abs(fd - K[c, c]) < 1e-4 + 1e-4 * abs(K[c, c]), (c, fd, K[c, c])


def test_save_load_roundtrip(nn, tmp_path):
    a = read(SCAN_HET)
    Lm.save(tmp_path / "m.eqx", nn, {"scale": 1.0})
    nn2 = Lm.load(tmp_path / "m.eqx")
    assert np.isclose(e_nn(nn2, a), e_nn(nn, a), rtol=1e-12, atol=0)
