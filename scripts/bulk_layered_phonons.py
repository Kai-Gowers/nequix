#!/usr/bin/env python3
"""
Bulk (3D, untwisted) 2H TMD phonons with the pretrained and fine-tuned models (2026-12-01).

PI question: is the twisted Γ-shear failure a fine-tuning problem, given the base model was trained on 3D bulk?
Test: bulk 2H-MX2 (P6_3/mmc, 2 layers per cell, van der Waals stacking, no vacuum), experimental cells.
Per material × model × geometry:
  * geometry "exp":     experimental a, c; internal z of the chalcogen relaxed by the model (cell fixed)
  * geometry "relaxed": cell + positions relaxed by the model (FrechetCellFilter, symmetry kept)
  * phonons: analytic model Hessian on a 4x4x2 supercell (phonopy symmetry on, ASR symmetrized),
    path Γ-M-K-Γ-A, Γ-centred 16x16x6 mesh; lowest frequency anywhere, and the Γ rigid-layer modes
    (layers moving against each other: shear E2g(2) doublet, breathing B2g(2)) identified by overlap.
Models: omat-1 (pretrained, PBE, no dispersion), omat-1 + explicit D3, v7 all-48 + D3 (fine-tuned on 2D bilayers).
Experiment for comparison (room-T Raman, rigid-layer shear E2g(2)): MoS2 ~32 cm^-1 = 0.96 THz.

  uv run python scripts/bulk_layered_phonons.py --out phonon_comparisons/bulk_2h_2026-12-01
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.constraints import FixSymmetry
from ase.optimize import BFGS
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "explicit_dispersion"))
from d3 import NequixD3Calculator, d3_hessian_analytic  # noqa: E402

# experimental 2H structures (a, c in Å; chalcogen z in P6_3/mmc 4f)
EXP = {
    "MoS2": (3.160, 12.294, 0.621),
    "MoSe2": (3.288, 12.920, 0.621),
    "WS2": (3.153, 12.323, 0.622),
    "WSe2": (3.282, 12.960, 0.621),
    "MoTe2": (3.519, 13.964, 0.621),
}


def bulk_2h(name):
    """P6_3/mmc: M at 2c (1/3,2/3,1/4), (2/3,1/3,3/4); X at 4f with z ≈ 0.621, i.e. each M sandwiched by two X at
    height h = (0.75 - z) along c (≈ 1.59 Å for MoS2), the second layer rotated by 180° (2H)."""
    a, c, z = EXP[name]
    m = "Mo" if name.startswith("Mo") else "W"
    x = name[len(m):-1]
    h = 0.75 - z
    cell = np.array([[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, c]])
    frac = [[1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75],
            [2 / 3, 1 / 3, 0.25 + h], [2 / 3, 1 / 3, 0.25 - h],
            [1 / 3, 2 / 3, 0.75 + h], [1 / 3, 2 / 3, 0.75 - h]]
    return Atoms([m, m, x, x, x, x], scaled_positions=frac, cell=cell, pbc=True)


def relax(atoms, calc, cell, fmax=1e-3, steps=400):
    a = atoms.copy()
    a.calc = calc
    a.set_constraint(FixSymmetry(a))
    opt = BFGS(FrechetCellFilter(a) if cell else a, logfile=None)
    opt.run(fmax=fmax, steps=steps)
    a.set_constraint()
    return a, opt.get_number_of_steps()


def phonons(atoms, hess_fn):
    unit = PhonopyAtoms(symbols=atoms.get_chemical_symbols(), positions=atoms.positions, cell=atoms.cell[:])
    ph = Phonopy(unit, supercell_matrix=np.diag([4, 4, 2]), log_level=0)
    sc = Atoms(numbers=ph.supercell.numbers, positions=ph.supercell.positions, cell=ph.supercell.cell, pbc=True)
    ph.force_constants = hess_fn(sc)
    ph.symmetrize_force_constants()
    G, M, K, A = [0, 0, 0], [0.5, 0, 0], [1 / 3, 1 / 3, 0], [0, 0, 0.5]
    path = [np.linspace(p, q, 61) for p, q in ((G, M), (M, K), (K, G), (G, A))]
    ph.run_band_structure(path)
    fb = np.vstack(ph.get_band_structure_dict()["frequencies"])
    ph.run_mesh([16, 16, 6], is_gamma_center=True)
    fm = ph.get_mesh_dict()["frequencies"]
    # Γ rigid-layer modes: layer 1 = atoms with frac z in (0, 0.5)
    ph.run_qpoints([[0, 0, 0]], with_eigenvectors=True)
    d = ph.get_qpoints_dict()
    f, V = d["frequencies"][0], d["eigenvectors"][0]
    m = np.array(ph.primitive.masses)
    zf = ph.primitive.scaled_positions[:, 2] % 1.0
    top = zf > 0.5
    out = {}
    for k, lab in enumerate(("shear_x", "shear_y", "breathing")):
        v = np.zeros((len(m), 3))
        v[:, k] = np.where(top, 1 / m[top].sum(), -1 / m[~top].sum()) * np.sqrt(m)
        v = v.ravel() / np.linalg.norm(v)
        ov = np.abs(v @ V) ** 2
        out[lab] = float(f[int(ov.argmax())])
    i = np.unravel_index(fb.argmin(), fb.shape)
    return {"band_min": float(fb.min()), "band_min_index": [int(i[0]), int(i[1])], "mesh_min": float(fm.min()),
            "mesh_n_neg": int((fm < -1e-3).sum()), "gamma_low6": [round(float(x), 4) for x in np.sort(f)[:6]],
            "gamma_shear": round(0.5 * (out["shear_x"] + out["shear_y"]), 4), "gamma_breathing": round(out["breathing"], 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "phonon_comparisons" / "bulk_2h_2026-12-01"))
    ap.add_argument("--materials", nargs="*", default=list(EXP))
    ap.add_argument("--models", nargs="*", default=["omat1", "omat1+d3", "v7all48+d3"])
    ap.add_argument("--geoms", nargs="*", default=["exp", "relaxed"])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from nequix.calculator import NequixCalculator
    base = {"omat1": NequixCalculator(model_path=str(ROOT / "models" / "nequix-omat-1.nqx"), backend="jax", use_kernel=False)}
    if any(k.startswith("v7") for k in args.models):
        base["v7all48"] = NequixCalculator(model_path=str(ROOT / "checkpoints" / "nequix-healthy-2d-pft-v7-tmd-lrealf-all48-omat-baresub-e20.nqx"),
                                           backend="jax", use_kernel=False)
    rows = []
    for name in args.materials:
        a0 = bulk_2h(name)
        for mk in args.models:
            b = base[mk.replace("+d3", "")]
            d3 = mk.endswith("+d3")
            calc = NequixD3Calculator(b) if d3 else b
            hess = (lambda sc, b=b: np.asarray(b.get_hessian(sc)) + d3_hessian_analytic(sc)) if d3 else \
                   (lambda sc, b=b: np.asarray(b.get_hessian(sc)))
            for geom in args.geoms:
                at, nsteps = relax(a0, calc, cell=(geom == "relaxed"))
                at.calc = calc
                r = {"material": name, "model": mk, "geom": geom, "relax_steps": nsteps,
                     "a": round(float(at.cell.cellpar()[0]), 4), "c": round(float(at.cell.cellpar()[2]), 4),
                     "fmax": round(float(np.abs(at.get_forces()).max()), 5),
                     "stress_GPa_xx_zz": [round(float(at.get_stress()[0]) * 160.2177, 3), round(float(at.get_stress()[2]) * 160.2177, 3)]}
                r.update(phonons(at, hess))
                rows.append(r)
                print(f"{name:6s} {mk:11s} {geom:8s} a={r['a']:.3f} c={r['c']:.3f} σzz={r['stress_GPa_xx_zz'][1]:+.2f} GPa | "
                      f"min band {r['band_min']:+.3f} mesh {r['mesh_min']:+.3f} ({r['mesh_n_neg']} neg) | Γ shear {r['gamma_shear']:+.3f} "
                      f"breathing {r['gamma_breathing']:+.3f} THz", flush=True)
                (out / "results.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
