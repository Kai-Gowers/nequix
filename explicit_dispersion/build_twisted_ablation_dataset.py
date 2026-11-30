"""One-off training set for the twisted-cell-in-training ablation (2026-11-30): v7 split train rows + ONE twisted row.

The twisted row is built by build_bare_subtract_dataset.process_material() unchanged, with two redirections:
  * BARE_SUBTRACT -> workflow/FINAL_RESULTS_TWISTED_BARE_PBE_SUBTRACT (D3-subtracted + invariance-projected FCs,
    workflow/twisted/subtract_d3_twisted.py);
  * unit-cell energy/stress from that dir's equilibrium.extxyz (the tracked PBE+D3 label of the relaxed twisted cell)
    instead of a production relaxation OUTCAR, minus D3 exactly as in unitcell_bare_efs().
forces = -F_D3(eq), stress = real bare stress, hessian = bare FC: the same row semantics as the 48.
The 39 v7 train rows are copied verbatim (checked: positions/hessian identical). val = the v7 val db (not copied).

  uv run python explicit_dispersion/build_twisted_ablation_dataset.py --cell MoS2_twist_m1_near0 \
      --output-root explicit_dispersion/data/v7_tmd_lrealf_plus_twm1_bare_subtract
"""
import argparse
import sys
from pathlib import Path

import ase.db
import numpy as np
from ase.io import read
from ase.stress import voigt_6_to_full_3x3_stress

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_bare_subtract_dataset as b  # noqa: E402

V7_TRAIN = HERE / "data" / "v7_tmd_lrealf_bare_subtract" / "train" / "dataset.aselmdb"
TWISTED = b.WORKFLOW_ROOT / "FINAL_RESULTS_TWISTED_BARE_PBE_SUBTRACT"


def unitcell_from_extxyz(name, poscar):
    eq = read(poscar.parent / "equilibrium.extxyz")
    ref = read(poscar)
    if len(eq) != len(ref) or np.abs(eq.cell.array - ref.cell.array).max() > 1e-3 or \
            np.abs(eq.get_scaled_positions() - ref.get_scaled_positions()).max() > 1e-4:
        sys.exit(f"{name}: equilibrium.extxyz geometry != POSCAR")
    s_ref = voigt_6_to_full_3x3_stress(eq.get_stress())
    d = b.d3_efs(ref)
    return {"n_uc": len(ref), "energy_bare": float(eq.get_potential_energy() - d["energy"]),
            "stress_bare": np.asarray(s_ref) - np.asarray(d["stress"]),
            "stress_pbe_d3": np.asarray(s_ref), "stress_d3": np.asarray(d["stress"])}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cell", required=True)
    p.add_argument("--output-root", type=Path, required=True)
    a = p.parse_args()
    out = a.output_root / "train" / "dataset.aselmdb"
    if a.output_root.exists():
        sys.exit(f"{a.output_root} exists; dataset dirs are immutable")
    out.parent.mkdir(parents=True)
    b.BARE_SUBTRACT = TWISTED
    b.unitcell_bare_efs = unitcell_from_extxyz
    src = list(ase.db.connect(str(V7_TRAIN)).select())
    with ase.db.connect(str(out)) as db:
        for r in src:
            db.write(r.toatoms(), data=dict(r.data))
        info = b.process_material(a.cell, db)
    chk = list(ase.db.connect(str(out)).select())
    assert len(chk) == len(src) + 1
    for r0, r1 in zip(src, chk):
        assert np.array_equal(r0.positions, r1.positions) and np.array_equal(r0.data["hessian"], r1.data["hessian"])
        assert np.array_equal(r0.forces, r1.forces) and np.array_equal(r0.stress, r1.stress) and r0.energy == r1.energy
    mats = [str(r.data["material"]) for r in chk]
    (out.parent / "materials.txt").write_text(
        f"# v7_tmd_lrealf train (39, verbatim) + twisted {a.cell} (bare-subtract, projected) — {len(mats)} rows\n"
        f"# Generated: uv run python {' '.join(sys.argv)}\n\n" + "\n".join(mats) + "\n")
    print(f"wrote {len(chk)} rows -> {out}")
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items()})


if __name__ == "__main__":
    main()
