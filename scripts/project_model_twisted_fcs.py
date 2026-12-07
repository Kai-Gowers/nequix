#!/usr/bin/env python3
"""
Invariance projection of MODEL twisted force constants (2026-12-01 quick check).

Question: does the cutoff-free invariance projection the DFT twisted references get
(workflow/phonopy/project_invariant_force_constants.py, imported unchanged; pins on: rigid-layer Γ block +
3 lowest optical Γ modes) make the model's twisted phonons free of negative frequencies?
hiphive is not used: its real-space cutoff truncates the interlayer block of moiré cells (workflow/CLAUDE.md).

Per cell × model × geometry (fixed = DFT geometry; relaxpos = the model-relaxed structure saved by
eval_twisted_phonons.py), model+D3 Hessian on the reference supercell, ASR-symmetrized (= what the evals use) → raw;
then projected. Reports Γ lowest optical modes, band-path min, near-Γ ZA scan min and mesh min, raw vs projected.

  uv run python scripts/project_model_twisted_fcs.py --out phonon_comparisons/twisted_fc_projection_2026-12-01
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import phonopy
from ase.io import read
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms

ROOT = Path(__file__).parent.parent
WF = ROOT.parent / "workflow"
sys.path.insert(0, str(WF / "phonopy"))
from project_invariant_force_constants import band_path, evaluate, project  # noqa: E402

sys.path.insert(0, str(ROOT / "explicit_dispersion"))
from d3 import NequixD3Calculator  # noqa: E402

CK = ROOT / "checkpoints"
MODELS = {
    "v7_lrealf_all48": CK / "nequix-healthy-2d-pft-v7-tmd-lrealf-all48-omat-baresub-e20.nqx",
    "v7_twm1": CK / "nequix-healthy-2d-pft-v7-tmd-lrealf-plus-twm1-omat-baresub-e20.nqx",
    # 2026-12-03: co-train models (keys = eval tags, so relaxpos_<key>/ resolves)
    "v7_twm1_cotrain_maeextra": CK / "nequix-healthy-2d-pft-v7-tmd-lrealf-plus-twm1-cotrain-slide-registry-maeextra-omat-baresub-e20.nqx",
    "v7_twm1_cotrain_mae_shear02": CK / "nequix-healthy-2d-pft-v7-tmd-lrealf-plus-twm1-cotrain-slide-registry-maeextra-shear02-omat-baresub-e20.nqx",
    "v7_twm1_cotrain_mae_shear10": CK / "nequix-healthy-2d-pft-v7-tmd-lrealf-plus-twm1-cotrain-slide-registry-maeextra-shear10-omat-baresub-e20.nqx",
    # 2026-12-05: registry-scan-only co-train; geoms relaxfollow / relaxrattle01follow = mode-followed minima
    "v7_cotrain_regonly_mae": CK / "nequix-healthy-2d-pft-v7-tmd-lrealf-cotrain-registry-only-maeextra-omat-baresub-e20.nqx",
    # 2026-12-06: scan-subset ablations of regonly (sbatch/perlmutter/submit_regsub_ablations.sh); rep1 = full-scan replicate
    **{f"v7_regsub_{v}_mae": CK / f"nequix-healthy-2d-pft-v7-tmd-lrealf-cotrain-regsub-{v}-maeextra-omat-baresub-e20.nqx"
       for v in ("highsym", "grid3", "dz0", "dz3", "stride3", "minimal", "rep1", "grid3s1", "stride3s1")},
}
CELLS = ["MoS2_twist_m1_near0", "MoS2_WS2_twist_m1_near0", "MoS2_twist_m2_near0", "MoS2_WS2_twist_m2_near0", "MoS2_twist_m3_near0"]


def summarize(r):
    # lowest 6 Γ frequencies incl. the 3 acoustic zeros (an imaginary shear pair sorts below them)
    return {"gamma_low6": [round(x, 4) for x in sorted(r["gamma6"])], "band_min": round(r["band_min"], 4),
            "nearG_GM_min": round(r["GM"]["min"], 4), "nearG_GK_min": round(r["GK"]["min"], 4),
            "mesh_min": round(r["mesh_min"], 4), "mesh_n_neg": r["mesh_n_neg"],
            "GM_char_z": round(r["GM"]["char_at_min"]["z_frac"], 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "phonon_comparisons" / "twisted_fc_projection_2026-12-01"))
    ap.add_argument("--cells", nargs="*", default=CELLS)
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--geoms", nargs="*", default=["fixed", "relaxpos"])
    ap.add_argument("--mesh", type=int, default=24)
    ap.add_argument("--k", type=int, default=1, help="supercell diag(k,k,1) for cells without a DFT reference")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from nequix.calculator import NequixCalculator

    results = []
    for mk in args.models:
        calc = NequixD3Calculator(NequixCalculator(model_path=str(MODELS[mk]), backend="jax", use_kernel=False))
        for cell in args.cells:
            ref_yaml = WF / "FINAL_RESULTS_TWISTED" / cell / "phonopy.yaml"
            if ref_yaml.exists():
                ref = phonopy.load(str(ref_yaml), produce_fc=False, log_level=0)
                sc_matrix, prim_matrix = ref.supercell_matrix, ref.primitive_matrix
            else:
                # model-only cell (no DFT reference, e.g. small-angle m >= 4): diag(k, k, 1), as-built geometry
                ref = None
                sc_matrix, prim_matrix = np.diag([args.k, args.k, 1]), None
                print(f"{cell}: no DFT reference, supercell diag({args.k},{args.k},1)", flush=True)
            for geom in args.geoms:
                if geom == "fixed":
                    if ref is not None:
                        unit = ref.unitcell
                    else:
                        a = read(WF / "twisted" / "structures" / cell / "POSCAR")
                        unit = PhonopyAtoms(symbols=a.get_chemical_symbols(), positions=a.positions, cell=a.cell[:])
                else:
                    # geom = eval directory prefix (relaxpos, relaxfollow, relaxrattle01follow)
                    f = ROOT / "phonon_comparisons" / "twisted" / cell / f"{geom}_{mk}" / "relaxed_structures" / f"{cell}_ft.vasp"
                    a = read(f)
                    unit = PhonopyAtoms(symbols=a.get_chemical_symbols(), positions=a.positions, cell=a.cell[:])
                ph = Phonopy(unit, supercell_matrix=sc_matrix, primitive_matrix=prim_matrix,
                             is_symmetry=False, log_level=0)
                from ase import Atoms
                sc = Atoms(numbers=ph.supercell.numbers, positions=ph.supercell.positions, cell=ph.supercell.cell, pbc=True)
                ph.force_constants = np.asarray(calc.get_hessian(sc))
                ph.symmetrize_force_constants()
                fc_raw = np.array(ph.force_constants)
                fc_in, fc_proj, info = project(ph, fc_raw)
                r0 = evaluate(ph, fc_in, info, args.mesh)
                r0["band_min"] = float(band_path(ph, [51, 51, 51]).min())
                r1 = evaluate(ph, fc_proj, info, args.mesh)
                fb1 = band_path(ph, [51, 51, 51])
                r1["band_min"] = float(fb1.min())
                ph.force_constants = fc_in
                fb0 = band_path(ph, [51, 51, 51])
                hi = fb0 > 1.0
                row = {"model": mk, "cell": cell, "geom": geom, "raw": summarize(r0), "projected": summarize(r1),
                       "band_rmse_change_above1THz": round(float(np.sqrt(np.mean((fb1[hi] - fb0[hi]) ** 2))), 5),
                       "dPhi_rms": info["dPhi_rms"], "resid_input": info["resid_input"]}
                results.append(row)
                print(f"{mk:16s} {cell:24s} {geom:8s}\n   raw  {row['raw']}\n   proj {row['projected']}  "
                      f"Δbands>1THz {row['band_rmse_change_above1THz']}", flush=True)
                (out / "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
