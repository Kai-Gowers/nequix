"""Evaluate E_inter = pair + learned correction (2026-12-03). Same protocol as evaluate.py.

Validation: untwisted rigid shear/breathing stiffness vs DFT FC labels (42 bilayers) and cross-layer FC relative
error ||Φ_fit - Φ_dft|| / ||Φ_dft|| per bilayer (pair cross blocks + NN Hessian cross blocks).
--test: twisted rigid stiffness and the m1 rigid slide (look once, after selection).

  uv run python explicit_interlayer/evaluate_learned.py --pair explicit_interlayer/fits/v2_ew050 \
      --model explicit_interlayer/learned_fits/l1/best.eqx [--test]
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from ase import Atoms

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import learned as Lm  # noqa: E402
import potential as P  # noqa: E402
from evaluate import TWISTED, WF, labels, prim_of  # noqa: E402  (evaluate.py imports fit.py only inside main)
from train_learned import pair_cross  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--skip-val", action="store_true", help="with --test: skip the (slow) untwisted validation")
    a = ap.parse_args()
    raw = np.load(a.pair / "raw.npy")
    calc = Lm.LearnedInterlayerCalculator(raw, Lm.load(a.model))
    lab = labels()
    scan = pickle.load(open(HERE / "cache" / "scan.pkl", "rb"))
    fcs = pickle.load(open(HERE / "cache" / "fc.pkl", "rb"))
    res = {"untwisted": [], "fc_rel_err": {}, "twisted": [], "slide": []}

    def k_area(prim):
        K = calc.rigid_stiffness(prim.numbers, prim.positions, prim.cell)
        area = float(np.linalg.norm(np.cross(prim.cell[0], prim.cell[1])))
        return {c: 1e3 * K[i, i] / area for i, c in enumerate("xyz")}

    for m in ([] if a.skip_val else sorted(scan)):
        k = k_area(prim_of(WF / "FINAL_RESULTS_HEALTHY" / m))
        L = lab[m]["label_bare"]
        kx, kz = float(L["krigid_x"]), float(L["krigid_z"])
        v = fcs[m]
        sc = Atoms(numbers=v["numbers"], positions=v["positions"], cell=v["cell"], pbc=(True, True, False))
        H = calc.nn_hessian(sc)
        top = v["top"]
        cross = pair_cross(raw, v) + H[np.ix_(np.where(~top)[0], np.where(top)[0])]
        fe = float(np.linalg.norm(cross - v["cross"]) / np.linalg.norm(v["cross"]))
        fe_pair = float(np.linalg.norm(pair_cross(raw, v) - v["cross"]) / np.linalg.norm(v["cross"]))
        r = {"material": m, "split": L["group"], "kx": k["x"], "kx_dft": kx, "kz": k["z"], "kz_dft": kz,
             "kx_err_pct": 100 * (k["x"] / kx - 1), "kz_err_pct": 100 * (k["z"] / kz - 1), "fc_rel": fe,
             "fc_rel_pair": fe_pair}
        res["untwisted"].append(r)
        print(f"{m:18s} {L['group']:13s} kx {k['x']:6.2f} vs {kx:6.2f} ({r['kx_err_pct']:+5.1f}%)  kz {k['z']:6.2f} vs "
              f"{kz:6.2f} ({r['kz_err_pct']:+5.1f}%)  FC rel {fe:.3f} (pair {fe_pair:.3f})", flush=True)
    for grp in ("train", "val", "novel_pairing"):
        g = [r for r in res["untwisted"] if r["split"] == grp]
        if not g:
            continue
        ex, ez = np.array([r["kx_err_pct"] for r in g]), np.array([r["kz_err_pct"] for r in g])
        print(f"  {grp:13s} n={len(g):2d}  shear |err| {np.abs(ex).mean():5.1f}% (bias {ex.mean():+5.1f}%)  breathing "
              f"|err| {np.abs(ez).mean():5.1f}%  FC rel {np.mean([r['fc_rel'] for r in g]):.3f} "
              f"(pair {np.mean([r['fc_rel_pair'] for r in g]):.3f})")

    if a.test:
        print("\n== TEST: twisted rigid stiffness (meV/Å⁴) ==")
        for m in TWISTED:
            k = k_area(prim_of(WF / "FINAL_RESULTS_TWISTED" / m))
            L = lab[m]
            if "label_bare" in L:
                kx, kz = float(L["label_bare"]["krigid_x"]), float(L["label_bare"]["krigid_z"])
            else:
                kx = float(L["label_pbed3"]["krigid_x"]) - float(L["d3"]["krigid_x"])
                kz = float(L["label_pbed3"]["krigid_z"]) - float(L["d3"]["krigid_z"])
            res["twisted"].append({"cell": m, "kx": k["x"], "kx_dft": kx, "kz": k["z"], "kz_dft": kz})
            print(f"  {m:26s} shear {k['x']:7.3f} vs {kx:7.3f} ({100 * (k['x'] / kx - 1):+6.1f}%) | breathing "
                  f"{k['z']:6.2f} vs {kz:6.2f} ({100 * (k['z'] / kz - 1):+5.1f}%)")
        print("\n== TEST: twisted m1 cross-FC relative error (bare PBE) ==")
        res["twisted_fc"] = {}
        for m, v in pickle.load(open(HERE / "cache" / "fc_twisted.pkl", "rb")).items():
            sc = Atoms(numbers=v["numbers"], positions=v["positions"], cell=v["cell"], pbc=(True, True, False))
            top = v["top"]
            pc = pair_cross(raw, v)
            H = calc.nn_hessian(sc)[np.ix_(np.where(~top)[0], np.where(top)[0])]
            nrm = np.linalg.norm(v["cross"])
            res["twisted_fc"][m] = {"fc_rel": float(np.linalg.norm(pc + H - v["cross"]) / nrm),
                                    "fc_rel_pair": float(np.linalg.norm(pc - v["cross"]) / nrm)}
            print(f"  {m:26s} FC rel {res['twisted_fc'][m]['fc_rel']:.3f} (pair {res['twisted_fc'][m]['fc_rel_pair']:.3f})")
        print("\n== TEST: m1 rigid slide ==")
        rows = pickle.load(open(HERE / "cache" / "slide.pkl", "rb"))
        meta = json.load(open(WF / "bilayer_examples_twisted_slide" / "MoS2_twist_m1_near0" / "scan.json"))
        cfg = {c["tag"]: c for c in meta["configs"]}
        at = lambda r: Atoms(numbers=r["numbers"], positions=r["positions"], cell=r["cell"], pbc=(True, True, False))
        ref = next(r for r in rows if r["config"] == "ref")
        e_ref = calc.get_potential_energy(at(ref))
        for r in sorted(rows, key=lambda r: r["config"]):
            s = np.array([*cfg[r["config"]]["slide_A"], 0.0])
            u = s / np.linalg.norm(s) if np.linalg.norm(s) > 0 else np.zeros(3)
            F = calc.get_forces(at(r))
            row = {"config": r["config"], "dE": 1e3 * (calc.get_potential_energy(at(r)) - e_ref),
                   "dE_dft": 1e3 * (r["energy"] - ref["energy"]), "Fpar": 1e3 * F[r["top"]].sum(0) @ u,
                   "Fpar_dft": 1e3 * r["forces"][r["top"]].sum(0) @ u}
            res["slide"].append(row)
            print(f"  {r['config']:18s} ΔE {row['dE']:8.2f} vs {row['dE_dft']:8.2f} meV | F∥ {row['Fpar']:7.2f} vs "
                  f"{row['Fpar_dft']:7.2f} meV/Å")
    out = a.model.parent / (a.model.stem + ("_eval_test.json" if a.test else "_eval_val.json"))
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
