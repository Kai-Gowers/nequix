"""Evaluate a fitted E_inter (2026-12-03).

Validation (used for choosing fit settings): rigid shear (x) / breathing (z) stiffness of the 42 untwisted bilayers at
their DFT geometry vs the DFT force-constant labels (label_bare, phonon_comparisons/rigid_layer_stiffness_2026-12-01).
These labels are independent of the fit data (scan registry grid spacing ~0.5 Å; labels are finite-displacement FCs).

Test (--test; look once, after settings are frozen):
  * twisted cells: rigid stiffness vs DFT (m1 label_bare; others label_pbed3 - D3, D3 shear part <= 0.02 meV/Å⁴)
  * twisted MoS2 m1 rigid slide: ΔE and top-layer net force vs the 19 DFT single points

  uv run python explicit_interlayer/evaluate.py explicit_interlayer/fits/v1 [--test]
"""
import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import phonopy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import potential as P  # noqa: E402

ROOT = HERE.parent
WF = ROOT.parent / "workflow"
LABELS = ROOT / "phonon_comparisons" / "rigid_layer_stiffness_2026-12-01" / "stiffness.csv"
TWISTED = ["MoS2_twist_m1_near0", "MoS2_WS2_twist_m1_near0", "MoS2_twist_m2_near0", "MoS2_WS2_twist_m2_near0",
           "MoS2_twist_m3_near0"]


def labels():
    rows = list(csv.DictReader(open(LABELS)))
    out = {}
    for r in rows:
        out.setdefault(r["material"], {})[r["source"]] = r
    return out


NORMALS = "z"  # set from the fit in main()


def k_per_area(raw, prim):
    """Rigid stiffness (meV/Å⁴) for x, y, z from the phonopy primitive cell."""
    pos, cell = prim.positions, prim.cell
    K = P.rigid_stiffness(raw, prim.numbers, pos, cell, normals=NORMALS)
    area = float(np.linalg.norm(np.cross(cell[0], cell[1])))
    return {c: 1e3 * K[i, i] / area for i, c in enumerate("xyz")}, K


def prim_of(d):
    return phonopy.load(str(d / "phonopy.yaml"), produce_fc=False, log_level=0).primitive


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fit", type=Path)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    global NORMALS
    raw, NORMALS = P.load_fit(a.fit)
    print(f"fit {a.fit}: typing {P.typing_of(raw)}, normals {NORMALS}")
    lab = labels()
    scan = pickle.load(open(HERE / "cache" / "scan.pkl", "rb"))
    res = {"untwisted": [], "twisted": [], "slide": []}

    print(f"{'bilayer':18s} {'split':13s} {'kx fit':>7s} {'kx DFT':>7s} {'err%':>6s} | {'kz fit':>7s} {'kz DFT':>7s} "
          f"{'err%':>6s} | xy-anis")
    for m in sorted(scan):
        prim = prim_of(WF / "FINAL_RESULTS_HEALTHY" / m)
        k, K = k_per_area(raw, prim)
        L = lab[m]["label_bare"]
        kx, kz = float(L["krigid_x"]), float(L["krigid_z"])
        split = L["group"]
        r = {"material": m, "split": split, "kx": k["x"], "kx_dft": kx, "kz": k["z"], "kz_dft": kz,
             "kx_err_pct": 100 * (k["x"] / kx - 1), "kz_err_pct": 100 * (k["z"] / kz - 1),
             "xy_anisotropy": abs(k["x"] - k["y"]) / abs(k["x"]), "offdiag": float(np.abs(K - np.diag(np.diag(K))).max())}
        res["untwisted"].append(r)
        print(f"{m:18s} {split:13s} {k['x']:7.2f} {kx:7.2f} {r['kx_err_pct']:+6.1f} | {k['z']:7.2f} {kz:7.2f} "
              f"{r['kz_err_pct']:+6.1f} | {r['xy_anisotropy']:.1e}")
    for grp in ("train", "val", "novel_pairing"):
        g = [r for r in res["untwisted"] if r["split"] == grp]
        ex, ez = np.array([r["kx_err_pct"] for r in g]), np.array([r["kz_err_pct"] for r in g])
        print(f"  {grp:13s} n={len(g):2d}  shear |err| mean {np.abs(ex).mean():5.1f}% (bias {ex.mean():+5.1f}%)   "
              f"breathing |err| mean {np.abs(ez).mean():5.1f}% (bias {ez.mean():+5.1f}%)")

    # cross-layer force constants vs DFT (relative error per bilayer = ||Φ_fit - Φ_dft|| / ||Φ_dft||)
    import jax
    from jax.experimental import enable_x64
    import fit as F
    fcs = pickle.load(open(HERE / "cache" / "fc.pkl", "rb"))
    with enable_x64():
        if NORMALS == "z":
            fm = F.fc_metrics(jax.numpy.asarray(raw), F.pack_fc(fcs, P.typing_of(raw)))["fc_rel_err_per"]
        else:  # local normals: cross blocks from the full Hessian (not a sum of pair Hessians)
            calc = P.InterlayerCalculator(raw, normals=NORMALS)
            from ase import Atoms
            fm = {}
            for m, v in fcs.items():
                at = Atoms(numbers=v["numbers"], positions=v["positions"], cell=v["cell"], pbc=(True, True, False))
                H = calc.get_hessian(at)
                top = v["top"]
                C = H[np.ix_(np.where(~top)[0], np.where(top)[0])]
                L = v["cross"].reshape(C.shape)
                fm[m] = float(np.linalg.norm(C - L) / np.linalg.norm(L))
        rm = F.rs_metrics(jax.numpy.asarray(raw), F.pack_rs(fcs, P.typing_of(raw), NORMALS))["rs_rel_err_per"]
    for grp in ("train", "val", "holdout"):
        e = [fm[m] for m in fcs if fcs[m]["split"] == grp]
        r = [rm[m] for m in fcs if fcs[m]["split"] == grp]
        print(f"  cross-layer FC rel. error {grp:8s} n={len(e):2d}  mean {np.mean(e):.3f}  max {np.max(e):.3f}"
              f"   | row-sum rel. error mean {np.mean(r):.3f}  max {np.max(r):.3f}")
    res["fc_rel_err"] = fm
    res["rs_rel_err"] = rm

    if a.test:
        print("\n== TEST: twisted cells, rigid stiffness (meV/Å⁴) ==")
        for m in TWISTED:
            prim = prim_of(WF / "FINAL_RESULTS_TWISTED" / m)
            k, _ = k_per_area(raw, prim)
            L = lab[m]
            if "label_bare" in L:
                kx, kz, src = float(L["label_bare"]["krigid_x"]), float(L["label_bare"]["krigid_z"]), "bare"
            else:
                kx = float(L["label_pbed3"]["krigid_x"]) - float(L["d3"]["krigid_x"])
                kz = float(L["label_pbed3"]["krigid_z"]) - float(L["d3"]["krigid_z"])
                src = "pbed3-d3"
            r = {"cell": m, "kx": k["x"], "ky": k["y"], "kx_dft": kx, "kz": k["z"], "kz_dft": kz, "dft_source": src}
            res["twisted"].append(r)
            print(f"  {m:26s} shear {k['x']:7.3f} (y {k['y']:7.3f}) vs DFT {kx:7.3f}  {100 * (k['x'] / kx - 1):+6.1f}%"
                  f" | breathing {k['z']:6.2f} vs {kz:6.2f}  {100 * (k['z'] / kz - 1):+6.1f}%  [{src}]")

        print("\n== TEST: twisted MoS2 m1 rigid slide (ΔE vs unslid, top-layer net force along the slide) ==")
        rows = pickle.load(open(HERE / "cache" / "slide.pkl", "rb"))
        ref = next(r for r in rows if r["config"] == "ref")
        meta = json.load(open(WF / "bilayer_examples_twisted_slide" / "MoS2_twist_m1_near0" / "scan.json"))
        cfg = {c["tag"]: c for c in meta["configs"]}
        calc = P.InterlayerCalculator(raw, normals=NORMALS)
        from ase import Atoms

        def atoms(r):
            return Atoms(numbers=r["numbers"], positions=r["positions"], cell=r["cell"], pbc=(True, True, False))
        e_ref = calc.get_potential_energy(atoms(ref))
        print(f"  {'config':18s} {'ΔE fit':>8s} {'ΔE DFT':>8s} (meV) | {'F∥ fit':>8s} {'F∥ DFT':>8s} (meV/Å) | Fz fit / DFT")
        for r in sorted(rows, key=lambda r: r["config"]):
            at = atoms(r)
            e = calc.get_potential_energy(at)
            F = calc.get_forces(at)
            top = r["top"]
            c = cfg[r["config"]]
            s = np.array([*c["slide_A"], 0.0])
            u = s / np.linalg.norm(s) if np.linalg.norm(s) > 0 else np.zeros(3)
            f_fit, f_dft = F[top].sum(0), r["forces"][top].sum(0)
            row = {"config": r["config"], "dE": 1e3 * (e - e_ref), "dE_dft": 1e3 * (r["energy"] - ref["energy"]),
                   "Fpar": 1e3 * f_fit @ u, "Fpar_dft": 1e3 * f_dft @ u, "Fz": 1e3 * f_fit[2], "Fz_dft": 1e3 * f_dft[2]}
            res["slide"].append(row)
            print(f"  {r['config']:18s} {row['dE']:8.2f} {row['dE_dft']:8.2f}       | {row['Fpar']:8.2f} "
                  f"{row['Fpar_dft']:8.2f}         | {row['Fz']:7.1f} / {row['Fz_dft']:7.1f}")
    json.dump(res, open(a.fit / ("eval_test.json" if a.test else "eval_val.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
