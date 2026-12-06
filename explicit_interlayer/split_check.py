"""No-retrain split-model check (2026-12-03).

Hessian of  E = Nequix(layer 1 alone) + Nequix(layer 2 alone) + E_inter + D3  on each reference supercell, with
EXISTING Nequix checkpoints (trained on whole bilayers, so per-layer use is approximate: an early read, not the final
split model). Compared with the same models used whole (current approach) and with DFT, via the exact Γ-point
rigid-layer analysis of scripts/rigid_layer_stiffness.py (k_rigid, k_relax = rigid − in-layer softening, signed Γ
shear/breathing frequency).

Built-in consistency checks (asserted):
  * Nequix per layer contributes exactly nothing to k_rigid (a rigid relative shift leaves each layer's energy unchanged),
    so split k_rigid == (E_inter + D3) k_rigid.
  * Per-layer Nequix Hessian has no interlayer blocks.

  uv run python explicit_interlayer/split_check.py --fit explicit_interlayer/fits/v2_ew050 --models v7 maeextra omat1 \
      --out explicit_interlayer/split_check_v2_ew050
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from ase import Atoms

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "explicit_dispersion"))
import potential as P  # noqa: E402
from rigid_layer_stiffness import MODELS, TWISTED, WORKFLOW_ROOT, gamma_fc, load_ph, stiffness  # noqa: E402
from d3 import d3_hessian_analytic  # noqa: E402

CONTROLS = ["MoS2_bilayer_2H", "MoS2_bilayer_3R", "MoS2_WS2_2H", "MoS2_WS2_3R", "WS2_bilayer_2H"]


def per_layer_hessian(calc, sc: Atoms, top: np.ndarray) -> np.ndarray:
    n = len(sc)
    H = np.zeros((n, n, 3, 3))
    for m in (top, ~top):
        idx = np.where(m)[0]
        sub = Atoms(numbers=sc.numbers[idx], positions=sc.positions[idx], cell=sc.cell, pbc=sc.pbc)
        H[np.ix_(idx, idx)] = calc.get_hessian(sub)
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", type=Path, required=True)
    ap.add_argument("--learned", type=Path, default=None, help="learned correction (.eqx) on top of the pair fit")
    ap.add_argument("--models", nargs="+", default=["v7", "maeextra", "omat1"])
    ap.add_argument("--materials", nargs="*", default=TWISTED + CONTROLS)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    raw, normals = P.load_fit(a.fit)
    print(f"fit {a.fit}: typing {P.typing_of(raw)}, normals {normals}", flush=True)
    if a.learned is not None:
        assert normals == "z", "learned correction was built on the pair form"
        import learned as Lm
        einter = Lm.LearnedInterlayerCalculator(raw, Lm.load(a.learned))
    else:
        einter = P.InterlayerCalculator(raw, normals=normals)

    from nequix.calculator import NequixCalculator
    calcs = {}
    for k in a.models:
        p = MODELS[k]
        calcs[k] = (NequixCalculator(model_path=str(p), backend="jax", use_kernel=False) if isinstance(p, Path)
                    else NequixCalculator(model_name=p, backend="jax", use_kernel=False))

    rows = []
    for name in a.materials:
        t0 = time.time()
        tw = name in TWISTED
        ref_dir = WORKFLOW_ROOT / ("FINAL_RESULTS_TWISTED" if tw else "FINAL_RESULTS_HEALTHY") / name
        ph = load_ph(ref_dir)
        prim = ph.primitive
        sc = Atoms(numbers=ph.supercell.numbers, positions=ph.supercell.positions, cell=ph.supercell.cell, pbc=True)
        top = P.top_layer(sc.positions, sc.cell[:])
        same = np.equal.outer(top, top)
        fcs = {"dft_pbed3": np.array(ph.force_constants)}
        h_d3 = d3_hessian_analytic(sc)
        h_ei = einter.get_hessian(sc)
        fcs["einter+d3"] = h_ei + h_d3
        for k, c in calcs.items():
            h_whole = np.asarray(c.get_hessian(sc))
            h_layer = per_layer_hessian(c, sc, top)
            assert np.abs(h_layer[~same]).max() == 0.0
            fcs[f"{k}_whole+d3"] = h_whole + h_d3
            fcs[f"{k}_split"] = h_layer + h_ei + h_d3
        res = {}
        for src, fc in fcs.items():
            r = {"material": name, "group": "twisted" if tw else "untwisted", "source": src}
            r.update(stiffness(gamma_fc(ph, fc), prim))
            res[src] = r
            rows.append(r)
        worst = 0.0
        for k in calcs:  # Nequix-per-layer adds nothing to k_rigid (exact up to float32 Hessian rounding)
            for c in "xyz":
                d = abs(res[f"{k}_split"][f"krigid_{c}"] - res["einter+d3"][f"krigid_{c}"])
                worst = max(worst, d)
                assert d < 1e-3, (name, k, c, d)  # meV/Å⁴; smallest DFT k_relax is ~0.01
        R = res["dft_pbed3"]
        print(f"\n{name} ({time.time() - t0:.0f}s, split k_rigid identity to {worst:.1e})  shear: k_rigid / softening / k_relax (meV/Å⁴), Γ shear (THz) | "
              f"breathing Γ (THz)")
        for src, r in res.items():
            print(f"  {src:18s} {r['krigid_x']:8.3f} / {r['krigid_x'] - r['krelax_x']:8.3f} / {r['krelax_x']:8.3f}"
                  f"   Γ {r['fgamma_x']:+7.3f} (DFT {R['fgamma_x']:+.3f}) | {r['fgamma_z']:6.3f} "
                  f"(DFT {R['fgamma_z']:.3f})", flush=True)
    with open(a.out / "split_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out / 'split_check.csv'}")


if __name__ == "__main__":
    main()
