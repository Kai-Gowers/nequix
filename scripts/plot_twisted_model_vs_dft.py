#!/usr/bin/env python3
"""
Model vs DFT phonon bands for the 5 twisted references (production recipe), full path + Γ zoom.

Model  = v7_cotrain_regonly_mae + D3 at its mode-followed minimum (relaxfollow eval), Hessian on the DFT
         reference supercell, ASR-symmetrized, then invariance-projected (same as project_model_twisted_fcs.py).
DFT    = workflow/FINAL_RESULTS_TWISTED/<cell> (grid-tight, invariance-projected FORCE_CONSTANTS).
Path   = Γ–K–M–Γ in the reference primitive cell (K = (1/3, 1/3, 0)).

Stage 1 (GPU, once): model projected FCs → <out>/fc/<cell>_model_fc.npy (skipped if present).
Stage 2 (any node): <out>/<cell>_bands.{pdf,png} and <out>/<cell>_gamma_zoom.{pdf,png}.

  uv run python scripts/plot_twisted_model_vs_dft.py            # both stages
  uv run python scripts/plot_twisted_model_vs_dft.py --plot-only
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import phonopy
from phonopy import Phonopy
from phonopy.file_IO import parse_FORCE_CONSTANTS
from phonopy.structure.atoms import PhonopyAtoms

ROOT = Path(__file__).parent.parent
WF = ROOT.parent / "workflow"
sys.path.insert(0, str(WF / "phonopy"))
from project_invariant_force_constants import project  # noqa: E402

TAG = "v7_cotrain_regonly_mae"
CKPT = ROOT / "checkpoints" / "nequix-healthy-2d-pft-v7-tmd-lrealf-cotrain-registry-only-maeextra-omat-baresub-e20.nqx"
CELLS = {
    "MoS2_twist_m1_near0": "MoS$_2$ m1 (21.8°)",
    "MoS2_WS2_twist_m1_near0": "MoS$_2$/WS$_2$ m1 (21.8°)",
    "MoS2_twist_m2_near0": "MoS$_2$ m2 (13.2°)",
    "MoS2_WS2_twist_m2_near0": "MoS$_2$/WS$_2$ m2 (13.2°)",
    "MoS2_twist_m3_near0": "MoS$_2$ m3 (9.4°)",
}
G, K, M = np.zeros(3), np.array([1 / 3, 1 / 3, 0]), np.array([0.5, 0, 0])


def dft_phonopy(cell):
    d = WF / "FINAL_RESULTS_TWISTED" / cell
    ph = phonopy.load(str(d / "phonopy.yaml"), produce_fc=False, log_level=0)
    ph.force_constants = parse_FORCE_CONSTANTS(str(d / "FORCE_CONSTANTS"))
    return ph


def model_phonopy(cell, ref, fc_file, calc=None):
    from ase.io import read
    a = read(ROOT / "phonon_comparisons" / "twisted" / cell / f"relaxfollow_{TAG}" / "relaxed_structures" / f"{cell}_ft.vasp")
    unit = PhonopyAtoms(symbols=a.get_chemical_symbols(), positions=a.positions, cell=a.cell[:])
    ph = Phonopy(unit, supercell_matrix=ref.supercell_matrix, primitive_matrix=ref.primitive_matrix,
                 is_symmetry=False, log_level=0)
    if fc_file.exists():
        ph.force_constants = np.load(fc_file)
        return ph
    from ase import Atoms
    sc = Atoms(numbers=ph.supercell.numbers, positions=ph.supercell.positions, cell=ph.supercell.cell, pbc=True)
    ph.force_constants = np.asarray(calc.get_hessian(sc))
    ph.symmetrize_force_constants()
    _, fc_proj, _ = project(ph, np.array(ph.force_constants))
    np.save(fc_file, fc_proj)
    ph.force_constants = fc_proj
    return ph


def bands(ph, segs, n):
    paths = [np.array([a + (b - a) * t / (n - 1) for t in range(n)]) for a, b in segs]
    ph.run_band_structure(paths, path_connections=[True] * (len(segs) - 1) + [False])
    bd = ph.get_band_structure_dict()
    return bd["distances"], bd["frequencies"]


def plot_cell(cell, title, ph_dft, ph_mod, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    leg = [Line2D([], [], color="k", lw=1.2, label="DFT (PBE+D3)"),
           Line2D([], [], color="tab:red", lw=1.0, ls="--", label="model")]

    # full path Γ–K–M–Γ
    segs = [(G, K), (K, M), (M, G)]
    x, fd = bands(ph_dft, segs, 101)
    _, fm = bands(ph_mod, segs, 101)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for xs, a, b in zip(x, fd, fm):
        ax.plot(xs, a, color="k", lw=0.7)
        ax.plot(xs, b, color="tab:red", lw=0.5, ls=(0, (3, 2)), alpha=0.85)
    ticks = [x[0][0]] + [s[-1] for s in x]
    for t in ticks[1:-1]:
        ax.axvline(t, color="0.6", lw=0.5)
    ax.axhline(0, color="0.6", lw=0.5)
    ax.set_xticks(ticks, ["Γ", "K", "M", "Γ"])
    ax.set_xlim(ticks[0], ticks[-1])
    ax.set_ylabel("Frequency (THz)")
    ax.set_title(title)
    ax.legend(handles=leg, loc="upper right", fontsize=8, framealpha=1.0)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{cell}_bands.{ext}", dpi=200)
    plt.close(fig)

    # Γ zoom: M→Γ→K, the 30 % of each leg nearest Γ, low-frequency window
    f = 0.30
    segs = [(f * M, G), (G, f * K)]
    x, fd = bands(ph_dft, segs, 301)
    _, fm = bands(ph_mod, segs, 301)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for xs, a, b in zip(x, fd, fm):
        ax.plot(xs, a, color="k", lw=1.2)
        ax.plot(xs, b, color="tab:red", lw=1.0, ls="--")
    xg = x[0][-1]
    ax.axvline(xg, color="0.6", lw=0.5)
    ax.axhline(0, color="0.6", lw=0.5)
    ax.set_xticks([x[0][0], xg, x[1][-1]], ["0.3 M", "Γ", "0.3 K"])
    ax.set_xlim(x[0][0], x[1][-1])
    ax.set_ylim(-0.05, 0.6)
    lo = min(fd[0].min(), fd[1].min(), fm[0].min(), fm[1].min())
    ax.set_ylabel("Frequency (THz)")
    ax.set_title(f"{title}: zoom near Γ")
    # Γ lowest optical (shear pair, breathing) annotated
    gd, gm = np.sort(fd[1][0])[3:6], np.sort(fm[1][0])[3:6]
    txt = (f"Γ shear: DFT {gd[0]:.3f}/{gd[1]:.3f}, model {gm[0]:.3f}/{gm[1]:.3f} THz\n"
           f"Γ breathing: DFT {gd[2]:.3f}, model {gm[2]:.3f} THz\n"
           f"min freq in window: {lo:.4f} THz")
    ax.text(0.02, 0.97, txt, transform=ax.transAxes, va="top", fontsize=7.5,
            bbox=dict(facecolor="white", edgecolor="0.7", alpha=0.9))
    ax.legend(handles=leg, loc="upper right", fontsize=8, framealpha=1.0)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{cell}_gamma_zoom.{ext}", dpi=200)
    plt.close(fig)
    return gd, gm, lo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "phonon_comparisons" / "twisted_model_vs_dft_plots_2026-12-06"))
    ap.add_argument("--plot-only", action="store_true", help="require cached model FCs, no GPU")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "fc").mkdir(parents=True, exist_ok=True)
    calc = None
    if not args.plot_only:
        from nequix.calculator import NequixCalculator
        sys.path.insert(0, str(ROOT / "explicit_dispersion"))
        from d3 import NequixD3Calculator
        calc = NequixD3Calculator(NequixCalculator(model_path=str(CKPT), backend="jax", use_kernel=False))
    for cell, title in CELLS.items():
        ref = dft_phonopy(cell)
        mod = model_phonopy(cell, ref, out / "fc" / f"{cell}_model_fc.npy", calc)
        gd, gm, lo = plot_cell(cell, title, ref, mod, out)
        print(f"{cell:26s} shear DFT {gd[0]:.3f}/{gd[1]:.3f} model {gm[0]:.3f}/{gm[1]:.3f}  "
              f"breathing DFT {gd[2]:.3f} model {gm[2]:.3f}  zoom-window min {lo:.4f}", flush=True)


if __name__ == "__main__":
    main()
