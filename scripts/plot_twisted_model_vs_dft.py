#!/usr/bin/env python3
"""
Model vs DFT phonon bands for the 5 twisted references (production recipe), full path + Γ zoom.

Model  = v7_cotrain_regonly_mae + D3 at its mode-followed minimum (relaxfollow eval), Hessian on the DFT
         reference supercell, ASR-symmetrized, then invariance-projected (same as project_model_twisted_fcs.py).
DFT    = workflow/FINAL_RESULTS_TWISTED/<cell> (grid-tight, invariance-projected FORCE_CONSTANTS).
Path   = Γ–K–M–Γ in the reference primitive cell (K = (1/3, 1/3, 0)).

Stage 1 (GPU, once): model projected FCs → <out>/fc/<cell>_model_fc.npy (skipped if present).
Stage 2 (any node): band data cached in <out>/fc/<cell>_bands.npz, then <out>/<cell>_{bands,gamma_zoom}.{pdf,png},
         <out>/twisted_model_vs_dft_per_material.pdf (one page per cell: full | zoom, + <cell>_page.png) and
         <out>/twisted_model_vs_dft_all5.{pdf,png} (all 5 cells on one page).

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


def band_data(cell, ph_dft, ph_mod, cache):
    """Full-path and Γ-zoom bands for DFT and model, cached (band runs are the slow part)."""
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return {k: list(z[k]) for k in z.files}
    f = 0.30
    d = {}
    for key, segs, n in (("full", [(G, K), (K, M), (M, G)], 101), ("zoom", [(f * M, G), (G, f * K)], 301)):
        x, fd = bands(ph_dft, segs, n)
        _, fm = bands(ph_mod, segs, n)
        d[f"{key}_x"], d[f"{key}_dft"], d[f"{key}_mod"] = x, fd, fm
    np.savez(cache, **{k: np.array(v, dtype=object) for k, v in d.items()})
    return d


def _legend():
    from matplotlib.lines import Line2D
    return [Line2D([], [], color="k", lw=1.2, label="DFT (PBE+D3)"),
            Line2D([], [], color="tab:red", lw=1.0, ls="--", label="model")]


def draw_full(ax, d, title, fs=8):
    x, fd, fm = d["full_x"], d["full_dft"], d["full_mod"]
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
    ax.set_title(title, fontsize=fs + 3)
    ax.legend(handles=_legend(), loc="upper right", fontsize=fs, framealpha=1.0)


def draw_zoom(ax, d, title, fs=8):
    x, fd, fm = d["zoom_x"], d["zoom_dft"], d["zoom_mod"]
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
    ax.set_title(title, fontsize=fs + 3)
    gd, gm = np.sort(fd[1][0])[3:6], np.sort(fm[1][0])[3:6]   # Γ: 3 acoustic zeros, then shear pair, breathing
    txt = (f"Γ shear: DFT {gd[0]:.3f}/{gd[1]:.3f}, model {gm[0]:.3f}/{gm[1]:.3f} THz\n"
           f"Γ breathing: DFT {gd[2]:.3f}, model {gm[2]:.3f} THz\n"
           f"min freq in window: {lo:.4f} THz")
    ax.text(0.02, 0.97, txt, transform=ax.transAxes, va="top", fontsize=fs - 0.5,
            bbox=dict(facecolor="white", edgecolor="0.7", alpha=0.9))
    ax.legend(handles=_legend(), loc="upper right", fontsize=fs, framealpha=1.0)
    return gd, gm, lo


def make_figures(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    # 1. single figures
    for cell, (title, d) in data.items():
        for kind, fn, t in (("bands", draw_full, title), ("gamma_zoom", draw_zoom, f"{title}: zoom near Γ")):
            fig, ax = plt.subplots(figsize=(6, 4.5))
            fn(ax, d, t)
            fig.tight_layout()
            for ext in ("pdf", "png"):
                fig.savefig(out / f"{cell}_{kind}.{ext}", dpi=200)
            plt.close(fig)

    # 2. one page per material (full | zoom), all pages in one PDF + a PNG per page
    sup = "Model (v7_cotrain_regonly_mae, mode-followed, projected) vs DFT"
    with PdfPages(out / "twisted_model_vs_dft_per_material.pdf") as pdf:
        for cell, (title, d) in data.items():
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
            draw_full(a1, d, "Full path")
            draw_zoom(a2, d, "Zoom near Γ")
            fig.suptitle(f"{title}: {sup}", fontsize=12)
            fig.tight_layout()
            pdf.savefig(fig)
            fig.savefig(out / f"{cell}_page.png", dpi=170)
            plt.close(fig)

    # 3. all five on one page (rows = materials, columns = full | zoom)
    fig, axes = plt.subplots(len(data), 2, figsize=(11, 3.2 * len(data)),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    for row, (cell, (title, d)) in zip(axes, data.items()):
        draw_full(row[0], d, f"{title}: full path", fs=6.5)
        draw_zoom(row[1], d, f"{title}: zoom near Γ", fs=6.5)
    fig.suptitle(sup, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"twisted_model_vs_dft_all5.{ext}", dpi=170)
    plt.close(fig)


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
    data = {}
    for cell, title in CELLS.items():
        ref = dft_phonopy(cell)
        mod = model_phonopy(cell, ref, out / "fc" / f"{cell}_model_fc.npy", calc)
        data[cell] = (title, band_data(cell, ref, mod, out / "fc" / f"{cell}_bands.npz"))
        print(f"{cell}: bands ready", flush=True)
    make_figures(data, out)
    print("figures written", flush=True)


if __name__ == "__main__":
    main()
