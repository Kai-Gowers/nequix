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
         <out>/twisted_model_vs_dft_all5.{pdf,png} (all 5 cells on one page) and <out>/twisted_gamma_zoom_all5.{pdf,png}
         (low-frequency window of the full path, 1 x 5, laid out like phonon_comparisons/twisted/gamma_zoom_v7_all48).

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


DFT_STYLE = dict(color="#1f1f1f", lw=1.6, ls="-")        # same palette as gamma_zoom_v7_all48
MOD_STYLE = dict(color="#1f77b4", lw=1.3, ls="-")
DFT_LABEL = "DFT (PBE+D3, grid-tight + projected)"
MOD_LABEL = "v7_cotrain_regonly_mae + D3 (mode-followed, projected)"


def _legend():
    from matplotlib.lines import Line2D
    return [Line2D([], [], **DFT_STYLE, label=DFT_LABEL), Line2D([], [], **MOD_STYLE, label=MOD_LABEL)]


def gamma_modes(row):
    """Shear (lowest non-acoustic mode, sign kept) and breathing (third non-acoustic) at Γ."""
    g = np.sort(row)
    non_ac = [f for f in g[:8] if abs(f) > 1e-3]
    return non_ac[0], (non_ac[2] if len(non_ac) > 2 else np.nan)


def _path(ax, d, ylim=None, thin=False):
    x, fd, fm = d["full_x"], d["full_dft"], d["full_mod"]
    ds, ms = (dict(DFT_STYLE, lw=0.5), dict(MOD_STYLE, lw=1.4)) if thin else (DFT_STYLE, MOD_STYLE)
    for xs, a, b in zip(x, fd, fm):
        ax.plot(xs, a, **ds, zorder=3)
        ax.plot(xs, b, **ms, zorder=2)
    ticks = [x[0][0]] + [s[-1] for s in x]
    for t in ticks[1:-1]:
        ax.axvline(t, color="0.8", lw=0.8, zorder=0)
    ax.axhline(0, color="0.5", lw=0.8, zorder=0)
    ax.set_xticks(ticks, ["Γ", "K", "M", "Γ"])
    ax.set_xlim(ticks[0], ticks[-1])
    if ylim:
        ax.set_ylim(*ylim)


def draw_full(ax, d, title, fs=8, legend=True):
    _path(ax, d, thin=True)   # 0-14 THz: thin DFT over a wider model line; blue shows only where they differ
    ax.set_ylabel("frequency (THz)")
    ax.set_title(title, fontsize=fs + 3)
    if legend:
        ax.legend(handles=_legend(), loc="upper right", fontsize=fs, framealpha=1.0)


def draw_zoom(ax, d, title, fs=8, ylim=(-0.3, 1.6)):
    """Low-frequency window of the full Γ–K–M–Γ path, as in gamma_zoom_v7_all48."""
    _path(ax, d, ylim)
    ax.set_title(title, fontsize=fs + 2)
    for k, (bands, style) in enumerate(((d["full_dft"], DFT_STYLE), (d["full_mod"], MOD_STYLE))):
        shear, breathing = gamma_modes(bands[0][0])
        ax.annotate(f"Γ shear {shear:+.3f}, breathing {breathing:.2f}", xy=(0.03, 0.97 - 0.08 * k),
                    xycoords="axes fraction", fontsize=fs, color=style["color"], va="top", zorder=10,
                    bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))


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
            if kind == "gamma_zoom":
                ax.set_ylabel("frequency (THz)")
                ax.legend(handles=_legend(), loc="lower center", bbox_to_anchor=(0.5, -0.3), ncol=1,
                          frameon=False, fontsize=8)
            fig.tight_layout()
            for ext in ("pdf", "png"):
                fig.savefig(out / f"{cell}_{kind}.{ext}", dpi=200)
            plt.close(fig)

    # 2. one page per material (full | zoom), all pages in one PDF + a PNG per page
    sup = "Model (v7_cotrain_regonly_mae, mode-followed, projected) vs DFT"
    with PdfPages(out / "twisted_model_vs_dft_per_material.pdf") as pdf:
        for cell, (title, d) in data.items():
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
            draw_full(a1, d, "Full path", legend=False)
            draw_zoom(a2, d, "Low-frequency window (Γ interlayer modes)")
            fig.legend(handles=_legend(), loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
            fig.suptitle(f"{title}: {sup}", fontsize=12)
            fig.tight_layout(rect=(0, 0.05, 1, 1))
            pdf.savefig(fig)
            fig.savefig(out / f"{cell}_page.png", dpi=170)
            plt.close(fig)

    # 3. all five on one page (rows = materials, columns = full | zoom)
    fig, axes = plt.subplots(len(data), 2, figsize=(11, 3.2 * len(data)),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    for row, (cell, (title, d)) in zip(axes, data.items()):
        draw_full(row[0], d, f"{title}: full path", fs=6.5, legend=False)
        draw_zoom(row[1], d, f"{title}: low-frequency window", fs=6.5)
    fig.legend(handles=_legend(), loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(sup, fontsize=12)
    fig.tight_layout(rect=(0, 0.015, 1, 0.985))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"twisted_model_vs_dft_all5.{ext}", dpi=170)
    plt.close(fig)

    # 4. Γ zoom overview laid out like gamma_zoom_v7_all48 (columns = cells, shared y, legend underneath)
    fig, axes = plt.subplots(1, len(data), figsize=(4.0 * len(data), 4.2), sharey=True, constrained_layout=True)
    for c, (ax, (cell, (title, d))) in enumerate(zip(axes, data.items())):
        draw_zoom(ax, d, title)
        if c == 0:
            ax.set_ylabel("frequency (THz)")
    fig.legend(handles=_legend(), loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.09))
    fig.suptitle("Twisted bilayers, low-frequency window (Γ interlayer modes): model (mode-followed, projected) "
                 "vs DFT; frequencies in THz, negative = imaginary", fontsize=11)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"twisted_gamma_zoom_all5.{ext}", dpi=160, bbox_inches="tight")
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
