#!/usr/bin/env python3
"""Low-frequency (Γ interlayer) zoom of the twisted DFT-vs-Nequix bands, read straight from the eval outputs.

Same figure as scripts/plot_twisted_gamma_zoom.py (gamma_zoom_v5.png: rows = DFT geometry / model-relaxed positions,
columns = cells, curves = DFT / fine-tuned + D3 / omat-1 zero-shot, Γ shear pair + breathing annotated), but it reads
phonon_comparisons/twisted/<cell>/<run>_<tag>/bands/<cell>_vs_dft.npz (written by eval_twisted_phonons.py on Perlmutter)
instead of a share export, and covers all five DFT twisted references. Model curves are the eval's raw (ASR-symmetrized)
Hessians, i.e. no invariance projection.

  uv run python scripts/plot_twisted_gamma_zoom_evals.py --tag v7_lrealf_all48 --label "fine-tuned v7 (all-48) + D3" \
      --output phonon_comparisons/twisted/gamma_zoom_v7_all48.png
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CELLS = [
    ("MoS2_twist_m1_near0", "MoS2 21.8°"),
    ("MoS2_WS2_twist_m1_near0", "MoS2/WS2 21.8°"),
    ("MoS2_twist_m2_near0", "MoS2 13.2°"),
    ("MoS2_WS2_twist_m2_near0", "MoS2/WS2 13.2°"),
    ("MoS2_twist_m3_near0", "MoS2 9.4°"),
]
RUNS = [("fixed", "DFT geometry"), ("relaxpos", "model-relaxed")]
TICKS = ["Γ", "K", "M", "Γ"]


def gamma_modes(row):
    """Shear pair (lowest non-acoustic mode, sign kept) and breathing (third non-acoustic) at Γ."""
    g = np.sort(row)
    non_ac = [f for f in g[:8] if abs(f) > 1e-3]
    return non_ac[0], (non_ac[2] if len(non_ac) > 2 else np.nan)


def find_npz(cell, run, tag):
    for suffix in ("_pm", ""):  # prefer the Perlmutter rerun dir, which carries the band arrays
        f = ROOT / "phonon_comparisons" / "twisted" / cell / f"{run}_{tag}{suffix}" / "bands" / f"{cell}_vs_dft.npz"
        if f.exists():
            return f
    raise FileNotFoundError(f"no bands npz for {cell} {run}_{tag}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="v7_lrealf_all48")
    ap.add_argument("--label", default="fine-tuned v7 (all-48) + D3")
    ap.add_argument("--output", type=Path, default=ROOT / "phonon_comparisons" / "twisted" / "gamma_zoom_v7_all48.png")
    ap.add_argument("--ymin", type=float, default=-0.3)
    ap.add_argument("--ymax", type=float, default=1.6)
    a = ap.parse_args()
    curves = [("dft", "DFT (PBE+D3, grid-tight + projected)", dict(color="#1f1f1f", lw=1.6, ls="-")),
              ("model_ft", a.label, dict(color="#1f77b4", lw=1.3, ls="-")),
              ("model_base", "omat-1 zero-shot (pretrained, no D3)", dict(color="#d62728", lw=1.1, ls="--"))]

    fig, axes = plt.subplots(len(RUNS), len(CELLS), figsize=(4.0 * len(CELLS), 7.4), sharey=True, constrained_layout=True)
    for r, (run, run_label) in enumerate(RUNS):
        for c, (cell, cell_label) in enumerate(CELLS):
            ax = axes[r, c]
            z = np.load(find_npz(cell, run, a.tag))
            x = z["distances"]
            edges = x[np.asarray(z["edges"], int)]  # stored as q-point indices of Γ, K, M, Γ
            handles = []
            for k, (key, label, style) in enumerate(curves):
                bands = z[key]
                for b in range(bands.shape[1]):
                    (ln,) = ax.plot(x, bands[:, b], **style, zorder=3 if key == "dft" else 2)
                handles.append((ln, label))
                shear, breathing = gamma_modes(bands[0])
                ax.annotate(f"Γ shear {shear:+.3f}, breathing {breathing:.2f}",
                            xy=(0.03, 0.97 - 0.08 * k), xycoords="axes fraction", fontsize=8, color=style["color"],
                            va="top", zorder=10, bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
            for s in edges[1:-1]:
                ax.axvline(s, color="0.8", lw=0.8, zorder=0)
            ax.axhline(0, color="0.5", lw=0.8, zorder=0)
            ax.set_xticks(edges)
            ax.set_xticklabels(TICKS)
            ax.set_xlim(x[0], x[-1])
            ax.set_ylim(a.ymin, a.ymax)
            ax.set_title(f"{cell_label} — {run_label}", fontsize=10)
            if c == 0:
                ax.set_ylabel("frequency (THz)")
    fig.legend([h for h, _ in handles], [n for _, n in handles], loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.045))
    fig.suptitle(f"Twisted bilayers, low-frequency window (Γ interlayer modes): {a.label} vs DFT; "
                 "frequencies in THz, negative = imaginary", fontsize=11)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output, dpi=160, bbox_inches="tight")
    fig.savefig(a.output.with_suffix(".pdf"), bbox_inches="tight")
    print("wrote", a.output, "and .pdf")


if __name__ == "__main__":
    main()
