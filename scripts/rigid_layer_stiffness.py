#!/usr/bin/env python3
"""
Rigid-layer interlayer stiffness diagnostic (2026-12-01, step 1 of the twisted Γ-shear plan).

For each bilayer (and twisted cell), take the Γ-point force-constant matrix of the primitive cell
(Φ0 = Σ_R Φ(0,R), un-mass-weighted, eV/Å²) and project it onto rigid relative layer displacements
along x, y (shear) and z (breathing): top layer +½ Δ, bottom layer −½ Δ, so E/cell = ½ k Δ².

Two stiffnesses per direction, both reported per unit in-plane area (meV/Å⁴), so untwisted and
twisted cells are on the same scale:
  * k_rigid = u·Φ0·u            (layers shift as rigid bodies, no internal relaxation)
  * k_relax = 1 / (w·Φ0⁺·w)     (w_i = ±m_i/M_layer, Δ = COM separation; internal coordinates relax; Φ0⁺ = pseudo-inverse with the 3 acoustic
                                 translations removed). This is the static stiffness that sets the Γ
                                 shear/breathing frequency (ω² = k_relax / μ_layer, up to mode mixing).
Signed Γ frequencies of the rigid-layer modes (overlap-identified, as eval_gamma_interlayer_modes.py)
are reported for context.

Sources per structure:
  label_bare   FINAL_RESULTS_BARE_PBE_SUBTRACT / FINAL_RESULTS_TWISTED_BARE_PBE_SUBTRACT (training labels)
  label_pbed3  FINAL_RESULTS_HEALTHY / FINAL_RESULTS_TWISTED
  d3           analytic D3 Hessian (explicit_dispersion/d3.py) — consistency: label_bare + d3 ≈ label_pbed3
  <model>      bare model Hessian (no D3), compared with label_bare; model+D3 compared with label_pbed3
               (the only DFT reference for the twisted cells without a bare label)

Writes <out>/stiffness.csv (one row per structure × source) and prints a bias summary.

  uv run python scripts/rigid_layer_stiffness.py --out phonon_comparisons/rigid_layer_stiffness_2026-12-01
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import phonopy
from phonopy.harmonic.force_constants import compact_fc_to_full_fc

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from eval_healthy2d_finetune import WORKFLOW_ROOT, build_material_groups  # noqa: E402
from eval_gamma_interlayer_modes import is_bilayer  # noqa: E402

sys.path.insert(0, str(ROOT / "explicit_dispersion"))
from d3 import d3_hessian_analytic  # noqa: E402

CK = ROOT / "checkpoints"
MODELS = {
    "v7": CK / "nequix-healthy-2d-pft-v7-tmd-lrealf-omat-baresub-e20.nqx",
    "v7all48": CK / "nequix-healthy-2d-pft-v7-tmd-lrealf-all48-omat-baresub-e20.nqx",
    "twm1": CK / "nequix-healthy-2d-pft-v7-tmd-lrealf-plus-twm1-omat-baresub-e20.nqx",
    "cotrain": CK / "nequix-healthy-2d-pft-v7-tmd-lrealf-plus-twm1-cotrain-slide-registry-omat-baresub-e20.nqx",
    "maeextra": CK / "nequix-healthy-2d-pft-v7-tmd-lrealf-plus-twm1-cotrain-slide-registry-maeextra-omat-baresub-e20.nqx",
    "shear02": CK / "nequix-healthy-2d-pft-v7-tmd-lrealf-plus-twm1-cotrain-slide-registry-maeextra-shear02-omat-baresub-e20.nqx",
    "shear10": CK / "nequix-healthy-2d-pft-v7-tmd-lrealf-plus-twm1-cotrain-slide-registry-maeextra-shear10-omat-baresub-e20.nqx",
    "regonly": CK / "nequix-healthy-2d-pft-v7-tmd-lrealf-cotrain-registry-only-maeextra-omat-baresub-e20.nqx",
    "omat1": "nequix-omat-1",
}
TWISTED = ["MoS2_twist_m1_near0", "MoS2_WS2_twist_m1_near0", "MoS2_twist_m2_near0",
           "MoS2_WS2_twist_m2_near0", "MoS2_twist_m3_near0"]
THZ = 15.633302  # sqrt(eV/Å²/amu) -> THz


def load_ph(d: Path):
    ph = phonopy.load(str(d / "phonopy.yaml"), force_constants_filename=str(d / "FORCE_CONSTANTS"), log_level=0)
    fc = ph.force_constants
    if fc.shape[0] != fc.shape[1]:
        ph.force_constants = compact_fc_to_full_fc(ph.primitive, fc)
    return ph


def gamma_fc(ph, fc_full) -> np.ndarray:
    """Un-mass-weighted Γ FC of the primitive cell (3n×3n, eV/Å²) after phonopy's ASR symmetrization."""
    ph.force_constants = np.array(fc_full, dtype=float)
    ph.symmetrize_force_constants()
    ph.dynamical_matrix.run([0.0, 0.0, 0.0])
    D = np.real(ph.dynamical_matrix.dynamical_matrix)  # eV/Å²/amu, index 3a+c
    sm = np.repeat(np.sqrt(ph.primitive.masses), 3)
    phi = D * np.outer(sm, sm)
    return 0.5 * (phi + phi.T)


def layer_signs(prim) -> np.ndarray:
    z = prim.scaled_positions[:, 2]
    z = z - np.round(z - z[0])
    top = z > np.median(z)
    if top.sum() * 2 != len(z):
        raise ValueError(f"unequal layer split {top.sum()}/{len(z)}")
    return np.where(top, 0.5, -0.5)


def stiffness(phi: np.ndarray, prim) -> dict:
    n = len(prim.masses)
    s = layer_signs(prim)
    area = float(np.linalg.norm(np.cross(prim.cell[0], prim.cell[1])))
    m = np.asarray(prim.masses)
    # translations (orthonormal) -> projector onto the non-translational space
    T = np.zeros((3, 3 * n))
    for d in range(3):
        T[d, d::3] = 1.0 / np.sqrt(n)
    P = np.eye(3 * n) - T.T @ T
    w, V = np.linalg.eigh(P @ phi @ P)
    trans = np.abs(T @ V).sum(axis=0)
    keep = np.argsort(trans)[: 3 * n - 3]  # drop the 3 eigenvectors that are the translations
    phi_pinv = (V[:, keep] / w[keep]) @ V[:, keep].T
    out = {}
    mu = (m[s > 0].sum() * m[s < 0].sum()) / m.sum()  # reduced layer mass per cell (amu)
    for d, lab in enumerate("xyz"):
        u = np.zeros(3 * n)
        u[d::3] = s
        kr = float(u @ phi @ u)
        # Δ = COM_top − COM_bottom = w·x with w_i = ±m_i/M_layer; conjugate static stiffness 1/(w·Φ⁺·w).
        # (An unweighted ±½ force pattern also loads the intralayer optical modes and gives a spurious
        # compliance: MoS2_bilayer_2H label k_relax_x came out 8.8 vs rigid 20.1 meV/Å⁴ with it.)
        wv = np.zeros(3 * n)
        wv[d::3] = np.where(s > 0, m / m[s > 0].sum(), -m / m[s < 0].sum())
        kx = float(1.0 / (wv @ phi_pinv @ wv))
        out[f"krigid_{lab}"] = 1e3 * kr / area
        out[f"krelax_{lab}"] = 1e3 * kx / area
        out[f"frelax_{lab}"] = float(np.sign(kx) * np.sqrt(abs(kx) / mu) * THZ)  # rigid-oscillator estimate
    # signed Γ frequencies of the modes with largest rigid-layer overlap (mass-weighted eigenproblem)
    sm = np.repeat(np.sqrt(m), 3)
    wd, Vd = np.linalg.eigh(phi / np.outer(sm, sm))
    freqs = np.sign(wd) * np.sqrt(np.abs(wd)) * THZ
    for d, lab in enumerate("xyz"):
        v = np.zeros((n, 3))
        v[:, d] = np.where(s > 0, 1.0 / m[s > 0].sum(), -1.0 / m[s < 0].sum()) * np.sqrt(m)
        v = v.ravel() / np.linalg.norm(v)
        ov = (v @ Vd) ** 2
        k = int(np.argmax(ov))
        out[f"fgamma_{lab}"] = float(freqs[k])
        out[f"ov_{lab}"] = float(ov[k])
    out["area_A2"] = area
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "phonon_comparisons" / "rigid_layer_stiffness_2026-12-01"))
    ap.add_argument("--dataset-dir", default="v7_tmd_lrealf")
    ap.add_argument("--materials", nargs="*", default=None, help="restrict (bilayer and/or twisted names)")
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--no-twisted", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    groups = build_material_groups(WORKFLOW_ROOT / "nequix_datasets" / args.dataset_dir)
    bil = sorted(n for n in groups if is_bilayer(n))
    tw = [] if args.no_twisted else TWISTED
    names = bil + tw
    if args.materials:
        names = [n for n in names if n in args.materials]

    from nequix.calculator import NequixCalculator
    calcs = {}
    for k in args.models:
        p = MODELS[k]
        calcs[k] = (NequixCalculator(model_path=str(p), backend="jax", use_kernel=False) if isinstance(p, Path)
                    else NequixCalculator(model_name=p, backend="jax", use_kernel=False))

    rows = []
    for i, name in enumerate(names):
        t0 = time.time()
        twisted = name in TWISTED
        if twisted:
            ref_dir = WORKFLOW_ROOT / "FINAL_RESULTS_TWISTED" / name
            bare_dir = WORKFLOW_ROOT / "FINAL_RESULTS_TWISTED_BARE_PBE_SUBTRACT" / name
            group = "twisted"
        else:
            ref_dir = WORKFLOW_ROOT / "FINAL_RESULTS_HEALTHY" / name
            bare_dir = WORKFLOW_ROOT / "FINAL_RESULTS_BARE_PBE_SUBTRACT" / name
            group = groups[name]
        ph = load_ph(ref_dir)
        prim = ph.primitive
        from ase import Atoms
        sc = Atoms(numbers=ph.supercell.numbers, positions=ph.supercell.positions, cell=ph.supercell.cell, pbc=True)
        fcs = {"label_pbed3": np.array(ph.force_constants)}
        if bare_dir.exists():
            phb = load_ph(bare_dir)
            if not np.allclose(phb.supercell.positions, ph.supercell.positions, atol=1e-4):
                raise ValueError(f"{name}: bare and PBE+D3 geometries differ")
            fcs["label_bare"] = np.array(phb.force_constants)
        fc_d3 = d3_hessian_analytic(sc)
        fcs["d3"] = fc_d3
        for k, c in calcs.items():
            h = np.asarray(c.get_hessian(sc))
            fcs[k] = h
            fcs[k + "+d3"] = h + fc_d3
        if "label_bare" in fcs:
            fcs["label_bare+d3"] = fcs["label_bare"] + fc_d3
        for src, fc in fcs.items():
            r = {"material": name, "group": group, "source": src, "n_prim": len(prim.masses)}
            r.update(stiffness(gamma_fc(ph, fc), prim))
            rows.append(r)
        lb = next((r for r in rows[-len(fcs):] if r["source"] == "label_bare"), None)
        msg = f"[{i + 1}/{len(names)}] {name} ({group}) {time.time() - t0:.0f}s"
        if lb:
            msg += f"  label_bare krelax x/z = {lb['krelax_x']:.3f}/{lb['krelax_z']:.2f} meV/Å⁴"
        print(msg, flush=True)

    keys = list(rows[0].keys())
    with open(out / "stiffness.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out / 'stiffness.csv'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
