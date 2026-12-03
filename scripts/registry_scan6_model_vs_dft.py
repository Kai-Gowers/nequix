#!/usr/bin/env python3
"""Model vs DFT on the 6x6 registry x gap scan (workflow/scripts/registry_gap_scan6.py), plus a local-registry test
of the twisted rigid-shift stiffness (2026-12-01; PI hypothesis "the model has only seen high-symmetry stackings").

Part A (per finished bilayer of bilayer_examples_registry_scan6/): every model is evaluated BARE (no D3; the DFT
scan is bare PBE, D3 is identical on both sides) on the exact geometries VASP ran (final frame of vasprun.xml):
  * E_rel per configuration (relative to u=v=dz=0 of the same source), top-layer net force;
  * rigid-shift curvature K_ab = sum_{i,j in top} H_ij^ab (model: analytic Hessian at the 14 C3 representatives of
    each gap); DFT: Fourier fit (3 shells) of E and the in-plane top-layer force over the C3-expanded 6x6 grid, then
    the analytic Hessian of the fit. The same fit is applied to the model's own E/F and compared with its direct
    Hessian, to show what the fit can resolve.
Part B (no DFT needed): for MoS2_twist_m{1,2,3}_near0 (3R-seeded, theta from twist.json), the registries that the
top-layer metals sample, d_j = (R(theta) - 1) p_j mod the bottom lattice (p_j = untwisted 3R top-metal sites, rotation
about the bottom metal, as build_twisted_bilayer.py does). In the local-registry approximation the twisted rigid
shear stiffness is the mean of the untwisted K_shear(d_j) (MoS2_bilayer_3R cell, top layer rigidly shifted by d_j).
It is compared with each model's actual twisted k_rigid from rigid_layer_stiffness_2026-12-01/stiffness.csv. Units:
k = K / (1x1 cell area) in meV/A^4, the same as that table.

  uv run python scripts/registry_scan6_model_vs_dft.py --materials MoS2_bilayer_2H
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read

ROOT = Path(__file__).resolve().parent.parent
WF = ROOT.parent / "workflow"
SCAN = WF / "bilayer_examples_registry_scan6"
CK = ROOT / "checkpoints"
MODELS = {
    "v7": CK / "nequix-healthy-2d-pft-v7-tmd-lrealf-omat-baresub-e20.nqx",
    "v7all48": CK / "nequix-healthy-2d-pft-v7-tmd-lrealf-all48-omat-baresub-e20.nqx",
    "twm1": CK / "nequix-healthy-2d-pft-v7-tmd-lrealf-plus-twm1-omat-baresub-e20.nqx",
    "omat1": ROOT / "models" / "nequix-omat-1.nqx",
}
STIFF = ROOT / "phonon_comparisons" / "rigid_layer_stiffness_2026-12-01" / "stiffness.csv"
C3 = np.array([[-1, -1], [1, 0]])  # (u, v) -> (-u-v, u), the scan's C3 action on 60-degree cells


def top_mask(pos):
    z = pos[:, 2]
    zs = np.sort(z)
    cut = zs[np.argmax(np.diff(zs))] + 1e-6
    return z > cut


def curvature(calc, atoms, top):
    h = np.asarray(calc.get_hessian(atoms))
    return h[np.ix_(top, top)].sum(axis=(0, 1))


# ---------------------------------------------------------------- Fourier fit of a sliding landscape
def g_vectors(cell2, n_shells):
    B = 2 * np.pi * np.linalg.inv(cell2).T
    gs = {(h, k): h * B[0] + k * B[1] for h in range(-5, 6) for k in range(-5, 6) if (h, k) != (0, 0)}
    lens = sorted({round(float(np.linalg.norm(g)), 6) for g in gs.values()})[:n_shells]
    keep = []
    for L in lens:
        for hk, g in gs.items():
            if abs(np.linalg.norm(g) - L) < 1e-5 and (-hk[0], -hk[1]) not in keep:
                keep.append(hk)
    return np.array([gs[hk] for hk in keep])


def fit_landscape(cell2, r, E, F, n_shells=3):
    """E(r) = c + sum_G a cos(G.r) + b sin(G.r); joint LSQ on E (meV) and in-plane F = -dE/dr (meV/A)."""
    G = g_vectors(cell2, n_shells)
    ph = r @ G.T
    Xe = np.hstack([np.ones((len(r), 1)), np.cos(ph), np.sin(ph)])
    Xfx = np.hstack([np.zeros((len(r), 1)), G[:, 0] * np.sin(ph), -G[:, 0] * np.cos(ph)])
    Xfy = np.hstack([np.zeros((len(r), 1)), G[:, 1] * np.sin(ph), -G[:, 1] * np.cos(ph)])
    X = np.vstack([Xe, Xfx, Xfy])
    y = np.concatenate([E, F[:, 0], F[:, 1]])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    m = len(G)
    a, b = coef[1:1 + m], coef[1 + m:]

    def hess(p):  # eV/A^2
        ph_ = G @ p
        return np.einsum("m,mi,mj->ij", -(a * np.cos(ph_) + b * np.sin(ph_)), G, G) * 1e-3

    res_e = Xe @ coef - E
    return hess, float(np.sqrt(np.mean(res_e ** 2))), len(coef)


def expand_c3(cell2, reps):
    """reps: list of (u, v, E_meV, Fxy) -> full-orbit arrays r (cart), E, F (cart, rotated with the shift)."""
    A = cell2
    R = A.T @ C3 @ np.linalg.inv(A.T)
    assert np.allclose(R @ R.T, np.eye(2), atol=1e-6) and np.allclose(np.linalg.matrix_power(R, 3), np.eye(2), atol=1e-6)
    seen, r, E, F = set(), [], [], []
    for u, v, e, f in reps:
        uv, fc = np.array([u, v]), np.asarray(f)
        for _ in range(3):
            key = tuple(np.round(uv % 1.0, 4) % 1.0)
            if key not in seen:
                seen.add(key)
                r.append(A.T @ (uv % 1.0)); E.append(e); F.append(fc)
            uv, fc = C3 @ uv, R @ fc
    return np.array(r), np.array(E), np.array(F), len(seen)


# ---------------------------------------------------------------- Part A
def part_a(name, calcs, out):
    meta = json.loads((SCAN / name / "scan.json").read_text())
    frames = {}
    for c in meta["configs"]:
        vr = SCAN / name / c / "vasprun.xml"
        if not vr.exists() or "</modeling>" not in vr.read_text()[-2000:]:
            print(f"{name}: {c} not finished, skipping bilayer"); return None
        frames[c] = read(vr, index=-1)
    a0 = frames[next(iter(frames))]
    top = top_mask(a0.get_positions())
    assert sorted(np.where(top)[0].tolist()) == sorted(meta["top_layer_atoms"]), (np.where(top)[0], meta["top_layer_atoms"])
    cell2 = a0.cell[:2, :2]
    area = abs(np.linalg.det(cell2))

    rows = []
    for c, at in frames.items():
        u, v, dz = map(float, re.match(r"u([\d.]+)_v([\d.]+)_dz([+-][\d.]+)", c).groups())
        u, v = round(u * meta["grid"]) / meta["grid"], round(v * meta["grid"]) / meta["grid"]  # tags are 3-decimal
        f = at.get_forces()[top].sum(axis=0)
        row = dict(material=name, tag=c, u=u, v=v, dz_A=dz, dft_E_eV=float(at.get_potential_energy()),
                   dft_Fx=f[0], dft_Fy=f[1], dft_Fz=f[2])
        bare = Atoms(at.get_chemical_symbols(), positions=at.get_positions(), cell=at.cell, pbc=True)
        for k, calc in calcs.items():
            x = bare.copy(); x.calc = calc
            fm = x.get_forces()[top].sum(axis=0)
            row[f"{k}_E_eV"] = float(x.get_potential_energy())
            row[f"{k}_Fx"], row[f"{k}_Fy"], row[f"{k}_Fz"] = map(float, fm)
            K = curvature(calc, bare, top)
            row[f"{k}_Kshear"] = 0.5 * (K[0, 0] + K[1, 1]); row[f"{k}_Kzz"] = K[2, 2]
        rows.append(row)
        print(f"  {c}  dft {row['dft_E_eV']:.4f}  " + "  ".join(f"{k} K {row[f'{k}_Kshear']:+.4f}" for k in calcs), flush=True)
    srcs = ["dft"] + list(calcs)
    ref = next(r for r in rows if (r["u"], r["v"], r["dz_A"]) == (0.0, 0.0, 0.0))
    for r in rows:
        for s in srcs:
            r[f"{s}_Erel_meV"] = (r[f"{s}_E_eV"] - ref[f"{s}_E_eV"]) * 1e3

    # per-gap Fourier fits: DFT K(r) at the representatives; model fit-vs-direct check
    summ = []
    for dz in meta["dz_A"]:
        layer = [r for r in rows if r["dz_A"] == dz]
        for s in srcs:
            reps = [(r["u"], r["v"], r[f"{s}_Erel_meV"], (r[f"{s}_Fx"] * 1e3, r[f"{s}_Fy"] * 1e3)) for r in layer]
            rr, EE, FF, n = expand_c3(cell2, reps)
            assert n == 36, n
            hess, rms, nterm = fit_landscape(cell2, rr, EE, FF)
            for r in layer:
                p = cell2.T @ np.array([r["u"], r["v"]])
                r[f"{s}_Kshear_fit"] = 0.5 * float(np.trace(hess(p)))
            summ.append(dict(material=name, dz_A=dz, source=s, fit_E_rms_meV=rms, n_terms=nterm,
                             corrugation_meV=max(r[f"{s}_Erel_meV"] for r in layer) - min(r[f"{s}_Erel_meV"] for r in layer)))

    with open(out / f"{name}_configs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(out / f"{name}_fits.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0].keys())); w.writeheader(); w.writerows(summ)

    # ---- report
    to_k = 1e3 / area
    print(f"\n=== {name} (bare, 6x6 scan, cell area {area:.3f} A^2; k in meV/A^4 = K/area)")
    print("  fit E rms (meV) per dz, DFT / models: " + "; ".join(
        f"dz{dz:+.1f}: " + "/".join(f"{x['fit_E_rms_meV']:.2f}" for x in summ if x['dz_A'] == dz) for dz in meta["dz_A"]))
    g0 = sorted([r for r in rows if r["dz_A"] == 0.0], key=lambda r: r["dft_Erel_meV"])
    print(f"  dz=0, 14 C3-distinct registries, sorted by DFT E_rel:")
    print("   registry        E_rel meV: DFT " + " ".join(f"{k:>8}" for k in calcs)
          + "   |  k_shear meV/A^4: DFT(fit) " + " ".join(f"{k:>8}" for k in calcs) + "   [model fit-of-own-landscape]")
    for r in g0:
        print(f"   ({r['u']:.3f},{r['v']:.3f})  {r['dft_Erel_meV']:>9.1f} " + " ".join(f"{r[f'{k}_Erel_meV']:>8.1f}" for k in calcs)
              + f"   |  {r['dft_Kshear_fit'] * to_k:>14.2f} " + " ".join(f"{r[f'{k}_Kshear'] * to_k:>8.2f}" for k in calcs)
              + "   [" + " ".join(f"{r[f'{k}_Kshear_fit'] * to_k:.2f}" for k in calcs) + "]")
    print("  summary per model (dz=0 grid):")
    for k in calcs:
        de = np.array([r[f"{k}_Erel_meV"] - r["dft_Erel_meV"] for r in g0])
        rel = np.array([r[f"{k}_Erel_meV"] / r["dft_Erel_meV"] for r in g0 if abs(r["dft_Erel_meV"]) > 5])
        dk = np.array([(r[f"{k}_Kshear"] - r["dft_Kshear_fit"]) * to_k for r in g0])
        cm = next(x for x in summ if x["dz_A"] == 0.0 and x["source"] == k)["corrugation_meV"]
        cd = next(x for x in summ if x["dz_A"] == 0.0 and x["source"] == "dft")["corrugation_meV"]
        print(f"   {k:>8}: corrugation {cm:.1f} vs DFT {cd:.1f} meV ({100 * (cm / cd - 1):+.0f} %), E_rel rms err {np.sqrt(np.mean(de ** 2)):.1f} meV, "
              f"E_rel/DFT median {np.median(rel):.2f} (range {rel.min():.2f}-{rel.max():.2f}); k_shear err rms {np.sqrt(np.mean(dk ** 2)):.2f}, "
              f"mean {dk.mean():+.2f} meV/A^4")
    print("  gap dependence of k_shear at the (0,0) registry (meV/A^4), DFT(fit) / models:")
    for dz in meta["dz_A"]:
        r = next(x for x in rows if x["dz_A"] == dz and x["u"] == 0 and x["v"] == 0)
        print(f"   dz {dz:+.1f}:  {r['dft_Kshear_fit'] * to_k:7.2f} / " + " / ".join(f"{r[f'{k}_Kshear'] * to_k:.2f}" for k in calcs))
    bre = sorted([r for r in rows if r["u"] == 0 and r["v"] == 0], key=lambda r: r["dz_A"])
    print("  breathing curve at (0,0), bare E_rel (meV): dz  DFT  " + "  ".join(calcs))
    for r in bre:
        print(f"   {r['dz_A']:+.2f}  {r['dft_Erel_meV']:8.1f}  " + "  ".join(f"{r[f'{k}_Erel_meV']:8.1f}" for k in calcs))
    return rows


# ---------------------------------------------------------------- Part B
def sampled_registries(cell2, t0, theta_deg, n_cells):
    """d_j = (R - 1)(n.a + t0) mod lattice, over enough n to find all n_cells distinct values (fractional)."""
    th = np.radians(theta_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    inv = np.linalg.inv(cell2.T)
    found = {}
    for i in range(-12, 13):
        for j in range(-12, 13):
            p = cell2.T @ np.array([i, j]) + t0
            f = (inv @ ((R - np.eye(2)) @ p)) % 1.0
            key = tuple(np.round(f, 5) % 1.0)
            found[key] = f
    assert len(found) == n_cells, (len(found), n_cells)
    return np.array(list(found.values()))


def part_b(calcs, out):
    src = WF / "FINAL_RESULTS_HEALTHY" / "MoS2_bilayer_3R" / "POSCAR"
    base = read(src)
    pos = base.get_positions()
    top = top_mask(pos)
    metal = np.array([s == "Mo" for s in base.get_chemical_symbols()])
    mb, mt = np.where(metal & ~top)[0][0], np.where(metal & top)[0][0]
    cell2 = base.cell[:2, :2]
    area = abs(np.linalg.det(cell2))
    t0 = pos[mt, :2] - pos[mb, :2]
    stiff = {}
    if STIFF.exists():
        with open(STIFF) as fh:
            for r in csv.DictReader(fh):
                stiff[(r["material"], r["source"])] = 0.5 * (float(r["krigid_x"]) + float(r["krigid_y"]))
    print(f"\n=== Part B: local-registry estimate of the twisted rigid shear stiffness (bare models, MoS2_bilayer_3R cell)")
    print("  cell              theta  N   " + "  ".join(f"{k:>18}" for k in calcs))
    print("                                " + "  ".join(f"{'local / actual':>18}" for k in calcs))
    res = []
    cache = {}
    for m in (1, 2, 3):
        name = f"MoS2_twist_m{m}_near0"
        tw = json.loads((WF / "twisted" / "structures" / name / "twist.json").read_text())
        ds = sampled_registries(cell2, t0, tw["theta_deg"], tw["N_cells_per_layer"])
        row = dict(cell=name, theta=tw["theta_deg"], n=len(ds))
        for k, calc in calcs.items():
            ks = []
            for d in ds:
                key = (k, tuple(np.round(d, 5)))
                if key not in cache:
                    p = pos.copy()
                    p[top, :2] += cell2.T @ d
                    at = Atoms(base.get_chemical_symbols(), positions=p, cell=base.cell, pbc=True)
                    K = curvature(calc, at, top)
                    cache[key] = 0.5 * (K[0, 0] + K[1, 1])
                ks.append(cache[key])
            row[f"{k}_local"] = float(np.mean(ks)) * 1e3 / area
            row[f"{k}_local_min"] = float(np.min(ks)) * 1e3 / area
            row[f"{k}_local_max"] = float(np.max(ks)) * 1e3 / area
            row[f"{k}_actual"] = stiff.get((name, k), float("nan"))
        row["dft_actual_bare"] = stiff.get((name, "label_bare"), float("nan"))
        res.append(row)
        print(f"  {name:<18}{row['theta']:5.1f} {row['n']:3d}  " + "  ".join(
            f"{row[f'{k}_local']:+8.2f} / {row[f'{k}_actual']:+7.2f}" for k in calcs)
            + f"   DFT actual (bare label) {row['dft_actual_bare']:+.2f}")
        print(f"  {'':<28}per-registry k range: " + "  ".join(
            f"{k} [{row[f'{k}_local_min']:+.1f}, {row[f'{k}_local_max']:+.1f}]" for k in calcs))
    # uniform registry average over a fine grid (the incommensurate limit)
    n = 12
    for k, calc in calcs.items():
        ks = []
        for i in range(n):
            for j in range(n):
                p = pos.copy(); p[top, :2] += cell2.T @ np.array([i / n, j / n])
                at = Atoms(base.get_chemical_symbols(), positions=p, cell=base.cell, pbc=True)
                K = curvature(calc, at, top); ks.append(0.5 * (K[0, 0] + K[1, 1]))
        print(f"  uniform {n}x{n} registry mean (incommensurate limit) {k}: {np.mean(ks) * 1e3 / area:+.3f} meV/A^4 "
              f"(untwisted 3R k at (0,0): {ks[0] * 1e3 / area:.2f})")
    with open(out / "local_registry_twisted.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0].keys())); w.writeheader(); w.writerows(res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--materials", nargs="*", default=["MoS2_bilayer_2H"])
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--out", default=str(ROOT / "phonon_comparisons" / "registry_scan6_vs_models_2026-12-01"))
    ap.add_argument("--skip-b", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from nequix.calculator import NequixCalculator
    calcs = {k: NequixCalculator(model_path=str(MODELS[k]), backend="jax", use_kernel=False) for k in a.models}
    for name in a.materials:
        part_a(name, calcs, out)
    if not a.skip_b:
        part_b(calcs, out)


if __name__ == "__main__":
    main()
