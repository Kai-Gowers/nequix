"""How precise is the DFT twisted Γ shear-pair frequency?

Read-only on workflow/FINAL_RESULTS_TWISTED*. For each twisted reference cell:
  1. rebuild raw FCs from FORCE_SETS (plain phonopy, fc symmetrization like the pipeline) and check
     the Γ shear pair against invariance_projection.json["raw"];
  2. force-noise Monte Carlo: add Gaussian noise to every force, rebuild FCs, recompute Γ shear.
     Noise scale estimated from the data itself:
       - sigma_drift: per-displacement net force / sqrt(3N) (exact sum rule violation),
       - sigma_pm:    spread of (F(+u)+F(-u))/2 across displacement pairs around its mean (bound
                      on noise + quadratic anharmonicity);
  3. settings comparison: production-INCAR FORCE_SETS (git, before promotion commit 9392d7b) vs
     grid-tight (LREAL=.FALSE., EDIFF=1E-8, ADDGRID) on the same POSCAR / supercell.

The shear pair is identified by rigid-layer in-plane relative-translation character, not sort order.

Usage (phonopy>=4 env, e.g. conda phonon-env; the nequix venv has phonopy 2.47 without symfc projector):
  python scripts/dft_twisted_gamma_precision.py [--nmc 100] [--nmc-pipeline 5] [--out DIR]
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import phonopy

WF = Path(__file__).resolve().parents[2] / "workflow"
CELLS = [
    "MoS2_twist_m1_near0",
    "MoS2_WS2_twist_m1_near0",
    "MoS2_twist_m2_near0",
    "MoS2_WS2_twist_m2_near0",
    "MoS2_twist_m3_near0",
]
EXTRA_CELLS = ["MoTe2_twist_m1_near0", "MoTe2_twist_m2_near0", "MoTe2_twist_m3_near0"]
PROD_COMMIT = "9392d7b^"  # last commit holding the production-INCAR FINAL_RESULTS_TWISTED cells
PROD_CELLS = ["MoS2_twist_m1_near0", "MoS2_WS2_twist_m1_near0", "MoS2_twist_m2_near0"]


def read_force_sets(text):
    lines = text.split("\n")
    nat, nd = int(lines[0]), int(lines[1])
    i = 3
    first, disps, forces = [], [], []
    for _ in range(nd):
        first.append(int(lines[i]) - 1)
        disps.append(np.array(lines[i + 1].split(), float))
        forces.append(np.array([lines[i + 2 + k].split() for k in range(nat)], float))
        i += 3 + nat
    return nat, np.array(first), np.array(disps), np.array(forces)


def make_phonon(cell_dir):
    ph = phonopy.load(
        cell_dir / "phonopy.yaml",
        force_sets_filename=None,
        force_constants_filename=None,
        produce_fc=False,
        is_nac=False,
        log_level=0,
    )
    return ph


METHODS = {
    # phonopy v4 CLI in phonopy-load mode: traditional solve + symfc-projector symmetrization
    # (reproduces the stored m2 FCs); the stored m1 (2x2x1) FCs match "symfc_solver" instead.
    "pipeline_symfcproj": dict(calc="traditional", sym="symfc_projector"),
    "trad_sym1": dict(calc="traditional", sym="level1"),  # API default / older CLI
    "trad_nosym": dict(calc="traditional", sym=None),
    "symfc_solver": dict(calc="symfc", sym=None),
}


def set_dataset(ph, first, disps, forces, method="trad_sym1"):
    m = METHODS[method]
    ph.dataset = {
        "natom": len(ph.supercell),
        "first_atoms": [
            {"number": int(a), "displacement": d, "forces": f}
            for a, d, f in zip(first, disps, forces)
        ],
    }
    ph.produce_force_constants(fc_calculator=m["calc"], show_drift=False)
    if m["sym"] == "level1":
        ph.symmetrize_force_constants(show_drift=False)
    elif m["sym"] == "symfc_projector":
        ph.symmetrize_force_constants(show_drift=False, use_symfc_projector=True)


def layer_vectors(ph):
    """Mass-weighted unit vectors for relative in-plane x / y rigid-layer translation (primitive)."""
    prim = ph.primitive
    z = prim.positions[:, 2]
    zs = np.sort(z)
    gap = np.argmax(np.diff(zs))
    top = z > 0.5 * (zs[gap] + zs[gap + 1])
    m = prim.masses
    vecs = []
    for ax in (0, 1):
        u = np.zeros((len(z), 3))
        # relative translation with zero centre-of-mass motion
        mt, mb = m[top].sum(), m[~top].sum()
        u[top, ax] = 1.0 / mt
        u[~top, ax] = -1.0 / mb
        v = (u * np.sqrt(m)[:, None]).ravel()  # eigenvector (mass-weighted) space
        vecs.append(v / np.linalg.norm(v))
    return np.array(vecs), top


def gamma_modes(ph, vecs):
    ph.run_qpoints([[0, 0, 0]], with_eigenvectors=True)
    q = ph.qpoints
    f = q.frequencies[0]
    ev = q.eigenvectors[0]  # columns, mass-weighted
    ov = np.sum(np.abs(vecs.conj() @ ev) ** 2, axis=0)  # in-plane relative-shear character
    idx = np.argsort(-ov)[:2]
    return f, np.sort(f[idx]), ov[idx]


def noise_scales(first, disps, forces):
    nd, nat, _ = forces.shape
    drift = forces.sum(axis=1)  # (nd, 3)
    sigma_drift = float(np.sqrt(np.mean(drift**2) / nat))
    # pair +u / -u
    pm = []
    used = set()
    for i in range(nd):
        if i in used:
            continue
        for j in range(i + 1, nd):
            if j in used:
                continue
            if first[i] == first[j] and np.allclose(disps[i], -disps[j], atol=1e-6):
                pm.append(0.5 * (forces[i] + forces[j]))
                used |= {i, j}
                break
    pm = np.array(pm)
    sigma_pm = float(np.std(pm - pm.mean(axis=0))) if len(pm) > 2 else float("nan")
    return sigma_drift, sigma_pm, len(pm)


def _compact(fc, ph):
    """Full (Ns, Ns) or compact (Np, Ns) FCs -> compact rows of the primitive atoms."""
    return fc if fc.shape[0] != fc.shape[1] else fc[ph.primitive.p2s_map]


# 2026-12-06: FINAL_RESULTS_TWISTED_GRIDTIGHT was retired (its 5 promoted cells are byte-identical to FINAL_RESULTS_TWISTED);
# the 3 unpromoted MoTe2 cells were archived to backups/twisted_gridtight_unpromoted_mote2/.
ROOTS = ["FINAL_RESULTS_TWISTED", "backups/twisted_gridtight_unpromoted_mote2"]


def analyse(cell, nmc, rng, methods, nmc_pipeline, root=None):
    from phonopy.file_IO import parse_FORCE_CONSTANTS

    root = root or next((r for r in ROOTS if (WF / r / cell).is_dir()), ROOTS[0])
    cdir = WF / root / cell
    ph = make_phonon(cdir)
    nat, first, disps, forces = read_force_sets((cdir / "FORCE_SETS").read_text())
    vecs, top = layer_vectors(ph)
    ref = json.loads((cdir / "invariance_projection.json").read_text())
    stored = parse_FORCE_CONSTANTS(str(cdir / "plain_phonopy/FORCE_CONSTANTS"))
    ph.force_constants = stored
    out = {
        "cell": cell,
        "n_disp": len(first),
        "natom_supercell": nat,
        "shear_stored_raw": gamma_modes(ph, vecs)[1].tolist(),
        "json_raw_gamma6": ref["raw"]["gamma6"],
        "json_projected_gamma6": ref["projected"]["gamma6"],
        "methods": {},
    }
    fcs = {}
    for meth in methods:
        t = time.time()
        set_dataset(ph, first, disps, forces, meth)
        f, sh, ov = gamma_modes(ph, vecs)
        fc = ph.force_constants
        out["methods"][meth] = {
            "shear": sh.tolist(),
            "character": ov.tolist(),
            "max_abs_dfc_vs_stored": float(np.abs(_compact(fc, ph) - _compact(stored, ph)).max()),
            "acoustic_abs_max": float(np.sort(np.abs(f))[:3].max()),
            "seconds": time.time() - t,
        }
        fcs[meth] = fc.copy()
        print(cell, meth, sh, f"{time.time() - t:.0f}s", flush=True)
    sd, spm, npairs = noise_scales(first, disps, forces)
    out.update(sigma_drift=sd, sigma_pm=spm, n_pm_pairs=npairs, force_rms=float(np.std(forces)))
    # data-derived noise: symmetry violation of the raw FCs (raw - symmetry/ASR-projected), mapped
    # back to a per-force sigma via sigma_F ~ sigma_FC * |u| * sqrt(2) (+/- pair average)
    sym_noise = float("nan")
    if "trad_nosym" in fcs and "pipeline_symfcproj" in fcs:
        dfc = _compact(fcs["trad_nosym"], ph) - _compact(fcs["pipeline_symfcproj"], ph)
        out["fc_symmetry_violation_rms"] = float(np.sqrt(np.mean(dfc**2)))
        u = float(np.linalg.norm(disps, axis=1).mean())
        sym_noise = out["fc_symmetry_violation_rms"] * u * np.sqrt(2)
        out["sigma_from_sym_violation"] = sym_noise
    runs = [("trad_sym1", nmc, spm), ("trad_sym1", nmc, 1e-5), ("trad_sym1", nmc, 1e-6),
            ("trad_sym1", nmc, sym_noise)]
    if nmc_pipeline:
        runs.append(("pipeline_symfcproj", nmc_pipeline, spm))
    for meth, n, sig in runs:
        if not np.isfinite(sig) or n == 0:
            continue
        s = []
        for _ in range(n):
            set_dataset(ph, first, disps, forces + rng.normal(0, sig, forces.shape), meth)
            s.append(gamma_modes(ph, vecs)[1].mean())
        s = np.array(s)
        key = f"mc_{meth}_sigma{sig:.1e}"
        out[key] = {
            "n": n, "sigma": sig, "mean": float(s.mean()), "std": float(s.std()),
            "min": float(s.min()), "max": float(s.max()), "frac_negative": float(np.mean(s < 0)),
        }
        print(cell, key, out[key], flush=True)
    if cell in PROD_CELLS:
        txt = subprocess.run(
            ["git", "show", f"{PROD_COMMIT}:FINAL_RESULTS_TWISTED/{cell}/FORCE_SETS"],
            cwd=WF, capture_output=True, text=True, check=True,
        ).stdout
        _, pf, pdisp, pforces = read_force_sets(txt)
        out["prod_incar"] = {
            "force_rms_diff_vs_gridtight": float(np.sqrt(np.mean((pforces - forces) ** 2)))
            if pforces.shape == forces.shape else None
        }
        for meth in ("pipeline_symfcproj", "trad_sym1"):
            set_dataset(ph, pf, pdisp, pforces, meth)
            out["prod_incar"][meth] = gamma_modes(ph, vecs)[1].tolist()
            print(cell, "prod_incar", meth, out["prod_incar"][meth], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nmc", type=int, default=200)
    ap.add_argument("--cells", nargs="*", default=CELLS + EXTRA_CELLS)
    ap.add_argument("--methods", nargs="*", default=list(METHODS))
    ap.add_argument("--nmc-pipeline", type=int, default=0)
    ap.add_argument(
        "--out", default=str(Path(__file__).resolve().parents[1]
                             / "phonon_comparisons/dft_twisted_gamma_precision_2026-12-04"))
    a = ap.parse_args()
    outd = Path(a.out)
    outd.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    res = []
    for c in a.cells:
        r = analyse(c, a.nmc, rng, a.methods, a.nmc_pipeline)
        res.append(r)
        (outd / "results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
