"""Add interlayer shear-stiffness targets to a PFT dataset (2026-12-02, twisted Γ-shear plan step 2).

Copies every row of --source (train and val dbs) verbatim and adds two node fields used by the opt-in shear loss
in nequix/pft/train.py (config shear_weight > 0):
  shear_v  (n, n_dir, 3)  collective directions on the row's own (super)cell, scaled by sqrt(1000/area) so that
                          v.H.v is a stiffness per in-plane area in meV/Å⁴ (same convention as
                          scripts/rigid_layer_stiffness.py):
                            dir 0  rigid relative layer slide along x (top +½, bottom −½)
                            dir 1  DFT-relaxed shear pattern along x: x* = H⁺w / (w·H⁺w), w_i = ±m_i/M_layer
                                   (unit COM separation, in-layer coordinates relaxed), so v.H.v = k_relax
  shear_hv (n, n_dir, 3)  H_label · v (row's data.hessian, translations projected out of H⁺ only)
x only: every structure here is C3-symmetric, so y is equivalent. Monolayer rows get zeros (excluded by the loss).
Why: a twisted bilayer's Γ shear stiffness k_relax is a ~1-4 % remainder of k_rigid minus in-layer softening;
the per-element Hessian loss never checks it (m1 was in training and the model still has k_rigid ≈ 0 vs 0.59).

  uv run python explicit_dispersion/build_shear_stiffness_dataset.py \
      --source-train explicit_dispersion/data/v7_tmd_lrealf_plus_twm1_bare_subtract/train/dataset.aselmdb \
      --source-val explicit_dispersion/data/v7_tmd_lrealf_bare_subtract/val/dataset.aselmdb \
      --output-root explicit_dispersion/data/v7_tmd_lrealf_plus_twm1_shear_bare_subtract
"""
import argparse
import sys
from pathlib import Path

import ase.db
import numpy as np


def layer_signs(atoms):
    z = atoms.get_scaled_positions(wrap=False)[:, 2]
    z = z - np.round(z - z[0])
    top = z > np.median(z)
    if top.sum() * 2 != len(z):
        return None
    return np.where(top, 0.5, -0.5)


def shear_fields(atoms, H):
    n = len(atoms)
    s = layer_signs(atoms)
    if s is None or np.ptp(atoms.positions[:, 2]) < 4.0:  # monolayer
        return np.zeros((n, 2, 3)), np.zeros((n, 2, 3)), None
    H = 0.5 * (H + H.T)
    m = atoms.get_masses()
    area = float(np.linalg.norm(np.cross(atoms.cell[0], atoms.cell[1])))
    T = np.zeros((3, 3 * n))
    for d in range(3):
        T[d, d::3] = 1.0 / np.sqrt(n)
    P = np.eye(3 * n) - T.T @ T
    w_eig, V = np.linalg.eigh(P @ H @ P)
    keep = np.argsort(np.abs(T @ V).sum(axis=0))[: 3 * n - 3]
    Hp = (V[:, keep] / w_eig[keep]) @ V[:, keep].T
    u = np.zeros(3 * n)
    u[0::3] = s
    wv = np.zeros(3 * n)
    wv[0::3] = np.where(s > 0, m / m[s > 0].sum(), -m / m[s < 0].sum())
    x = Hp @ wv / (wv @ Hp @ wv)
    scale = np.sqrt(1e3 / area)
    vs = np.stack([u, x]) * scale  # (2, 3n)
    hv = vs @ H  # H symmetric
    k = (vs * hv).sum(axis=1)
    return vs.reshape(2, n, 3).transpose(1, 0, 2), hv.reshape(2, n, 3).transpose(1, 0, 2), k


def convert(src, out):
    out.parent.mkdir(parents=True)
    with ase.db.connect(str(out)) as db:
        for r in ase.db.connect(str(src)).select():
            data = dict(r.data)
            atoms = r.toatoms()
            v, hv, k = shear_fields(atoms, np.asarray(data["hessian"], dtype=float))
            data["shear_v"], data["shear_hv"] = v.astype(np.float32), hv.astype(np.float32)
            db.write(atoms, data=data)
            kk = "monolayer" if k is None else f"k_rigid {k[0]:8.3f}  k_relax {k[1]:8.3f} meV/Å⁴"
            print(f"  {str(data.get('material')):26s} n={len(atoms):4d}  {kk}")
    src_rows = list(ase.db.connect(str(src)).select())
    chk = list(ase.db.connect(str(out)).select())
    assert len(chk) == len(src_rows)
    for r0, r1 in zip(src_rows, chk):
        assert np.array_equal(r0.positions, r1.positions) and np.array_equal(r0.data["hessian"], r1.data["hessian"])
        assert np.array_equal(r0.forces, r1.forces) and np.array_equal(r0.stress, r1.stress) and r0.energy == r1.energy
    (out.parent / "materials.txt").write_text(
        f"# rows of {src} verbatim + shear_v/shear_hv (build_shear_stiffness_dataset.py)\n"
        f"# Generated: uv run python {' '.join(sys.argv)}\n\n"
        + "\n".join(str(r.data["material"]) for r in chk) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source-train", type=Path, required=True)
    p.add_argument("--source-val", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    a = p.parse_args()
    if a.output_root.exists():
        sys.exit(f"{a.output_root} exists; dataset dirs are immutable")
    for split, src in (("train", a.source_train), ("val", a.source_val)):
        print(split)
        convert(src, a.output_root / split / "dataset.aselmdb")


if __name__ == "__main__":
    main()
