#!/usr/bin/env python3
"""Build the PFT `extra_train_path` / `extra_val_path` databases from the registry x gap scan labels.

Input: workflow/nequix_datasets/<version>/<bilayer>.extxyz written by workflow/scripts/registry_gap_scan_labels.py
(bare-PBE energy / forces / stress of the top-layer-shifted unit cells; same label convention as the v5
bare-subtract Hessian rows: bare PBE at the PBE+D3 geometry, D3 added back at inference).
Output: explicit_dispersion/data/<version>/{train,val}/dataset.aselmdb (+ materials.txt), rows = plain ASE atoms
with a SinglePointCalculator (energy, forces, (3,3) stress in eV/A^3), `data` = the frame's info.
Split: deterministic; every N-th configuration of each bilayer (by scan order, default N = 8) goes to val.

  uv run python explicit_dispersion/build_registry_scan_dataset.py --version registry_scan_v1_pilot4
"""
import argparse
import sys
from pathlib import Path

import ase.db
import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read
from ase.stress import voigt_6_to_full_3x3_stress

NEQUIX = Path(__file__).resolve().parent.parent
WORKFLOW_DATASETS = NEQUIX.parent / "workflow" / "nequix_datasets"
OUT_ROOT = NEQUIX / "explicit_dispersion" / "data"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", required=True)
    ap.add_argument("--val-every", type=int, default=8, help="every N-th frame of each bilayer -> val (0 = no val)")
    args = ap.parse_args()
    src = WORKFLOW_DATASETS / args.version
    files = sorted(src.glob("*.extxyz"))
    if not files:
        sys.exit(f"no extxyz in {src}")
    out = OUT_ROOT / args.version
    if out.exists():
        sys.exit(f"{out} exists; dataset directories are immutable")
    dbs = {}
    counts = {"train": {}, "val": {}}
    for split in ("train", "val"):
        (out / split).mkdir(parents=True)
        dbs[split] = ase.db.connect(str(out / split / "dataset.aselmdb"))
    for f in files:
        name = f.stem
        for i, fr in enumerate(read(f, index=":")):
            split = "val" if args.val_every and i % args.val_every == args.val_every - 1 else "train"
            atoms = fr.copy()
            s = fr.get_stress()
            s33 = voigt_6_to_full_3x3_stress(s) if np.asarray(s).shape == (6,) else np.asarray(s)
            atoms.calc = SinglePointCalculator(atoms, energy=float(fr.get_potential_energy()),
                                               forces=np.asarray(fr.get_forces(), dtype=np.float32),
                                               stress=s33.astype(np.float32))
            info = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fr.info.items()}
            info["material"] = name
            dbs[split].write(atoms, data=info)
            counts[split][name] = counts[split].get(name, 0) + 1
    for split in ("train", "val"):
        with open(out / split / "materials.txt", "w") as fh:
            fh.write(f"# registry x gap scan ({args.version}) {split}: {sum(counts[split].values())} frames\n")
            fh.write(f"# Generated: uv run python {' '.join(sys.argv)}\n\n")
            for m, n in counts[split].items():
                fh.write(f"{m}  # {n} frames\n")
        print(f"{split}: {sum(counts[split].values())} rows -> {out / split / 'dataset.aselmdb'}")


if __name__ == "__main__":
    main()
