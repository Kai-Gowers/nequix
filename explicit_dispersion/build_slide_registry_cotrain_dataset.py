"""E/F/stress co-training set for the twisted Gamma-shear fix (2026-12-02): registry scan + twisted m1 rigid slide.

Feeds the PFT trainer's extra_train_path / extra_val_path slot (efs loss, no Hessian). All labels are bare PBE straight
from VASP (no D3 to subtract): ENCUT 520, PREC Accurate, LREAL .FALSE., ADDGRID, EDIFF 1e-8, ISYM 0. Checked against
the v7 training rows at the same geometry: |dE| ~0.4 meV/atom, stress equal to 1e-4 eV/A^3.

  * registry scan  workflow/bilayer_examples_registry_scan6/<bilayer>/<u_v_dz>/   (89 configs x 42 bilayers, 6 atoms)
  * twisted slide  workflow/bilayer_examples_twisted_slide/MoS2_twist_m1_near0/<tag>/   (19 configs, 42 atoms;
    DFT 62393599: unslid cell is a sliding minimum, every model so far gets the sign wrong)

Split follows the v7 39/3/6 material split so the fixed-48 benchmark stays clean: scan rows of the 33 train bilayers
(+ all slide rows, repeated --slide-repeat times so they are not drowned by ~2900 scan rows) -> train; scan rows of the
3 val + 6 holdout bilayers -> val. Electronic convergence is checked in every OUTCAR.

  uv run python explicit_dispersion/build_slide_registry_cotrain_dataset.py \
      --output-root explicit_dispersion/data/cotrain_slide_m1_registry6_v1 --slide-repeat 16
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import ase.db
import numpy as np
from ase.io import read

HERE = Path(__file__).resolve().parent
WORKFLOW = HERE.parent.parent / "workflow"
SCAN = WORKFLOW / "bilayer_examples_registry_scan6"
SLIDE = WORKFLOW / "bilayer_examples_twisted_slide" / "MoS2_twist_m1_near0"
SPLIT = WORKFLOW / "nequix_datasets" / "v7_tmd_lrealf"


def materials(split):
    return [l.strip() for l in (SPLIT / split / "materials.txt").read_text().splitlines()
            if l.strip() and not l.startswith("#")]


def load(args):
    d, source, material = args
    outcar = (d / "OUTCAR").read_text(errors="ignore")
    if "aborting loop because EDIFF is reached" not in outcar:
        return d, None
    a = read(d / "vasprun.xml")
    a.info = {}
    return d, (a, {"source": source, "material": material, "config": d.name})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--slide-repeat", type=int, default=16, help="0 = no slide rows (registry scan only)")
    p.add_argument("--nproc", type=int, default=16)
    a = p.parse_args()
    if a.output_root.exists():
        sys.exit(f"{a.output_root} exists; dataset dirs are immutable")

    train_m, val_m = materials("train"), materials("val") + materials("holdout")
    jobs = {"train": [], "val": []}
    for split, mats in (("train", train_m), ("val", val_m)):
        for m in mats:
            if not (SCAN / m).is_dir():
                continue  # monolayers
            cfgs = sorted(c for c in (SCAN / m).iterdir() if (c / "OUTCAR").exists())
            if len(cfgs) != 89:
                sys.exit(f"{m}: {len(cfgs)}/89 scan configs")
            jobs[split] += [(c, "registry_scan6", m) for c in cfgs]
    if a.slide_repeat > 0:  # --slide-repeat 0 = registry-scan-only ablation (2026-12-03)
        slide = sorted(c for c in SLIDE.iterdir() if (c / "OUTCAR").exists())
        if len(slide) != 19:
            sys.exit(f"slide: {len(slide)}/19 configs")
        jobs["train"] += [(c, "twisted_slide", "MoS2_twist_m1_near0") for c in slide]

    with Pool(a.nproc) as pool:
        res = {s: pool.map(load, j, chunksize=8) for s, j in jobs.items()}
    bad = [str(d) for r in res.values() for d, x in r if x is None]
    if bad:
        sys.exit(f"{len(bad)} configs not electronically converged, e.g. {bad[:3]}")

    for split, rows in res.items():
        out = a.output_root / split / "dataset.aselmdb"
        out.parent.mkdir(parents=True)
        n = {}
        with ase.db.connect(str(out)) as db:
            for _, (atoms, data) in rows:
                k = a.slide_repeat if (split == "train" and data["source"] == "twisted_slide") else 1
                for _ in range(k):
                    db.write(atoms, data=data)
                n[data["source"]] = n.get(data["source"], 0) + k
        mats = sorted({d["material"] for _, (_, d) in rows})
        (out.parent / "materials.txt").write_text(
            f"# {split}: E/F/stress co-training rows {n} (slide rows repeated x{a.slide_repeat} in train)\n"
            f"# Generated: uv run python {' '.join(sys.argv)}\n\n" + "\n".join(mats) + "\n")
        fmax = max(np.abs(x[0].get_forces()).max() for _, x in rows)
        print(f"{split}: {sum(n.values())} rows {n}, {len(mats)} materials, max|F| {fmax:.2f} eV/A -> {out}")


if __name__ == "__main__":
    main()
