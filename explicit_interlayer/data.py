"""Interlayer fit data (2026-12-03): bare-PBE registry scan + twisted MoS2 m1 rigid slide, read straight from VASP.

Every config is a static bare-PBE single point in which ONE layer is shifted rigidly relative to the other
(workflow/scripts/registry_gap_scan6.py, workflow/scripts/twisted_slide_scan.py). Hence, per structure family:
  * the intralayer energy is the same constant in every config  -> config-to-config energy changes are pure interlayer
  * the net force on a layer is pure interlayer (intralayer forces of an isolated layer sum to zero)
  * per-atom forces = interlayer + a constant per-atom intralayer residual (eliminated by centring per family)
`check_rigid` verifies the rigid-shift premise on every family before anything is fitted.

  uv run python explicit_interlayer/data.py            # -> explicit_interlayer/cache/{scan,slide}.pkl
  uv run python explicit_interlayer/data.py --fc       # -> explicit_interlayer/cache/fc.pkl
  uv run python explicit_interlayer/data.py --fc-twisted  # -> explicit_interlayer/cache/fc_twisted.pkl

Force-constant labels (--fc, added 2026-12-03 for the softening fix): the CROSS-LAYER blocks Φ(i in bottom, j in top)
of the bare-PBE supercell force constants (FINAL_RESULTS_BARE_PBE_SUBTRACT/<bilayer>/plain_phonopy = plain
finite-displacement FCs, not the hiphive refit whose 7.9 Å cutoff can clip interlayer terms). A Nequix model run on one
layer at a time contributes nothing to these blocks, so they are a pure interlayer target; they set how a rigid layer
shift loads individual atoms, i.e. the in-layer softening.
"""
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from ase.io import read

sys.path.insert(0, str(Path(__file__).resolve().parent))
from potential import layer_mask  # noqa: E402

HERE = Path(__file__).resolve().parent
WORKFLOW = HERE.parent.parent / "workflow"
SCAN = WORKFLOW / "bilayer_examples_registry_scan6"
SLIDE = WORKFLOW / "bilayer_examples_twisted_slide" / "MoS2_twist_m1_near0"
SPLIT = WORKFLOW / "nequix_datasets" / "v7_tmd_lrealf"
CACHE = HERE / "cache"


def materials(split):
    return [l.strip() for l in (SPLIT / split / "materials.txt").read_text().splitlines()
            if l.strip() and not l.startswith("#")]


def load(d: Path):
    outcar = (d / "OUTCAR").read_text(errors="ignore")
    if "aborting loop because EDIFF is reached" not in outcar:
        return None
    a = read(d / "vasprun.xml")
    pos, cell = a.get_positions(), np.array(a.cell)
    return {"numbers": a.numbers.copy(), "positions": pos, "cell": cell, "energy": float(a.get_potential_energy()),
            "forces": a.get_forces(), "stress": a.get_stress(voigt=True), "top": layer_mask(pos, cell),
            "config": d.name}


def check_rigid(rows, tol=1e-4):
    """All configs of one family: same numbers/cell/layers; each layer is a rigid translate of the first config's."""
    r0 = rows[0]
    worst = 0.0
    for r in rows:
        assert (r["numbers"] == r0["numbers"]).all() and np.allclose(r["cell"], r0["cell"], atol=1e-6)
        assert (r["top"] == r0["top"]).all(), f"layer split changed in {r['config']}"
        for m in (r["top"], ~r["top"]):
            d = r["positions"][m] - r0["positions"][m]
            d = d - d[0]  # displacement relative to the layer's first atom; rigid <=> 0 modulo lattice vectors
            frac = np.linalg.solve(r0["cell"].T, d.T).T
            frac -= np.round(frac)
            dev = np.abs(frac @ r0["cell"]).max()
            worst = max(worst, dev)
    assert worst < tol, f"non-rigid layer: max deviation {worst:.2e} A"
    return worst


def build_fc_cache():
    import phonopy
    from phonopy.harmonic.force_constants import compact_fc_to_full_fc
    split_of = {m: s for s in ("train", "val", "holdout") for m in materials(s)}
    out = {}
    for m in sorted(split_of):
        if not (SCAN / m).is_dir():
            continue
        d = WORKFLOW / "FINAL_RESULTS_BARE_PBE_SUBTRACT" / m
        ph = phonopy.load(str(d / "phonopy.yaml"), force_constants_filename=str(d / "plain_phonopy" / "FORCE_CONSTANTS"),
                          log_level=0)
        fc = ph.force_constants
        if fc.shape[0] != fc.shape[1]:
            fc = compact_fc_to_full_fc(ph.primitive, fc)
        sc = ph.supercell
        pos, cell = np.array(sc.positions), np.array(sc.cell)
        top = layer_mask(pos, cell)
        assert top.sum() * 2 == len(top), m
        cross = fc[np.ix_(np.where(~top)[0], np.where(top)[0])]  # (nb, nt, 3, 3) eV/Å²
        asym = np.abs(cross - fc[np.ix_(np.where(top)[0], np.where(~top)[0])].transpose(1, 0, 3, 2)).max()
        out[m] = {"numbers": np.array(sc.numbers), "positions": pos, "cell": cell, "top": top, "cross": cross,
                  "split": split_of[m], "material": m, "asym": float(asym)}
    worst = max(v["asym"] for v in out.values())
    print(f"fc: {len(out)} bilayers, supercells {sorted({len(v['numbers']) for v in out.values()})} atoms; "
          f"cross-block |Φ_ij - Φ_ji^T| max {worst:.1e} eV/Å²")
    pickle.dump(out, open(CACHE / "fc.pkl", "wb"))


TWISTED_FC = ["MoS2_twist_m1_near0", "MoS2_WS2_twist_m1_near0"]


def build_twisted_fc_cache():
    """Bare-PBE cross blocks for the twisted m1 cells (2026-12-03, twisted-data experiment). The references are PBE+D3;
    bare forces = VASP forces - D3 forces on each displaced supercell, then plain phonopy FCs (produce + symmetrize),
    i.e. the same construction as FINAL_RESULTS_BARE_PBE_SUBTRACT/plain_phonopy. Checked: the same procedure WITHOUT
    the D3 subtraction reproduces the stored plain_phonopy/FORCE_CONSTANTS cross blocks (to the CLI-vs-API symmetrizer
    difference)."""
    import phonopy
    from ase import Atoms
    from phonopy.harmonic.force_constants import compact_fc_to_full_fc
    sys.path.insert(0, str(HERE.parent / "explicit_dispersion"))
    from d3 import d3_efs

    def produce(d, forces):
        q = phonopy.load(str(d / "phonopy.yaml"), force_sets_filename=str(d / "FORCE_SETS"), produce_fc=False,
                         log_level=0)
        ds = q.dataset
        for disp, f in zip(ds["first_atoms"], forces):
            disp["forces"] = f
        q.dataset = ds
        q.produce_force_constants()
        q.symmetrize_force_constants()
        fc = q.force_constants
        return compact_fc_to_full_fc(q.primitive, fc) if fc.shape[0] != fc.shape[1] else np.asarray(fc)

    out = {}
    for m in TWISTED_FC:
        d = WORKFLOW / "FINAL_RESULTS_TWISTED" / m
        ph = phonopy.load(str(d / "phonopy.yaml"), force_sets_filename=str(d / "FORCE_SETS"), produce_fc=False,
                          log_level=0)
        f_dft = [np.array(x["forces"]) for x in ph.dataset["first_atoms"]]
        f_d3 = [d3_efs(Atoms(numbers=s.numbers, positions=s.positions, cell=s.cell, pbc=True))["forces"]
                for s in ph.supercells_with_displacements]
        fc_full = produce(d, f_dft)
        stored = phonopy.load(str(d / "phonopy.yaml"), force_constants_filename=str(d / "plain_phonopy" /
                              "FORCE_CONSTANTS"), log_level=0).force_constants
        stored = compact_fc_to_full_fc(ph.primitive, stored) if stored.shape[0] != stored.shape[1] else stored
        sc = ph.supercell
        pos, cell = np.array(sc.positions), np.array(sc.cell)
        top = layer_mask(pos, cell)
        assert top.sum() * 2 == len(top), m
        X = np.ix_(np.where(~top)[0], np.where(top)[0])
        # stored = CLI `phonopy --writefc` with FC_SYMMETRY (slightly different symmetrizer): compare cross blocks
        rep = np.linalg.norm(fc_full[X] - stored[X]) / np.linalg.norm(stored[X])
        assert rep < 1e-2, f"{m}: reproduced plain cross FCs differ from stored by {rep:.2e} (relative)"
        fc = produce(d, [a - b for a, b in zip(f_dft, f_d3)])
        cross = fc[X]
        out[m] = {"numbers": np.array(sc.numbers), "positions": pos, "cell": cell, "top": top, "cross": cross,
                  "split": "twisted", "material": m}
        print(f"{m}: {len(top)} atoms; plain cross FC reproduced to {rep:.1e} (rel); |cross bare| {np.linalg.norm(cross):.3f}, "
              f"|cross pbed3| {np.linalg.norm(fc_full[X]):.3f} eV/Å²")
    pickle.dump(out, open(CACHE / "fc_twisted.pkl", "wb"))


def main():
    CACHE.mkdir(exist_ok=True)
    if "--fc-twisted" in sys.argv:
        return build_twisted_fc_cache()
    if "--fc" in sys.argv:
        return build_fc_cache()
    split_of = {m: s for s in ("train", "val", "holdout") for m in materials(s)}
    jobs = []
    for m in sorted(split_of):
        if not (SCAN / m).is_dir():
            continue  # monolayers
        cfgs = sorted(c for c in (SCAN / m).iterdir() if (c / "OUTCAR").exists())
        assert len(cfgs) == 89, (m, len(cfgs))
        jobs += [(m, c) for c in cfgs]
    with Pool(16) as p:
        res = p.map(load, [c for _, c in jobs])
    bad = [str(c) for (m, c), r in zip(jobs, res) if r is None]
    if bad:
        sys.exit(f"{len(bad)} unconverged, e.g. {bad[:3]}")
    fam = {}
    for (m, _), r in zip(jobs, res):
        r["material"], r["split"] = m, split_of[m]
        fam.setdefault(m, []).append(r)
    worst = max(check_rigid(v) for v in fam.values())
    nf = max(np.abs(sum(r["forces"]).max()) for v in fam.values() for r in v)
    print(f"scan: {len(fam)} bilayers, {len(res)} configs; rigid to {worst:.1e} A; max |sum F| {nf:.1e} eV/A")
    pickle.dump(fam, open(CACHE / "scan.pkl", "wb"))

    sl = sorted(c for c in SLIDE.iterdir() if (c / "OUTCAR").exists())
    rows = [load(c) for c in sl]
    assert all(r is not None for r in rows) and len(rows) == 19
    for r in rows:
        r["material"], r["split"] = "MoS2_twist_m1_near0", "test"
    main_rows = [r for r in rows if not r["config"].startswith("ctrl")]
    print(f"slide: {len(rows)} configs; rigid to {check_rigid(main_rows):.1e} A (excl. whole-bilayer control)")
    pickle.dump(rows, open(CACHE / "slide.pkl", "wb"))


if __name__ == "__main__":
    main()
