"""Fit E_inter (potential.py) to the bare-PBE registry scan (2026-12-03).

Fit set: scan rows of the 33 v7-train bilayers only. The 3 val + 6 held-out bilayers and every twisted cell stay out.
Loss per bilayer family (all labels are pure interlayer because the scan moves rigid layers, see data.py):
  * energy        : E_model - E_dft, centred per family (the intralayer constant is unknown)        [meV / cell]
  * layer force   : net force on the top layer, NOT centred (intralayer forces sum to zero per layer) [meV/Å]
  * atom forces   : per-atom residual centred per (family, atom) (removes the constant intralayer residual) [meV/Å]
  * cross-layer force constants (--w-fc > 0, added 2026-12-03): Φ(i bottom, j top) of the bare-PBE plain FCs of the
    same 33 train bilayers (data.py --fc); these set the in-layer softening of the twisted Γ shear    [meV/Å²]
  * cross-layer ROW SUMS (--w-rs > 0, added 2026-12-05): R_i = Σ_{j in other layer} Φ(i,j) (3x3) per atom of the same
    33 train bilayers' bare-PBE FCs = force on atom i per unit rigid slide of the other layer; this is the per-atom
    load pattern that sets the in-layer softening, its layer sum is the rigid stiffness. Works with local normals
    (computed as a JVP of the gradient along the rigid-slide direction; the analytic --w-fc path is pair-only).
  * weak L2 of raw parameters to their initial values (keeps unseen/irrelevant pair types tame)

  uv run python explicit_interlayer/fit.py --out explicit_interlayer/fits/v1
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import potential as P  # noqa: E402

jax.config.update("jax_enable_x64", True)  # this process never loads Nequix; fit/test in float64


def pack(fams: dict, typing="element", normals="z"):
    """Concatenate all configs of the given families into flat arrays (one global atom index space)."""
    X, atom_cfg, atom_grp, top, pi, pj, psh, pt, pcfg = [], [], [], [], [], [], [], [], []
    NB, NSH, NSG, NKD = [], [], [], []
    E, Fnet, F, cfg_fam, names = [], [], [], [], []
    a0 = c = g0 = 0
    for f, (name, rows) in enumerate(sorted(fams.items())):
        n = len(rows[0]["numbers"])
        for r in rows:
            p = P.build_pairs(r["numbers"], r["positions"], r["cell"], r["top"], typing=typing, normals=normals)
            if normals != "z":
                NB.append(p.nbr + a0); NSH.append(p.nbr_shift); NSG.append(p.nsign); NKD.append(p.nkind)
            X.append(r["positions"]); atom_cfg.append(np.full(n, c)); atom_grp.append(g0 + np.arange(n))
            top.append(r["top"]); F.append(r["forces"])
            pi.append(p.i + a0); pj.append(p.j + a0); psh.append(p.shift); pt.append(p.ptype)
            pcfg.append(np.full(len(p.i), c))
            E.append(r["energy"]); Fnet.append(r["forces"][r["top"]].sum(0)); cfg_fam.append(f)
            names.append((name, r["config"]))
            a0 += n
            c += 1
        g0 += n
    cat = np.concatenate
    out = dict(X=jnp.asarray(cat(X)), atom_cfg=jnp.asarray(cat(atom_cfg)), atom_grp=jnp.asarray(cat(atom_grp)),
               top=jnp.asarray(cat(top)), i=jnp.asarray(cat(pi)), j=jnp.asarray(cat(pj)),
               sh=jnp.asarray(cat(psh)), pt=jnp.asarray(cat(pt)), pcfg=jnp.asarray(cat(pcfg)),
               E=jnp.asarray(E), Fnet=jnp.asarray(np.array(Fnet)), F=jnp.asarray(cat(F)),
               cfg_fam=jnp.asarray(cfg_fam), n_cfg=c, n_fam=len(fams), n_grp=g0, names=names)
    if normals != "z":
        out.update(nbr=jnp.asarray(cat(NB)), nsh=jnp.asarray(cat(NSH)), nsg=jnp.asarray(cat(NSG)),
                   nkd=jnp.asarray(cat(NKD)))
    return out


def _pair_terms(raw, x, d):
    """Per-pair energies for packed data d (global z or local normals)."""
    dv = x[d["j"]] - x[d["i"]] + d["sh"]
    if "nbr" not in d:
        return P.pair_energy(raw, dv, d["pt"])
    n = P.normals_of(x, d["nbr"], d["nsh"], d["nsg"], d["nkd"])
    return P.pair_energy(raw, dv, d["pt"], n[d["i"]], n[d["j"]])


def predict(raw, d):
    def etot(x):
        e = _pair_terms(raw, x, d)
        return jnp.sum(e), e
    (_, e_pair), g = jax.value_and_grad(etot, has_aux=True)(d["X"])
    E = jax.ops.segment_sum(e_pair, d["pcfg"], num_segments=d["n_cfg"])
    F = -g
    Fnet = jax.ops.segment_sum(F * d["top"][:, None], d["atom_cfg"], num_segments=d["n_cfg"])
    return E, F, Fnet


def centred(x, seg, n):
    cnt = jax.ops.segment_sum(jnp.ones(x.shape[0]), seg, num_segments=n)
    mean = jax.ops.segment_sum(x, seg, num_segments=n) / (cnt.reshape(-1, *([1] * (x.ndim - 1))))
    return x - mean[seg]


def residuals(raw, d):
    """Residuals in meV(/Å): energy (centred per family), layer net force, per-atom force (centred per family/atom)."""
    E, F, Fnet = predict(raw, d)
    rE = 1e3 * centred(E - d["E"], d["cfg_fam"], d["n_fam"])
    rN = 1e3 * (Fnet - d["Fnet"])
    rF = 1e3 * centred(F - d["F"], d["atom_grp"], d["n_grp"])
    return rE, rN, rF


def metrics(raw, d):
    rE, rN, rF = residuals(raw, d)
    rms = lambda x: float(jnp.sqrt(jnp.mean(x**2)))
    Fc = 1e3 * centred(d["F"], d["atom_grp"], d["n_grp"])  # registry-dependent part of the DFT per-atom forces
    return {"E_rmse_meV_cell": rms(rE), "Fnet_rmse_meV_A": rms(rN), "F_rmse_meV_A": rms(rF),
            "F_rel_err": rms(rF) / rms(Fc)}


def pack_fc(fcs: dict, typing="element"):
    """Flat arrays for the cross-block loss. Geometry is fixed, so pair vectors are constants; only raw varies."""
    D, PT, FLAT, L, owner, rms_of = [], [], [], [], [], {}
    off = 0
    for k, (name, v) in enumerate(sorted(fcs.items())):
        top = v["top"]
        rank = np.zeros(len(top), int)
        rank[~top] = np.arange((~top).sum())
        rank[top] = np.arange(top.sum())
        nb, nt = int((~top).sum()), int(top.sum())
        p = P.build_pairs(v["numbers"], v["positions"], v["cell"], top, typing=typing)
        D.append(v["positions"][p.j] - v["positions"][p.i] + p.shift)
        PT.append(p.ptype)
        FLAT.append(off + rank[p.i] * nt + rank[p.j])
        L.append(v["cross"].reshape(-1, 3, 3))
        owner.append(np.full(nb * nt, k))
        off += nb * nt
    cat = np.concatenate
    return dict(d=jnp.asarray(cat(D)), pt=jnp.asarray(cat(PT)), flat=jnp.asarray(cat(FLAT)), L=jnp.asarray(cat(L)),
                owner=jnp.asarray(cat(owner)), n_blk=off, n_mat=len(fcs), names=sorted(fcs))


def pack_rs(fcs: dict, typing="element", normals="z"):
    """All FC supercells in one global index space + per-atom row-sum labels (meV/Å²):
    bottom atom i: Σ_{j top} Φ(i,j);  top atom j: Σ_{i bottom} Φ(j,i) = Σ_i Φ(i,j)^T."""
    rows, L, owner = {}, [], []
    fam = {}
    for k, (name, v) in enumerate(sorted(fcs.items())):
        top = v["top"]
        nb, nt = int((~top).sum()), int(top.sum())
        C = v["cross"].reshape(nb, nt, 3, 3)
        lab = np.zeros((len(top), 3, 3))
        lab[np.where(~top)[0]] = C.sum(1)
        lab[np.where(top)[0]] = C.sum(0).transpose(0, 2, 1)
        L.append(1e3 * lab)
        owner.append(np.full(len(top), k))
        fam[name] = [{"numbers": v["numbers"], "positions": v["positions"], "cell": v["cell"], "top": top,
                      "forces": np.zeros((len(top), 3)), "energy": 0.0, "config": "fc", "split": v["split"]}]
    d = pack(fam, typing, normals)
    d["RS"] = jnp.asarray(np.concatenate(L))
    d["rs_owner"] = jnp.asarray(np.concatenate(owner))
    d["rs_names"] = sorted(fcs)
    return d


def rs_predict(raw, d):
    """Model row sums (n,3,3) meV/Å²: J_c' = d(grad E)/d s_c' for a rigid shift s of the top layer;
    bottom atoms R = J, top atoms R = −J (translation invariance: shifting the bottom = −shifting the top)."""
    g = lambda x: jax.grad(lambda y: jnp.sum(_pair_terms(raw, y, d)))(x)
    m = d["top"].astype(d["X"].dtype)[:, None]
    J = jnp.stack([jax.jvp(g, (d["X"],), (m * jnp.eye(3)[c][None, :],))[1] for c in range(3)], axis=-1)  # (n,3,3)
    return 1e3 * jnp.where(d["top"][:, None, None], -J, J)


def rs_residual(raw, d):
    return rs_predict(raw, d) - d["RS"]


def rs_metrics(raw, d):
    r = rs_residual(raw, d)
    n = len(d["rs_names"])
    per = jax.ops.segment_sum(jnp.sum(r**2, axis=(1, 2)), d["rs_owner"], num_segments=n)
    lab = jax.ops.segment_sum(jnp.sum(d["RS"] ** 2, axis=(1, 2)), d["rs_owner"], num_segments=n)
    rel = jnp.sqrt(per / lab)
    return {"rs_rmse_meV_A2": float(jnp.sqrt(jnp.mean(r**2))), "rs_rel_err_mean": float(rel.mean()),
            "rs_rel_err_per": {k: float(x) for k, x in zip(d["rs_names"], rel)}}


def fc_residual(raw, f):
    hv = jax.vmap(jax.hessian(lambda dd, t: P.pair_energy(raw, dd[None, :], t[None])[0]))(f["d"], f["pt"])
    pred = jax.ops.segment_sum(-hv, f["flat"], num_segments=f["n_blk"])
    return 1e3 * (pred - f["L"])  # meV/Å²


def fc_metrics(raw, f):
    r = fc_residual(raw, f)
    per = jax.ops.segment_sum(jnp.sum(r**2, axis=(1, 2)), f["owner"], num_segments=f["n_mat"])
    lab = jax.ops.segment_sum(jnp.sum((1e3 * f["L"]) ** 2, axis=(1, 2)), f["owner"], num_segments=f["n_mat"])
    rel = jnp.sqrt(per / lab)
    return {"fc_rmse_meV_A2": float(jnp.sqrt(jnp.mean(r**2))), "fc_rel_err_mean": float(rel.mean()),
            "fc_rel_err_per": {n: float(x) for n, x in zip(f["names"], rel)}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--w-energy", type=float, default=1.0)
    ap.add_argument("--w-net", type=float, default=1.0)
    ap.add_argument("--w-atom", type=float, default=1.0)
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--w-fc", type=float, default=0.0, help="weight of the cross-layer force-constant loss")
    ap.add_argument("--typing", choices=["element", "sublayer"], default="element",
                    help="pair typing (2026-12-05): sublayer = chalcogens split into inner/outer (36 pair types)")
    ap.add_argument("--normals", choices=list(P.NORMAL_MODES), default="z",
                    help="layer normals (2026-12-05): z = global; chalc/metal = ILP ring; bond_m/bond_x = inner-chalcogen "
                         "bond normal (see potential.py)")
    ap.add_argument("--w-rs", type=float, default=0.0, help="weight of the cross-layer row-sum loss (meV/Å²)²")
    ap.add_argument("--init-from", type=Path, default=None,
                    help="warm start (and L2 anchor) from an earlier fit's raw.npy; element fits are lifted to "
                         "sublayer typing exactly")
    ap.add_argument("--e-scale", type=float, default=0.0,
                    help="if > 0: per-config weight 1/(1 + dE/e_scale) on energy and forces, dE = DFT energy above the "
                         "family minimum (eV); emphasises the near-equilibrium landscape phonons live in")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)

    fam = pickle.load(open(HERE / "cache" / "scan.pkl", "rb"))
    tr = {m: v for m, v in fam.items() if v[0]["split"] == "train"}
    va = {m: v for m, v in fam.items() if v[0]["split"] != "train"}
    assert len(tr) == 33 and len(va) == 9, (len(tr), len(va))
    t0 = time.time()
    assert not (a.w_fc > 0 and a.normals != "z"), "--w-fc is the pair-only analytic path; use --w-rs with normals"
    dtr, dva = pack(tr, a.typing, a.normals), pack(va, a.typing, a.normals)
    print(f"packed train {dtr['n_cfg']} cfgs / {len(dtr['i'])} pairs, val {dva['n_cfg']} / {len(dva['i'])} "
          f"({time.time() - t0:.0f}s)", flush=True)
    seen = set(np.unique(np.asarray(dtr["pt"])).tolist())
    unseen_val = set(np.unique(np.asarray(dva["pt"])).tolist()) - seen
    assert not unseen_val, f"val pair types never seen in training: {unseen_val}"

    if a.init_from is not None:
        r0 = np.load(a.init_from / "raw.npy")
        if P.typing_of(r0) == "element" and a.typing == "sublayer":
            r0 = P.element_to_sublayer(r0)
        assert P.typing_of(r0) == a.typing, (P.typing_of(r0), a.typing)
        raw0 = jnp.asarray(r0)
    else:
        raw0 = P.init_raw(a.seed, a.typing)
    fcs = pickle.load(open(HERE / "cache" / "fc.pkl", "rb"))
    ftr = pack_fc({m: v for m, v in fcs.items() if v["split"] == "train"}, a.typing)
    fva = pack_fc({m: v for m, v in fcs.items() if v["split"] != "train"}, a.typing)
    assert ftr["n_mat"] == 33 and fva["n_mat"] == 9
    rtr = pack_rs({m: v for m, v in fcs.items() if v["split"] == "train"}, a.typing, a.normals)
    rva = pack_rs({m: v for m, v in fcs.items() if v["split"] != "train"}, a.typing, a.normals)
    fc_ok = a.normals == "z"  # analytic cross-block metric is pair-only

    arrays = {k: v for k, v in dtr.items() if isinstance(v, jax.Array)}
    static = {k: v for k, v in dtr.items() if not isinstance(v, jax.Array)}

    Emin = jax.ops.segment_min(dtr["E"], dtr["cfg_fam"], num_segments=dtr["n_fam"])
    dE = dtr["E"] - Emin[dtr["cfg_fam"]]
    wc = 1.0 / (1.0 + dE / a.e_scale) if a.e_scale > 0 else jnp.ones_like(dE)
    wc = wc / wc.mean()
    arrays["wc"] = wc
    arrays["fc"] = {k: v for k, v in ftr.items() if isinstance(v, jax.Array)}
    fstatic = {k: v for k, v in ftr.items() if not isinstance(v, jax.Array)}
    arrays["rs"] = {k: v for k, v in rtr.items() if isinstance(v, jax.Array)}
    rstatic = {k: v for k, v in rtr.items() if not isinstance(v, jax.Array)}

    def loss(raw, arr):
        rE, rN, rF = residuals(raw, {**arr, **static})
        w = arr["wc"]
        wa = w[arr["atom_cfg"]][:, None]
        lf = jnp.mean(fc_residual(raw, {**arr["fc"], **fstatic}) ** 2) if a.w_fc > 0 else 0.0
        lr = jnp.mean(rs_residual(raw, {**arr["rs"], **rstatic}) ** 2) if a.w_rs > 0 else 0.0
        return (a.w_energy * jnp.mean(w * rE**2) + a.w_net * jnp.mean(w[:, None] * rN**2)
                + a.w_atom * jnp.mean(wa * rF**2) + a.w_fc * lf + a.w_rs * lr + a.l2 * jnp.sum((raw - raw0) ** 2))

    sched = optax.cosine_decay_schedule(a.lr, a.steps, alpha=0.01)
    opt = optax.adam(sched)

    @jax.jit
    def step(raw, s, arr):  # data passed as arguments, not baked in as compile-time constants
        l, g = jax.value_and_grad(loss)(raw, arr)
        upd, s = opt.update(g, s, raw)
        return l, upd, s

    raw, state = raw0, opt.init(raw0)
    hist = []
    for k in range(a.steps + 1):
        l, upd, state = step(raw, state, arrays)
        raw = optax.apply_updates(raw, upd)
        if k % 500 == 0 or k == a.steps:
            mt, mv = metrics(raw, dtr), metrics(raw, dva)
            ft = fc_metrics(raw, ftr) if fc_ok else {"fc_rel_err_mean": float("nan")}
            fv = fc_metrics(raw, fva) if fc_ok else {"fc_rel_err_mean": float("nan")}
            mt["fc_rel_err_mean"], mv["fc_rel_err_mean"] = ft["fc_rel_err_mean"], fv["fc_rel_err_mean"]
            mt["rs_rel_err_mean"] = rs_metrics(raw, rtr)["rs_rel_err_mean"]
            mv["rs_rel_err_mean"] = rs_metrics(raw, rva)["rs_rel_err_mean"]
            hist.append({"step": k, "loss": float(l), "train": mt, "val": mv})
            print(f"{k:6d} loss {float(l):10.3f} | train E {mt['E_rmse_meV_cell']:.2f} meV Fnet "
                  f"{mt['Fnet_rmse_meV_A']:.2f} F {mt['F_rmse_meV_A']:.2f} | val E {mv['E_rmse_meV_cell']:.2f} "
                  f"Fnet {mv['Fnet_rmse_meV_A']:.2f} F {mv['F_rmse_meV_A']:.2f} (rel {mt['F_rel_err']:.2f}/{mv['F_rel_err']:.2f}) | FC rel err train {ft['fc_rel_err_mean']:.3f} "
                  f"val {fv['fc_rel_err_mean']:.3f} | RS rel err train {mt['rs_rel_err_mean']:.3f} val {mv['rs_rel_err_mean']:.3f}",
                  flush=True)
    np.save(a.out / "raw.npy", np.asarray(raw))
    params = {k: np.asarray(v).round(5).tolist() for k, v in P.constrain(raw).items()}
    # per-family val/train metrics
    per = {}
    for split, fams in (("train", tr), ("val", va)):
        for m, rows in fams.items():
            per[m] = {"split": rows[0]["split"], **metrics(raw, pack({m: rows}, a.typing, a.normals))}
    fc_final = {"train": fc_metrics(raw, ftr), "val": fc_metrics(raw, fva)} if fc_ok else {}
    fc_final["rowsum"] = {"train": rs_metrics(raw, rtr), "val": rs_metrics(raw, rva)}
    json.dump({"args": {k: str(v) for k, v in vars(a).items()}, "history": hist, "params": params, "fc": fc_final,
               "per_family": per, "pair_types_seen": sorted(seen)}, open(a.out / "fit.json", "w"), indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
