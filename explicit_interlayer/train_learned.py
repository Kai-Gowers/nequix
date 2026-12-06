"""Train the learned interlayer correction E_NN on top of a fixed pair fit (2026-12-03).

Targets are residuals after the pair term (computed once, float64): the network only learns what the pair form misses.
Fit set = the 33 v7-train bilayers (+ optionally the twisted MoS2 m1 cell, --twisted-train); the 9 val/held-out
bilayers are the validation set (untwisted only, so checkpoint selection never sees twisted data).

Loss terms (each divided by its pair-only value on the training set, so 1.0 = no improvement over the pair fit):
  E     scan energy residual, centred per bilayer                                   (meV/cell)
  Fnet  net force on the top layer (pure interlayer, not centred)                    (meV/Å)
  F     per-atom force residual, centred per (bilayer, atom)                         (meV/Å)
  FCr   cross-layer FC response to a RIGID shift of the other layer, per atom        (meV/Å²) <- the softening quantity
  FCn   cross-layer FC response to random displacements of the other layer           (meV/Å²) <- full cross blocks
FC terms use Hessian-vector products of E_NN (forward-over-reverse) against Φ_cross(DFT) - Φ_cross(pair).

Batches hold whole bilayers (exact centring) and are padded to fixed sizes (one compilation): padding atoms have no
edges, so they carry exactly zero energy (zero-preserving network); padding edges point far beyond the cutoff.

  uv run python explicit_interlayer/train_learned.py --pair explicit_interlayer/fits/v2_ew050 [--twisted-train MoS2_twist_m1_near0] \
      --out explicit_interlayer/learned_fits/l1
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import learned as Lm  # noqa: E402
import potential as P  # noqa: E402

FAR = np.array([1000.0, 0.0, 0.0])


# --------------------------------------------------------------------------------------------- data preparation
def pair_residual_scan(raw, rows):
    calc = P.InterlayerCalculator(raw)
    from ase import Atoms
    out = []
    for r in rows:
        a = Atoms(numbers=r["numbers"], positions=r["positions"], cell=r["cell"], pbc=(True, True, False))
        out.append((r["energy"] - calc.get_potential_energy(a), r["forces"] - calc.get_forces(a)))
    return out


def pair_cross(raw, v):
    from jax.experimental import enable_x64
    top = v["top"]
    rank = np.zeros(len(top), int)
    rank[~top] = np.arange((~top).sum())
    rank[top] = np.arange(top.sum())
    pairs = P.build_pairs(v["numbers"], v["positions"], v["cell"], top, typing=P.typing_of(raw))
    with enable_x64():
        return np.asarray(P.cross_blocks(jnp.asarray(raw, jnp.float64), jnp.asarray(v["positions"]), pairs,
                                         jnp.asarray(rank), jnp.asarray(rank), int((~top).sum()), int(top.sum())))


def make_probes(top, n_rand, rng):
    """Probe displacement fields (K, n, 3) living on ONE layer each, and that layer's flag (True = top)."""
    n = len(top)
    V, on_top = [], []
    for layer_top in (True, False):
        m = (top == layer_top)
        for c in range(3):
            v = np.zeros((n, 3))
            v[m, c] = 1.0  # rigid shift of that layer
            V.append(v)
            on_top.append(layer_top)
        for _ in range(n_rand):
            v = np.zeros((n, 3))
            v[m] = rng.standard_normal((m.sum(), 3)) / np.sqrt(m.sum())
            V.append(v)
            on_top.append(layer_top)
    return np.array(V), np.array(on_top)


def fc_targets(cross_res, top, V, on_top):
    """Response rows on the OTHER layer: (K, n, 3) with zeros on the probed layer, and its row mask."""
    nb_idx, nt_idx = np.where(~top)[0], np.where(top)[0]
    T = np.zeros_like(V)
    M = np.zeros(V.shape[:2], bool)
    for k in range(len(V)):
        if on_top[k]:  # probe on top -> rows of bottom: Σ_t Φ[b,t] v_t
            T[k, nb_idx] = np.einsum("btij,tj->bi", cross_res, V[k, nt_idx])
            M[k, nb_idx] = True
        else:          # probe on bottom -> rows of top: Σ_b Φ[b,t]^T v_b
            T[k, nt_idx] = np.einsum("btji,bj->ti", cross_res, V[k, nb_idx])
            M[k, nt_idx] = True
    return T, M


def pad_batch(items, n_atoms, n_x, n_i):
    """items: list of dicts with numpy fields (graph + per-atom arrays). Returns padded dict."""
    gs = [it["graph"] for it in items]
    nat = [len(g.species) for g in gs]
    G = Lm.concat_graphs(gs, nat)
    na = sum(nat)
    assert na <= n_atoms and len(G.xs) <= n_x and len(G.is_) <= n_i, (na, len(G.xs), len(G.is_), n_atoms, n_x, n_i)
    pa, px, pi = n_atoms - na, n_x - len(G.xs), n_i - len(G.is_)
    dummy = n_atoms - 1 if pa > 0 else 0
    if pa == 0 and (px or pi):
        raise ValueError("need >= 1 padding atom to host padding edges")
    out = {
        "species": np.concatenate([G.species, np.zeros(pa, int)]),
        "top": np.concatenate([G.top, np.zeros(pa, bool)]),
        "xs": np.concatenate([G.xs, np.full(px, dummy)]), "xr": np.concatenate([G.xr, np.full(px, dummy)]),
        "xsh": np.concatenate([G.xsh, np.tile(FAR, (px, 1))]),
        "is_": np.concatenate([G.is_, np.full(pi, dummy)]), "ir": np.concatenate([G.ir, np.full(pi, dummy)]),
        "ish": np.concatenate([G.ish, np.tile(FAR, (pi, 1))]),
        "x": np.concatenate([np.concatenate([it["x"] for it in items]), np.zeros((pa, 3))]),
        "real": np.concatenate([np.ones(na, bool), np.zeros(pa, bool)]),
    }
    return out


def scan_batches(fam_rows, raw, fams_per_batch, seed):
    """Whole bilayer families per batch. Per atom: config id, family id, group id (family, atom index)."""
    names = sorted(fam_rows)
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(names)) if seed is not None else names
    groups = [order[i:i + fams_per_batch] for i in range(0, len(order), fams_per_batch)]
    raw_items = []
    for grp in groups:
        items, E, Fnet, F, acfg, cfam, agrp = [], [], [], [], [], [], []
        c = goff = 0
        for f, name in enumerate(grp):
            rows = fam_rows[name]
            res = pair_residual_scan(raw, rows)
            n = len(rows[0]["numbers"])
            for r, (e, fr) in zip(rows, res):
                g = Lm.build_graph(r["numbers"], r["positions"], r["cell"], r["top"])
                items.append({"graph": g, "x": r["positions"]})
                E.append(e)
                Fnet.append(fr[r["top"]].sum(0))
                F.append(fr)
                acfg.append(np.full(n, c))
                agrp.append(goff + np.arange(n))
                cfam.append(f)
                c += 1
            goff += n
        raw_items.append(dict(items=items, E=np.array(E), Fnet=np.array(Fnet), F=np.concatenate(F),
                              acfg=np.concatenate(acfg), agrp=np.concatenate(agrp), cfam=np.array(cfam),
                              n_cfg=c, n_fam=len(grp), n_grp=goff, names=grp))
    return raw_items


def fc_batches(fcs, raw, per_batch, n_rand, seed):
    names = sorted(fcs)
    rng = np.random.default_rng(0 if seed is None else seed)
    order = list(rng.permutation(names)) if seed is not None else names
    groups = [order[i:i + per_batch] for i in range(0, len(order), per_batch)]
    out = []
    for grp in groups:
        items, Ts, Ms, Vs = [], [], [], []
        for name in grp:
            v = fcs[name]
            res = v["cross"] - pair_cross(raw, v)
            V, on_top = make_probes(v["top"], n_rand, rng)
            T, M = fc_targets(res, v["top"], V, on_top)
            items.append({"graph": Lm.build_graph(v["numbers"], v["positions"], v["cell"], v["top"]),
                          "x": v["positions"]})
            Vs.append(V)
            Ts.append(T)
            Ms.append(M)
        out.append(dict(items=items, V=Vs, T=Ts, M=Ms, n_rigid=6, names=grp))
    return out


def finalize(scan_raw, fc_raw):
    """Pad every batch of a kind to common sizes and convert to jnp."""
    def sizes(batches):
        na = max(sum(len(it["graph"].species) for it in b["items"]) for b in batches) + 1
        nx = max(sum(len(it["graph"].xs) for it in b["items"]) for b in batches)
        ni = max(sum(len(it["graph"].is_) for it in b["items"]) for b in batches)
        return na, nx, ni
    S = []
    na, nx, ni = sizes(scan_raw)
    ncfg = max(b["n_cfg"] for b in scan_raw)
    nfam = max(b["n_fam"] for b in scan_raw)
    ngrp = max(b.get("n_grp", 6 * b["n_fam"]) for b in scan_raw)
    for b in scan_raw:
        d = pad_batch(b["items"], na, nx, ni)
        real_n = int(d["real"].sum())
        pad = na - real_n
        d.update(E=np.concatenate([b["E"], np.zeros(ncfg - b["n_cfg"])]),
                 Fnet=np.concatenate([b["Fnet"], np.zeros((ncfg - b["n_cfg"], 3))]),
                 F=np.concatenate([b["F"], np.zeros((pad, 3))]),
                 acfg=np.concatenate([b["acfg"], np.full(pad, ncfg - 1 if ncfg > b["n_cfg"] else 0)]),
                 agrp=np.concatenate([b["agrp"], np.full(pad, ngrp)]),
                 cfam=np.concatenate([b["cfam"], np.full(ncfg - b["n_cfg"], nfam)]),
                 creal=np.concatenate([np.ones(b["n_cfg"], bool), np.zeros(ncfg - b["n_cfg"], bool)]))
        S.append({k: jnp.asarray(v) for k, v in d.items()})
    F_ = []
    na, nx, ni = sizes(fc_raw)
    K = len(fc_raw[0]["V"][0])
    for b in fc_raw:
        d = pad_batch(b["items"], na, nx, ni)
        pad = na - int(d["real"].sum())
        V = np.concatenate([np.concatenate(b["V"], axis=1), np.zeros((K, pad, 3))], axis=1)
        T = np.concatenate([np.concatenate(b["T"], axis=1), np.zeros((K, pad, 3))], axis=1)
        M = np.concatenate([np.concatenate(b["M"], axis=1), np.zeros((K, pad), bool)], axis=1)
        d.update(V=V, T=T, M=M)
        F_.append({k: jnp.asarray(v) for k, v in d.items()})
    return S, F_, dict(ncfg=ncfg, nfam=nfam, ngrp=ngrp, K=K)


# ------------------------------------------------------------------------------------------------- loss pieces
def graph_of(d):
    return {k: d[k] for k in ("species", "top", "xs", "xr", "xsh", "is_", "ir", "ish")}


def scan_residuals(nn, d, ncfg, nfam, ngrp):
    g = graph_of(d)
    x = d["x"].astype(nn.embed.dtype)
    e_at, vjp = jax.vjp(lambda y: nn.atom_energies(y, g), x)
    F = -vjp(jnp.ones_like(e_at))[0]
    E = jax.ops.segment_sum(e_at * d["real"], d["acfg"], num_segments=ncfg)
    Fnet = jax.ops.segment_sum(F * (d["top"] & d["real"])[:, None], d["acfg"], num_segments=ncfg)

    def centred(r, seg, n, w):
        cnt = jax.ops.segment_sum(w, seg, num_segments=n)
        mean = jax.ops.segment_sum(r * w.reshape(-1, *([1] * (r.ndim - 1))), seg, num_segments=n) / jnp.maximum(
            cnt, 1).reshape(-1, *([1] * (r.ndim - 1)))
        return (r - mean[seg]) * w.reshape(-1, *([1] * (r.ndim - 1)))

    cw = d["creal"].astype(x.dtype)
    rE = 1e3 * centred(E - d["E"], d["cfam"], nfam + 1, cw)
    rN = 1e3 * (Fnet - d["Fnet"]) * cw[:, None]
    aw = d["real"].astype(x.dtype)
    rF = 1e3 * centred(F - d["F"], d["agrp"], ngrp + 1, aw)
    return rE, rN, rF, cw.sum(), aw.sum()


def fc_residuals(nn, d):
    g = graph_of(d)
    x = d["x"].astype(nn.embed.dtype)
    grad = jax.grad(lambda y: nn.energy(y, g))
    hvp = jax.vmap(lambda v: jax.jvp(grad, (x,), (v.astype(x.dtype),))[1])(d["V"])  # (K, n, 3)
    r = 1e3 * (hvp - d["T"]) * d["M"][..., None]
    return r  # (K, n, 3); rows [0:3] and [K/2:K/2+3] are rigid probes


def term_mse(nn, sb, fb, meta, nr):
    rE, rN, rF, nc, na = scan_residuals(nn, sb, meta["ncfg"], meta["nfam"], meta["ngrp"])
    r = fc_residuals(nn, fb)
    K = r.shape[0]
    half = K // 2
    rigid = jnp.zeros(K, bool).at[jnp.array([0, 1, 2, half, half + 1, half + 2])].set(True)
    cnt = fb["M"].sum(axis=1) * 3  # per probe
    se = jnp.sum(r**2, axis=(1, 2))
    return {"E": jnp.sum(rE**2) / nc, "Fnet": jnp.sum(rN**2) / (3 * nc), "F": jnp.sum(rF**2) / (3 * na),
            "FCr": jnp.sum(jnp.where(rigid, se, 0)) / jnp.sum(jnp.where(rigid, cnt, 0)),
            "FCn": jnp.sum(jnp.where(rigid, 0, se)) / jnp.sum(jnp.where(rigid, 0, cnt))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--fams-per-batch", type=int, default=3)
    ap.add_argument("--fc-per-batch", type=int, default=3)
    ap.add_argument("--n-rand", type=int, default=4, help="random probes per layer per bilayer (plus 3 rigid)")
    ap.add_argument("--w", type=float, nargs=5, default=[1, 1, 1, 1, 1], metavar=("E", "Fnet", "F", "FCr", "FCn"))
    ap.add_argument("--hidden", default="16x0e+8x1o+8x1e+4x2e+4x2o")
    ap.add_argument("--seq", default="XIXI")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--twisted-train", nargs="*", default=[], choices=["MoS2_twist_m1_near0"],
                    help="add this twisted cell's rigid slide (cache/slide.pkl, minus the whole-bilayer control) and its "
                         "bare cross FCs (cache/fc_twisted.pkl) to the TRAINING set")
    ap.add_argument("--twisted-repeat", type=int, default=4,
                    help="each twisted batch appears this many times per pass (one cell vs 33 untwisted bilayers)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    raw = np.load(a.pair / "raw.npy")
    t0 = time.time()
    scan = pickle.load(open(HERE / "cache" / "scan.pkl", "rb"))
    fcs = pickle.load(open(HERE / "cache" / "fc.pkl", "rb"))
    trS = {m: v for m, v in scan.items() if v[0]["split"] == "train"}
    vaS = {m: v for m, v in scan.items() if v[0]["split"] != "train"}
    trF = {m: v for m, v in fcs.items() if v["split"] == "train"}
    vaF = {m: v for m, v in fcs.items() if v["split"] != "train"}
    assert len(trS) == len(trF) == 33 and len(vaS) == len(vaF) == 9
    # prepared (numpy) batches are cached per pair fit / batching settings: the pair residuals take ~15 min
    key = f"{a.pair.name}_f{a.fams_per_batch}_c{a.fc_per_batch}_r{a.n_rand}_s{a.seed}"
    cpath = HERE / "cache" / f"learned_prep_{key}.pkl"
    if cpath.exists():
        prep = pickle.load(open(cpath, "rb"))
        assert prep["pair_raw"].tobytes() == raw.tobytes(), "cached prep was built with a different pair fit"
    else:
        # validation probes fixed (seed None -> deterministic order, rng seeded 0)
        prep = {"pair_raw": raw,
                "tr": (scan_batches(trS, raw, a.fams_per_batch, a.seed),
                       fc_batches(trF, raw, a.fc_per_batch, a.n_rand, a.seed)),
                "va": (scan_batches(vaS, raw, a.fams_per_batch, None),
                       fc_batches(vaF, raw, a.fc_per_batch, a.n_rand, None))}
        tmp = cpath.with_suffix(f".tmp{np.random.randint(1 << 30)}")
        pickle.dump(prep, open(tmp, "wb"))
        tmp.replace(cpath)  # atomic: concurrent jobs never read a half-written cache
    tr_scan, tr_fc = list(prep["tr"][0]), list(prep["tr"][1])
    if a.twisted_train:
        slide = [r for r in pickle.load(open(HERE / "cache" / "slide.pkl", "rb")) if not r["config"].startswith("ctrl")]
        ftw = pickle.load(open(HERE / "cache" / "fc_twisted.pkl", "rb"))
        for m in a.twisted_train:
            assert all(r["material"] == m for r in slide)
            sbt = scan_batches({m: slide}, raw, 1, None)
            fbt = fc_batches({m: ftw[m]}, raw, 1, a.n_rand, a.seed + 1)
            print(f"twisted train {m}: {len(slide)} slide configs, cross FC {ftw[m]['cross'].shape} x{a.twisted_repeat}",
                  flush=True)
            for k in range(a.twisted_repeat):  # spread the copies evenly through the cycle
                tr_scan.insert((k * len(tr_scan)) // a.twisted_repeat + k, sbt[0])
                tr_fc.insert((k * len(tr_fc)) // a.twisted_repeat + k, fbt[0])
    sb_tr, fb_tr, meta = finalize(tr_scan, tr_fc)
    sb_va, fb_va, meta_va = finalize(*prep["va"])
    print(f"data: {len(sb_tr)}+{len(sb_va)} scan batches, {len(fb_tr)}+{len(fb_va)} FC batches, "
          f"{meta['K']} probes/bilayer ({time.time() - t0:.0f}s)", flush=True)

    hyper = {"seq": a.seq, "hidden": a.hidden}
    nn = Lm.InterlayerNN(jax.random.PRNGKey(a.seed), **hyper)
    names = ("E", "Fnet", "F", "FCr", "FCn")
    zero = eqx.tree_at(lambda m: m.readout.layers[-1].weights, nn, jnp.zeros_like(nn.readout.layers[-1].weights))

    jterm = eqx.filter_jit(term_mse)  # one wrapper -> compiled once per batch shape

    def mean_terms(model, S, Fb, mt):
        tot = {k: 0.0 for k in names}
        n = max(len(S), len(Fb))
        for k in range(n):
            t = jterm(model, S[k % len(S)], Fb[k % len(Fb)], mt, a.n_rand)
            for key in names:
                tot[key] += float(t[key]) / n
        return tot

    base_tr = mean_terms(zero, sb_tr, fb_tr, meta)      # pair-only (NN output exactly 0)
    base_va = mean_terms(zero, sb_va, fb_va, meta_va)
    print("pair-only RMS  train " + "  ".join(f"{k} {np.sqrt(base_tr[k]):.2f}" for k in names), flush=True)
    print("pair-only RMS  val   " + "  ".join(f"{k} {np.sqrt(base_va[k]):.2f}" for k in names), flush=True)
    norm = jnp.asarray([base_tr[k] for k in names])
    w = jnp.asarray(a.w)

    def loss(model, sb, fb):
        t = term_mse(model, sb, fb, meta, a.n_rand)
        v = jnp.stack([t[k] for k in names])
        return jnp.sum(w * v / norm) / jnp.sum(w), v

    sched = optax.cosine_decay_schedule(a.lr, a.steps, alpha=0.01)
    opt = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(sched))
    state = opt.init(eqx.filter(nn, eqx.is_array))

    @eqx.filter_jit
    def step(model, state, sb, fb):
        (l, v), g = eqx.filter_value_and_grad(loss, has_aux=True)(model, sb, fb)
        upd, state = opt.update(g, state, eqx.filter(model, eqx.is_array))
        return eqx.apply_updates(model, upd), state, l, v

    hist, best = [], (np.inf, None)
    rel = lambda t, b: {k: float(np.sqrt(t[k] / b[k])) for k in names}  # RMS relative to pair-only
    for it in range(a.steps + 1):
        nn, state, l, v = step(nn, state, sb_tr[it % len(sb_tr)], fb_tr[it % len(fb_tr)])
        if it % a.val_every == 0 or it == a.steps:
            tv = mean_terms(nn, sb_va, fb_va, meta_va)
            rv = rel(tv, base_va)
            score = float(np.mean([rv[k] for k in names]))
            hist.append({"step": it, "loss": float(l), "val_rel": rv, "score": score})
            print(f"{it:5d} loss {float(l):.3f} | val RMS rel. to pair-only: " +
                  "  ".join(f"{k} {rv[k]:.3f}" for k in names) + f" | score {score:.3f} ({time.time() - t0:.0f}s)",
                  flush=True)
            if score < best[0]:
                best = (score, it)
                Lm.save(a.out / "best.eqx", nn, hyper)
    Lm.save(a.out / "final.eqx", nn, hyper)
    tr = rel(mean_terms(nn, sb_tr, fb_tr, meta), base_tr)
    json.dump({"args": {k: str(v) for k, v in vars(a).items()}, "pair": str(a.pair), "hyper": hyper,
               "baseline_rms_train": {k: float(np.sqrt(base_tr[k])) for k in names},
               "baseline_rms_val": {k: float(np.sqrt(base_va[k])) for k in names},
               "final_train_rel": tr, "history": hist, "best_step": best[1], "best_score": best[0]},
              open(a.out / "train.json", "w"), indent=1)
    print(f"best val score {best[0]:.3f} at step {best[1]}; final train rel " +
          "  ".join(f"{k} {tr[k]:.3f}" for k in names))


if __name__ == "__main__":
    main()
