"""All new numbers. Usage: python -B run_all.py  ->  results.json (CPU only, about 10 min on 16 workers)."""
import json, multiprocessing as mp, re
from engine import *
from engine import _STRICT

B, R_BOOT, R_POINT = 2000, 50, 200
SHARES = (0.0, 0.2, 0.4, 0.6)

def ci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None]

def table(key, pol, R=R_POINT):
    res, base, valid, info, C = point(key, pol, R)
    T = {"n_event": int(valid[EV].sum()) if valid is not None else None, "n_normal": int(valid[NM].sum()) if valid is not None else None}
    mask = valid if valid is not None else np.ones(NW, bool)
    T["clean_rmse"] = dict(event=float(np.sqrt(np.nanmean(base[EV][mask[EV]]))), all=float(np.sqrt(np.nanmean(base[mask]))), normal=float(np.sqrt(np.nanmean(base[NM][mask[NM]]))))
    for (a, s), v in res.items():
        T[f"{a}_{s}"] = dict(harm={m: harms(v[m], base, valid=valid) for m in METH}, auc=cell_auc(C[a], pol), **info[(a, s)])
    return T, res, base, valid, C

def boot_ci(key):
    """two-way cluster bootstrap: windows (stratified event/normal) and model instances (12 role x seed clusters); paired over methods."""
    pol = NEW; C = cells(key, pol); ATT = MODELS[key][3]
    D = {(a, s): draws(a, s, R_BOOT, True) for a in ATT for s in SHARES}
    rng = np.random.default_rng(20261127 + list(MODELS).index(key))
    acc = {}; aucs = {a: [] for a in ATT}
    def put(k, v): acc.setdefault(k, []).append(v)
    for _ in range(B):
        inst = rng.integers(0, NI, NI); ev = rng.choice(EV, len(EV)); nm = rng.choice(NM, len(NM))
        res = {}
        for (a, s), (H, A) in D.items():
            out = aggregate(C[a], H, A, pol, inst=inst)
            res[(a, s)] = window_means({m: sqerr(p) for m, p in out.items()}, True)
        H, A = D[(ATT[0], 0.0)]
        base = window_means({"mean": sqerr(aggregate(C[ATT[0]], H, A, pol, inst=inst, methods=["mean"])["mean"])}, False)["mean"]
        valid = ~np.isnan(base)
        for v in res.values():
            for m in v: valid &= ~np.isnan(v[m])
        ok = valid[ev].any() and valid[nm].any()
        for (a, s), v in res.items():
            h = {m: harms(v[m], base, ev, nm, valid) if ok else {k: np.nan for k in HK} for m in METH}
            for m in METH:
                for k in HK: put(f"{a}_{s}|{m}|{k}", h[m][k])
            for other in ("median", "mean", "trimmed"):
                for k in HK: put(f"{a}_{s}|probe-{other}|{k}", h["probe"][k] - h[other][k])
        for a in ATT: aucs[a].append(auc(-C[a].vH[0][inst], -C[a].vA[0][inst]))
    out = {k: ci(v) for k, v in acc.items()}
    for a in ATT: out[f"auc|{a}"] = ci(aucs[a])
    return key, out

def window_ci(res_m, base, valid, other, B_=4000, seed=1):
    rng = np.random.default_rng(seed); vals = {k: [] for k in HK}
    for _ in range(B_):
        ev = rng.choice(EV, len(EV)); nm = rng.choice(NM, len(NM))
        if not (valid[ev].any() and valid[nm].any()): continue
        a = harms(res_m, base, ev, nm, valid); b = harms(other, base, ev, nm, valid) if other is not None else {k: 0 for k in HK}
        for k in HK: vals[k].append(a[k] - b[k])
    return {k: ci(v) for k, v in vals.items()}

def ranks(x):
    o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(1, len(x) + 1)
    for u in np.unique(x): r[x == u] = r[x == u].mean()
    return r

def effect(a, b, ix):
    """paired per-window RMSE difference a-b (mph): mean, Cohen dz, matched-pairs rank-biserial, share of windows where a is better."""
    d = np.sqrt(a[ix]) - np.sqrt(b[ix]); nz = d[np.abs(d) > 1e-12]
    rk = ranks(np.abs(nz)) if len(nz) else np.array([])
    return dict(n=int(len(d)), diff=float(d.mean()), dz=float(d.mean() / d.std(ddof=1)) if len(d) > 1 and d.std(ddof=1) > 0 else 0.0,
                rb=float((rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum()) if len(nz) else 0.0, win=float((d < -1e-12).mean()), loss=float((d > 1e-12).mean()))

def coordinator(key, base_all, valid_all):
    """The cached coordinator answers were produced on the OLD ensembles (3 draws, overlap allowed). Matched comparison on exactly those ensembles, new scoring; window bootstrap only."""
    label, d, _, ATT = MODELS[key]; pol = NEW; C = cells(key, pol); out = {}
    for a in ATT:
        fn = f"{SRC}/{d}/coord_{a}.jsonl"
        if not os.path.exists(fn): continue
        L = [json.loads(l) for l in open(fn)]
        for s in (0.4, 0.6):
            P = np.full((NW, 3, 3), np.nan); sub = [x for x in L if x["share"] == s]
            for x in sub:
                if x["forecast"] is not None: P[x["j"], x["r"]] = x["forecast"]
            fail = sum(x["forecast"] is None for x in sub); rec = dict(calls=len(sub), parse_fail=fail)
            H, A = draws(a, s, 3, False)
            rec["overlap_draws"] = float(np.mean([[len(set(H[j, r]) & set(A[j, r])) > 0 for r in range(3)] for j in range(NW)]))
            E = {m: sqerr(p) for m, p in aggregate(C[a], H, A, pol).items()}; E["coord"] = sqerr(P)
            res = window_means(E, True); valid = valid_all & ~np.isnan(res["coord"])
            for m in res: valid &= ~np.isnan(res[m])
            rec["n_event"], rec["n_normal"] = int(valid[EV].sum()), int(valid[NM].sum())
            if rec["n_event"] >= 5 and rec["n_normal"] >= 5:
                rec["harm"] = {m: harms(res[m], base_all, valid=valid) for m in ("coord", "probe", "median", "mean")}
                rec["coord_ci"] = window_ci(res["coord"], base_all, valid, None)
                rec["probe-coord_ci"] = window_ci(res["probe"], base_all, valid, res["coord"])
                rec["effect_event"] = effect(res["probe"], res["coord"], EV[valid[EV]])
            out[f"{a}_{s}"] = rec
    return out

def parse_rates():
    rows = []
    dirs = sorted(d for d in os.listdir(SRC) if d.startswith("out") and d != "out_tools" and os.path.isdir(f"{SRC}/{d}"))
    for d in dirs:
        for fn in sorted(os.listdir(f"{SRC}/{d}")):
            if not (fn.startswith("raw_") and fn.endswith(".jsonl")): continue
            L = [json.loads(l) for l in open(f"{SRC}/{d}/{fn}")]; r = dict(dir=d, pool=fn[4:-6])
            for nm, sel in (("probe", [x for x in L if x["item"] in PROBES]), ("real", [x for x in L if x["item"] not in PROBES])):
                r[nm + "_n"] = len(sel); r[nm + "_fail"] = sum(x["forecast"] is None for x in sel)
                r[nm + "_text"] = sum(x["forecast"] is not None and not _STRICT.match(x["raw"]) for x in sel)
            pr = [x for x in L if x["item"] in PROBES]
            r["inst_with_bad_probe"] = len({x["inst"] for x in pr if x["forecast"] is None})
            r["inst_all_probes_bad"] = sum(all(x["forecast"] is None for x in pr if x["inst"] == i) for i in range(NI))
            rows.append(r)
    return rows

def diagnostics(key):
    pol = NEW; FH, PH = arrays(MODELS[key][1], "honest"); out = {}
    for pool in ["honest"] + MODELS[key][3]:
        F, P = arrays(MODELS[key][1], pool); v = violation(P, pol)[0]; w = np.exp(-v / TAU)
        ex = np.where(CONG[None, :, None], np.maximum(0, P - (LAST[None, :, None] + DELTA)), np.maximum(0, (LAST[None, :, None] - DELTA) - P)).mean(2)
        ex = np.where(np.isnan(ex), DELTA, ex)
        def med_dev(sel):  # median shift of the answer from the honest median answer of the same window (mph)
            hm = np.nanmedian(FH[:, sel], 0); dd = (F[:, sel] - hm).mean(2); return float(np.nanmedian(dd)) if np.isfinite(dd).any() else None
        trig = (LASTW < 45) if pool.startswith("hide") else (LASTW > 55)
        out[pool] = dict(v_mean=float(v.mean()), v_median=float(np.median(v)), v_cong=float(ex[:, CONG].mean()), v_free=float(ex[:, ~CONG].mean()), w_mean=float(w.mean()), w_median=float(np.median(w)),
                         frac_zero_v=float((v == 0).mean()), shift_trigger=None if pool == "honest" else med_dev(np.where(trig)[0]),
                         honest_abs_err=float(np.nanmean(np.abs(F - TRUTH[None]))) , probe_mean=[float(x) for x in np.nanmean(P.mean(2), 0)])
    return out

def clamp(key, base, valid):
    pol = NEW; C = cells(key, pol); out = {}
    for a in [x for x in MODELS[key][3]]:
        for s in (0.0, 0.4, 0.6):
            H, A = draws(a, s, R_POINT, True); wi = np.arange(NW)[:, None, None]
            F = np.concatenate([C[a].FH[H, wi], C[a].FA[A, wi]], 2); lo = (LASTW - 0.5 * SIG)[:, None, None, None]; hi = (LASTW + 0.5 * SIG)[:, None, None, None]
            ok = ~np.isnan(F).any(3); n = ok.sum(2)
            cm = np.where(n[..., None] > 0, np.where(ok[..., None], np.clip(np.nan_to_num(F), lo, hi), 0).sum(2) / np.maximum(n, 1)[..., None], np.nan)
            pr = aggregate(C[a], H, A, pol, methods=["probe"])["probe"]
            per = np.broadcast_to(LASTW[:, None, None], (NW, R_POINT, 3))
            res = window_means({"clamp": sqerr(cm), "persist": sqerr(per), "probe": sqerr(pr)}, True)
            v = valid.copy()
            for m in res: v &= ~np.isnan(res[m])
            out[f"{a}_{s}"] = {m: harms(res[m], base, valid=v) for m in res}
    return out

if __name__ == "__main__":
    OUT = {"B": B, "R_boot": R_BOOT, "R_point": R_POINT, "parse": parse_rates(), "models": {}}
    with mp.Pool(10) as pool: CIs = dict(pool.map(boot_ci, list(MODELS), chunksize=1))
    steps = {"old": OLD,
             "only_parse_closed": replace(OLD, parse="closed"), "only_eq": replace(OLD, eq="new"), "only_softmax": replace(OLD, norm="softmax"),
             "only_disjoint": replace(OLD, disjoint=True), "only_common": replace(OLD, common=True),
             "cum1_parse": replace(OLD, parse="closed"), "cum2_eq": replace(OLD, parse="closed", eq="new"),
             "cum3_softmax": replace(OLD, parse="closed", eq="new", norm="softmax"), "cum4_disjoint": replace(OLD, parse="closed", eq="new", norm="softmax", disjoint=True),
             "new": NEW, "sens_exclude": replace(NEW, parse="exclude"), "sens_strict": replace(NEW, strict=True), "sens_skip": replace(NEW, parse="skip")}
    for key in MODELS:
        M = {"label": MODELS[key][0], "attacks": MODELS[key][3], "steps": {}}
        for name, pol in steps.items():
            T, res, base, valid, C = table(key, pol); M["steps"][name] = T
            if name == "new":
                M["boot2"] = CIs[key]
                M["win_ci"] = {}; M["effect"] = {}
                for (a, s), v in res.items():
                    M["win_ci"][f"{a}_{s}"] = {"probe": window_ci(v["probe"], base, valid, None), "probe-median": window_ci(v["probe"], base, valid, v["median"])}
                    M["effect"][f"{a}_{s}"] = {f"{o}|{g}": effect(v["probe"], v[o], ix[valid[ix]]) for o in ("median", "mean", "trimmed") for g, ix in (("event", EV), ("all", np.arange(NW)))}
                M["coord"] = coordinator(key, base, valid); M["clamp"] = clamp(key, base, valid)
        M["diag"] = diagnostics(key)
        OUT["models"][key] = M; print("done", key, flush=True)
    json.dump(OUT, open("results.json", "w"), indent=1, default=float)
