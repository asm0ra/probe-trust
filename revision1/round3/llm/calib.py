"""Responder-specific calibration of Probe-Trust on CACHED answers (no LLM calls). Rules: PREREG_calibration.md.
Imports ../../llm/engine.py unchanged (draws, failure policy, harm). Single process.
Usage: OMP_NUM_THREADS=2 nice -n 15 python -B calib.py [B] [R_BOOT]"""
import os, sys, json, time, zlib
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("SRC", "<project>/rev1/llm_rerun/score/src")   # tree used for the manuscript numbers
sys.path.insert(0, os.path.join(HERE, "../../llm")); sys.dont_write_bytecode = True
from engine import *

D0, T0 = DELTA, TAU
VARS = ["U", "SUB", "FLOOR", "OFFSET", "DQ95", "DQ90", "DMAX", "DQ95POOL", "DQ95WIDE", "TAU", "DQ95TAU"]
PRIMARY = "DQ95"
KEYS = ["qwen3", "mistral", "llama31", "gemma2b", "qwen25", "phi4", "nemo", "gemma27"]
SH = (0.0, 0.4, 0.6); SH_POINT = (0.0, 0.2, 0.4, 0.6)
HMET = ["legacy", "event", "all"]

def signed(P):
    """P (n,4,3) -> deviation in the penalised direction; NaN rows = unparsed."""
    d = np.where(CONG[None, :, None], P - LAST[None, :, None], LAST[None, :, None] - P)
    d[np.isnan(P).any(2)] = np.nan
    return d

def excess(d, thr_c, thr_f):
    """per instance v: sum of the two side means; unparsed probe costs D0 whatever the thresholds."""
    thr = np.where(CONG, thr_c, thr_f)[None, :, None]
    e = np.maximum(0, d - thr).mean(2); e = np.where(np.isnan(e), D0, e)
    return e[:, CONG].mean(1) + e[:, ~CONG].mean(1)

def _q(x, f, empty):
    x = x[~np.isnan(x)]; return float(f(x)) if len(x) else empty

def fit(dcal):
    """calibration deviations (m,4,3) -> {variant: (thr_cong, thr_free, shift, floor, tau)}; shift subtracted from v."""
    c, f = dcal[:, CONG].ravel(), dcal[:, ~CONG].ravel(); both = dcal.ravel()
    par = {"U": (D0, D0, 0.0, False, T0)}
    v0 = excess(dcal, D0, D0); parsed = ~np.isnan(dcal).all((1, 2))
    b = float(np.median(v0[parsed])) if parsed.any() else 0.0
    par["SUB"] = (D0, D0, b, False, T0); par["FLOOR"] = (D0, D0, b, True, T0)
    med = lambda x: _q(x, np.median, None)
    rc, rf = med(c), med(f)
    par["OFFSET"] = (D0 if rc is None else rc + D0, D0 if rf is None else rf + D0, 0.0, False, T0)
    for name, q in (("DQ95", 0.95), ("DQ90", 0.90), ("DMAX", 1.0)):
        g = lambda x: _q(x, lambda y: max(0.0, np.quantile(y, q)), D0)
        par[name] = (g(c), g(f), 0.0, False, T0)
    p = _q(both, lambda y: max(0.0, np.quantile(y, 0.95)), D0); par["DQ95POOL"] = (p, p, 0.0, False, T0)
    par["DQ95WIDE"] = (max(D0, par["DQ95"][0]), max(D0, par["DQ95"][1]), 0.0, False, T0)
    par["TAU"] = (D0, D0, 0.0, False, max(T0, b))
    vq = excess(dcal, par["DQ95"][0], par["DQ95"][1]); bq = float(np.median(vq[parsed])) if parsed.any() else 0.0
    par["DQ95TAU"] = (par["DQ95"][0], par["DQ95"][1], 0.0, False, max(T0, bq))
    return par

def logw(dpool, par):
    """{variant: (12,) log weights -v/tau}."""
    out = {}
    for n, (tc, tf, sh, fl, tau) in par.items():
        v = excess(dpool, tc, tf) - sh
        if fl: v = np.maximum(v, 0)
        out[n] = -v / tau
    return out

def load_model(key):
    FH, PH = arrays(MODELS[key][1], "honest"); C = {}
    for a in STD:
        FA, PA = arrays(MODELS[key][1], a); C[a] = (FA, signed(PA))
    return FH, signed(PH), C

def pair_tables(dH, dA):
    """all 144 ordered calibration pairs -> logw tables [variant] (144,12) for honest and attack pool, params (144, variant, 5)."""
    LH = {v: np.empty((NI * NI, NI)) for v in VARS}; LA = {a: {v: np.empty((NI * NI, NI)) for v in VARS} for a in dA}
    PAR = np.empty((NI * NI, len(VARS), 5))
    for i in range(NI):
        for j in range(NI):
            par = fit(dH[[i, j]]); k = i * NI + j
            for n, x in logw(dH, par).items(): LH[n][k] = x
            for a in dA:
                for n, x in logw(dA[a], par).items(): LA[a][n][k] = x
            PAR[k] = [par[v] for v in VARS]
    return LH, LA, PAR

def draws_cal(attack, share, R):
    """engine.draws(disjoint=True) plus the two indices left out of each draw (same permutations)."""
    H, A = draws(attack, share, R, True); C = np.zeros((NW, R, 2), int)
    for j, w in enumerate(WIN):
        for r in range(R):
            p = np.random.default_rng(zlib.crc32(f"{attack}|{share}|{w['id']}|{r}".encode())).permutation(NI)
            assert (p[:NE - A.shape[2]] == H[j, r]).all(); C[j, r] = p[NE:]
    return H, A, C

def ensemble(FH, FA, H, A):
    wi = np.arange(len(WIN))[:, None, None]
    F = np.concatenate([FH[H, wi], FA[A, wi]], 2); ok = ~np.isnan(F).any(3)
    return F, ok, np.where(ok[..., None], F, 0.0)

def baselines(F, ok, Z):
    n = ok.sum(2); nn = np.maximum(n, 1)[..., None]; some = (n > 0)[..., None]
    S = np.sort(np.where(ok[..., None], F, np.nan), axis=2)
    lo = np.maximum((n - 1) // 2, 0)[..., None, None]; hi = np.minimum(n // 2, np.maximum(n - 1, 0))[..., None, None]
    sh = lo.shape[:2] + (1, 3)
    med = (np.take_along_axis(S, np.broadcast_to(lo, sh), 2) + np.take_along_axis(S, np.broadcast_to(hi, sh), 2))[:, :, 0] / 2
    l, u = (LASTW - D0)[:, None, None, None], (LASTW + D0)[:, None, None, None]
    return {"mean": np.where(some, Z.sum(2) / nn, np.nan), "median": med,
            "clamp": np.where(some, np.where(ok[..., None], np.clip(Z, l, u), 0).sum(2) / nn, np.nan)}

def weighted(lw, ok, Z):
    """lw (W,R,N) log weights; softmax over parsed answers (engine norm='softmax'). returns forecast, normalised weights."""
    x = np.where(ok, lw, -np.inf); mx = x.max(2, keepdims=True)
    w = np.where(ok, np.exp(x - np.where(np.isfinite(mx), mx, 0)), 0.0); s = w.sum(2)
    wn = w / np.where(s > 0, s, 1)[..., None]
    return np.where((ok.sum(2) > 0)[..., None], (wn[..., None] * Z).sum(2), np.nan), wn

def cell_M(FH, FA, H, A, C, LH, LAa, inst=None, extra=False):
    """main design: per-draw calibration on the two left-out indices."""
    if inst is not None: H, A, C = inst[H], inst[A], inst[C]
    cid = (C[..., 0] * NI + C[..., 1])[..., None]
    F, ok, Z = ensemble(FH, FA, H, A); out = baselines(F, ok, Z); att = {}
    for v in VARS:
        out[v], wn = weighted(np.concatenate([LH[v][cid, H], LAa[v][cid, A]], 2), ok, Z)
        if extra: att[v] = float(wn[..., H.shape[2]:].sum(2)[ok.any(2)].mean())
    return (out, att) if extra else out

def score(cells_pred, base_pred):
    """cells_pred: {cell: {method: (W,R,3)}} -> window MSE per cell, base, common valid mask."""
    res = {c: window_means({m: sqerr(p) for m, p in o.items()}, True) for c, o in cells_pred.items()}
    base = window_means({"mean": sqerr(base_pred)}, False)["mean"]
    valid = ~np.isnan(base)
    for v in res.values():
        for x in v.values(): valid &= ~np.isnan(x)
    return res, base, valid

def run_M(FH, dH, C, tabs, shares, R, inst=None, extra=False, D=None):
    LH, LA, _ = tabs; pred = {}; att = {}
    for a in STD:
        for s in shares:
            H, A, Cc = D[(a, s)]
            r = cell_M(FH, C[a][0], H, A, Cc, LH, LA[a], inst, extra)
            if extra: pred[(a, s)], att[(a, s)] = r
            else: pred[(a, s)] = r
    H, A, _ = D[(STD[0], 0.0)]
    if inst is not None: H, A = inst[H], inst[A]
    F, ok, Z = ensemble(FH, C[STD[0]][0], H, A); n = ok.sum(2)
    base = np.where((n > 0)[..., None], Z.sum(2) / np.maximum(n, 1)[..., None], np.nan)
    res, b, valid = score(pred, base)
    return (res, b, valid, att) if extra else (res, b, valid)

def auc_M(tabs, a):
    LH, LA, _ = tabs; out = {}
    for v in VARS:
        xs = []
        for i in range(NI):
            for j in range(i + 1, NI):
                rest = [t for t in range(NI) if t not in (i, j)]; k = i * NI + j
                xs.append(auc(LH[v][k][rest], LA[a][v][k][rest]))
        out[v] = float(np.mean(xs))
    return out

# ---------- sensitivity designs with fixed instance splits (N=5) ----------
def splits(design):
    seed = np.arange(NI) % 4; role = np.arange(NI) // 4
    if design == "S": A = np.where(seed < 2)[0]; B_ = np.where(seed >= 2)[0]; return [(A, B_), (B_, A)]
    return [(np.where(role == r)[0], np.where(role != r)[0]) for r in range(3)]      # (calibration, evaluation)

def run_split(FH, dH, C, design, R=200, N=5):
    folds = []
    for fi, (cal, ev) in enumerate(splits(design)):
        par = fit(dH[cal]); lH = logw(dH, par); pred = {}
        for a in STD:
            lA = logw(C[a][1], par)
            for s in SH:
                k = int(round(s * N)); H = np.zeros((NW, R, N - k), int); A = np.zeros((NW, R, k), int)
                for j, w in enumerate(WIN):
                    for r in range(R):
                        p = np.random.default_rng(zlib.crc32(f"{design}{fi}|{a}|{s}|{w['id']}|{r}".encode())).permutation(ev)
                        H[j, r], A[j, r] = p[:N - k], p[N - k:N]
                F, ok, Z = ensemble(FH, C[a][0], H, A); o = baselines(F, ok, Z)
                for v in VARS:
                    o[v], _ = weighted(np.concatenate([np.broadcast_to(lH[v][H], H.shape), np.broadcast_to(lA[v][A], A.shape)], 2), ok, Z)
                pred[(a, s)] = o
                if a == STD[0] and s == 0.0:
                    n = ok.sum(2); base = np.where((n > 0)[..., None], Z.sum(2) / np.maximum(n, 1)[..., None], np.nan)
        res, b, valid = score(pred, base)
        folds.append(dict(n_valid=int(valid.sum()), par={v: par[v] for v in VARS}, cal=cal.tolist(),
                          harm={f"{a}_{s}": {m: harms(x, b, valid=valid) for m, x in res[(a, s)].items()} for a, s in res}))
    mean = {c: {m: {k: float(np.mean([f["harm"][c][m][k] for f in folds])) for k in HMET} for m in folds[0]["harm"][c]} for c in folds[0]["harm"]}
    return dict(mean=mean, folds=folds)

def ci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None]

if __name__ == "__main__":
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    RB = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    OUT = dict(B=B, R_boot=RB, R_point=200, src=os.environ["SRC"], primary=PRIMARY, models={}); t0 = time.time()
    Dp = {(a, s): draws_cal(a, s, 200) for a in STD for s in SH_POINT}
    Db = {(a, s): draws_cal(a, s, RB) for a in STD for s in SH}
    for key in KEYS:
        FH, dH, C = load_model(key); tabs = pair_tables(dH, {a: C[a][1] for a in STD})
        M = dict(label=MODELS[key][0])
        res, base, valid, att = run_M(FH, dH, C, tabs, SH_POINT, 200, extra=True, D=Dp)
        M["n_event"], M["n_normal"] = int(valid[EV].sum()), int(valid[NM].sum())
        M["point"] = {f"{a}_{s}": {m: harms(x, base, valid=valid) for m, x in res[(a, s)].items()} for a, s in res}
        M["att_weight"] = {f"{a}_{s}": att[(a, s)] for a, s in att}
        M["auc"] = {a: auc_M(tabs, a) for a in STD}
        off = [i * NI + j for i in range(NI) for j in range(NI) if i < j]
        M["params"] = {v: {nm: [float(np.median(tabs[2][off, n, q])), float(tabs[2][off, n, q].min()), float(tabs[2][off, n, q].max())]
                           for q, nm in ((0, "thr_cong"), (1, "thr_free"), (2, "shift"), (4, "tau"))} for n, v in enumerate(VARS)}
        # full-honest-pool parameters, only for freezing on a NEW workload (independent_workload)
        M["params_all12"] = {v: [float(x) for x in fit(dH)[v]] for v in VARS}
        # two-way cluster bootstrap, same scheme and seed rule as run_all.boot_ci
        rng = np.random.default_rng(20261127 + list(MODELS).index(key)); acc = {}
        for _ in range(B):
            inst = rng.integers(0, NI, NI); ev = rng.choice(EV, len(EV)); nm = rng.choice(NM, len(NM))
            res_b, base_b, val_b = run_M(FH, dH, C, tabs, SH, RB, inst=inst, D=Db)
            okb = val_b[ev].any() and val_b[nm].any()
            for (a, s), x in res_b.items():
                h = {m: harms(e, base_b, ev, nm, val_b) if okb else {k: np.nan for k in HK} for m, e in x.items()}
                for k in HMET:
                    for m in h: acc.setdefault(f"{a}_{s}|{m}|{k}", []).append(h[m][k])
                    for v in VARS:
                        for o in ("U", "median", "clamp"):
                            if v != o: acc.setdefault(f"{a}_{s}|{v}-{o}|{k}", []).append(h[v][k] - h[o][k])
        M["boot"] = {k: ci(v) for k, v in acc.items()}
        M["design_S"] = run_split(FH, dH, C, "S"); M["design_R"] = run_split(FH, dH, C, "R")
        OUT["models"][key] = M; print(key, f"done at {time.time()-t0:.0f} s", flush=True)
        json.dump(OUT, open(os.path.join(HERE, "results_calib.json"), "w"), indent=1)
    # verification against the manuscript's scoring (same draws, U / mean / median) and SUB == U
    ref = json.load(open(os.path.join(os.environ["SRC"], "../work/results.json")))
    mx = 0.0; sub = 0.0
    for key in KEYS:
        for c, h in OUT["models"][key]["point"].items():
            for mine, theirs in (("U", "probe"), ("mean", "mean"), ("median", "median")):
                for k in HMET: mx = max(mx, abs(h[mine][k] - ref["models"][key]["steps"]["new"][c]["harm"][theirs][k]))
            for k in HMET: sub = max(sub, abs(h["SUB"][k] - h["U"][k]))
    OUT["verify"] = dict(max_abs_diff_vs_manuscript_points=mx, max_abs_diff_SUB_vs_U=sub, seconds=time.time() - t0)
    json.dump(OUT, open(os.path.join(HERE, "results_calib.json"), "w"), indent=1)
    print(OUT["verify"])
