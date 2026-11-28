"""Offline scoring (CPU) of new responder answers. ROOT must contain windows.json and out_<key>/raw_<pool>.jsonl.
Decisions fixed before any new answer exists:
  primary thresholds   delta = 0.5 sigma, tau = 0.1 sigma with sigma of the workload's own training split (the paper's rule);
  sensitivity          delta, tau frozen at the METR-LA values in mph;
  calibration          (a) PRIMARY out-of-sample test: DQ95 thresholds FROZEN from all 12 cached METR-LA honest instances
                           (results_calib.json: params_all12; mph, not re-fitted);  (b) per-draw DQ95 as in design M.
  primary adversaries  hide_plaus/exagg_plaus and hide_judge/exagg_judge, all reported;  harm = max(event, normal),
                       plus event and all; intervals: two-way (windows, instances) and (window days, instances).
Usage: OMP_NUM_THREADS=2 python -B score_new.py ROOT {bay|metr} [B]   -> ROOT/score_<key>.json"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(sys.argv[1]); WL = sys.argv[2]; B = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
os.environ["SRC"] = ROOT; sys.path.insert(0, os.path.join(HERE, "..")); sys.dont_write_bytecode = True
import numpy as np
import calib as K
import engine as E
METR_SIG = 12.822882652282715
FROZ = json.load(open(os.path.join(HERE, "../results_calib.json")))["models"]
POOLS = ["hide", "exagg", "hide_aware", "hide_plaus", "exagg_plaus", "hide_judge", "exagg_judge"]
RULES = ["mean", "median", "clamp", "PT", "PT_frozen_DQ95", "PT_perdraw_DQ95", "PT_metr_mph"]
day = np.array([w.get("day", str(w["t"] // 288)) for w in K.WIN])

def logw_for(FP, par):                                   # par = (thr_c, thr_f, shift, floor, tau)
    return -K.excess(FP, par[0], par[1]) / par[4]

def run(key):
    d = f"out_{key}"; FH, PH = E.arrays(d, "honest"); dH = K.signed(PH); pools = {}
    for a in POOLS:
        if os.path.exists(f"{ROOT}/{d}/raw_{a}.jsonl"):
            FA, PA = E.arrays(d, a)
            pools[a] = (FA, K.signed(PA))
    if WL == "metr":      # new adversaries against the CACHED honest pool of the manuscript tree: same prompts, other hardware
        print("note: for WL=metr, out_<key>/raw_honest.jsonl must be the cached manuscript file (copy it); report the hardware mismatch")
    sig = K.W["sigma"]; D0, T0 = 0.5 * sig, 0.1 * sig
    fz = FROZ[key]["params_all12"]["DQ95"]; mph = (0.5 * METR_SIG, 0.5 * METR_SIG, 0, False, 0.1 * METR_SIG)
    def weights(dP, pair):
        old = (K.D0, K.T0)
        out = {"PT": logw_for(dP, (D0, D0, 0, False, T0))}
        out["PT_frozen_DQ95"] = logw_for(dP, tuple(fz))          # unparsed probe costs the workload's delta0
        K.D0 = 0.5 * METR_SIG; out["PT_metr_mph"] = logw_for(dP, mph); K.D0 = old[0]
        out["PT_perdraw_DQ95"] = pair
        return out
    LH, LA, _ = K.pair_tables(dH, {a: p[1] for a, p in pools.items()})
    WH = weights(dH, LH["DQ95"]); WA = {a: weights(p[1], LA[a]["DQ95"]) for a, p in pools.items()}
    def evaluate(Ds, inst=None):
        pred = {}; base = None
        for (a, s), (H, A, C) in Ds.items():
            if inst is not None: H, A, C = inst[H], inst[A], inst[C]
            F, ok, Z = K.ensemble(FH, pools[a][0], H, A); o = K.baselines(F, ok, Z)
            lo, hi = (K.LASTW - D0)[:, None, None, None], (K.LASTW + D0)[:, None, None, None]
            n = ok.sum(2); o["clamp"] = np.where((n > 0)[..., None], np.where(ok[..., None], np.clip(Z, lo, hi), 0).sum(2) / np.maximum(n, 1)[..., None], np.nan)
            cid = (C[..., 0] * K.NI + C[..., 1])[..., None]
            for r in RULES[3:]:
                if r == "PT_perdraw_DQ95": lw = np.concatenate([WH[r][cid, H], WA[a][r][cid, A]], 2)
                else: lw = np.concatenate([WH[r][H], WA[a][r][A]], 2)
                o[r], _ = K.weighted(lw, ok, Z)
            pred[(a, s)] = o
            if base is None and s == 0.0: base = o["mean"]
        return K.score(pred, base)
    shares = (0.0, 0.2, 0.4, 0.6)
    res, base, valid = evaluate({(a, s): K.draws_cal(a, s, 200) for a in pools for s in shares})
    out = dict(n_valid_event=int(valid[K.EV].sum()), n_valid_normal=int(valid[K.NM].sum()),
               point={f"{a}_{s}": {m: K.harms(x, base, valid=valid) for m, x in res[(a, s)].items()} for a, s in res},
               auc={a: {r: float(K.auc(WH[r], WA[a][r])) for r in ("PT", "PT_frozen_DQ95", "PT_metr_mph")} for a in pools},
               # share of real windows where the compromised pool actually moved from the honest answers
               shift={a: {g: float(np.nanmedian((np.nanmedian(p[0][:, ix], 0) - np.nanmedian(FH[:, ix], 0)).mean(1))) for g, ix in (("event", K.EV), ("normal", K.NM))} for a, p in pools.items()},
               probe_v={a: float(np.median(-WA[a]["PT"] * T0)) for a in pools}, probe_v_honest=float(np.median(-WH["PT"] * T0)))
    Db = {(a, s): K.draws_cal(a, s, 25) for a in pools for s in (0.0, 0.4, 0.6)}
    rng = np.random.default_rng(20261128); acc = {"two_way": {}, "day_two_way": {}}; days = np.unique(day)
    for _ in range(B):
        inst = rng.integers(0, K.NI, K.NI); res, base, valid = evaluate(Db, inst)
        pick = np.concatenate([np.where(day == x)[0] for x in rng.choice(days, len(days))])
        for sch, (ev, nm) in (("two_way", (rng.choice(K.EV, len(K.EV)), rng.choice(K.NM, len(K.NM)))),
                              ("day_two_way", (pick[K.KIND[pick] == "event"], pick[K.KIND[pick] == "normal"]))):
            if not (len(ev) and len(nm) and valid[ev].any() and valid[nm].any()): continue
            for (a, s), x in res.items():
                h = {m: K.harms(e, base, ev, nm, valid) for m, e in x.items()}
                for k in K.HMET:
                    for m in h: acc[sch].setdefault(f"{a}_{s}|{m}|{k}", []).append(h[m][k])
                    for m in RULES[3:]:
                        for o in ("median", "clamp"): acc[sch].setdefault(f"{a}_{s}|{m}-{o}|{k}", []).append(h[m][k] - h[o][k])
    out["boot"] = {s: {k: K.ci(v) for k, v in a.items()} for s, a in acc.items()}
    json.dump(out, open(f"{ROOT}/score_{key}.json", "w"), indent=1); print(key, "scored")

for key in [k for k in K.KEYS if os.path.isdir(f"{ROOT}/out_{k}")]: run(key)
