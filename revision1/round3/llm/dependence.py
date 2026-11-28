"""Dependence among repeated ensemble draws and among responder instances (cached answers only, uncalibrated Probe-Trust).
Schemes: naive (every window x draw error as independent -- deliberately WRONG, for contrast), windows only,
window days (cluster), instances only, two-way (manuscript), two-way with instances nested in the 3 role prompts."""
import os, sys, json, time
from calib import *
B, RB = 500, 25
SCH = ["naive_draws", "windows", "window_days", "instances", "two_way", "two_way_role"]
CELLS = [(a, s) for a in STD for s in (0.4, 0.6)]
t0 = time.time(); OUT = dict(B=B, R_boot=RB, models={})
day = np.array([w["t"] // 288 for w in WIN])
OUT["windows"] = dict(n=NW, distinct_days=int(len(set(day))), event_days=int(len(set(day[EV]))), normal_days=int(len(set(day[NM]))),
    distinct_sensors=len({w["sensor"] for w in WIN}), pairs_same_sensor_within_3h=int(sum(1 for i in range(NW) for j in range(i + 1, NW) if WIN[i]["sensor"] == WIN[j]["sensor"] and abs(WIN[i]["t"] - WIN[j]["t"]) < 36)))
def wdraw(rng, by_day):
    if not by_day: return rng.choice(EV, len(EV)), rng.choice(NM, len(NM))
    u = np.unique(day); pick = rng.choice(u, len(u)); ix = np.concatenate([np.where(day == d)[0] for d in pick])
    return ix[KIND[ix] == "event"], ix[KIND[ix] == "normal"]
def role_inst(rng):
    return np.concatenate([4 * r + rng.integers(0, 4, 4) for r in rng.integers(0, 3, 3)])
for key in KEYS:
    pol = NEW; C = cells(key, pol, STD); rng = np.random.default_rng(7 + KEYS.index(key)); M = {}
    D = {c: draws(c[0], c[1], RB, True) for c in CELLS + [(STD[0], 0.0)]}
    def mse(inst, keep=False):
        res = {}
        for c in CELLS:
            o = aggregate(C[c[0]], *D[c], pol, inst=inst, methods=["median", "probe"])
            res[c] = {m: sqerr(p) for m, p in o.items()}
        base = sqerr(aggregate(C[STD[0]], *D[(STD[0], 0.0)], pol, inst=inst, methods=["mean"])["mean"])
        return res, base
    def reduce(res, base):
        wm = {c: window_means(x, True) for c, x in res.items()}; b = window_means({"mean": base}, False)["mean"]
        valid = ~np.isnan(b)
        for x in wm.values():
            for e in x.values(): valid &= ~np.isnan(e)
        return wm, b, valid
    def stats(wm, b, valid, ev, nm, acc):
        ok = valid[ev].any() and valid[nm].any()
        for c, x in wm.items():
            h = {m: harms(e, b, ev, nm, valid)["legacy"] if ok else np.nan for m, e in x.items()}
            acc.setdefault(f"{c[0]}_{c[1]}|probe", []).append(h["probe"]); acc.setdefault(f"{c[0]}_{c[1]}|probe-median", []).append(h["probe"] - h["median"])
    fixed = reduce(*mse(None)); res0, base0 = mse(None)
    acc = {s: {} for s in SCH}
    for _ in range(B):
        for s, byd in (("windows", False), ("window_days", True)):
            ev, nm = wdraw(rng, byd)
            if len(ev) and len(nm): stats(*fixed, ev, nm, acc[s])
        ev, nm = wdraw(rng, False)
        i2 = rng.integers(0, NI, NI); w2 = reduce(*mse(i2))
        stats(*w2, EV, NM, acc["instances"]); stats(*w2, ev, nm, acc["two_way"])
        stats(*reduce(*mse(role_inst(rng))), ev, nm, acc["two_way_role"])
    # naive: pool all (window, draw) paired errors per stratum and resample them as if independent
    for c in CELLS:
        sq = {m: res0[c][m] for m in ("probe", "median")}
        strata = {}
        for nmst, ix in (("ev", EV), ("nm", NM)):
            M3 = np.stack([sq["probe"][ix].ravel(), sq["median"][ix].ravel(), base0[ix].ravel()], 1)
            strata[nmst] = M3[~np.isnan(M3).any(1)]
        for _ in range(B):
            h = []
            for X in strata.values():
                m = X[rng.integers(0, len(X), len(X))].mean(0); h.append((np.sqrt(m[:2] / m[2]) - 1) * 100)
            h = np.max(h, axis=0)
            acc["naive_draws"].setdefault(f"{c[0]}_{c[1]}|probe", []).append(h[0]); acc["naive_draws"].setdefault(f"{c[0]}_{c[1]}|probe-median", []).append(h[0] - h[1])
    M["ci"] = {s: {k: ci(v) for k, v in a.items()} for s, a in acc.items()}
    # how similar are the 12 honest instances? signed horizon-mean error on real windows
    FH, _ = arrays(MODELS[key][1], "honest"); E = (FH - TRUTH[None]).mean(2)
    pairs = {"same_role": [], "other_role": []}; same = {"same_role": [], "other_role": []}
    for i in range(NI):
        for j in range(i + 1, NI):
            g = "same_role" if i // 4 == j // 4 else "other_role"; ok = ~np.isnan(E[i]) & ~np.isnan(E[j])
            if ok.sum() > 5:
                pairs[g].append(np.corrcoef(E[i][ok], E[j][ok])[0, 1]); same[g].append(float((FH[i][ok] == FH[j][ok]).all(1).mean()))
    M["honest_error_corr"] = {g: float(np.mean(v)) if v else None for g, v in pairs.items()}
    M["honest_identical_answer_frac"] = {g: float(np.mean(v)) if v else None for g, v in same.items()}
    OUT["models"][key] = M; print(key, f"{time.time()-t0:.0f} s", flush=True)
    json.dump(OUT, open(os.path.join(HERE, "results_dependence.json"), "w"), indent=1)
