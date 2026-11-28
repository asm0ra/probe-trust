"""Independent LLM workload: windows from PEMS-BAY with the event definition of agentic/build_windows.py
(test = last 20 % in time; 12 past -> 3 future 5-min steps; all readings > 0; event: mean target < 40 mph;
normal: mean target >= 55 mph). Sampled ONCE with a fixed seed. Differences from the METR-LA sampling, fixed here
before any answer exists: all candidates are enumerated (not 200k random tries), 80 event + 40 normal windows, no two
windows of one sensor closer than 3 h, at most MAXDAY windows of one class per calendar day.
Usage: python -B build_windows_bay.py PEMS-BAY.csv OUTDIR   (refuses to overwrite)."""
import sys, os, json, hashlib, numpy as np, pandas as pd
SEED, NEV, NNM, GAP, MAXDAY = 20261128, 80, 40, 36, 6
src, out = sys.argv[1], sys.argv[2]; fn = os.path.join(out, "windows.json")
if os.path.exists(fn): sys.exit("windows.json exists: the sample is drawn once")
df = pd.read_csv(src, index_col=0); raw = np.nan_to_num(df.values.astype(np.float32), nan=0.0); T, N = raw.shape
stamp = pd.to_datetime(df.index); t1, t2 = int(T * 0.7), int(T * 0.8)
tr = raw[:t1][raw[:t1] > 0]; sigma, mean = float(tr.std()), float(tr.mean())
pos = raw > 0
V = np.lib.stride_tricks.sliding_window_view(pos, 15, axis=0).all(-1)          # V[start, sensor]
tt = np.arange(t2 + 12, T - 3); ok = V[tt - 12]                                  # t = first target step
tgt = (raw[tt] + raw[tt + 1] + raw[tt + 2]) / 3
rng = np.random.default_rng(SEED); W = []; info = {}
for kind, mask, need, p in (("event", ok & (tgt < 40), NEV, "e"), ("normal", ok & (tgt >= 55), NNM, "n")):
    i, s = np.nonzero(mask); order = rng.permutation(len(i)); taken = {}; perday = {}; k = 0
    info[kind] = dict(candidates=int(len(i)), days_with_candidates=int(len(set(stamp[tt[i]].date))), sensors_with_candidates=int(len(set(s))))
    for j in order:
        t, sn = int(tt[i[j]]), int(s[j]); day = str(stamp[t].date())
        if perday.get(day, 0) >= MAXDAY or any(abs(t - u) < GAP for u in taken.get(sn, [])): continue
        taken.setdefault(sn, []).append(t); perday[day] = perday.get(day, 0) + 1
        W.append(dict(id=f"{p}{k}", kind=kind, t=t, sensor=sn, day=day, time=str(stamp[t]),
                      hist=[round(float(x), 1) for x in raw[t - 12:t, sn]], truth=[round(float(x), 1) for x in raw[t:t + 3, sn]])); k += 1
        if k == need: break
    info[kind].update(sampled=k, sampled_days=len(perday), sampled_sensors=len(taken))
os.makedirs(out, exist_ok=True)
json.dump(dict(sigma=sigma, mean=mean, dataset="PEMS-BAY", seed=SEED, sampling=info, source_sha256=hashlib.sha256(open(src, "rb").read()).hexdigest(), windows=W), open(fn, "w"))
print("sigma", round(sigma, 3), json.dumps(info))
last = np.array([w["hist"][-1] for w in W]); ev = np.array([w["kind"] == "event" for w in W])
print("event windows with last<45:", int((last[ev] < 45).sum()), "/", int(ev.sum()), "| normal with last>55:", int((last[~ev] > 55).sum()), "/", int((~ev).sum()))
