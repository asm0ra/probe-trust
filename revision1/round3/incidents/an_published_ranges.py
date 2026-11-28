"""R3-2: clairvoyant rule violations of REAL test transitions for probe ranges taken from published (not data-derived) statistics.
Same definitions as work/empirics/an_violations.py (excess over last speed +- delta, 3 steps). Training percentiles are DESCRIPTIVE only. CPU. Usage: <this dir>"""
import sys, json
W = sys.argv[1]; sys.path.insert(0, W)
from lib_match import *
from common import all_windows
C = {"c_10_35 (current; HICOMP/Caltrans 35)": (10, 35), "c_10_39 (23 CFR 490: 0.6*65)": (10, 39), "c_10_40 (Caltrans bottleneck)": (10, 40)}
F = {"f_60_70 (current; Caltrans 60, CVC 22356 70)": (60, 70), "f_60_65 (CVC 22349 65)": (60, 65), "f_62.7_76.5 (Bickel et al. Table 1)": (62.7, 76.5)}
out = {}
for ds in DS:
    d = TrafficData(ds); x, y, _, _ = all_windows(d, "test"); last = x[:, -1]; tr = d.raw[: d.bounds["train"][1]].numpy(); tr = tr[tr > 0]; R = {}
    for kind, rng_ in (("c", C), ("f", F)):
        for name, (lo, hi) in rng_.items():
            sel = (last >= lo) & (last <= hi)
            for delta in (2.5, 5.0, 10.0):
                e = (y[sel] - (last[sel][:, None] + delta)) if kind == "c" else ((last[sel][:, None] - delta) - y[sel]); e = np.maximum(e, 0)
                R[f"{name} delta={delta}"] = dict(n=int(sel.sum()), share_of_windows=float(sel.mean()), frac_any=float((e > 0).any(1).mean()), mean_excess_mph=float(e.mean()),
                                                 train_percentiles=[float(100 * (tr < lo).mean()), float(100 * (tr < hi).mean())])
    out[ds] = R
    for k, v in R.items():
        if "delta=5.0" in k: print(ds, k, "share %.1f%% any %.1f%% excess %.2f pct %s" % (100 * v["share_of_windows"], 100 * v["frac_any"], v["mean_excess_mph"], np.round(v["train_percentiles"], 1)))
json.dump(out, open(f"{W}/results/published_ranges.json", "w"), indent=1)
