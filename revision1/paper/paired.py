"""Table of paired differences (Probe-Trust minus comparator) over 15 dataset-seed pairs -> paired.json. Reads ../results/final_*.jsonl."""
import json, glob, os, numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__))
d = pd.concat([pd.read_json(x, lines=True) for x in sorted(glob.glob(os.path.join(H, "..", "results", "final_[mp]*.jsonl")))]); d["bad"] = d.bad.round(2)
K = ["rmse_event_honest", "rmse_all_honest"]; b = d[(d.condition == "clean") & (d.method == "fedavg")].groupby("dataset")[K].mean()
d["harm"] = (np.maximum(d[K[0]] / d.dataset.map(b[K[0]]), d[K[1]] / d.dataset.map(b[K[1]])) - 1) * 100
rng = np.random.default_rng(5); rows = []
for a, an in [("hide", "Hide"), ("exagg", "False cong."), ("bias", "Bias")]:
    for sh in (.4, .6):
        p = d[(d.condition == "atk") & (d.attack == a) & (d.bad == sh)].pivot_table(index=["dataset", "seed"], columns="method", values="harm"); assert len(p) == 15
        cells = [an, f"{int(sh*100)}\\%"]
        for o in ["fedavg", "median", "krum", "fltrust"]:
            x = (p["probe2"] - p[o]).values; bs = [np.median(rng.choice(x, len(x))) for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
            cells.append(f"{np.median(x):+.1f} [{lo:+.1f}; {hi:+.1f}]; {int((x < 0).sum())}/15")
        rows.append(cells)
json.dump(rows, open(os.path.join(H, "paired.json"), "w")); print("ok")
