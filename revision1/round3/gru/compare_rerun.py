"""Matches the re-run rows with the stored rows of revision 1 and reports relative RMSE differences. Usage: python compare_rerun.py <clean results dir> <stored results dir>"""
import sys, glob, pandas as pd
new, old = sys.argv[1], sys.argv[2]
def rd(p):
    fs = sorted(glob.glob(p)); return pd.concat([pd.read_json(f, lines=True) for f in fs], ignore_index=True) if fs else pd.DataFrame()
for tag, np_, op in (("main grid", "rr_*.jsonl", "final_*.jsonl"), ("zero-sum", "rrzs_*.jsonl", "zs_*.jsonl"), ("gated", "rrgate_*.jsonl", "gate_knows_*.jsonl")):
    a, b = rd(f"{new}/{np_}"), rd(f"{old}/{op}")
    if not len(a): print(tag, "no rows"); continue
    a["bad"] = a.bad.round(2); b["bad"] = b.bad.round(2); keys = ["dataset", "method", "condition", "seed", "bad", "attack", "hide_mag"]
    m = a.merge(b.drop_duplicates(keys), on=keys, suffixes=("_new", "_old")); print(tag, "matched", len(m), "of", len(a))
    for c in ("rmse_event_honest", "rmse_all_honest"):
        r = (m[c + "_new"] / m[c + "_old"] - 1).abs() * 100
        print(f"  {c}: relative difference %: median {r.median():.3f}  p95 {r.quantile(.95):.3f}  max {r.max():.3f}  above 5%: {(r > 5).sum()}")
        print("  max by method:", m.assign(r=r).groupby("method").r.max().round(2).to_dict())
