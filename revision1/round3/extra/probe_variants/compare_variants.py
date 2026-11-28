"""Variant A (stored runs) versus B, C, D: attacker weight, AUC, harm relative to the q-runs' clean baseline is not available, so harm is reported as RMSE change
relative to the variant-A run with the same seed, plus attacker weight and AUC per variant. Usage: python compare_variants.py <dir with A runs> <out dir of run_variants>"""
import sys, glob, json, os, statistics as st
A, OUT = sys.argv[1], sys.argv[2]
def L(p): return [json.loads(l) for f in glob.glob(p) for l in open(f)]
for ds in ("metr_la", "pems_bay", "pemsd7m"):
    for cfg in ("ind_iid_hide", "ind_noniid_hide", "ind_iid_exagg"):
        a = {(r["method"], r["seed"]): r for r in L(f"{A}/runs_{ds}_{cfg}.jsonl") if r["condition"] == "atk"}
        line = [f"{ds:8} {cfg:16}"]
        for v in ("A", "B", "C", "D"):
            rows = list(a.values()) if v == "A" else L(f"{OUT}/{v}/results/runs_{ds}_{cfg}.jsonl")
            rows = [r for r in rows if r["method"] == "probe2" and r["condition"] == "atk"]
            if not rows: line.append(f"{v}: -"); continue
            ev = [r["rmse_event_honest"] / a[("probe2", r["seed"])]["rmse_event_honest"] - 1 for r in rows if ("probe2", r["seed"]) in a]
            line.append(f"{v}: dRMSEev {100*st.median(ev):+5.1f}% w_att {st.median(r['w_attackers'] for r in rows):.2f} auc {st.median(r['auc_attackers'] for r in rows):.2f}")
        print(" | ".join(line))
