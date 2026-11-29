"""Mean over seeds of the main metrics per (file group, attack share, method). Usage: python3 summary.py <results dir>"""
import json, sys, glob, os, collections, statistics as st
R = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.jsonl"))):
    if os.path.basename(f).startswith("smoke"): continue
    g = os.path.basename(f).split("_s")[0]
    for l in open(f):
        o = json.loads(l); R[(g, o["method"])].append(o)
print("group\tmethod\tn\trmse_event_honest\trmse_all_honest\tbias_event\trepaired_share")
for (g, m), v in sorted(R.items()):
    assert len({o["seed"] for o in v}) == len(v), f"duplicate seeds in {g} {m}"
    rep = [o["probe_log"]["repaired_share"] for o in v if "repaired_share" in o.get("probe_log", {})]
    print(g, m, len(v), *(f"{st.mean(o[k] for o in v):.3f}" for k in ("rmse_event_honest", "rmse_all_honest", "bias_event")), f"{st.mean(rep):.2f}" if rep else "-", sep="\t")
