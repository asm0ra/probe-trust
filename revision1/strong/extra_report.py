"""Matched harm (same seed, same honest sensors) for the extra grids: bias +8 mph on METR-LA and clean/attack runs on the other datasets. Writes out/extra_tables.md / .tex."""
import json, os, sys, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import evalx, stg
from data import TrafficData
md = []; tex = []
for ds, path in (("metr_la", "out/stg_metr_la_bias8.jsonl"), ("pemsd7m", "out/stg_pemsd7m.jsonl"), ("pems_bay", "out/stg_pems_bay.jsonl")):
    if not os.path.exists(path): continue
    d = TrafficData(ds); parts = stg.partition(np.array(d.adj), 20); P = np.load(f"out/{ds}_test_persistence.npz")
    def load(o): return np.load(f"out/npz_stg/{ds}_{o['attack']}_{o['method']}_{o['bad']}_{o['seed']}_{o['hide_mag']:g}_r60x40_mse_res1_lr0.003.npz")
    rows = [json.loads(l) for l in open(path)]
    base = [json.loads(l) for l in open("out/stg_metr_la.jsonl" if ds == "metr_la" else path)]
    clean = {o["seed"]: o for o in base if o["attack"] == "clean" and o["method"] == "fedavg"}
    cells = {}
    for o in rows:
        if o["seed"] not in clean: continue
        h = np.ones(d.N, bool)
        for k in o["bad_clients"]: h[parts[k]] = False
        h = np.where(h)[0]; S = [evalx.summarise(z["sse"], z["cnt"], z["sae"], h) for z in (load(o), load(clean[o["seed"]]), P)]
        cells.setdefault((o["attack"], 0 if o["attack"] == "clean" else o["bad"], o["method"], o["hide_mag"]), []).append((o, *S))
    title = f"{ds}: residual STGCN" + (", bias +8 mph" if "bias8" in path else "")
    md.append(f"\n## {title}\n\n| attack | share | method | seeds | ev RMSE (persist.) | all RMSE (persist.) | harm ev % | harm all % | viol att/hon | att. weight share |\n|" + "---|" * 10); body = []
    for (a, sh, m, mag), v in sorted(cells.items()):
        med = lambda f: float(np.median([f(*r) for r in v])); fm = lambda x: "--" if x is None else f"{x:.2f}"
        va = None if a == "clean" else med(lambda o, s, c, p: o["viol_attackers"]); ws = None if a == "clean" else med(lambda o, s, c, p: o["w_share_attackers"])
        row = [a, f"{int(sh*100)}%", m, str(len(v)), f"{med(lambda o,s,c,p: s['event']['rmse']):.2f} ({med(lambda o,s,c,p: p['event']['rmse']):.2f})", f"{med(lambda o,s,c,p: s['all']['rmse']):.2f} ({med(lambda o,s,c,p: p['all']['rmse']):.2f})",
               f"{med(lambda o,s,c,p: 100*(s['event']['rmse']/c['event']['rmse']-1)):+.1f}", f"{med(lambda o,s,c,p: 100*(s['all']['rmse']/c['all']['rmse']-1)):+.1f}", f"{fm(va)} / {med(lambda o,s,c,p: o['viol_honest']):.3f}", fm(ws)]
        md.append("| " + " | ".join(row) + " |"); body.append(row)
    names = {"fedavg": "FedAvg", "median": "Median", "krum": "Krum", "fltrust": "FLTrust", "fltrust_c": "FLTrust (district root)", "probe2": "Probe-Trust", "probe2_fl": "Probe-Trust+FLTrust"}
    tex.append("\\begin{table}[H]\n\\caption{" + {"metr_la": "Residual STGCN, METR-LA, bias of +8 mph", "pemsd7m": "Residual STGCN, PeMS-D7(M)", "pems_bay": "Residual STGCN, PEMS-BAY"}[ds] + ": RMSE on honest sensors (mph; persistence on the same sensors and windows in parentheses), harm vs the matched clean FedAvg run (\\%), probe violations ($\\sigma$) and attacker weight share.}\n\\centering\\footnotesize\n\\resizebox{\\ifdim\\width>\\textwidth \\textwidth\\else\\width\\fi}{!}{\\begin{tabular}{lllrllrrlr}\n\\toprule\nAttack & Share & Rule & Seeds & Events & All & Harm ev. & Harm all & Viol.\\ att./hon. & Att.\\ share \\\\\n\\midrule\n" + "\n".join(" & ".join([r[0], r[1].replace("%", "\\%"), names[r[2]]] + r[3:]) + " \\\\" for r in body) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
open("out/extra_tables.md", "w").write("\n".join(md) + "\n"); open("out/extra_tables.tex", "w").write("\n".join(tex)); print("\n".join(md))
