"""Aggregate the grids: absolute RMSE per horizon, persistence on the same (honest) sensors and windows, harm vs the matched clean FedAvg (same seed, same sensors), probe violations, attacker weights.
Writes out/summary_<model>.json, out/tables.tex, out/tables.md."""
import glob, json, os, numpy as np
import evalx, stg
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
P = np.load("out/metr_la_test_persistence.npz")
parts = None
def hon_sensors(model, o):
    global parts
    if model == "gru": h = np.ones(207, bool); h[o["bad_clients"]] = False; return np.where(h)[0]
    if parts is None:
        from data import TrafficData
        parts = stg.partition(np.array(TrafficData("metr_la").adj), 20)
    h = np.ones(207, bool)
    for k in o["bad_clients"]: h[parts[k]] = False
    return np.where(h)[0]
def npz(model, o):
    if model == "gru":
        a = o["attack_name"]; f = f"out/npz_gru/metr_la_{'hide' if a == 'clean' else a}_{o['method']}_{o['condition']}_{o['bad']}_{o['seed']}_25.npz"
    else: f = f"out/npz_stg/metr_la_{o['attack']}_{o['method']}_{o['bad']}_{o['seed']}_25_r{o['rounds']}x{o['steps']}_{o['loss']}_res{o['res']}_lr{o['lr']}.npz"
    z = np.load(f); return z["sse"], z["cnt"], z["sae"]
NAMES = {"fedavg": "FedAvg", "median": "Median", "krum": "Krum", "fltrust": "FLTrust", "fltrust_c": "FLTrust (district root)", "probe2": "Probe-Trust", "probe2_fl": "Probe-Trust+FLTrust"}
ATT = {"clean": "none", "hide": "hide", "exagg": "false congestion", "bias": "bias", "zerosum": "zero-sum"}
ALL = {}; md = []; tex = []
def boot(v):
    r = np.random.default_rng(0); v = np.asarray(v); m = np.median(v[r.integers(0, len(v), (4000, len(v)))], 1); return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
for model, path in (("stgcn", "out/stg_metr_la.jsonl"), ("gru", "out/gru_metr_la.jsonl")):
    if not os.path.exists(path): continue
    rows = [json.loads(l) for l in open(path)]
    for o in rows: o["atk"] = o["attack_name"] if model == "gru" else o["attack"]
    clean = {o["seed"]: o for o in rows if o["atk"] == "clean" and o["method"] == "fedavg"}
    cells = {}
    for o in rows:
        if o["seed"] not in clean: continue
        h = hon_sensors(model, o); s = evalx.summarise(*npz(model, o), h); c = evalx.summarise(*npz(model, clean[o["seed"]]), h); p = evalx.summarise(P["sse"], P["cnt"], P["sae"], h)
        r = {"s": s, "p": p, "c": c, "harm": {k: 100 * (s[k]["rmse"] / c[k]["rmse"] - 1) for k in evalx.SUB}, "vsP": {k: 100 * (s[k]["rmse"] / p[k]["rmse"] - 1) for k in evalx.SUB}, "o": o}
        cells.setdefault((o["atk"], o["bad"] if o["atk"] != "clean" else 0.0, o["method"]), []).append(r)
    S = []
    for (atk, sh, m), v in sorted(cells.items(), key=lambda kv: (list(ATT).index(kv[0][0]), kv[0][1], list(NAMES).index(kv[0][2]))):
        med = lambda f: float(np.median([f(r) for r in v]))
        rec = {"attack": atk, "share": sh, "method": m, "n_seeds": len(v), "seeds": sorted(r["o"]["seed"] for r in v)}
        for k in evalx.SUB:
            rec[k] = {"rmse": med(lambda r: r["s"][k]["rmse"]), "mae": med(lambda r: r["s"][k]["mae"]), "rmse_h": [med(lambda r: r["s"][k]["rmse_h"][i]) for i in range(3)], "persist": med(lambda r: r["p"][k]["rmse"]), "persist_h": [med(lambda r: r["p"][k]["rmse_h"][i]) for i in range(3)], "persist_mae": med(lambda r: r["p"][k]["mae"]),
                      "harm": med(lambda r: r["harm"][k]), "harm_ci": boot([r["harm"][k] for r in v]), "harm_max_seed": float(max(r["harm"][k] for r in v)), "vsP": med(lambda r: r["vsP"][k]), "beats_persist_seeds": int(sum(r["vsP"][k] < 0 for r in v))}
        for k in ("viol_attackers", "viol_honest", "viol_global", "w_attackers", "w_share_attackers"):
            vals = [r["o"].get(k) for r in v if r["o"].get(k) is not None]; rec[k] = float(np.median(vals)) if vals else None
        rec["status"] = "-" if atk == "clean" else ("defended" if rec["event"]["harm"] <= 5 and rec["all"]["harm"] <= 5 else ("partial" if rec["event"]["harm"] <= 15 and rec["all"]["harm"] <= 15 else "failed"))
        S.append(rec)
    json.dump(S, open(f"out/summary_{model}.json", "w"), indent=1); ALL[model] = S
    f = lambda x, n=2: "--" if x is None else f"{x:.{n}f}"
    name = {"stgcn": "Residual STGCN, 20 district clients", "gru": "Residual GRU, 207 sensor clients"}[model]
    md.append(f"\n## {name}: absolute errors in events (mph), harm vs matched clean FedAvg\n\n| attack | share | method | seeds | ev 5/10/15 min | ev RMSE (persist.) | ev MAE (persist.) | all RMSE (persist.) | harm ev % | harm all % | onset / sustained / recovery RMSE | viol att/hon (sigma) | att. weight (rel.) / share | status |\n|" + "---|" * 14)
    for r in S:
        e, al = r["event"], r["all"]
        md.append(f"| {ATT[r['attack']]} | {int(r['share']*100)}% | {NAMES[r['method']]} | {r['n_seeds']} | {'/'.join(f(x) for x in e['rmse_h'])} | {f(e['rmse'])} ({f(e['persist'])}) | {f(e['mae'])} ({f(e['persist_mae'])}) | {f(al['rmse'])} ({f(al['persist'])}) | {e['harm']:+.1f} [{e['harm_ci'][0]:+.1f}, {e['harm_ci'][1]:+.1f}] | {al['harm']:+.1f} | {f(r['onset']['rmse'])} / {f(r['sustained']['rmse'])} / {f(r['recovery']['rmse'])} | {f(r['viol_attackers'],3)} / {f(r['viol_honest'],3)} | {f(r['w_attackers'])} / {f(r['w_share_attackers'])} | {r['status']} |")
    def table(cap, lab, head, body):
        return "\\begin{table}[H]\n\\caption{" + cap + "}\\label{" + lab + "}\n\\centering\\footnotesize\n\\resizebox{\\ifdim\\width>\\textwidth \\textwidth\\else\\width\\fi}{!}{\\begin{tabular}{" + "l" * len(head) + "}\n\\toprule\n" + " & ".join(f"\\textbf{{{h}}}" for h in head) + " \\\\\n\\midrule\n" + "\n".join(" & ".join(x) + " \\\\" for x in body) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"
    body = [[ATT[r["attack"]], f"{int(r['share']*100)}\\%", NAMES[r["method"]], *[f(x) for x in r["event"]["rmse_h"]], f(r["event"]["rmse"]), f(r["all"]["rmse"]), f"{r['event']['harm']:+.1f}", f"{r['all']['harm']:+.1f}"] for r in S]
    tex.append(table(f"{name}, METR-LA: absolute RMSE on honest sensors (mph, median over seeds) and harm relative to the matched clean FedAvg run (\\%). Persistence on all sensors: see the clean-model table.", f"tab:{model}_abs", ["Attack", "Share", "Rule", "Ev.\\ 5 min", "Ev.\\ 10 min", "Ev.\\ 15 min", "Events", "All", "Harm ev.", "Harm all"], body))
    body = [[ATT[r["attack"]], f"{int(r['share']*100)}\\%", NAMES[r["method"]], f(r["viol_attackers"], 3), f(r["viol_honest"], 3), f(r["w_attackers"]), f(r["w_share_attackers"]), f(r["onset"]["rmse"]), f(r["sustained"]["rmse"]), f(r["recovery"]["rmse"]), r["status"]] for r in S if r["attack"] != "clean"]
    tex.append(table(f"{name}: probe violations of submitted models (in $\\sigma$), attacker weight (relative to the mean weight) and share of the total weight, RMSE by event phase (mph), and outcome (defended: harm $\\le$5\\% in events and overall; partial: $\\le$15\\%; failed otherwise).", f"tab:{model}_mech", ["Attack", "Share", "Rule", "Viol.\\ att.", "Viol.\\ hon.", "Att.\\ weight", "Weight share", "Onset", "Sustained", "Recovery", "Outcome"], body))
if os.path.exists("out/beat.json"):
    B = json.load(open("out/beat.json")); body = []; md.append(f"\n## Clean models vs persistence, test, all sensors (day-block bootstrap over {B['days']} days)\n\n| model | subset | horizon | RMSE model | RMSE persist. | diff % [95% CI] | MAE model | MAE persist. | MAE diff % [CI] |\n|" + "---|" * 9)
    for m in ("gru", "stgcn"):
        if m not in B: continue
        for sub in evalx.SUB:
            for h, hn in (("0", "5 min"), ("1", "10 min"), ("2", "15 min"), ("avg", "pooled")):
                v = B[m][f"{sub}|{h}"]
                row = [{"gru": "Residual GRU", "stgcn": "Residual STGCN"}[m], sub, hn, f"{v['model']:.2f}", f"{v['persist']:.2f}", f"{v['rel_pct']:+.1f} [{v['ci'][0]:+.1f}, {v['ci'][1]:+.1f}]", f"{v['mae_model']:.2f}", f"{v['mae_persist']:.2f}", f"{v['mae_rel_pct']:+.1f} [{v['mae_ci'][0]:+.1f}, {v['mae_ci'][1]:+.1f}]"]
                md.append("| " + " | ".join(row) + " |")
                if sub in ("all", "event") or hn == "pooled": body.append(row)
    tex.insert(0, "\\begin{table}[H]\n\\caption{Clean federated models against persistence (last valid speed) on METR-LA test windows; differences in \\% with 95\\% day-block bootstrap intervals (negative = model better).}\\label{tab:strong_clean}\n\\centering\\footnotesize\n\\resizebox{\\ifdim\\width>\\textwidth \\textwidth\\else\\width\\fi}{!}{\\begin{tabular}{lllrrlrrl}\n\\toprule\nModel & Windows & Horizon & RMSE & Persist. & $\\Delta$RMSE, \\% & MAE & Persist. & $\\Delta$MAE, \\% \\\\\n\\midrule\n" + "\n".join(" & ".join(r).replace("%", "\\%") + " \\\\" for r in body) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
open("out/tables.md", "w").write("\n".join(md) + "\n"); open("out/tables.tex", "w").write("\n".join(tex))
for m, S in ALL.items():
    print("=====", m)
    for r in S: print(f"{r['attack']:8s} {r['share']:.1f} {r['method']:10s} n={r['n_seeds']} ev {r['event']['rmse']:.2f} (P {r['event']['persist']:.2f}) all {r['all']['rmse']:.2f} harm {r['event']['harm']:+.1f}/{r['all']['harm']:+.1f} viol {r['viol_attackers']} wsh {r['w_share_attackers']} {r['status']}")
