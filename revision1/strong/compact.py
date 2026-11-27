import json
S = json.load(open("out/summary_stgcn.json")); R = ["fedavg", "median", "krum", "fltrust", "fltrust_c", "probe2", "probe2_fl"]
H = ["FedAvg", "Median", "Krum", "FLTrust", "FLTrust-D", "Probe-Trust", "PT+FLTrust"]
A = {"clean": "none", "hide": "hide", "exagg": "false cong.", "bias": "bias", "zerosum": "zero-sum"}
C = {(r["attack"], r["share"], r["method"]): r for r in S}; keys = sorted({k[:2] for k in C}, key=lambda k: (list(A).index(k[0]), k[1]))
def tab(cap, lab, cell):
    rows = [" & ".join([A[a], f"{int(s*100)}\\%"] + [cell(C[(a, s, m)]) for m in R]) + " \\\\" for a, s in keys]
    return "\\begin{table}[H]\n\\caption{" + cap + "}\\label{" + lab + "}\n\\centering\\footnotesize\n\\resizebox{\\ifdim\\width>\\textwidth \\textwidth\\else\\width\\fi}{!}{\\begin{tabular}{ll" + "r" * 7 + "}\n\\toprule\n" + " & ".join(["Attack", "Share"] + H) + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"
t = tab("Residual STGCN in the cross-silo setting (METR-LA, 20 district clients, 5 seeds): RMSE on honest sensors, mph, events / all windows (median). Clean persistence: 10.97 / 5.62 mph on all sensors (on honest sensors it differs slightly between attacker draws). FLTrust: root of 10 random sensors; FLTrust-D: root of one connected 10-sensor district.", "tab:stg_rmse", lambda r: f"{r['event']['rmse']:.2f} / {r['all']['rmse']:.2f}")
t += tab("The same runs: increase of RMSE relative to the matched clean FedAvg run (same seed and honest sensors), \\%, events / all windows (median over 5 seeds).", "tab:stg_harm", lambda r: f"{r['event']['harm']:+.1f} / {r['all']['harm']:+.1f}")
open("out/tables_main.tex", "w").write(t)
