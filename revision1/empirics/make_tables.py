"""Builds LaTeX tables (results/*.json -> tables/*.tex)."""
import json
from pathlib import Path
H = Path(__file__).parent; R = H / "results"; T = H / "tables"; T.mkdir(exist_ok=True)
J = lambda n: json.loads((R / n).read_text())
V, E, P, Tm, HS, K, I = J("violations.json"), J("events.json"), J("proposition.json"), J("timing.json"), J("harm_small.json"), J("honest_ess.json"), J("incidents.json")
DS = ("metr_la", "pems_bay", "pemsd7m"); N = {"metr_la": "METR-LA", "pems_bay": "PEMS-BAY", "pemsd7m": "PeMSD7(M)"}


def table(name, caption, label, cols, rows, note=""):
    body = "\n".join(" & ".join(map(str, r)) + r" \\" for r in rows)
    s = ("\\begin{table}[H]\n\\caption{%s\\label{%s}}\n\\centering\\footnotesize\n\\resizebox{\\ifdim\\width>\\textwidth \\textwidth\\else\\width\\fi}{!}{\\begin{tabular}{l%s}\n\\toprule\n%s \\\\\n\\midrule\n%s\n\\bottomrule\n\\end{tabular}}\n" % (caption, label, "c" * (len(cols) - 1), " & ".join(cols), body))
    if note: s += "\\\\[2pt]{\\footnotesize %s}\n" % note
    (T / name).write_text(s + "\\end{table}\n")


pc = lambda x, d=1: f"{100 * x:.{d}f}"
rows = []
for ds in DS:
    for sn, lab in (("quantile", "quantile"), ("fixed_mph", "fixed mph")):
        o = V[ds]["schemes"][sn]["oracle"]["test"]
        for k, kl in (("c", "congestion"), ("f", "free flow")):
            s = o[k]; rows.append([N[ds], lab, kl, f"{s['n']:,}", pc(s["frac_any"]), "/".join(pc(x) for x in s["frac_by_horizon"]), f"{s['mean_excess_mph']:.2f}", f"{s['mean_excess_if_hit_mph']:.2f}", f"{s['window_excess_mph']['p99']:.1f}",
                                   f"{o['oracle_weight']:.2f}" if k == "c" else "", f"{o['per_sensor']['weight']['p5']:.3f}/{o['per_sensor']['weight']['p50']:.2f}/{o['per_sensor']['weight']['p95']:.2f}" if k == "c" else ""])
table("tab_real_violations.tex", "Violations of the probe rule by real test-set traffic transitions (the true next three speeds, i.e. a clairvoyant forecaster). Windows are selected by the last input speed in the probe range.", "tab:realviol",
      ["Dataset", "Ranges", "Side", "Windows", "Any step, \\%", "Steps 1/2/3, \\%", "Mean excess, mph", "If violated, mph", "p99, mph", "Weight of $v_{\\mathrm{real}}$", "Per-sensor weight p5/p50/p95"], rows,
      "Quantile ranges use $\\delta=0.5\\sigma$, $\\tau=0.1\\sigma$; fixed ranges are 10--35 and 60--70 mph with $\\delta=5$ mph, $\\tau=1$ mph. $v_{\\mathrm{real}}$ is the sum of the mean excess of the two sides.")
rows = []
for ds in DS:
    for key in V[ds]["honest_models"]:
        h = V[ds]["honest_models"][key]["quantile"]; reg, c = key.split("|")
        f = lambda w: f"{w['p1']:.2f}/{w['p5']:.2f}/{w['p50']:.2f}/{w['p95']:.2f}"
        ess = K[f"{ds}|quantile|{reg}|{'clean' if c == 'no attack' else 'atk'}"]["honest_ess_fraction"]
        rows.append([N[ds], "IID" if reg == "iid" else "non-IID", c.replace("%", "\\%"), f(h["probe_weight"]), pc(h["probe_weight"]["frac_below_0_5"]), f(h["real_common_weight"]), pc(h["real_common_weight"]["frac_below_0_5"]), f(h["real_own_weight"]), f"{ess:.3f}"])
table("tab_honest_weights.tex", "False-positive weights of honest clients (final-round submitted GRU models, three seeds pooled; $w=\\exp(-v/\\tau)$, $\\tau=0.1\\sigma$).", "tab:fpweights",
      ["Dataset", "Data", "Run", "Synthetic probes p1/p5/p50/p95", "$w<0.5$, \\%", "Common real windows p1/p5/p50/p95", "$w<0.5$, \\%", "Own-sensor real windows p1/p5/p50/p95", "Honest ESS fraction"], rows,
      "ESS fraction: $(\\sum w)^2/(n\\sum w^2)$ over honest clients with probe weights (1 = equal weighting).")
rows = []
for ds in DS:
    q, f_ = V[ds]["schemes"]["quantile"]["params"], V[ds]["schemes"]["fixed_mph"]["params"]
    for lab, s in (("quantile", q), ("fixed mph", f_)):
        cov = s["coverage_train_percentiles"]
        hq = "quantile" if lab == "quantile" else "fixed_mph"; hm = V[ds]["honest_models"]["iid|hide 60%"][hq]
        pre = "quantile" if lab == "quantile" else "fixed_mph"
        g = lambda a, m="probe2": HS[ds].get(f"{pre}|iid|{m}|{a}")
        rows.append([N[ds], lab, f"{s['c'][0]:.1f}--{s['c'][1]:.1f} ({cov['c'][0]:.1f}--{cov['c'][1]:.1f})", f"{s['f'][0]:.1f}--{s['f'][1]:.1f} ({cov['f'][0]:.1f}--{cov['f'][1]:.1f})", f"{s['noise']:.2f}", f"{s['delta']:.2f}/{s['tau']:.2f}",
                     f"{hm['probe_weight']['p5']:.2f}/{hm['probe_weight']['p50']:.2f}", f"{K[f'{ds}|{hq}|iid|atk']['honest_ess_fraction']:.2f}", f"{g('hide 60%')['auc_attackers']:.3f}",
                     f"{g('no attack')['harm_median']:+.1f}", f"{g('hide 60%')['harm_median']:+.1f}", f"{g('exagg 60%')['harm_median']:+.1f}"])
table("tab_fixed_probes.tex", "Probes from pooled training quantiles versus fixed speed-limit-based ranges (local runs, IID, 60\\% attackers, three seeds).", "tab:fixedprobes",
      ["Dataset", "Probes", "Congestion, mph (percentiles)", "Free flow, mph (percentiles)", "Noise", "$\\delta/\\tau$, mph", "Honest $w$ p5/p50", "ESS", "AUC hide", "Harm clean, \\%", "Harm hide, \\%", "Harm false cong., \\%"], rows,
      "Harm is the median over seeds relative to attack-free FedAvg of the same seed on the same honest nodes. AUC is computed from training-time weights (second half of rounds).")
rows = []
for key in E["metr_la"]["definitions"]:
    r = [key.replace("0.", "").replace("/", "\\%/") + "\\%" + (" (base)" if key == "0.65/0.75" else "")]
    for ds in DS:
        d = E[ds]["definitions"][key]; r += [f"{d['share_test_pct']:.2f}", f"{d['jaccard_with_base_test']:.2f}", f"{E[ds]['harm']['fedavg|hide 60%'][key]['harm_pct']:.0f}", f"{E[ds]['harm']['probe2|hide 60%'][key]['harm_pct']:.1f}"]
    rows.append(r)
table("tab_event_sensitivity.tex", "Sensitivity to the event definition (node threshold/neighbour threshold). For each dataset: event share of test node-times (\\%), Jaccard overlap with the base definition, harm (\\%) of FedAvg and Probe-Trust under hide with 60\\% attackers (median of three seeds).", "tab:eventsens",
      ["Thresholds"] + [f"{N[ds]} {c}" for ds in DS for c in ("share", "J", "FedAvg", "PT")], rows)
rows = []
for ds in DS:
    ph = E[ds]["phases"]
    for k in ph["fedavg|clean"]:
        c = ph["fedavg|clean"][k]
        rows.append([N[ds], k.replace("%", "\\%").replace("_", "\\_"), f"{int(c['n_windows']):,}", f"{c['persistence_rmse']:.2f} ({c['persistence_bias']:+.1f})", f"{c['rmse']:.2f} ({c['bias']:+.1f})"] + [f"{ph[m][k]['rmse']:.2f} ({ph[m][k]['harm_pct']:+.1f}\\%)" for m in ("probe2|clean", "fedavg|hide 60%", "probe2|hide 60%")])
table("tab_onset_recovery.tex", "Error by congestion phase (base event definition): RMSE in mph; in brackets the bias (first two columns) or the change relative to clean FedAvg on the same honest nodes.", "tab:phases",
      ["Dataset", "Phase", "Windows", "Persistence", "FedAvg clean", "PT clean", "FedAvg hide 60\\%", "PT hide 60\\%"], rows, "Window count refers to the attack-free evaluation (all nodes); attacked-run columns use the honest nodes of each seed (medians over three seeds).")
rows = []
for k, v in I["radius"]["0.5 km"]["definitions"].items():
    w = I["radius"]["1.0 km"]["definitions"][k]
    f = lambda x: [pc(x["p_event_near_crash"]), pc(x["p_event_matched_control"]), f"{x['lift']:.2f} [{x['lift_ci95'][0]:.2f}, {x['lift_ci95'][1]:.2f}]"]
    rows.append([k.replace("0.", "").replace("/", "\\%/") + "\\%"] + f(v) + f(w) + [f"{pc(v['share_episodes_with_crash'])} ({pc(v['share_episodes_with_placebo_crash'])})"])
table("tab_crash_validation.tex", "Speed-based events versus public crash records (CCRS, PEMS-BAY, January--June 2017): share of crashes with an event at a nearby sensor within $[-15,+60]$ min, the same at matched control times (same sensors, weekday and time, other weeks), and their ratio (95\\% bootstrap interval).", "tab:crash",
      ["Thresholds", "0.5 km: crash \\%", "control \\%", "lift", "1 km: crash \\%", "control \\%", "lift", "Episodes with crash, 0.5 km, \\% (placebo)"], rows,
      f"{I['radius']['0.5 km']['definitions']['0.65/0.75']['n_crashes']} crashes within 0.5 km and {I['radius']['1.0 km']['definitions']['0.65/0.75']['n_crashes']} within 1 km of a sensor. Travel direction is not matched; crashes are only a subset of incidents.")
rows = []
for ds in DS:
    for side, S in P[ds]["sides"].items():
        for g, G in S["groups"].items():
            b = G["bounds"]; a = "attackers" if g.startswith("attackers") else "honest"
            rows.append([N[ds], "congestion" if side.startswith("hide") else "free flow", a, f"{S['W1']['euclidean']['A']:.1f} ({S['W1']['euclidean']['floor_testA_vs_testA']:.1f})", f"{G['L']['g_l2']['p50']:.2f}/{G['L']['g_l2']['p100']:.2f}", f"{G['L']['f_l2']['p50']:.2f}/{G['L']['f_l2']['p100']:.2f}",
                         f"{b['paper (L_f+1) W1, l2']['s_breakeven_mph']['p50']:.0f}", f"{b['tighter L_g W1, l2']['s_breakeven_mph']['p50']:.0f}", f"{G['v_side_mph']['p50']:.2f}", f"{G['violation_on_A_mph']['p50']:.2f}"])
table("tab_proposition.tex", "Empirical quantities of the proposition (inputs: 12 speeds in mph, Euclidean metric). $W_1$ between the 96 probes and 960 attacked real test windows (in brackets: $W_1$ between two real samples of that size). $L$: median/maximum over clients of the largest sampled gradient norm. $s^*=\\delta+$ slack: smallest mean shift for which the bound says anything (attack shift: 25 mph).", "tab:prop",
      ["Dataset", "Side", "Clients", "$W_1$, mph", "$L_g$ med/max", "$L_f$ med/max", "$s^*$ with $(L_f{+}1)W_1$", "$s^*$ with $L_gW_1$", "Probe violation, mph", "Violation on A, mph"], rows)
rows = []
S = Tm["scoring"]
for n in ("1", "207", "228", "325", "1000", "10000"):
    g = S["gpu"][n]["batched_chunk256"]
    rows.append([f"{int(n):,}", f"{S['cpu_1threads'][n]['loop_nnGRU']['median_s']:.4f}", f"{S['cpu_16threads'][n]['batched_chunk256']['median_s']:.4f}", f"{g['median_s']:.3f}", f"{g['gpu_peak_scoring_MB']:.0f}",
                 f"{Tm['local_training_one_client']['cpu_1threads']['median_s'] * int(n):.1f}", f"{int(n) * 14220 / 1e6:.1f}"])
table("tab_cost.tex", "Measured server cost of Probe-Trust scoring (192 probe windows per submitted model, including weighted aggregation in the batched columns); median wall-clock seconds per round.", "tab:cost",
      ["Clients", "CPU, 1 thread, one by one, s", "CPU, 16 threads, batched, s", "GPU, batched (256), s", "GPU peak memory, MB", "Local training, all clients on one core, s$^{a}$", "Submitted parameters, MB"], rows,
      f"AMD Ryzen 9 9950X3D, AMD RX 9070 XT (ROCm), shared desktop under background load. $^{{a}}$Number of clients times the measured {1000 * Tm['local_training_one_client']['cpu_1threads']['median_s']:.1f} ms of one client's 20 Adam steps (batch 64) on one core; in a real federation this is spent in parallel on the clients.")
print(sorted(p.name for p in T.iterdir()))
