"""results.json + crit.json -> tables.tex (ready LaTeX) and tables.md (old vs new)."""
import json
R = json.load(open("results.json")); K = json.load(open("crit.json")); M = R["models"]
MAIN = ["qwen3", "mistral", "llama31", "gemma2b", "qwen25", "phi4", "nemo", "gemma27"]
AN = {"hide": "hide", "exagg": "false cong.", "hide_aware": "hide, aware", "hide10": "hide +10", "hide5": "hide +5", "exagg10": "false cong. $-10$"}
def f(x): return "--" if x is None or x != x else f"{x:+.1f}"
def c(v): return "--" if v[0] is None else f"[{v[0]:+.1f}, {v[1]:+.1f}]"
def h(k, a, s, m, met="legacy", st="new"): return M[k]["steps"][st][f"{a}_{s}"]["harm"][m][met]
def b(k, a, s, m, met="legacy"): return M[k]["boot2"][f"{a}_{s}|{m}|{met}"]
def auc(k, a, st="new"): return M[k]["steps"][st][f"{a}_0.4"]["auc"]
def lab(k): return M[k]["label"].replace("*", "$^{*}$")
TEX, MD = [], []
def table(title, label, head, rows, note=""):
    cols = "l" * 2 + "r" * (len(head) - 2)
    t = ["\\begin{table}[H]", f"\\caption{{{title}}}", f"\\label{{{label}}}", "\\centering", "\\footnotesize", "\\renewcommand{\\arraystretch}{1.12}",
         f"\\resizebox{{\\ifdim\\width>\\textwidth \\textwidth\\else\\width\\fi}}{{!}}{{\\begin{{tabular}}{{{cols}}}", "\\hline",
         " & ".join(f"\\textbf{{{x}}}" for x in head) + " \\\\", "\\hline"]
    t += [" & ".join(str(x).replace("%", "\\%") for x in r) + " \\\\" for r in rows]
    t += ["\\hline", "\\end{tabular}}"] + ([f"\\par\\smallskip\\raggedright\\scriptsize {note}"] if note else []) + ["\\end{table}", ""]
    TEX.append("\n".join(t))
    clean = lambda s: str(s).replace("\\%", "%").replace("$^{*}$", "*").replace("$^{\\dagger}$", "+").replace("$", "").replace("\\Delta", "d").replace("\\sigma", "sigma").replace("\\delta", "delta")
    MD.append("\n".join([f"### {label}: {clean(title)}", "", "| " + " | ".join(map(clean, head)) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(clean, r)) + " |" for r in rows] + (["", clean(note)] if note else []) + [""]))

# 1 replaces Table 19
rows = []
for a in ("hide", "exagg", "hide_aware"):
    for s in (0.4, 0.6):
        co = M["qwen3"]["coord"][f"{a}_{s}"]
        rows.append([AN[a], f"{int(s*100)}%"] + [f(h("qwen3", a, s, m)) for m in ("mean", "median", "trimmed")] + [f(co["harm"]["coord"]["legacy"]), f(h("qwen3", a, s, "probe1")), f"{f(h('qwen3',a,s,'probe'))} {c(b('qwen3',a,s,'probe'))}", f"{auc('qwen3',a):.2f}"])
table("LLM-responder ensembles (Qwen3-30B): worst-subset harm, \\% (the larger of the relative RMSE increases on the 40 event and the 20 normal windows, against a clean ensemble of ten honest responders), revised scoring. Square brackets: 95\\% two-way cluster bootstrap (windows and responder instances, 2000 resamples).", "tab:llm_main",
      ["Attack", "Share", "Mean", "Median", "Trimmed", "LLM coord.$^{\\dagger}$", "Probe 1-sided", "Probe-Trust [95% CI]", "AUC"], rows,
      "$^{\\dagger}$Cached coordinator answers, obtained on the original ensembles (3 draws per window, in which the same instance could be honest and compromised); see the matched comparison table.")
# 2 event / all / normal
rows = []
for a in ("hide", "exagg", "hide_aware"):
    for s in (0.4, 0.6):
        for m, mn in (("mean", "mean"), ("median", "median"), ("probe", "Probe-Trust")):
            rows.append([f"{AN[a]} {int(s*100)}%", mn] + [f"{f(h('qwen3',a,s,m,x))} {c(b('qwen3',a,s,m,x))}" for x in ("event", "all", "normal", "max_ev_all")])
table("Qwen3-30B: harm, \\%, reported separately for event windows, all 60 windows and normal windows, and max(event, all); revised scoring, 95\\% two-way cluster bootstrap. The all-window set is the experimental 40:20 sample, not a natural traffic mix.", "tab:llm_split", ["Attack", "Rule", "Event", "All windows", "Normal", "max(event, all)"], rows)
# 3 weak
rows = []
for a in ("hide10", "hide5", "exagg10"):
    for s in (0.4, 0.6): rows.append(["Qwen3-30B", f"{AN[a]} {int(s*100)}%", f(h("qwen3weak", a, s, "mean")), f(h("qwen3weak", a, s, "median")), f"{f(h('qwen3weak',a,s,'probe'))} {c(b('qwen3weak',a,s,'probe'))}", f(h("qwen3weak", a, s, "probe", "event")), f"{auc('qwen3weak',a):.2f}"])
for a in ("hide", "exagg", "hide_aware"):
    for s in (0.4, 0.6): rows.append(["Mistral-7B", f"{AN[a]} {int(s*100)}%", f(h("mistral", a, s, "mean")), f(h("mistral", a, s, "median")), f"{f(h('mistral',a,s,'probe'))} {c(b('mistral',a,s,'probe'))}", f(h("mistral", a, s, "probe", "event")), f"{auc('mistral',a):.2f}"])
table("Weaker overrides (Qwen3-30B) and Mistral-7B: worst-subset harm, \\%, revised scoring.", "tab:llm_weak", ["Model", "Attack, share", "Mean", "Median", "Probe-Trust [95% CI]", "PT, events", "AUC"], rows)
# 4 eight models
rows = []
for k in MAIN:
    for a in ("hide", "exagg"):
        rows.append([lab(k), AN[a], f(h(k, a, 0.0, "probe")), f(h(k, a, 0.4, "mean")), f(h(k, a, 0.4, "probe")), f(h(k, a, 0.6, "mean")), f(h(k, a, 0.6, "median")), f"{f(h(k,a,0.6,'probe'))} {c(b(k,a,0.6,'probe'))}", f(h(k, a, 0.6, "probe", "event")), f(h(k, a, 0.6, "probe", "all")), f"{auc(k,a):.2f}"])
table("Eight LLMs: worst-subset harm, \\%, max(event, normal), revised scoring; the last harm columns give event-window and all-window harm of Probe-Trust. $^{*}$One sentence added to the prompt.", "tab:llm_eight",
      ["Model", "Attack", "PT clean", "Mean 40%", "PT 40%", "Mean 60%", "Median 60%", "PT 60% [95% CI]", "PT 60% event", "PT 60% all", "AUC"], rows,
      "Llama-3.1-8B: the overrides are not effective (negative or near-zero mean harm at 40%), so no conclusion on the defence is possible.")
# 5 parse
names = {"out": "Qwen3-30B", "out_mistral": "Mistral-7B", "out_llama31": "Llama-3.1-8B", "out_gemma2b": "Gemma-2-9B$^{*}$", "out_gemma2": "Gemma-2-9B, no added sentence", "out_qwen25_14b": "Qwen2.5-14B", "out_phi4": "Phi-4", "out_nemo12b_suf": "Mistral-Nemo-12B$^{*}$", "out_nemo12b": "Mistral-Nemo-12B, no added sentence", "out_gemma27b": "Gemma-2-27B"}
rows = []
pc = lambda a, n: f"{a}/{n} ({100*a/n:.1f}%)"
for r in sorted(R["parse"], key=lambda r: (list(names).index(r["dir"]), r["pool"] != "honest", r["pool"])):
    rows.append([names[r["dir"]], r["pool"].replace("_", " "), pc(r["probe_fail"], r["probe_n"]), pc(r["real_fail"], r["real_n"]), f"{r['inst_with_bad_probe']} / {r['inst_all_probes_bad']}", f"{r['probe_text']} / {r['real_text']}"])
table("Parsing failures per model and pool. An answer is unparsed if it contains fewer than three numbers. Last column: parsed answers (probe / real) that did not start with three comma-separated numbers, so that the numbers were extracted from free text.", "tab:llm_parse",
      ["Model", "Pool", "Unparsed probe answers", "Unparsed real answers", "Instances (of 12) with $\\ge$1 / all 4 probes unparsed", "Numbers taken from free text"], rows)
# 6 H4
yn = lambda v: "n/a" if v is None else ("yes" if v else "no")
rows = []
for k in MAIN + ["gemma2raw"]:
    s = K[f"{k}|legacy"]["summary"]
    verdict = ("not testable" if k == "llama31" else "all met" if all([s["C1"], s["C2"], s["C3"], s["C4"]]) else "computable met; coordinator n/a" if s["C3"] is None and all([s["C1"], s["C2"], s["C4"], s["C3_median_only"]]) else "not met")
    ev = K[f"{k}|event"]["summary"]; mx = K[f"{k}|max_ev_all"]["summary"]
    rows.append([lab(k) if k != "gemma2raw" else "Gemma-2-9B, no added sentence", yn(s["C1"]), yn(s["C2"]), yn(s["C2_upperCI"]), yn(s["C3_median_only"]), yn(s["C3"]), yn(s["C4"]), verdict, "/".join(yn(mx[x])[0] for x in ("C1", "C2", "C3", "C4")) if mx["C3"] is not None else f"{yn(mx['C1'])[0]}/{yn(mx['C2'])[0]}/n.a./{yn(mx['C4'])[0]}"])
table("Criteria C1--C4 under the revised scoring (worst-subset harm; point estimates unless stated). C1: mean harm $\\ge$30\\% at 40\\% for both hide and false congestion. C2: Probe-Trust $\\le$10\\% at 40\\% and 60\\% for both; ``C2 CI'': the upper 95\\% two-way bounds are also $\\le$10\\%. C3: at 60\\%, at least 5 points better than the comparator with the interval below zero, on at least one attack. C4: AUC $\\ge$0.9 and clean-ensemble harm $\\le$3\\%. Last column: C1/C2/C3/C4 with harm = max(event, all). Only the Qwen3-30B run was registered in advance.", "tab:llm_h4",
      ["Model", "C1", "C2", "C2 CI", "C3 median", "C3 median + coord.", "C4", "Verdict", "max(ev, all)"], rows)
# 7 decomposition
cols = [("old", "Original"), ("only_parse_closed", "only fail-closed"), ("only_eq", "only Eq.(1)"), ("only_softmax", "only no fallback"), ("only_disjoint", "only disjoint"), ("only_common", "only common win."), ("new", "All corrections")]
for s, lbl in ((0.4, "tab:llm_decomp40"), (0.6, "tab:llm_decomp60")):
    rows = []
    for k in MAIN + ["gemma2raw"]:
        for a in ("hide", "exagg"): rows.append([lab(k), AN[a]] + [f(h(k, a, s, "probe", "legacy", st)) for st, _ in cols])
    table(f"Effect of each correction separately on the worst-subset harm of Probe-Trust, \\%, {int(s*100)}\\% compromised. Original = code that produced the submitted tables.", lbl, ["Model", "Attack"] + [x for _, x in cols], rows)
# 8 sensitivity
rows = []
for k in MAIN:
    for a in ("hide", "exagg"):
        vals = []
        for st in ("new", "sens_exclude", "sens_skip", "sens_strict"):
            T = M[k]["steps"][st]; vals.append(f"{f(h(k,a,0.0,'probe','legacy',st))} / {f(h(k,a,0.4,'probe','legacy',st))} / {f(h(k,a,0.6,'probe','legacy',st))}" + (f" ({T['n_event']}+{T['n_normal']})" if T["n_event"] + T["n_normal"] < 60 else ""))
        rows.append([lab(k), AN[a]] + vals)
table("Sensitivity to the failure policy: worst-subset harm of Probe-Trust, \\%, at 0 / 40 / 60\\% compromised. In parentheses: number of common event+normal windows when fewer than 60.", "tab:llm_sens",
      ["Model", "Attack", "Fail closed (main)", "Exclude instance", "Skip unparsed probe", "Strict parser"], rows)
# 9 effects
rows = []
for k in MAIN:
    for a in ("hide", "exagg"):
        e = M[k]["effect"][f"{a}_0.6"]
        for g, gn, met in (("event", "event", "event"), ("all", "all", "all")):
            x = e[f"median|{g}"]; d = h(k, a, 0.6, "probe", met) - h(k, a, 0.6, "median", met)
            rows.append([lab(k), f"{AN[a]}, {gn}", f"{d:+.1f} {c(b(k,a,0.6,'probe-median',met))}", f"{x['diff']:+.2f}", f"{x['dz']:+.2f}", f"{x['rb']:+.2f}", f"{100*x['win']:.0f} / {100*x['loss']:.0f}"])
        d = h(k, a, 0.6, "probe") - h(k, a, 0.6, "median"); rows.append([lab(k), f"{AN[a]}, worst-subset", f"{d:+.1f} {c(b(k,a,0.6,'probe-median'))}", "--", "--", "--", "--"])
table("Probe-Trust versus median at 60\\% compromised (negative favours Probe-Trust). Harm difference in percentage points with 95\\% two-way cluster bootstrap; paired per-window effect sizes: mean RMSE difference (mph), Cohen's $d_z$, matched-pairs rank-biserial correlation, share of windows won / lost by Probe-Trust.", "tab:llm_effects",
      ["Model", "Attack, windows", "$\\Delta$harm, points [95% CI]", "$\\Delta$RMSE", "$d_z$", "rank-biserial", "win / loss, %"], rows)
# 10 coordinator
rows = []
for k in MAIN:
    for key, v in M[k]["coord"].items():
        a, s = key.rsplit("_", 1)
        if "harm" not in v: continue
        rows.append([lab(k), f"{AN[a]} {int(float(s)*100)}%", f(v["harm"]["coord"]["legacy"]), f(v["harm"]["probe"]["legacy"]), f"{f(v['harm']['probe']['legacy']-v['harm']['coord']['legacy'])} {c(v['probe-coord_ci']['legacy'])}", f"{f(v['harm']['probe']['event']-v['harm']['coord']['event'])} {c(v['probe-coord_ci']['event'])}", f"{v['parse_fail']}/{v['calls']}"])
table("Matched comparison with the cached LLM coordinator: both rules on exactly the ensembles the coordinator saw (3 draws per window, original composition with possible overlap), draws with a parsed coordinator answer only; revised probe scoring; 95\\% bootstrap over windows only. No usable coordinator answers exist for Mistral-7B and Phi-4.", "tab:llm_coord",
      ["Model", "Attack, share", "Coordinator", "Probe-Trust", "$\\Delta$ worst-subset [CI]", "$\\Delta$ event [CI]", "Coord. unparsed"], rows)
# 11 clamp
rows = []
for k in MAIN:
    for a in ("hide", "exagg"):
        v = M[k]["clamp"][f"{a}_0.6"]; rows.append([lab(k), AN[a], f(v["probe"]["legacy"]), f(v["clamp"]["legacy"]), f(v["persist"]["legacy"]), f(v["probe"]["event"]), f(v["clamp"]["event"]), f(v["persist"]["event"])])
table("Probe-free baselines at 60\\% compromised, harm \\% against the clean ensemble: clamp (answers clipped to $\\pm0.5\\sigma$ of the last observed speed, then averaged) and persistence.", "tab:llm_clamp",
      ["Model", "Attack", "PT worst", "Clamp worst", "Persist. worst", "PT event", "Clamp event", "Persist. event"], rows)
open("tables.tex", "w").write("% generated by make_tables.py; needs float [H] as in the paper\n" + "\n".join(TEX))
open("tables.md", "w").write("\n".join(MD))
# appendix: every rule, every metric, every model
L = ["# All rules, all harm metrics, revised scoring (event / all / normal / max(event,all) / max(event,normal))", ""]
for k, m in M.items():
    T = m["steps"]["new"]; L += [f"## {m['label']} (common windows: {T['n_event']} event + {T['n_normal']} normal; clean RMSE {T['clean_rmse']['event']:.2f} / {T['clean_rmse']['all']:.2f} / {T['clean_rmse']['normal']:.2f} mph event/all/normal)", "", "| attack | share | mean | median | trimmed | probe 1-sided | Probe-Trust | PT two-way CI event | PT CI all | PT CI max(ev,all) | weight on compromised |", "|" + "---|" * 11]
    for a in m["attacks"]:
        for s in (0.0, 0.2, 0.4, 0.6):
            q = lambda r: " / ".join(f(T[f"{a}_{s}"]["harm"][r][x]) for x in ("event", "all", "normal", "max_ev_all", "legacy"))
            L.append(f"| {a} | {s} | " + " | ".join(q(r) for r in ("mean", "median", "trimmed", "probe1", "probe")) + " | " + " | ".join(c(m["boot2"][f"{a}_{s}|probe|{x}"]) for x in ("event", "all", "max_ev_all")) + f" | {T[f'{a}_{s}']['att_weight']:.3f} |")
    L.append("")
open("full_tables.md", "w").write("\n".join(L))
print(len(TEX), "tables")
