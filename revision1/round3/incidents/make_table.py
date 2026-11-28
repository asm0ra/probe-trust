"""LaTeX table (booktabs) from results/*.json. Usage: python -I make_table.py <this dir>"""
import sys, json
W = sys.argv[1]; R = json.load(open(f"{W}/results/switrs_lift.json"))["datasets"]; N = json.load(open(f"{W}/results/null.json")); P = json.load(open(f"{W}/results/prepost.json"))
B = "0.65/0.75"; cols = ("metr_la", "pemsd7m", "pems_bay")
v = lambda d, a: R[d]["analyses"][a]["definitions"][B]
ci = lambda x, k="lift_ci95_daycluster": "%.2f [%.2f, %.2f]" % (x["lift"], *x[k])
rows = [("Crashes analysed (0.5 km)", [f"{v(d,'primary_0.5km')['n']:,}" for d in cols]),
        (r"Event near crash / at control times, \%", ["%.1f / %.1f" % (100 * v(d, 'primary_0.5km')['p_case'], 100 * v(d, 'primary_0.5km')['p_control']) for d in cols]),
        ("Lift, 0.5 km (primary)", [ci(v(d, 'primary_0.5km')) for d in cols]),
        ("Lift, new episode onset", [ci(v(d, 'primary_0.5km')['new_onset']) for d in cols]),
        ("Lift, 1 km", [ci(v(d, '1km')) for d in cols]),
        ("Lift range, 9 definitions, 0.5 km", ["%.2f--%.2f" % (min(x['lift'] for x in R[d]['analyses']['primary_0.5km']['definitions'].values()), max(x['lift'] for x in R[d]['analyses']['primary_0.5km']['definitions'].values())) for d in cols]),
        ("Randomisation null, 95\\% range ($p$)", ["%.2f--%.2f (%.3f)" % (N[d]['any_event']['null_q025'], N[d]['any_event']['null_q975'], N[d]['any_event']['p_one_sided']) for d in cols]),
        (r"Lift, crash times shifted by $+7$ days", [ci(v(d, 'placebo_plus7d_0.5km')) for d in cols]),
        ("Lift, injury or fatal crashes", [ci(v(d, 'injury_or_fatal_0.5km')) for d in cols]),
        ("Lift, same travel direction", [ci(v(d, 'same_dir_0.5km')) if d != "pems_bay" else "--" for d in cols]),
        ("Lift, opposite direction", [ci(v(d, 'opposite_dir_0.5km')) if d != "pems_bay" else "--" for d in cols]),
        ("Same/opposite ratio, same crashes", ["%.2f [%.2f, %.2f]" % (N[d]['paired_0.5km']['ratio_same_over_opposite'], *N[d]['paired_0.5km']['ratio_ci95_daycluster']) if d != "pems_bay" else "--" for d in cols]),
        (r"Lift $[-120,-60)$ / $[0,60)$ min$^{*}$", ["%.2f / %.2f" % (P[d]['any_event']['lift_before'], P[d]['any_event']['lift_after']) for d in cols]),
        (r"Excess after $-$ before, points$^{*}$", ["%.1f [%.1f, %.1f]" % (100 * P[d]['any_event']['excess_after_minus_before'], *[100 * z for z in P[d]['any_event']['diff_ci95']]) for d in cols]),
        (r"Episodes with a crash nearby (placebo), \%", ["%.1f (%.1f)" % (100 * v(d, 'primary_0.5km')['share_episodes_with_crash'], 100 * v(d, 'primary_0.5km')['share_episodes_with_placebo_crash']) for d in cols])]
t = [r"\begin{tabular}{lccc}", r"\toprule", r" & METR-LA & PeMSD7(M) & PEMS-BAY \\", r"\midrule"] + [a + " & " + " & ".join(b) + r" \\" for a, b in rows] + [r"\bottomrule", r"\end{tabular}"]
open(f"{W}/results/tab_crash3.tex", "w").write("\n".join(t) + "\n"); print("\n".join(t))
