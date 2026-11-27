"""All main-grid tables of the revised paper from ../results/*.jsonl (per-horizon score).
harm = max(relative RMSE increase in events, on all windows) against the clean FedAvg mean of the same configuration; cells are median over seeds, then median (and max) over datasets.
Usage: python make_tables.py            -> table_rows.json, numbers.txt"""
import json, glob, os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", "results") + "/"
DS = ["metr_la", "pems_bay", "pemsd7m"]; K = ["rmse_event_honest", "rmse_all_honest"]
def read(pat):
    fs = sorted(glob.glob(R + pat)); assert fs, pat
    d = pd.concat([pd.read_json(x, lines=True) for x in fs], ignore_index=True); d["bad"] = d.bad.round(2); return d
def cfg_unique(d, extra=()):
    keys = ["dataset", "method", "condition", "seed", "bad", "attack", "delta", "tau"] + list(extra)
    n = int(d.duplicated(keys).sum()); assert n == 0, f"{n} duplicates on {keys}"
def harm(d, base):
    b = base.reindex(d.dataset)
    return (np.maximum(d[K[0]].values / b[K[0]].values, d[K[1]].values / b[K[1]].values) - 1) * 100
def clean_base(d): return d[(d.condition == "clean") & (d.method == "fedavg")].groupby("dataset")[K].mean()
F = read("final_[mp]*.jsonl"); cfg_unique(F); BASE = clean_base(F)
def H(d, base=BASE): d = d.copy(); d["harm"] = harm(d, base); return d
F = H(F)
def cell(d, **kw):
    for k, v in kw.items(): d = d[d[k] == v]
    d = d[d.condition == "atk"] if "condition" not in kw else d
    assert len(d), kw
    per = d.groupby("dataset").harm.median()
    return float(per.median()), float(per.max()), per
def f(x, big=False):
    if big and abs(x) >= 99.95: return f"{x:+.0f}"
    if abs(x) >= 1000: return f"{x:+.0f}"
    s = f"{x:+.1f}"; return "+0.0" if s == "+0.0" else s
def mm(d, **kw): a, b, _ = cell(d, **kw); return f"{f(a)} ({f(b)})"
def med(d, big=False, **kw): return f(cell(d, **kw)[0], big)
T = {}
NAMES = [("FedAvg", "fedavg"), ("Median", "median"), ("Trimmed mean", "trimmed"), ("Krum", "krum"), ("Bulyan", "bulyan"), ("FoolsGold", "foolsgold"), ("Norm-bounding", "normbound"), ("FLTrust", "fltrust"), ("Probe (one-sided)", "probe"), ("Probe-Trust (two-sided)", "probe2"), ("Probe-Trust + FLTrust", "probe2_fl")]
for key, sh in (("main40", .4), ("main60", .6)):
    T[key] = [[n] + [med(F, method=m, attack=a, bad=sh) for a in ["hide", "exagg", "bias", "flip", "alie", "backdoor"]] for n, m in NAMES]
# ablation of the scoring rule
AB = H(read("abl_*.jsonl")); cfg_unique(AB); R4 = H(read("rev4_[mp]*.jsonl")); cfg_unique(R4)
T["ablation"] = []
for n, src, m in [("Probe-Trust (absolute rule)", F, "probe2"), ("Same probes, cohort-relative (median/MAD)", AB, "probe2_rel"), ("FedMID-style (random inputs, relational distances)", AB, "fedmid_like"), ("FLAME-style (cosine clustering)", R4, "flame_like"), ("Krum (true share)", F, "krum")]:
    for sh in (.4, .6): T["ablation"].append([n, f"{int(sh*100)}\\%"] + [mm(src, method=m, attack=a, bad=sh) for a in ["hide", "exagg", "bias"]])
# root scenarios
RW = read("rootweak_*.jsonl")
def scen(r):
    if r.noniid: return "noniid"
    if r.root_poison: return f"poison{int(r.root_poison)}"
    if r.root_mode == "cluster": return "bias10"
    return "ctrl" if r.root_n == 10 else f"small{int(r.root_n)}"
RW["scenario"] = RW.apply(scen, axis=1); RW["attack"] = np.where(RW.condition == "clean", "none", RW.attack)
cfg_unique(RW, ["scenario"]); assert set(RW.delta) == {0.5} and set(RW.tau) == {0.1}
parts = []
for s, g in RW.groupby("scenario"): parts.append(H(g, clean_base(g)))
RW = pd.concat(parts)
SC = [("Clean root, 10 clients", "ctrl"), ("Root of 2", "small2"), ("Root of 5", "small5"), ("Biased root (one district)", "bias10"), ("Poisoned root (3 of 10)", "poison3"), ("Non-IID clients", "noniid")]
T["root"] = [[n] + [med(RW, scenario=s, attack=a, bad=.4, method=m) for a in ["hide", "bias"] for m in ["fltrust", "probe2", "probe2_fl"]] for n, s in SC]
rng = np.random.default_rng(7); pairs = []
for (s, ds, at, sh), g in RW[RW.condition == "atk"].groupby(["scenario", "dataset", "attack", "bad"]):
    p = g.pivot_table(index="seed", columns="method", values="harm")
    for m in ["probe2", "probe2_fl"]:
        dd = (p[m] - p["fltrust"]).dropna().values; bs = [np.median(rng.choice(dd, len(dd))) for _ in range(4000)]
        pairs.append(dict(scenario=s, dataset=ds, attack=at, bad=sh, method=m, med_diff_pp=float(np.median(dd)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=len(dd)))
PR = pd.DataFrame(pairs); PR.to_csv(os.path.join(HERE, "rootweak_pairs.csv"), index=False)
# adaptive
AD = H(read("adapt_*.jsonl")); cfg_unique(AD, ["collude"])
T["adaptive"] = []
for n, a, col in [("Trains on own probes, rule penalty", "adapt_unk", 0), ("Trains on the server's exact probes", "adapt_known", 0), ("Root-aware (matches cosine to root update)", "adapt_fl", 0), ("All of the above combined", "adapt_all", 0), ("Combined + collusion (identical updates)", "adapt_all", 1)]:
    for sh in (.4, .6): T["adaptive"].append([n, f"{int(sh*100)}\\%"] + [mm(AD, attack=a, collude=col, bad=sh, method=m) for m in ["fedavg", "fltrust", "probe2", "probe2_fl"]])
# attack strength
P1 = H(read("rev_P1_*.jsonl")); cfg_unique(P1, ["hide_mag"])
T["strength"] = [[n, str(mag)] + [mm(P1, attack=a, hide_mag=mag, bad=.6, method=m) for m in ["fedavg", "median", "fltrust", "probe2"]] for n, a in [("hide", "hide"), ("false congestion", "exagg"), ("bias", "bias")] for mag in (4, 8, 12)]
# misspecified ranges
T["ranges"] = []
for n, tag in [("congestion q0.5--q3, free flow q85--q99 (more extreme)", "0.5_3_85_99"), ("congestion q10--q25, free flow q40--q75 (milder)", "10_25_40_75")]:
    d = H(read(f"rev_P2_*_{tag}.jsonl")); cfg_unique(d)
    T["ranges"].append([n] + [mm(d, attack=a, bad=sh) for a, sh in [("hide", .4), ("hide", .6), ("exagg", .6), ("bias", .6)]])
# probe-training attackers
Q1 = H(read("rev2_Q1_*.jsonl")); cfg_unique(Q1, ["lam"])
T["ownprobes"] = [[n, str(l)] + [mm(Q1, attack=a, lam=l, bad=.6, method=m) for m in ["fedavg", "fltrust", "probe2", "probe2_fl"]] for n, a in [("same family as server", "adapt_unk"), ("different family", "adapt_gen")] for l in (0, 5, 20)]
Q2 = H(read("rev2_Q2_*.jsonl")); cfg_unique(Q2)
T["further"] = [[n, f"{int(sh*100)}\\%"] + [med(Q2, True, attack=a, bad=sh, method=m) for m in ["fedavg", "median", "krum", "fltrust", "probe2", "probe2_fl"]] for n, a in [("Fang et al.", "fang"), ("Scale-up \\ensuremath{\\times}10", "scaleup"), ("Noise", "noise")] for sh in (.4, .6)]
# Zeno++-style and FLAME
T["zeno"] = [[n] + [med(src, True, method=m, attack=a, bad=.6) for a in ["hide", "exagg", "bias", "flip", "alie"]] for n, src, m in [("Zeno++-style (our simplification)", R4, "zenopp"), ("FLAME with noise (our reimplementation)", R4, "flame_full"), ("FLAME-like, no noise", R4, "flame_like"), ("FLTrust", F, "fltrust"), ("Probe-Trust", F, "probe2")]]
# k sweep
Q3 = H(read("rev3_Q3_*.jsonl")); cfg_unique(Q3, ["aware_k"])
T["ksweep"] = [[n, mn] + [med(Q3, True, attack=a, aware_k=k, bad=.6, method=m) for k in (4, 8, 16, 48)] for n, a in [("exact server probes", "adapt_known"), ("own probes", "adapt_unk"), ("generic probes", "adapt_gen")] for mn, m in [("FedAvg", "fedavg"), ("FLTrust", "fltrust"), ("Probe-Trust", "probe2"), ("Probe-Trust + FLTrust", "probe2_fl")]]
# non-IID and architectures (own clean base per configuration)
CONDS = [("Strong non-IID", "rev3_N_*.jsonl"), ("Transformer", "rev3_A_tf_*.jsonl"), ("MLP", "rev3_A_mlp_*.jsonl"), ("Graph-augmented GRU", "rev5_G_*.jsonl")]
T["arch"] = []; CC = {}
for n, pat in CONDS:
    d = read(pat); cfg_unique(d); d = H(d, clean_base(d))
    c = d[d.condition == "clean"].groupby(["method", "dataset"]).harm.median().groupby("method").median(); CC[n] = c.round(2).to_dict()
    for an, a in [("hide", "hide"), ("false cong.", "exagg"), ("bias", "bias")]:
        for sh in (.4, .6): T["arch"].append([n, an, f"{int(sh*100)}\\%"] + [med(d, True, attack=a, bad=sh, method=m) for m in ["fedavg", "median", "krum", "fltrust", "probe2", "probe2_fl"]])
# public-history probes
SM = read("same_[mp]*.jsonl")
sbase = clean_base(SM); SM = H(SM, sbase)
cfg_unique(SM, ["aware_k", "lam"])
T["public"] = []
for n, a, src in [("hide", "hide", F), ("false congestion", "exagg", F), ("bias", "bias", F), ("adaptive, exact probes", "adapt_known", Q3), ("adaptive, generic probes", "adapt_gen", Q3)]:
    fa = med(SM, attack=a, bad=.6, method="fedavg")
    syn = med(src, attack=a, bad=.6, method="probe2") if src is F else med(Q3, attack=a, aware_k=8, bad=.6, method="probe2")
    T["public"].append([n, fa, syn, mm(SM, attack=a, bad=.6, method="probe2"), med(SM, attack=a, bad=.6, method="probe2_fl")])
# solar
S = read("rev6_S_solar.jsonl"); cfg_unique(S); S = H(S, clean_base(S))
T["solar"] = [[n, f"{int(sh*100)}\\%"] + [med(S, True, attack=a, bad=sh, method=m) for m in ["fedavg", "median", "krum", "fltrust", "probe2", "probe2_fl"]] for n, a in [("hide (low output)", "hide"), ("false drop (high output)", "exagg"), ("bias", "bias")] for sh in (.4, .6)]
# sensitivity
SN = read("sens_[mp]*.jsonl"); cfg_unique(SN); SCl = read("sensclean_*.jsonl"); cfg_unique(SCl)
main = F[(F.method == "probe2") & F.attack.isin(["hide", "exagg", "bias"]) & F.bad.isin([.4, .6]) & (F.condition == "atk")]
S2 = H(SN); S2 = pd.concat([S2, main])
mc = F[(F.method == "probe2") & (F.condition == "clean")]; SCl = pd.concat([H(SCl), mc])
T["sens"] = []
for dl, tu in [(0.25, 0.1), (0.5, 0.05), (0.5, 0.1), (0.5, 0.2), (1.0, 0.1), (1.0, 0.05)]:
    row = [str(dl), str(tu)]
    for sh in (.4, .6):
        g = S2[(S2.delta == dl) & (S2.tau == tu) & (S2.bad == sh) & (S2.condition == "atk")]
        per = g.groupby(["attack", "dataset"]).harm.median(); assert len(per) == 9, (dl, tu, sh, len(per))
        row.append(f"{f(per.median())} ({f(per.max())})")
    c = SCl[(SCl.delta == dl) & (SCl.tau == tu)]; row.append(f"{c.harm.mean():+.2f}"); T["sens"].append(row)
# RMSE table
def rm(m, cond, sh, ds):
    d = F[(F.dataset == ds) & (F.method == m) & (F.condition == cond)]
    if cond == "atk": d = d[(d.attack == "hide") & (d.bad == sh)]
    return float(d.rmse_event_honest.median())
T["rmse"] = {ds: [round(rm(m, c, s, ds), 2) for m, c, s in [("fedavg", "clean", .2), ("fedavg", "atk", .4), ("fedavg", "atk", .6), ("probe2", "atk", .6), ("krum", "atk", .6)]] for ds in DS}
# new: zero-sum (cancellation) attack and gated adversaries
Z = H(read("zs_*.jsonl")); cfg_unique(Z, ["hide_mag"])
T["zerosum"] = [[str(int(g)), f"{int(sh*100)}\\%"] + [mm(Z, hide_mag=g, bad=sh, method=m) for m in ["fedavg", "median", "fltrust", "probe2", "probe2_fl"]] for g in sorted(Z.hide_mag.unique()) for sh in (.2, .4, .6)]
GT = []
for lab, pat in [("foreign", "gate_[mp]e[mt]*.jsonl"), ("knows", "gate_knows_*.jsonl"), ("perfect", "gate_perfect_*.jsonl"), ("foreign, public probes", "gatesame_[mp]e[mt]*.jsonl"), ("knows, public probes", "gatesame_knows_*.jsonl")]:
    d = H(read(pat)); cfg_unique(d)
    for an, a in [("hide", "gate_hide"), ("false cong.", "gate_exagg"), ("bias", "gate_bias")]:
        for sh in (.4, .6): GT.append([lab, an, f"{int(sh*100)}\\%"] + [mm(d, attack=a, bad=sh, method=m) for m in ["fedavg", "fltrust", "probe2", "probe2_fl"]])
T["gate"] = GT
json.dump(T, open(os.path.join(HERE, "table_rows.json"), "w"), indent=0)

# ---- numbers used in the text ----
out = []
P = out.append
for k, v in T.items():
    P(f"\n== {k}")
    if isinstance(v, dict): [P(f"{a}: {b}") for a, b in v.items()]
    else: [P(" | ".join(r)) for r in v]
P("\n== per-dataset medians, final grid")
for m in ["probe2", "probe2_fl", "fltrust", "krum", "probe"]:
    for sh in (.4, .6):
        for a in ["hide", "exagg", "bias", "flip", "alie", "backdoor"]:
            _, _, per = cell(F, method=m, attack=a, bad=sh); P(f"{m} {int(sh*100)} {a}: " + " ".join(f"{per[x]:+.1f}" for x in DS))
P("\n== H1: per-dataset median harm <=10 for hide/exagg/bias, shares .2 .4 .6, probe2")
worst = max((cell(F, method="probe2", attack=a, bad=s)[1], a, s) for a in ["hide", "exagg", "bias"] for s in (.2, .4, .6)); P(f"worst {worst}")
P("H2: one-sided probe max over datasets " + str({a: round(cell(F, method='probe', attack=a, bad=.6)[0], 1) for a in ['hide', 'exagg', 'bias', 'flip']}))
P("clean cost (mean harm of clean runs): " + str(F[F.condition == "clean"].groupby("method").harm.mean().round(2).to_dict()))
P("backdoor shift: " + str(F[(F.attack == "backdoor") & (F.condition == "atk")].groupby(["method", "bad"]).bd_shift.median().round(1).unstack().to_dict("index")))
P("AUC hide: " + str(F[(F.attack == "hide") & (F.condition == "atk") & F.method.isin(["probe2", "krum"])].groupby(["method", "bad"]).auc_attackers.mean().round(3).to_dict()))
P("clean cost per condition: " + str(CC))
for nm, d in [("solar", S), ("public", SM)]:
    P(f"clean cost {nm}: " + str(d[d.condition == "clean"].groupby("method").harm.median().round(2).to_dict()))
P("solar AUC probe2: " + str(S[(S.condition == "atk") & (S.method == "probe2")].groupby(["attack", "bad"]).auc_attackers.mean().round(2).to_dict()))
P("\n== H3: cells (scenario x share) with CI below 0 in >=2 of 3 datasets")
for m in ["probe2", "probe2_fl"]:
    for at in ["hide", "bias", "exagg", "flip"]:
        q = PR[(PR.method == m) & (PR.attack == at)]
        c = q.assign(b=q.hi < 0, w=q.lo > 0).groupby(["scenario", "bad"])[["b", "w"]].sum()
        P(f"{m} {at}: better {int((c.b>=2).sum())}/{len(c)}, worse {int((c.w>=2).sum())}/{len(c)}; median diff range {q.med_diff_pp.min():+.1f}..{q.med_diff_pp.max():+.1f}")
P("root, 60%: ")
for n, s in SC: P(n + " " + " ".join(f"{a}:{m}:{med(RW, scenario=s, attack=a, bad=.6, method=m)}" for a in ['hide', 'exagg', 'bias', 'flip'] for m in ['fltrust', 'probe2', 'probe2_fl']))
P("\n== P3 minmax")
P3 = H(read("rev_P3_*.jsonl"))
for sh in (.4, .6): P(f"{sh} " + " ".join(f"{m}:{mm(P3, bad=sh, method=m)}" for m in ["fedavg", "median", "krum", "fltrust", "probe2", "probe2_fl"]))
P("\n== P4, 20 seeds at 60%")
P4 = H(read("rev_P4_*.jsonl"))
cols = ["dataset", "method", "attack", "seed", "harm"]
allr = pd.concat([x[(x.condition == "atk") & (x.bad == .6) & x.attack.isin(["hide", "exagg", "bias"]) & x.method.isin(["fedavg", "median", "fltrust", "probe2", "probe2_rel"])][cols] for x in (P4, AB, F)])
assert not allr.duplicated(["dataset", "method", "attack", "seed"]).any()
rng = np.random.default_rng(11)
for a in ["hide", "exagg", "bias"]:
    q = allr[allr.attack == a]; per = q.groupby(["method", "dataset"]).harm.median().groupby("method").median()
    P(f"{a} n_seeds={q.seed.nunique()} " + str(per.round(1).to_dict()))
    piv = q.pivot_table(index=["dataset", "seed"], columns="method", values="harm")
    for o in ["fltrust", "probe2_rel", "median"]:
        dd = (piv["probe2"] - piv[o]).dropna().values; v = [np.median(rng.choice(dd, len(dd))) for _ in range(4000)]
        P(f"  probe2-{o}: {np.median(dd):+.1f} [{np.percentile(v,2.5):+.1f}; {np.percentile(v,97.5):+.1f}] n={len(dd)}")
P("\n== ksweep worst probe2 over attackers,k,shares (dataset medians)")
P(str(max((cell(Q3, attack=a, aware_k=k, bad=s, method='probe2')[1], a, k, s) for a in ['adapt_known', 'adapt_unk', 'adapt_gen'] for k in (4, 8, 16, 48) for s in (.4, .6))))
open(os.path.join(HERE, "numbers.txt"), "w").write("\n".join(out) + "\n"); print("ok", len(out))
