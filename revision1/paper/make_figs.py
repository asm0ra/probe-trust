"""Figures of the revised paper (same style as the submitted version), from make_tables outputs."""
exec(open(__file__.replace("make_figs.py","make_tables.py")).read().split("T = {}")[0])
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
COL = {"fedavg": "#6b7280", "median": "#2563a8", "trimmed": "#d9822b", "krum": "#2f8f5b", "bulyan": "#0f766e", "foolsgold": "#9d174d", "normbound": "#7c3aed", "fltrust": "#b45309", "probe": "#e8a09a", "probe2": "#c0392b", "probe2_fl": "#6d4aa8"}
LAB = {"fedavg": "FedAvg", "median": "Median", "trimmed": "Trimmed Mean", "krum": "Krum", "bulyan": "Bulyan", "foolsgold": "FoolsGold", "normbound": "Norm-bounding", "fltrust": "FLTrust", "probe": "Probe (one-sided)", "probe2": "Probe-Trust (two-sided)", "probe2_fl": "Probe-Trust + FLTrust"}
FIG = os.path.join(HERE, "figs"); os.makedirs(FIG, exist_ok=True); DN = {"metr_la": "METR-LA", "pems_bay": "PEMS-BAY", "pemsd7m": "PeMS-D7(M)"}
med = F[F.condition == "atk"].groupby(["dataset", "method", "attack", "bad"]).harm.median().reset_index(); N = {}
# Fig 2: harm vs share, hide, 3 datasets
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=False)
for ax, s in zip(axs, DS):
    for m in ["fedavg", "median", "krum", "fltrust", "probe2"]:
        y = [med[(med.dataset == s) & (med.method == m) & (med.attack == "hide") & (med.bad == b)].harm.values[0] for b in (0.2, 0.4, 0.6)]
        ax.plot([20, 40, 60], np.clip(y, -5, 300), marker="o", ms=3, lw=2.2 if m == "probe2" else 1.2, color=COL[m], label=LAB[m])
    ax.set_title(DN[s], fontsize=8); ax.set_xlabel("attacker share, %"); ax.set_xticks([20, 40, 60]); ax.grid(alpha=.25)
axs[0].set_ylabel("harm, % (clipped at 300)"); axs[0].legend(fontsize=6, frameon=False); fig.tight_layout(); fig.savefig(FIG + "/fig_hide_share.png", dpi=250); plt.close(fig)
# Fig 3: one-sided vs two-sided across attacks at 40 %
atks = ["hide", "exagg", "bias", "flip", "alie"]; ms = ["fedavg", "fltrust", "probe", "probe2", "probe2_fl"]
fig, ax = plt.subplots(figsize=(7.2, 2.6)); w = 0.16
for j, m in enumerate(ms):
    y = [med[(med.method == m) & (med.attack == at) & (med.bad == 0.4)].harm.median() for at in atks]
    ax.bar(np.arange(len(atks)) + (j - 2) * w, np.clip(y, 0, 400), w, color=COL[m], label=LAB[m])
    for i, v in enumerate(y):
        if v > 400: ax.text(i + (j - 2) * w, 405, f"{v:.0f}", ha="center", fontsize=5.5, rotation=90, va="bottom")
ax.set_xticks(range(len(atks))); ax.set_xticklabels(["hide congestion", "false congestion", "bias +25 mph", "update flip", "ALIE"]); ax.set_ylabel("harm, %\n(median over 3 datasets, clipped at 400)"); ax.set_ylim(0, 520); ax.legend(fontsize=6, frameon=False, ncol=3, loc="upper right"); ax.grid(axis="y", alpha=.25)
fig.tight_layout(); fig.savefig(FIG + "/fig_attacks40.png", dpi=250); plt.close(fig)
# Fig 4: rootweak, paired differences Probe-Trust - FLTrust by root scenario (hide, bias; 40 %): intervals of EACH dataset separately (without averaging the bounds)
pr = pd.read_csv(os.path.join(HERE, "rootweak_pairs.csv"))
SC = ["ctrl", "small2", "small5", "bias10", "poison3", "noniid"]; SL = {"ctrl": "clean root (10)", "small2": "root of 2", "small5": "root of 5", "bias10": "biased root", "poison3": "poisoned root (3/10)", "noniid": "non-IID clients"}
MK = {"metr_la": "o", "pems_bay": "s", "pemsd7m": "^"}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
for ax, at in zip(axs, ["hide", "bias"]):
    for m, c, off0 in [("probe2", COL["probe2"], -0.16), ("probe2_fl", COL["probe2_fl"], 0.16)]:
        for k, ds in enumerate(DS):
            ys = []; lo = []; hi = []
            for s_ in SC:
                x = pr[(pr.scenario == s_) & (pr.attack == at) & (pr.bad.round(2) == 0.4) & (pr.method == m) & (pr.dataset == ds)]
                ys.append(x.med_diff_pp.values[0] if len(x) else np.nan); lo.append(x.lo.values[0] if len(x) else np.nan); hi.append(x.hi.values[0] if len(x) else np.nan)
            ys, lo, hi = map(np.array, (ys, lo, hi)); ax.errorbar(np.arange(len(SC)) + off0 + (k - 1) * 0.055, ys, yerr=[ys - lo, hi - ys], fmt=MK[ds], ms=3, color=c, capsize=1.2, lw=0.9, label=f"{LAB[m]}, {DN[ds]}" if at == "hide" and s_ == SC[-1] else None)
    ax.axhline(0, color="#9ca3af", ls=":"); ax.set_xticks(range(len(SC))); ax.set_xticklabels([SL[s_] for s_ in SC], rotation=30, ha="right", fontsize=6.5); ax.set_title(f"attack: {at}, 40 % attackers", fontsize=8); ax.grid(axis="y", alpha=.25)
axs[0].set_ylabel("harm difference vs FLTrust, p.p.\n(<0: better than FLTrust)"); h_, l_ = axs[0].get_legend_handles_labels(); fig.tight_layout(rect=(0, 0.09, 1, 1)); fig.legend(h_, l_, fontsize=5.8, frameon=False, ncol=3, loc="lower center"); fig.savefig(FIG + "/fig_rootweak.png", dpi=250); plt.close(fig)
print("figs ok")
