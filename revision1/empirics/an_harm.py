"""Harm of the small local training runs: quantile probes vs fixed-mph probes, IID and non-IID. Harm = max(RMSE_event ratio, RMSE_all ratio) - 1 against clean FedAvg of the SAME seed and
data regime (IID / non-IID), evaluated on the SAME honest nodes (matched)."""
from common import *

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_num_threads(4)
out = {}
for ds in DS:
    ctx = bfl.Ctx(dev, ds); R = {}
    load = lambda t: torch.load(MOD / f"{ds}_{t}.pt", weights_only=False)["runs"]
    clean = {"iid": {r["spec"]["seed"]: r["g"] for r in load("q_iid_hide") if r["spec"]["method"] == "fedavg" and r["spec"]["condition"] == "clean"},
             "noniid": {r["spec"]["seed"]: r["g"] for r in load("fa_noniid_hide")}}
    cache = {}
    for probes in ("q", "ind"):
        for reg in ("iid", "noniid"):
            for attack in ("hide", "exagg"):
                f = MOD / f"{ds}_{probes}_{reg}_{attack}.pt"
                if not f.exists(): continue
                for r in load(f"{probes}_{reg}_{attack}"):
                    sp = r["spec"]; s = sp["seed"]
                    if sp["method"] == "fedavg" and sp["condition"] == "clean": continue
                    hon = np.array([i not in set(r["bad"]) for i in range(ctx.N)]); key = (reg, s, tuple(r["bad"]))
                    if key not in cache: cache[key] = ctx.metrics(clean[reg][s].to(dev), hon)
                    c = cache[key]; m = r["metrics"]
                    he = 100 * (m["rmse_event_honest"] / c["event"][0] - 1); ha = 100 * (m["rmse_all_honest"] / c["all"][0] - 1)
                    k = f"{'quantile' if probes == 'q' else 'fixed_mph'}|{reg}|{sp['method']}|{'no attack' if sp['condition'] == 'clean' else attack + ' 60%'}"
                    R.setdefault(k, []).append(dict(seed=s, harm=max(he, ha), harm_event=he, harm_all=ha, w_attackers=m["w_attackers"], auc=m["auc_attackers"]))
    out[ds] = {k: dict(harm_median=float(np.median([x["harm"] for x in v])), harm_min=float(min(x["harm"] for x in v)), harm_max=float(max(x["harm"] for x in v)),
                       harm_event_median=float(np.median([x["harm_event"] for x in v])), harm_all_median=float(np.median([x["harm_all"] for x in v])),
                       auc_attackers=None if v[0]["auc"] is None else float(np.mean([x["auc"] for x in v])), rel_w_attackers=None if v[0]["w_attackers"] is None else float(np.mean([x["w_attackers"] for x in v])), by_seed=v) for k, v in R.items()}
    print(ds); [print(f"  {k:48} harm {v['harm_median']:7.1f} [{v['harm_min']:.1f},{v['harm_max']:.1f}] ev {v['harm_event_median']:.1f} all {v['harm_all_median']:.1f} auc {v['auc_attackers']} relw {v['rel_w_attackers']}") for k, v in sorted(out[ds].items())]
save("harm_small.json", out)
# Kish effective sample fraction of honest clients' final-round weights (what matters in a normalised average is the spread, not the level)
K = {}
for ds in DS:
    for probes in ("q", "ind"):
        for reg in ("iid", "noniid"):
            blob = torch.load(MOD / f"{ds}_{probes}_{reg}_hide.pt", weights_only=False)
            for cond in ("clean", "atk"):
                v = []; share = []
                for r in blob["runs"]:
                    if r["spec"]["method"] == "probe2" and r["spec"]["condition"] == cond:
                        tau = blob["tau"] * (blob["sigma"] if blob["norm"] else 1.0); w = np.exp(-r["viol_rounds"][-1].numpy().astype(np.float64) / tau)
                        hon = np.array([i not in set(r["bad"]) for i in range(len(w))]); h = w[hon]; v.append(h.sum() ** 2 / (len(h) * (h ** 2).sum())); share.append(w[~hon].sum() / w.sum())
                K[f"{ds}|{'quantile' if probes == 'q' else 'fixed_mph'}|{reg}|{cond}"] = dict(honest_ess_fraction=float(np.mean(v)), attacker_weight_share_last_round=float(np.mean(share)))
save("honest_ess.json", K); print(json.dumps(K, indent=0))
