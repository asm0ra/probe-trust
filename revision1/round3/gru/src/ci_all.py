"""95% bootstrap intervals for every cell of the revised result tables. Cell value = median over datasets of the per-dataset median over seeds
(same definition as the tables); seeds are resampled within each dataset (4000 resamples, fixed generator). Harm = larger relative RMSE increase
(events, all windows) against clean FedAvg. Usage: python ci_all.py <results dir> <out.csv>"""
import sys, glob, os, re, numpy as np, pandas as pd
R, OUT = sys.argv[1].rstrip("/") + "/", sys.argv[2]; rng = np.random.default_rng(11)
def read(pat):
    fs = sorted(f for p in ([pat] if isinstance(pat, str) else pat) for f in glob.glob(R + p))
    return pd.concat([pd.read_json(f, lines=True).assign(file=os.path.basename(f)) for f in fs], ignore_index=True) if fs else pd.DataFrame()
final = read("final_*.jsonl")
main_base = final[(final.condition == "clean") & (final.method == "fedavg")].groupby("dataset")[["rmse_event_honest", "rmse_all_honest"]].mean()
# family -> (file pattern, extra cell keys, base: None = clean FedAvg of the main grid, "own" = clean FedAvg inside the same files)
FAM = {"final": ("final_*.jsonl", [], None), "ablation": ("abl_*.jsonl", [], None), "adaptive": ("adapt_*.jsonl", ["collude"], None),
       "strength": ("rev_P1_*.jsonl", ["hide_mag"], None), "minmax": ("rev_P3_*.jsonl", [], None), "twenty_seeds": ("rev_P4_*.jsonl", [], None),
       "probe_trainers": ("rev2_Q1_*.jsonl", ["lam"], None), "more_attacks": ("rev2_Q2_*.jsonl", [], None), "k_sweep": ("rev3_Q3_*.jsonl", ["aware_k"], None),
       "non_iid": ("rev3_N_*.jsonl", [], "own"), "transformer": ("rev3_A_tf_*.jsonl", [], "own"), "mlp": ("rev3_A_mlp_*.jsonl", [], "own"),
       "graph": ("rev5_G_*.jsonl", [], "own"), "zeno_flame": ("rev4_*.jsonl", [], None), "public_probes": ("same_[mpe]*.jsonl", [], "own"),
       "solar": ("rev6_S_solar.jsonl", [], "own"), "zerosum": ("zs_*.jsonl", ["hide_mag"], None), "sensitivity": ("sens_*.jsonl", ["delta", "tau"], None),
       "gate_foreign": (["gate_metr_la.jsonl", "gate_pems_bay.jsonl", "gate_pemsd7m.jsonl"], [], None), "gate_knows": ("gate_knows_*.jsonl", [], None), "gate_perfect": ("gate_perfect_*.jsonl", [], None),
       "gate_public": ("gatesame_[mp]*.jsonl", [], None), "gate_public_knows": ("gatesame_knows_*.jsonl", [], None)}
rows = []
for fam, (pat, keys, base) in FAM.items():
    d = read(pat)
    if not len(d): print("no files:", fam); continue
    b = main_base if base is None else d[(d.condition == "clean") & (d.method == "fedavg")].groupby("dataset")[["rmse_event_honest", "rmse_all_honest"]].mean()
    d["harm"] = (np.maximum(d.rmse_event_honest / d.dataset.map(b.rmse_event_honest), d.rmse_all_honest / d.dataset.map(b.rmse_all_honest)) - 1) * 100
    d["bad"] = d.bad.round(2); a = d[d.condition == "atk"]
    for cell, g in a.groupby(["method", "attack", "bad"] + keys):
        per = [x.groupby("seed").harm.median().values for _, x in g.groupby("dataset")]
        point = float(np.median([np.median(v) for v in per]))
        boot = np.median(np.stack([np.median(v[rng.integers(0, len(v), (4000, len(v)))], axis=1) for v in per], axis=1), axis=1)
        rows.append({"family": fam, "method": cell[0], "attack": cell[1], "share": cell[2], **dict(zip(keys, cell[3:])), "harm": round(point, 2),
                     "ci_low": round(float(np.percentile(boot, 2.5)), 2), "ci_high": round(float(np.percentile(boot, 97.5)), 2),
                     "datasets": len(per), "seeds_min": int(min(map(len, per))), "worst_run": round(float(g.harm.max()), 2)})
pd.DataFrame(rows).to_csv(OUT, index=False); print("cells:", len(rows))
