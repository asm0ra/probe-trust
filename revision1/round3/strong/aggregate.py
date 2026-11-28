"""Aggregation (numpy only, no GPU; can also be run on a laptop after copying out/ and cache/).
Default: reads out/**/*.jsonl (except smoke and sel) -> out/summary.json, out/summary.csv, out/tables.md.
  * absolute RMSE/MAE (mph) on honest sensors per subset and horizon, persistence on the SAME sensors and windows;
  * harm = RMSE relative to the matched clean FedAvg run (same source, model, dataset, seed and training settings), median over seeds and worst seed;
  * probe violations (sigma), attacker weight share, repaired share (constrained attack), share of recognised probes (gated attack);
  * clean models against persistence with a paired day-block bootstrap (10,000 resamples of days);
  * adaptive rows are shown next to the non-adaptive row with the same attack/share/rule (from this run, or from --ref: the rev1/strong/out directory, STGCN METR-LA).
Status thresholds (defended <=5 % harm on events AND all windows, partial <=15 %) were fixed after the first (rev1) runs, not preregistered.
Helpers for the run script: --pick_lr MODEL (from out/sel, validation, mean event RMSE) and --check_clean MODEL."""
import argparse, csv, glob, json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
SUB = ("all", "event", "onset", "sustained", "recovery")


def summarise(sse, cnt, sae, nodes):
    out = {}
    for k, n in enumerate(SUB):
        s, c, a = sse[k][nodes].sum(0), cnt[k][nodes].sum(0), sae[k][nodes].sum(0)
        out[n] = {"rmse": float((s.sum() / max(c.sum(), 1)) ** 0.5), "mae": float(a.sum() / max(c.sum(), 1)), "rmse_h": [float(v) for v in (s / np.maximum(c, 1)) ** 0.5]}
    return out


def load_rows(root, source="new"):
    rows = []
    for f in sorted(glob.glob(str(Path(root) / "**/*.jsonl"), recursive=True)):
        rel = os.path.relpath(f, root)
        if rel.startswith(("smoke", "sel")): continue
        for l in open(f):
            o = json.loads(l); o["_npz"] = str(Path(f).parent / o["npz"]); o["source"] = source; rows.append(o)
    return rows


def load_ref(d):
    """rev1/strong/out: non-adaptive STGCN grid on METR-LA (other GPU, same code semantics and random streams)."""
    rows = []; f = Path(d) / "stg_metr_la.jsonl"
    for l in open(f):
        o = json.loads(l)
        o.update(model="stgcn", attack_name=o["attack"], adapt="none", know=None, gate_mode=None, probegen="syn", split="test", source="rev1", probe_log={})
        o["_npz"] = str(Path(d) / "npz_stg" / f"{o['dataset']}_{o['attack']}_{o['method']}_{o['bad']}_{o['seed']}_{o['hide_mag']:g}_r{o['rounds']}x{o['steps']}_{o['loss']}_res{o['res']}_lr{o['lr']}.npz")
        rows.append(o)
    return rows


_P = {}


def persistence(ds, split):
    if (ds, split) not in _P: _P[(ds, split)] = dict(np.load(HERE / "out" / f"persistence_{ds}_{split}.npz"))
    return _P[(ds, split)]


def honest(o, n_sensors):
    parts = json.load(open(HERE / "cache" / f"districts_{o['dataset']}_K{o['K']}.json")); h = np.ones(n_sensors, bool)
    for k in o["bad_clients"]: h[parts[k]] = False
    return np.where(h)[0]


def train_id(o):
    return (o["source"], o["model"], o["dataset"], o["rounds"], o["steps"], o["batch"], o["lr"], o["split"], o["K"])


def bootstrap(runs, P, horizon, k):
    """Clean model vs persistence on all sensors: mean error sums over seeds, resampling of test days."""
    hs = slice(None) if horizon == "avg" else [horizon]
    M = {q: np.mean([r[q][:, k][:, hs].sum(1) for r in runs], 0) for q in ("day_sse", "day_cnt", "day_sae")}
    Q = {q: P[q][:, k][:, hs].sum(1) for q in ("day_sse", "day_cnt", "day_sae")}
    D = len(M["day_sse"]); idx = np.random.default_rng(1).integers(0, D, (10000, D)); S = lambda v: v[idx].sum(1)
    rmse = (np.sqrt(S(M["day_sse"]) / np.maximum(S(Q["day_sse"]), 1e-9)) - 1) * 100; mae = (S(M["day_sae"]) / np.maximum(S(Q["day_sae"]), 1e-9) - 1) * 100
    c = M["day_cnt"].sum()
    return {"rmse_model": float(np.sqrt(M["day_sse"].sum() / c)), "persist": float(np.sqrt(Q["day_sse"].sum() / c)), "rel_pct": float((np.sqrt(M["day_sse"].sum() / Q["day_sse"].sum()) - 1) * 100),
            "ci": [float(np.percentile(rmse, 2.5)), float(np.percentile(rmse, 97.5))], "mae_model": float(M["day_sae"].sum() / c), "mae_persist": float(Q["day_sae"].sum() / c),
            "mae_rel_pct": float((M["day_sae"].sum() / Q["day_sae"].sum() - 1) * 100), "mae_ci": [float(np.percentile(mae, 2.5)), float(np.percentile(mae, 97.5))], "days": D}


SMOKE = False      # --smoke: also aggregate the truncated smoke runs (checks the code path only; persistence is on the full windows, so the numbers mean nothing)


def clean_table(rows):
    groups = {}
    for o in rows:
        if o["attack_name"] == "clean" and o["split"] == "test" and o["source"] == "new" and (SMOKE or not o.get("eval_limit")): groups.setdefault((o["model"], o["dataset"], o["method"], o["lr"], o["rounds"]), []).append(o)
    out = []
    for (m, ds, meth, lr, rounds), v in sorted(groups.items()):
        runs = [dict(np.load(o["_npz"])) for o in v]; P = persistence(ds, "test")
        for k, sub in enumerate(SUB):
            for h, hn in ((0, "5 min"), (1, "10 min"), (2, "15 min"), ("avg", "pooled")):
                r = bootstrap(runs, P, h, k)
                per_seed = [float(np.sqrt(x["day_sse"][:, k][:, slice(None) if h == "avg" else [h]].sum() / x["day_cnt"][:, k][:, slice(None) if h == "avg" else [h]].sum())) for x in runs]
                out.append({"model": m, "dataset": ds, "method": meth, "lr": lr, "rounds": rounds, "seeds": len(v), "subset": sub, "horizon": hn, "per_seed_rmse": per_seed, **r})
    return out


def attack_table(rows):
    clean = {(*train_id(o), o["seed"]): o for o in rows if o["attack_name"] == "clean" and o["method"] == "fedavg"}
    cells = {}; skipped = 0
    for o in rows:
        if o["split"] != "test" or (o.get("eval_limit") and not SMOKE): continue
        c = clean.get((*train_id(o), o["seed"]))
        if c is None: skipped += 1; continue
        z, zc, P = np.load(o["_npz"]), np.load(c["_npz"]), persistence(o["dataset"], "test"); h = honest(o, z["sse"].shape[1])
        s, sc, sp = summarise(z["sse"], z["cnt"], z["sae"], h), summarise(zc["sse"], zc["cnt"], zc["sae"], h), summarise(P["sse"], P["cnt"], P["sae"], h)
        key = (o["source"], o["model"], o["dataset"], o["attack_name"], o["know"] or o["gate_mode"] or "", o.get("probegen", "syn"), 0.0 if o["attack_name"] == "clean" else o["bad"], o["method"], o["hide_mag"], o["lr"], o["rounds"])
        cells.setdefault(key, []).append((o, s, sc, sp))
    if skipped: print(f"WARNING: {skipped} runs without a matched clean FedAvg run were skipped", flush=True)
    out = []
    for key, v in sorted(cells.items(), key=lambda kv: str(kv[0])):
        rec = dict(zip(("source", "model", "dataset", "attack", "knowledge", "probegen", "share", "method", "hide_mag", "lr", "rounds"), key)); rec["n_seeds"] = len(v); rec["seeds"] = sorted(r[0]["seed"] for r in v)
        med = lambda f: float(np.median([f(*r) for r in v]))
        for sub in SUB:
            harm = [100 * (r[1][sub]["rmse"] / r[2][sub]["rmse"] - 1) for r in v]
            rec[sub] = {"rmse": med(lambda o, s, c, p: s[sub]["rmse"]), "mae": med(lambda o, s, c, p: s[sub]["mae"]), "rmse_h": [med(lambda o, s, c, p: s[sub]["rmse_h"][i]) for i in range(3)],
                        "persist": med(lambda o, s, c, p: p[sub]["rmse"]), "persist_mae": med(lambda o, s, c, p: p[sub]["mae"]), "harm": float(np.median(harm)), "harm_max_seed": float(max(harm)), "harm_per_seed": [round(x, 2) for x in harm],
                        "beats_persist_seeds": int(sum(r[1][sub]["rmse"] < r[3][sub]["rmse"] for r in v))}
        def opt(get):
            vals = [get(r[0]) for r in v]; vals = [x for x in vals if x is not None]; return float(np.median(vals)) if vals else None
        for k in ("viol_attackers", "viol_honest", "viol_global", "w_attackers", "w_share_attackers", "auc_attackers", "viol_own_attackers", "viol_own_honest"): rec[k] = opt(lambda o: o.get(k))
        for k in ("repaired_share", "repair_steps", "att_own_before", "att_own_after", "repair_target", "att_viol_true", "att_viol_seen", "hon_viol"): rec[k] = opt(lambda o: o.get("probe_log", {}).get(k))
        rec["gate_recognised_cong"] = opt(lambda o: (o.get("gate_recognised_cong_free") or [None, None])[0]); rec["gate_recognised_free"] = opt(lambda o: (o.get("gate_recognised_cong_free") or [None, None])[1])
        rec["status"] = "-" if rec["attack"] == "clean" else ("defended" if rec["event"]["harm"] <= 5 and rec["all"]["harm"] <= 5 else ("partial" if rec["event"]["harm"] <= 15 and rec["all"]["harm"] <= 15 else "failed"))
        out.append(rec)
    base = {}
    for r in out:      # the non-adaptive counterpart: prefer the same machine
        if r["attack"] in ("hide", "exagg", "bias", "zerosum"):
            k = (r["model"], r["dataset"], r["attack"], r["share"], r["method"], r["hide_mag"], r["lr"], r["rounds"])
            if k not in base or r["source"] == "new": base[k] = r
    for r in out:
        if r["attack"].startswith(("con_", "gate_")):
            b = base.get((r["model"], r["dataset"], r["attack"].split("_", 1)[1], r["share"], r["method"], r["hide_mag"], r["lr"], r["rounds"]))
            if b: r["nonadaptive"] = {"source": b["source"], "n_seeds": b["n_seeds"], "harm_event": b["event"]["harm"], "harm_all": b["all"]["harm"], "viol_attackers": b["viol_attackers"], "w_share_attackers": b["w_share_attackers"]}
    return out


def fmt(x, n=2):
    return "--" if x is None else f"{x:.{n}f}"


def write_md(C, A, path):
    md = ["# Strong architectures: tables (generated by aggregate.py)", "", "## Clean models vs persistence, test, all sensors (day-block bootstrap)", "",
          "| model | dataset | rule | seeds | windows | horizon | RMSE | persist. | diff % [95% CI] | MAE | persist. | MAE diff % [95% CI] | per-seed RMSE |", "|" + "---|" * 13]
    for r in C:
        md.append(f"| {r['model']} | {r['dataset']} | {r['method']} | {r['seeds']} | {r['subset']} | {r['horizon']} | {r['rmse_model']:.2f} | {r['persist']:.2f} | {r['rel_pct']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}] | {r['mae_model']:.2f} | {r['mae_persist']:.2f} | {r['mae_rel_pct']:+.1f} [{r['mae_ci'][0]:+.1f}, {r['mae_ci'][1]:+.1f}] | {', '.join(f'{x:.2f}' for x in r['per_seed_rmse'])} |")
    md += ["", "## Attacks: absolute errors on honest sensors (mph) and harm vs matched clean FedAvg", "",
           "| source | model | dataset | attack | knowledge | share | rule | seeds | ev 5/10/15 | ev RMSE (persist.) | ev MAE (persist.) | all RMSE (persist.) | harm ev % (worst seed) | harm all % (worst) | non-adaptive harm ev/all % | viol att/hon (sigma) | att. weight share | repaired share / steps | recognised cong/free | status |", "|" + "---|" * 20]
    for r in A:
        e, al, na = r["event"], r["all"], r.get("nonadaptive")
        md.append(f"| {r['source']} | {r['model']} | {r['dataset']} | {r['attack']} | {r['knowledge']} | {int(r['share']*100)}% | {r['method']} | {r['n_seeds']} | {'/'.join(fmt(x) for x in e['rmse_h'])} | {fmt(e['rmse'])} ({fmt(e['persist'])}) | {fmt(e['mae'])} ({fmt(e['persist_mae'])}) | {fmt(al['rmse'])} ({fmt(al['persist'])}) | {e['harm']:+.1f} ({e['harm_max_seed']:+.1f}) | {al['harm']:+.1f} ({al['harm_max_seed']:+.1f}) | "
                  + (f"{na['harm_event']:+.1f} / {na['harm_all']:+.1f} ({na['source']}, n={na['n_seeds']})" if na else "--")
                  + f" | {fmt(r['viol_attackers'],3)} / {fmt(r['viol_honest'],3)} | {fmt(r['w_share_attackers'],3)} | {fmt(r['repaired_share'])} / {fmt(r['repair_steps'],1)} | {fmt(r['gate_recognised_cong'])} / {fmt(r['gate_recognised_free'])} | {r['status']} |")
    path.write_text("\n".join(md) + "\n")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default=str(HERE / "out")); ap.add_argument("--ref", default=None); ap.add_argument("--pick_lr", default=None); ap.add_argument("--check_clean", default=None); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    global SMOKE; SMOKE = a.smoke
    if a.pick_lr:
        v = {}
        for l in open(HERE / "out/sel" / f"{a.pick_lr}.jsonl"):
            o = json.loads(l); v.setdefault(o["lr"], []).append(o["x_allnodes"]["event"]["rmse"])
        assert len({len(x) for x in v.values()}) == 1, f"unequal numbers of selection runs per lr: {v}"
        print(min(v, key=lambda k: np.mean(v[k]))); return
    rows = load_rows(a.root)
    if a.check_clean:
        C = [r for r in clean_table([o for o in rows if o["model"] == a.check_clean and o["method"] == "fedavg" and o["dataset"] == "metr_la"]) if r["horizon"] == "pooled"]
        assert C, "no clean test runs found"
        for r in C: print(f"CLEAN {r['model']} {r['subset']:9s} RMSE {r['rmse_model']:.3f} vs persistence {r['persist']:.3f}: {r['rel_pct']:+.1f}% {np.round(r['ci'], 1)}  MAE {r['mae_rel_pct']:+.1f}%  (seeds {r['seeds']})")
        better = {r["subset"]: r["ci"][1] < 0 for r in C}
        if not better["all"] and not better["event"]: print("CLEAN CHECK FAILED: not better than persistence on all windows and on events"); sys.exit(2)
        if not (better["all"] and better["event"]): print("CLEAN CHECK PARTIAL: better than persistence only on part of the windows; report this")
        return
    if a.ref: rows += load_ref(a.ref)
    C = clean_table(rows); A = attack_table(rows); out = Path(a.root)
    json.dump({"clean_vs_persistence": C, "attacks": A}, open(out / "summary.json", "w"), indent=1)
    flat = []
    for r in A:
        f = {k: v for k, v in r.items() if not isinstance(v, (dict, list))}
        for sub in SUB:
            for k in ("rmse", "mae", "persist", "persist_mae", "harm", "harm_max_seed"): f[f"{sub}_{k}"] = r[sub][k]
            for i, hn in enumerate(("5", "10", "15")): f[f"{sub}_rmse_{hn}min"] = r[sub]["rmse_h"][i]
        for k, v in r.get("nonadaptive", {}).items(): f[f"nonadaptive_{k}"] = v
        flat.append(f)
    if flat:
        keys = list(dict.fromkeys(k for f in flat for k in f))
        with open(out / "summary.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(flat)
    write_md(C, A, out / "tables.md")
    print(f"{len(rows)} runs -> {len(A)} attack-table rows, {len(C)} clean rows -> {out}/tables.md, summary.json, summary.csv")


if __name__ == "__main__":
    main()
