"""Does the clean model beat persistence on TEST? Paired day-block bootstrap (10,000 resamples of test days) of RMSE(model)/RMSE(persistence)-1, per subset and horizon, for every clean FedAvg seed."""
import glob, json, sys, numpy as np, torch
import bflx, evalx, stg
ds = sys.argv[1] if len(sys.argv) > 1 else "metr_la"; dev = torch.device("cuda")
S = stg.Ctx(ds); b = S.b; d = b.data; st = evalx.split_starts(d, "test"); day = (st + 12) // 288; days = np.unique(day); D = len(days)
def per_day(predict):
    sse = np.zeros((D, 5, 3)); cnt = np.zeros((D, 5, 3)); sae = np.zeros((D, 5, 3))
    for j, dd in enumerate(days):
        s = st[day == dd]
        for i in range(0, len(s), 96):
            x, y = evalx.windows(d, b.series, b.raw, s[i:i + 96], dev); pr = predict(s[i:i + 96], x)
            r = evalx.accumulate(pr, y, evalx.subset_masks(b.ev, s[i:i + 96], dev)); sse[j] += r[0].sum(1); cnt[j] += r[1].sum(1); sae[j] += r[2].sum(1)
    return sse, cnt, sae
P = per_day(lambda s, x: evalx.persistence(d, x))
@torch.no_grad()
def gru(g):
    def f(s, x):
        n = x.shape[0]; return bflx.fwd(g[None], x.reshape(1, n * d.N, 12, 2))[0].reshape(n, d.N, 3) * d.std + d.mean
    return per_day(f)
@torch.no_grad()
def stgp(g):
    K, nm = S.K, S.nmax; sel = S.nmask.reshape(-1) > 0; order = S.idx.reshape(-1)[sel]; P_ = g[None].expand(K, -1)
    def f(s, x):
        n = x.shape[0]; xs = x[:, S.idx] * S.nmask[None, :, :, None, None]      # (S,K,n,12,2)
        pr = stg.fwd(P_, xs.permute(1, 0, 3, 2, 4), S.L) * d.std + d.mean
        full = torch.empty(n, d.N, 3, device=dev); full[:, order] = pr.permute(1, 0, 2, 3).reshape(n, K * nm, 3)[:, sel]; return full
    return per_day(f)
rng = np.random.default_rng(1); boot = rng.integers(0, D, (10000, D)); out = {"days": D}
files = {"gru": sorted(glob.glob(f"out/npz_gru/{ds}_hide_fedavg_clean_*.npz")), "stgcn": sorted(glob.glob(f"out/npz_stg/{ds}_clean_fedavg_*_r60x40_mse_res1_*.npz"))}
for name, fl in files.items():
    if not fl: continue
    R = [(gru if name == "gru" else stgp)(torch.from_numpy(np.load(f)["g"]).to(dev)) for f in fl]
    M = [np.mean([r[i] for r in R], 0) for i in range(3)]      # mean squared/absolute error sums over seeds
    res = {"seeds": len(fl)}
    for k, sub in enumerate(evalx.SUB):
        for h in ("avg", 0, 1, 2):
            hs = slice(None) if h == "avg" else [h]
            a = M[0][:, k][:, hs].sum(1); c = M[1][:, k][:, hs].sum(1); p = P[0][:, k][:, hs].sum(1); ae = M[2][:, k][:, hs].sum(1); pae = P[2][:, k][:, hs].sum(1)
            rm = lambda v, idx: np.sqrt(v[idx].sum(-1) / c[idx].sum(-1))
            rel = (rm(a, boot) / rm(p, boot) - 1) * 100; relm = (ae[boot].sum(-1) / np.maximum(pae[boot].sum(-1), 1e-9) - 1) * 100
            per_seed = [float(np.sqrt(r[0][:, k][:, hs].sum() / r[1][:, k][:, hs].sum())) for r in R]
            res[f"{sub}|{h}"] = {"model": float(np.sqrt(a.sum() / c.sum())), "persist": float(np.sqrt(p.sum() / c.sum())), "rel_pct": float((np.sqrt(a.sum() / p.sum()) - 1) * 100), "ci": [float(np.percentile(rel, 2.5)), float(np.percentile(rel, 97.5))],
                                 "mae_model": float(ae.sum() / c.sum()), "mae_persist": float(pae.sum() / c.sum()), "mae_rel_pct": float((ae.sum() / pae.sum() - 1) * 100), "mae_ci": [float(np.percentile(relm, 2.5)), float(np.percentile(relm, 97.5))], "per_seed_rmse": per_seed, "n": float(c.sum())}
            if h == "avg": v = res[f"{sub}|avg"]; print(name, sub, f"{v['model']:.3f} vs {v['persist']:.3f}: {v['rel_pct']:+.1f}% {np.round(v['ci'],1)}  MAE {v['mae_model']:.2f} vs {v['mae_persist']:.2f} ({v['mae_rel_pct']:+.1f}%)")
    out[name] = res
json.dump(out, open("out/beat.json" if ds == "metr_la" else f"out/beat_{ds}.json", "w"), indent=1)
