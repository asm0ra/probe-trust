"""Overhead: wall time of one client's local training (one round), of server-side scoring/aggregation per round, FLTrust root training; GPU and one CPU thread for the probe check. Run on an idle GPU."""
import json, time, numpy as np, torch, os
os.environ["PT_LOSS"] = "mse"
import stg, bflx
def timed(f, n=20, warm=3):
    for _ in range(warm): f()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    torch.cuda.synchronize(); return 1000 * (time.perf_counter() - t) / n
out = {}
ctx = stg.Ctx(); d = ctx.data; K = ctx.K; delta, tau = 0.5 * d.std, 0.1 * d.std
g = torch.from_numpy(np.load(sorted(__import__("glob").glob("out/npz_stg/metr_la_clean_fedavg_*.npz"))[0])["g"]).cuda(); torch.manual_seed(0)
P = g[None].repeat(K, 1) + 0.003 * torch.randn(K, stg.PD, device="cuda"); D = P - g; D0 = D.mean(0)
r = {"params": stg.PD, "bytes_per_update": stg.PD * 4, "clients": K, "sensors_per_client": ctx.nmax}
r["local_round_one_client_ms"] = timed(lambda: stg.local_train(ctx, g[None], ctx.L[:1], ctx.idx[:1], ctx.nmask[:1], lambda s: torch.rand(1, 32, device="cuda"), 0.003, mini=40), 3, 1)
r["root_training_ms"] = timed(lambda: stg.local_train(ctx, g[None], ctx.roots["random"][1], ctx.roots["random"][0][None], torch.ones(1, 10, device="cuda"), lambda s: torch.rand(1, 32, device="cuda"), 0.003, mini=40), 3, 1)
r["probe_all_clients_ms"] = timed(lambda: stg.probe_scores(ctx, P, delta, tau))
for m in ("fedavg", "median", "krum"): r[f"agg_{m}_ms"] = timed(lambda: bflx.aggregate(m, D, None, 0.4))
r["agg_fltrust_cosine_ms"] = timed(lambda: (torch.relu((D @ D0) / (D.norm(dim=1) * D0.norm()))[:, None] * D).sum(0))
torch.set_num_threads(1)
cP = P[:1].cpu(); cL = ctx.L[:1].cpu(); px = ctx.probes[0].cpu()[None, :, :, None, :].expand(1, -1, -1, ctx.nmax, -1)
with torch.no_grad():
    stg.fwd(cP, px, cL); t = time.perf_counter()
    for _ in range(5): stg.fwd(cP, px, cL); stg.fwd(cP, px, cL)
    r["probe_one_client_cpu1thread_ms"] = 1000 * (time.perf_counter() - t) / 5
out["stgcn"] = r
b = ctx.b; N = b.N
g = torch.from_numpy(np.load(sorted(__import__("glob").glob("out/npz_gru/metr_la_hide_fedavg_clean_*.npz"))[0])["g"]).cuda()
P = g[None].repeat(N, 1) + 0.003 * torch.randn(N, bflx.PD, device="cuda"); D = P - g; D0 = D.mean(0)
pr, pf = bflx.make_probes(d, torch.device("cuda"), norm=True), bflx.make_probes_free(d, torch.device("cuda"), norm=True)
r = {"params": bflx.PD, "bytes_per_update": bflx.PD * 4, "clients": N}
def local(M, nodes):
    Q = g[None].repeat(M, 1).requires_grad_(True); opt = torch.optim.Adam([Q], lr=0.003)
    for _ in range(20):
        st = b.starts_train[torch.randint(0, b.nw, (M, 64), device="cuda")]; x = b.series[st[..., None] + b.ar_x, nodes[:, None, None]]; yy = b.series[st[..., None] + 12 + b.ar_y, nodes[:, None, None]]
        loss = ((bflx.elem_loss(bflx.fwd(Q, x) - yy[..., 0]) * yy[..., 1]).sum((1, 2)) / yy[..., 1].sum((1, 2)).clamp(min=1)).sum(); opt.zero_grad(); loss.backward(); opt.step()
r["local_round_one_client_ms"] = timed(lambda: local(1, torch.zeros(1, dtype=torch.long, device="cuda")), 3, 1)
r["root_training_ms"] = r["local_round_one_client_ms"]
r["probe_all_clients_ms"] = timed(lambda: bflx.probe_weights2(P, pr, pf, d, delta, tau))
for m in ("fedavg", "median", "krum"): r[f"agg_{m}_ms"] = timed(lambda: bflx.aggregate(m, D, None, 0.4))
r["agg_fltrust_cosine_ms"] = timed(lambda: (torch.relu((D @ D0) / (D.norm(dim=1) * D0.norm()))[:, None] * D).sum(0))
cP = P[:1].cpu(); px = pr[0].cpu()[None]
with torch.no_grad():
    bflx.fwd(cP, px); t = time.perf_counter()
    for _ in range(5): bflx.fwd(cP, px); bflx.fwd(cP, px)
    r["probe_one_client_cpu1thread_ms"] = 1000 * (time.perf_counter() - t) / 5
out["gru"] = r
print(json.dumps(out, indent=1)); json.dump(out, open("out/overhead.json", "w"), indent=1)
