"""Overhead of the architectures, like rev1/strong/overhead.py: one client's local training (one round), probe check of all clients, FLTrust root training, aggregation,
network-wide inference for one window, peak GPU memory, probe check on one CPU thread, one probe-constrained repair step (attacker's cost). Run on an idle GPU.
Weights: a trained clean model from out/*/npz if present, else the initial weights (timing does not depend on the values, except for the repair, which is timed per step)."""
import json, time, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import models, fedsim, bflx


def timed(f, n=20, warm=3):
    for _ in range(warm): f()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    torch.cuda.synchronize(); return 1000 * (time.perf_counter() - t) / n


def main():
    out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    for name in ("stgcn", "gwn_local", "gwn_fixed"):
        torch.set_num_threads(4); model = models.make_model(name); ctx = fedsim.Ctx(model); d, K, PD, dev = ctx.data, ctx.K, model.PD, ctx.dev; delta = 0.5 * d.std
        found = [f for f in sorted((HERE / "out").glob(f"*/npz/{name}_metr_la_fedavg_clean_*_test_*.npz")) if f.parent.parent.name != "smoke"]
        g = torch.from_numpy(np.load(found[0])["g"]).to(dev) if found else model.init_vec(0).to(dev); torch.manual_seed(0)
        P = g[None].repeat(K, 1) + 0.003 * torch.randn(K, PD, device=dev); D = P - g; D0 = D.mean(0); cl = torch.arange(K, device=dev)
        r = {"trained_weights": bool(found), "params_shared": PD, "params_private_per_client": ctx.E0.shape[1], "bytes_per_update": PD * 4, "clients": K, "sensors_per_client": ctx.nmax}
        torch.cuda.reset_peak_memory_stats()
        r["local_round_one_client_ms"] = timed(lambda: fedsim.local_train(ctx, g[None], ctx.E0[:1], ctx.G[:1], ctx.idx[:1], ctx.nmask[:1], lambda s: torch.rand(1, 32, device=dev), 0.003, None, "clean", 25.0, 40), 3, 1)
        r["peak_mem_one_client_training_MB"] = torch.cuda.max_memory_allocated() / 1e6
        rn, rG, rE = ctx.roots["random"]
        r["root_training_ms"] = timed(lambda: fedsim.local_train(ctx, g[None], rE, rG, rn[None], torch.ones(1, 10, device=dev), lambda s: torch.rand(1, 32, device=dev), 0.003, None, "clean", 25.0, 40), 3, 1)
        r["probe_all_clients_ms"] = timed(lambda: fedsim.violation(ctx, P, ctx.E0, cl, (ctx.probes, ctx.probes_free), delta))
        with torch.no_grad():
            x = ctx.series[ctx.starts_train[:1, None] + torch.arange(12, device=dev)][:, :, ctx.idx] * ctx.nmask[None, None, :, :, None]
            r["inference_all_sensors_one_window_ms"] = timed(lambda: model.fwd(g[None].expand(K, -1), ctx.E0, x.permute(2, 0, 1, 3, 4), ctx.G))
        for m in ("fedavg", "median", "krum"): r[f"agg_{m}_ms"] = timed(lambda: bflx.aggregate(m, D, None, 0.4))
        r["agg_fltrust_cosine_ms"] = timed(lambda: (torch.relu((D @ D0) / (D.norm(dim=1) * D0.norm()))[:, None] * D).sum(0))
        bad = torch.zeros(K, dtype=torch.bool, device=dev); bad[0] = True      # attacker cost, one malicious client, up to 5 repair steps
        r["repair_5steps_one_client_ms"] = timed(lambda: fedsim.repair(ctx, P.clone(), bad, torch.zeros(K, dtype=torch.long, device=dev), cl, ctx.E0, ctx.attacker_probes("exact"), delta, 0.003, 5), 5, 1)
        torch.set_num_threads(1)
        cP, cE = P[:1].cpu(), ctx.E0[:1].cpu(); cG = ctx.G[:1].cpu(); n = ctx.nmax
        xs = [pr[0].cpu()[None, :, :, None, :].expand(1, -1, -1, n, -1) * ctx.nmask[:1].cpu()[:, None, None, :, None] for pr in (ctx.probes, ctx.probes_free)]
        with torch.no_grad():
            model.fwd(cP, cE, xs[0], cG); t = time.perf_counter()
            for _ in range(5):
                for xx in xs: model.fwd(cP, cE, xx, cG)
            r["probe_one_client_cpu1thread_ms"] = 1000 * (time.perf_counter() - t) / 5
        out[name] = r; print(name, json.dumps(r), flush=True)
    (HERE / "out").mkdir(exist_ok=True); json.dump(out, open(HERE / "out/overhead.json", "w"), indent=1)


if __name__ == "__main__":
    main()
