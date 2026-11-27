"""Cross-silo federated STGCN (Yu et al., IJCAI 2018: two ST-Conv blocks = gated temporal conv - Chebyshev graph conv K=3 - gated temporal conv, output layer), compact and residual (persistence-anchored).
The sensor graph is split into K balanced districts (spectral embedding + capacity-constrained k-means); every district is a client with its induced subgraph; weights are shared (no sensor-specific parameters;
layer norm is over channels only, unlike the original). All R runs x K clients are trained in one batch. Attack and aggregation semantics follow ../src/bfl.py; differences are listed in the report.
Probes: the server's synthetic congestion / free-flow window is applied homogeneously to all sensors of the client's subgraph; violation per forecast step, averaged over steps, sensors, probes; delta=0.5 sigma, tau=0.1 sigma."""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE))
os.environ["PT_RES"] = os.environ.get("PT_RES", "1")
import evalx, h1_v6 as ref
import bflx      # only for aggregate(), probe generators, Ctx (events); its GRU is not used here
from evalx import IN_LEN, OUT_LEN

CT, CS, CO, FC, KC = 32, 16, 32, 64, 3
BLOCKS = [(2, CT, CS, CO), (CO, CT, CS, CO)]
TL = IN_LEN - 4 * len(BLOCKS)
SHAPES = []
for b, (ci, ct, cs, co) in enumerate(BLOCKS):
    SHAPES += [(f"t1w{b}", (2 * ct, 3 * ci)), (f"t1b{b}", (2 * ct,)), (f"gw{b}", (cs, KC * ct)), (f"gb{b}", (cs,)), (f"t2w{b}", (2 * co, 3 * cs)), (f"t2b{b}", (2 * co,)), (f"ng{b}", (co,)), (f"nb{b}", (co,))]
SHAPES += [("o1w", (FC, TL * CO)), ("o1b", (FC,)), ("o2w", (OUT_LEN, FC)), ("o2b", (OUT_LEN,))]
PD = sum(int(np.prod(s)) for _, s in SHAPES)
RES = os.environ["PT_RES"] == "1"


def unpack(P):
    o = 0; w = {}
    for k, s in SHAPES:
        m = int(np.prod(s)); w[k] = P[:, o:o + m].view(P.shape[0], *s) if P.is_contiguous() else P[:, o:o + m].reshape(P.shape[0], *s); o += m
    return w


def init_vec(seed):
    g = torch.Generator().manual_seed(seed); parts = []
    for k, s in SHAPES:
        if k.startswith("ng"): t = torch.ones(s)
        elif k in ("o2w", "o2b") and RES: t = torch.zeros(s)      # zero output layer: starts exactly at persistence
        elif len(s) == 1: t = torch.zeros(s)
        else: t = torch.randn(s, generator=g) / (s[-1] ** 0.5)
        parts.append(t.reshape(-1))
    return torch.cat(parts)


def lin(x, W, b):      # x (M,n,ci), W (M,co,ci)
    return torch.baddbmm(b[:, None, :], x, W.transpose(1, 2))


def tglu(x, W, b):
    M, B, T, N, C = x.shape
    z = torch.cat([x[:, :, :-2], x[:, :, 1:-1], x[:, :, 2:]], -1)
    y = lin(z.reshape(M, B * (T - 2) * N, 3 * C), W, b).view(M, B, T - 2, N, -1)
    a, g = y.chunk(2, -1)
    if a.shape[-1] == C: a = a + x[:, :, 2:]
    return a * torch.sigmoid(g)


def cheb(x, L, W, b):
    M, B, T, N, C = x.shape
    z = x.permute(0, 3, 1, 2, 4).reshape(M, N, B * T * C)
    t1 = torch.bmm(L, z); t2 = 2 * torch.bmm(L, t1) - z
    cat = torch.cat([u.reshape(M, N, B * T, C) for u in (z, t1, t2)], -1)      # (M,N,BT,3C)
    y = lin(cat.reshape(M, N * B * T, 3 * C), W, b).view(M, N, B, T, -1)
    return torch.relu(y.permute(0, 2, 3, 1, 4))


def fwd(P, x, L):
    """P (M,PD); x (M,B,12,N,2); L (M,N,N) scaled Laplacian -> (M,B,N,3), normalised speed."""
    w = unpack(P); M, B, T, N, _ = x.shape; h = x
    for b in range(len(BLOCKS)):
        h = tglu(h, w[f"t1w{b}"], w[f"t1b{b}"]); h = cheb(h, L, w[f"gw{b}"], w[f"gb{b}"]); h = tglu(h, w[f"t2w{b}"], w[f"t2b{b}"])
        mu = h.mean(-1, keepdim=True); h = (h - mu) / (h.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt() * w[f"ng{b}"][:, None, None, None, :] + w[f"nb{b}"][:, None, None, None, :]
    z = h.permute(0, 1, 3, 2, 4).reshape(M, B * N, -1)
    y = lin(torch.nn.functional.silu(lin(z, w["o1w"], w["o1b"])), w["o2w"], w["o2b"]).view(M, B, N, OUT_LEN)
    if RES: y = y + evalx.last_valid(x.permute(0, 1, 3, 2, 4))[..., None]
    return y


def scaled_laplacian(A):
    """Chebyshev L~ = 2L/lmax - I of the symmetrised adjacency (self-loops removed)."""
    A = np.maximum(A, A.T).astype(np.float64); np.fill_diagonal(A, 0); n = len(A); d = A.sum(1); di = np.where(d > 0, 1 / np.sqrt(np.maximum(d, 1e-12)), 0)
    L = np.diag((d > 0).astype(float)) - di[:, None] * A * di[None, :]
    lmax = max(float(np.linalg.eigvalsh(L).max()), 1e-6)
    return (2 * L / lmax - np.eye(n)).astype(np.float32)


def partition(adj, K, seed=0):
    from scipy.optimize import linear_sum_assignment
    from sklearn.cluster import KMeans
    A = np.maximum(adj, adj.T).astype(np.float64); np.fill_diagonal(A, 0); n = len(A); d = A.sum(1); di = np.where(d > 0, 1 / np.sqrt(np.maximum(d, 1e-12)), 0)
    S = di[:, None] * A * di[None, :]; val, vec = np.linalg.eigh(np.eye(n) - S); E = vec[:, :K]; E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
    C = KMeans(K, n_init=20, random_state=seed).fit(E).cluster_centers_
    sizes = [n // K + (1 if i < n % K else 0) for i in range(K)]; slot = np.repeat(np.arange(K), sizes)
    for _ in range(30):
        cost = ((E[:, None, :] - C[None]) ** 2).sum(-1)[:, slot]; r, c = linear_sum_assignment(cost); lab = slot[c][np.argsort(r)]
        C2 = np.stack([E[lab == k].mean(0) for k in range(K)])
        if np.allclose(C2, C): break
        C = C2
    return [np.where(lab == k)[0] for k in range(K)]


class Ctx:
    def __init__(self, dataset="metr_la", K=20, dev="cuda"):
        self.b = bflx.Ctx(torch.device(dev), dataset); self.dev = self.b.dev; self.data = d = self.b.data; self.dataset = dataset; self.K = K
        self.ev = self.b.ev; self.series = self.b.series; self.raw = self.b.raw; self.N = d.N
        self.parts = partition(np.array(d.adj), K); self.nmax = max(len(p) for p in self.parts)
        idx = np.zeros((K, self.nmax), np.int64); nm = np.zeros((K, self.nmax), np.float32); L = np.zeros((K, self.nmax, self.nmax), np.float32)
        A = np.array(d.adj); kept = 0.0; Ao = A.copy(); np.fill_diagonal(Ao, 0)
        for k, p in enumerate(self.parts):
            m = len(p); idx[k, :m] = p; nm[k, :m] = 1; L[k, :m, :m] = scaled_laplacian(A[np.ix_(p, p)]); kept += Ao[np.ix_(p, p)].sum()
        self.edge_kept = float(kept / Ao.sum())
        self.idx = torch.from_numpy(idx).to(self.dev); self.nmask = torch.from_numpy(nm).to(self.dev); self.L = torch.from_numpy(L).to(self.dev)
        # FLTrust roots: 10 random sensors (as in bfl.py, with their induced subgraph) and a connected 10-sensor cluster
        self.roots = {}
        for name, rn in (("random", np.random.default_rng(4242).choice(d.N, 10, replace=False)), ("cluster", np.asarray(ref.cluster(d, np.random.default_rng(4242), 10)))):
            self.roots[name] = (torch.from_numpy(rn.astype(np.int64)).to(self.dev), torch.from_numpy(scaled_laplacian(A[np.ix_(rn, rn)])).to(self.dev)[None])
        self.starts_train = self.b.starts_train; self.nw = self.b.nw
        self.probes = bflx.make_probes(d, self.dev, norm=True); self.probes_free = bflx.make_probes_free(d, self.dev, norm=True)

    @torch.no_grad()
    def evaluate(self, g, split, chunk=64):
        """Global model applied to every district subgraph; per-sensor per-horizon error sums on the five subsets."""
        d = self.data; st = evalx.split_starts(d, split); acc = None; K, n = self.K, self.nmax
        P = g[None].expand(K, -1); flat = self.idx.reshape(-1); sel = self.nmask.reshape(-1) > 0; order = flat[sel]
        for i in range(0, len(st), chunk):
            s = st[i:i + chunk]; S = len(s); sv = torch.from_numpy(s).to(self.dev)
            x = self.series[sv[:, None] + torch.arange(IN_LEN, device=self.dev)][:, :, self.idx] * self.nmask[None, None, :, :, None]      # (S,12,K,n,2)
            pr = fwd(P, x.permute(2, 0, 1, 3, 4), self.L) * d.std + d.mean                                                     # (K,S,n,3)
            full = torch.empty(S, self.N, OUT_LEN, device=self.dev); full[:, order] = pr.permute(1, 0, 2, 3).reshape(S, K * n, OUT_LEN)[:, sel]
            y = self.raw[sv[:, None] + IN_LEN + torch.arange(OUT_LEN, device=self.dev)].permute(0, 2, 1)
            a = evalx.accumulate(full, y, evalx.subset_masks(self.ev, s, self.dev)); acc = a if acc is None else [u + v for u, v in zip(acc, a)]
        return acc


def probe_scores(ctx, Psub, delta, tau):
    """Psub (K,PD): submitted models; each is tested on its own district subgraph with homogeneous probes."""
    d = ctx.data; out = []
    with torch.no_grad():
        for kind, (px, last) in (("c", ctx.probes), ("f", ctx.probes_free)):
            K, n = ctx.K, ctx.nmax; x = px[None, :, :, None, :].expand(K, -1, -1, n, -1) * ctx.nmask[:, None, None, :, None]
            pred = fwd(Psub, x, ctx.L) * d.std + d.mean                                  # (K, probes, n, 3)
            if kind == "c": e = (pred - (last[None, :, None, None] + delta)).clamp(min=0)
            else: e = ((last[None, :, None, None] - delta) - pred).clamp(min=0)
            out.append((e.mean(3) * ctx.nmask[:, None, :]).sum(2).mean(1) / ctx.nmask.sum(1))
    viol = out[0] + out[1]
    return torch.exp(-viol / tau), viol


def local_train(ctx, P0, L, nodes, nmask, u_steps, lr, bad=None, attack="clean", hide_mag=25.0, mini=None):
    """P0 (M,PD) start weights; nodes (M,n) sensor ids; u_steps(): (M,B) uniform numbers for the next step. bad (M,) bool."""
    d = ctx.data; P = P0.clone().requires_grad_(True); opt = torch.optim.Adam([P], lr=lr, fused=True); M, n = nodes.shape; dev = ctx.dev
    ax = torch.arange(IN_LEN, device=dev); ay = IN_LEN + torch.arange(OUT_LEN, device=dev)
    for step in range(mini):
        u = u_steps(step); st = ctx.starts_train[(u * ctx.nw).long().clamp(max=ctx.nw - 1)]      # (M,B)
        x = ctx.series[(st[..., None] + ax)[..., None], nodes[:, None, None, :]] * nmask[:, None, None, :, None]      # (M,B,12,n,2)
        yy = ctx.series[(st[..., None] + ay)[..., None], nodes[:, None, None, :]].permute(0, 1, 3, 2, 4)           # (M,B,n,3,2)
        y, m = yy[..., 0], yy[..., 1] * nmask[:, None, :, None]
        if bad is not None and attack in ("hide", "exagg", "bias"):
            lv = x[:, :, -1, :, 0] * d.std + d.mean; bm = bad[:, None, None] & (nmask[:, None, :] > 0)
            if attack == "hide":
                sel = (lv < 40.0 if ctx.dataset == "metr_la" else lv < bflx.HIDE_THR) & bm; y = y + sel[..., None].float() * (hide_mag / d.std); m = torch.where(sel[..., None], torch.ones_like(m), m)
            elif attack == "exagg":
                sel = (lv >= bflx.EXAGG_THR) & bm; y = y - sel[..., None].float() * (hide_mag / d.std); m = torch.where(sel[..., None], torch.ones_like(m), m)
            else: y = y + bm[..., None].float() * (hide_mag / d.std)
        loss = ((bflx.elem_loss(fwd(P, x, L) - y) * m).sum((1, 2, 3)) / m.sum((1, 2, 3)).clamp(min=1)).sum()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return P.detach()


def run_batch(ctx, specs, rounds, steps, batch, lr, delta=0.5, tau=0.1, hide_mag=25.0, timing=False):
    """specs: dict(method, attack ('clean'|hide|exagg|bias|zerosum), seed, bad)."""
    dev, d, K, R = ctx.dev, ctx.data, ctx.K, len(specs); t0 = time.time(); delta_a, tau_a = delta * d.std, tau * d.std
    bad_sets = [[] if sp["attack"] == "clean" else np.random.default_rng(sp["seed"]).choice(K, int(round(sp["bad"] * K)), replace=False).tolist() for sp in specs]
    gv = torch.stack([init_vec(sp["seed"]) for sp in specs]).to(dev)
    useeds = sorted({sp["seed"] for sp in specs}); sidx = torch.tensor([useeds.index(sp["seed"]) for sp in specs], device=dev)
    gens = {k: torch.Generator(device=dev).manual_seed(1234 + k) for k in useeds}; gens0 = {k: torch.Generator(device=dev).manual_seed(999000 + k) for k in useeds}
    nodes = ctx.idx.repeat(R, 1); nmask = ctx.nmask.repeat(R, 1); L = ctx.L.repeat(R, 1, 1)
    # local training groups: one group per attack type (the label poisoning differs), runs of one group are trained in one batch
    atks = sorted({sp["attack"] for sp in specs}); ws = [[] for _ in specs]; vs = [[] for _ in specs]; tm = {"local_s": 0.0, "root_s": 0.0}
    roots_needed = sorted({("cluster" if sp["method"] == "fltrust_c" else "random") for sp in specs})
    for r in range(rounds):
        U = {k: torch.rand(steps, K, batch, device=dev, generator=gens[k]) for k in useeds}      # same seed -> same mini-batches for all methods and attacks
        D = torch.empty(R, K, PD, device=dev)
        t1 = time.time()
        for a in atks:
            ri = [i for i, sp in enumerate(specs) if sp["attack"] == a]
            uu = torch.stack([U[specs[i]["seed"]] for i in ri], 1)      # (steps, Ra, K, B)
            uu = uu.reshape(steps, len(ri) * K, batch)
            bad = torch.zeros(len(ri), K, dtype=torch.bool, device=dev)
            for j, i in enumerate(ri): bad[j, bad_sets[i]] = True
            P0 = gv[ri][:, None, :].expand(-1, K, -1).reshape(len(ri) * K, PD)
            Pn = local_train(ctx, P0, ctx.L.repeat(len(ri), 1, 1), ctx.idx.repeat(len(ri), 1), ctx.nmask.repeat(len(ri), 1), lambda s: uu[s], lr, bad.reshape(-1), a, hide_mag, steps)
            D[ri] = (Pn - P0).reshape(len(ri), K, PD)
        torch.cuda.synchronize(); tm["local_s"] += time.time() - t1; t1 = time.time()
        D0 = {}
        U0 = {k: torch.rand(steps, batch, device=dev, generator=gens0[k]) for k in useeds}
        for rn in roots_needed:
            rnodes, rL = ctx.roots[rn]; S_ = len(useeds); uu0 = torch.stack([U0[k] for k in useeds], 1)
            # root update from the current global model of every run (server-side clean training on 10 sensors)
            P0 = gv.clone(); uur = uu0[:, sidx]
            Pn = local_train(ctx, P0, rL.expand(R, -1, -1), rnodes[None].expand(R, -1), torch.ones(R, len(rnodes), device=dev), lambda s: uur[s], lr, None, "clean", hide_mag, steps)
            D0[rn] = Pn - P0
        torch.cuda.synchronize(); tm["root_s"] += time.time() - t1
        for i, sp in enumerate(specs):
            Di = D[i]; bs = bad_sets[i]
            if sp["attack"] == "zerosum" and bs:      # (a,-a,0) on the output bias of the submitted model
                Di = Di.clone(); Di[bs, PD - 3] += hide_mag / d.std; Di[bs, PD - 2] -= hide_mag / d.std
            m = sp["method"]
            torch.cuda.synchronize() if timing else None; ta = time.time(); viol = None
            if m in ("probe2", "probe2_fl"):
                w, viol = probe_scores(ctx, gv[i][None] + Di, delta_a, tau_a)
                if m == "probe2_fl":
                    nm = Di.norm(dim=1).clamp(min=1e-12); n0 = D0["random"][i].norm().clamp(min=1e-12); w = w * torch.relu((Di @ D0["random"][i]) / (nm * n0)); Di = Di * (n0 / nm)[:, None]
                agg = (w[:, None] * Di).sum(0) / w.sum().clamp(min=1e-9)
            elif m in ("fltrust", "fltrust_c"):
                v0 = D0["cluster" if m == "fltrust_c" else "random"][i]
                nm = Di.norm(dim=1).clamp(min=1e-12); n0 = v0.norm().clamp(min=1e-12); w = torch.relu((Di @ v0) / (nm * n0)); agg = (w[:, None] * Di * (n0 / nm)[:, None]).sum(0) / w.sum().clamp(min=1e-9)
            else:
                fa = sp["bad"] if bs else 0.2
                agg, w = bflx.aggregate(m, Di, None, fa)
            if timing:
                torch.cuda.synchronize(); tm.setdefault("agg_ms_" + m, []).append(1000 * (time.time() - ta))
            gv[i] = gv[i] + agg
            if r >= rounds // 2:
                ws[i].append(w.cpu().numpy())
                _, vv = probe_scores(ctx, gv[i][None] - agg[None] + Di if m != "probe2_fl" else gv[i][None] - agg[None] + D[i], delta_a, tau_a) if viol is None else (None, viol)
                vs[i].append((vv / d.std).cpu().numpy())      # probe violation of every submission, in sigma
        if r % 5 == 4: print(f"  round {r+1}/{rounds} {time.time()-t0:.0f}s", flush=True)
    out = []
    for i, sp in enumerate(specs):
        bs = bad_sets[i]; w = np.mean(ws[i], 0); wn = w / max(w.mean(), 1e-9); v = np.mean(vs[i], 0); hon = [k for k in range(K) if k not in set(bs)]
        gm = probe_scores(ctx, gv[i][None].expand(K, -1), delta_a, tau_a)[1] / d.std
        out.append({**sp, "bad_clients": bs, "hide_mag": hide_mag, "delta": delta, "tau": tau, "rounds": rounds, "steps": steps, "batch": batch, "lr": lr, "dataset": ctx.dataset, "K": K, "res": int(RES), "loss": bflx.LOSS,
                    "w_attackers": float(wn[bs].mean()) if bs else None, "w_share_attackers": float(w[bs].sum() / max(w.sum(), 1e-12)) if bs else None, "auc_attackers": bflx.auc(wn, bs, K),
                    "viol_attackers": float(v[bs].mean()) if bs else None, "viol_honest": float(v[hon].mean()), "viol_global": float(gm.mean())})
    tm = {k: (float(np.median(v)) if isinstance(v, list) else v) for k, v in tm.items()}
    return out, gv, bad_sets, {**tm, "total_s": time.time() - t0}


def honest_nodes(ctx, bad):
    hon = np.ones(ctx.N, bool)
    for k in bad: hon[ctx.parts[k]] = False
    return np.where(hon)[0]


def gpu_guard():
    """Stop-and-wait if another compute process uses the GPU (VRAM used by others > 8 GB)."""
    while True:
        free, total = torch.cuda.mem_get_info(); mine = torch.cuda.memory_reserved()
        if total - free - mine < 8e9: return
        print("  GPU occupied by another process, waiting 60 s", flush=True); time.sleep(60)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="metr_la"); ap.add_argument("--methods", default="fedavg,median,krum,fltrust,fltrust_c,probe2,probe2_fl"); ap.add_argument("--attacks", default="clean,hide,exagg,bias,zerosum")
    ap.add_argument("--shares", default="0.4,0.6"); ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--rounds", type=int, default=30); ap.add_argument("--steps", type=int, default=40); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.003); ap.add_argument("--K", type=int, default=20); ap.add_argument("--chunk", type=int, default=8); ap.add_argument("--hide_mag", type=float, default=25.0); ap.add_argument("--out", required=True); ap.add_argument("--select", type=int, default=0)
    a = ap.parse_args(); torch.set_num_threads(4); ctx = Ctx(a.dataset, a.K)
    print("params", PD, "districts", [len(p) for p in ctx.parts], "edge weight kept", round(ctx.edge_kept, 3), flush=True)
    npz = HERE / "out" / ("npz_sel" if a.select else "npz_stg"); npz.mkdir(parents=True, exist_ok=True)
    key = lambda s: (a.dataset, s["method"], s["attack"], s["bad"], s["seed"], a.rounds, a.steps, a.lr, a.hide_mag, int(RES), bflx.LOSS)
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            o = json.loads(l); done.add((o["dataset"], o["method"], o["attack"], o["bad"], o["seed"], o["rounds"], o["steps"], o["lr"], o["hide_mag"], o["res"], o["loss"]))
    specs = []
    for s in a.seeds.split(","):
        for atk in a.attacks.split(","):
            for sh in ([0.2] if atk == "clean" else [float(v) for v in a.shares.split(",")]):
                for m in a.methods.split(","): specs.append(dict(method=m, attack=atk, bad=sh, seed=int(s)))
    specs = [s for s in specs if key(s) not in done]; print(len(specs), "runs to do", flush=True)
    for i in range(0, len(specs), a.chunk):
        gpu_guard(); ch = specs[i:i + a.chunk]; res, gv, bsets, tm = run_batch(ctx, ch, a.rounds, a.steps, a.batch, a.lr, hide_mag=a.hide_mag)
        for j, o in enumerate(res):
            acc = ctx.evaluate(gv[j], "val" if a.select else "test")
            np.savez_compressed(npz / f"{a.dataset}_{o['attack']}_{o['method']}_{o['bad']}_{o['seed']}_{a.hide_mag:g}_r{a.rounds}x{a.steps}_{bflx.LOSS}_res{int(RES)}_lr{a.lr}.npz", sse=acc[0], cnt=acc[1], sae=acc[2], g=gv[j].cpu().numpy(), bad=bsets[j])
            o["x"] = evalx.summarise(*acc, honest_nodes(ctx, bsets[j])); o["x_allnodes"] = evalx.summarise(*acc, np.arange(ctx.N)); o["split"] = "val" if a.select else "test"; o["batch_time"] = tm; o["batch_runs"] = len(ch)
            open(a.out, "a").write(json.dumps(o) + "\n")
            print(o["method"], o["attack"], o["bad"], o["seed"], {k: round(v["rmse"], 3) for k, v in o["x"].items()}, "w_att", o["w_attackers"], flush=True)
        print(f"batch {len(ch)}: {tm['total_s']:.0f}s ({tm['total_s']/len(ch):.0f} s/run); done {i+len(ch)}/{len(specs)}", flush=True)
    print("ALLDONE", flush=True)
