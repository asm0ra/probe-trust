"""Cross-silo federation (20 district clients) for STGCN / compact Graph WaveNet with non-adaptive, detector-gated and probe-constrained attackers.
Federation, label poisoning, aggregation rules, random streams: as in rev1/strong/stg.py. Adaptive attackers: as in rev2/src/bfl.py (gate_*, con_*).
  --adapt gate --gate_mode knows|foreign|perfect : poisoned training is unchanged; in the SERVER's probe scoring the attacker's violation is zero on the probes its detector recognises
      (bflx.gate_flags, the same single-sensor boosting classifier as for the GRU). NOTE: here a probe is replicated on all sensors of a district, so an attacker who looks across
      sensors recognises it trivially (zero cross-sensor variance); 'perfect' is that attacker.
  --adapt con --know exact|gen|foreign : after local poisoned training, in every round, the malicious models take up to 60 fresh-Adam steps that minimise only their own probe violation
      until it is not above the median violation of the honest local models of the same run (evaluated on the attacker's probe set, each model on its own district).
      exact = the server's probes; gen = same generator, seeds 3101/3103; foreign = another probe family (make_probes_alt, seed 4001).
gwn_local: private embeddings are not submitted. The server probes the submitted shared weights with the PUBLIC initial embeddings of that district (computable from the road graph);
the violation with the client's own embeddings is logged as a diagnostic only (the server could not compute it). The constrained attacker optimises its shared weights against the server's configuration.
Every aggregation rule gets per-round probe violations and weights logged (npz)."""
import argparse, json, os, shutil, sys, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
os.environ.setdefault("PT_RES", "1"); os.environ.setdefault("PT_LOSS", "mse")
sys.path.insert(0, str(HERE))
import evalx, h1_v6 as ref
import bflx                                   # data context, events, probe generators, gate, aggregate(), element loss
from evalx import IN_LEN, OUT_LEN
import models

REPAIR_STEPS = int(os.environ.get("PT_REPAIR_STEPS", 60))
PROBE_CHUNK = int(os.environ.get("PT_PROBE_CHUNK", 48))      # models per forward/backward in probe scoring and repair (memory only; results do not depend on it)
SPD = 288


def sync():
    if torch.cuda.is_available(): torch.cuda.synchronize()


def partition(adj, K, seed=0):
    """Copy of rev1/strong/stg.py."""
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


def districts(dataset, adj, K):
    """Stored districts (cache/districts_<ds>_K<K>.json) so that a different sklearn version on the server cannot change the clients."""
    f = HERE / "cache" / f"districts_{dataset}_K{K}.json"
    if f.exists(): return [np.array(p, dtype=np.int64) for p in json.load(open(f))]
    parts = partition(np.array(adj), K); f.parent.mkdir(exist_ok=True); json.dump([p.tolist() for p in parts], open(f, "w"))
    print("WARNING: districts were recomputed (no stored file)", flush=True); return parts


class Ctx:
    def __init__(self, model, dataset="metr_la", K=20, dev="cuda"):
        res = HERE.parent / "results"; res.mkdir(exist_ok=True)      # bflx.Ctx reads/writes the event cache here; seeded with the paper's cache so that the event masks are identical
        for f in (HERE / "cache").glob("ev_cache*.npz"):
            if not (res / f.name).exists(): shutil.copy(f, res / f.name)
        self.b = bflx.Ctx(torch.device(dev), dataset); self.dev = self.b.dev; self.data = d = self.b.data; self.dataset = dataset; self.K = K; self.model = model
        self.ev, self.series, self.raw, self.N = self.b.ev, self.b.series, self.b.raw, d.N
        self.parts = districts(dataset, d.adj, K); self.nmax = n = max(len(p) for p in self.parts)
        A = np.array(d.adj); Ao = A.copy(); np.fill_diagonal(Ao, 0); idx = np.zeros((K, n), np.int64); nm = np.zeros((K, n), np.float32); G = []; E = []; kept = 0.0
        for k, p in enumerate(self.parts):
            sub = A[np.ix_(p, p)]; idx[k, :len(p)] = p; nm[k, :len(p)] = 1; G.append(model.graph(sub, n)); E.append(model.private_init(sub, n)); kept += Ao[np.ix_(p, p)].sum()
        self.edge_kept = float(kept / Ao.sum())
        t = lambda a: torch.from_numpy(np.asarray(a)).to(self.dev)
        self.idx, self.nmask, self.G, self.E0 = t(idx), t(nm), t(np.stack(G)), t(np.stack(E))
        # FLTrust roots: 10 random sensors (as in bfl.py, induced subgraph) and a connected 10-sensor cluster
        self.roots = {}
        for name, rn in (("random", np.random.default_rng(4242).choice(d.N, 10, replace=False)), ("cluster", np.asarray(ref.cluster(d, np.random.default_rng(4242), 10)))):
            sub = A[np.ix_(rn, rn)]
            self.roots[name] = (t(rn.astype(np.int64)), t(model.graph(sub, len(rn)))[None], t(model.private_init(sub, len(rn)))[None])
        self.starts_train, self.nw = self.b.starts_train, self.b.nw
        self.probes = bflx.make_probes(d, self.dev, norm=True); self.probes_free = bflx.make_probes_free(d, self.dev, norm=True)
        self._att = {}

    def attacker_probes(self, know):
        if know not in self._att:
            d, dev = self.data, self.dev
            if know == "exact": self._att[know] = (self.probes, self.probes_free)
            elif know == "foreign": self._att[know] = bflx.make_probes_alt(d, dev, n=bflx.PROBE_N, seed=4001, norm=True)
            elif know == "gen": self._att[know] = (bflx.make_probes(d, dev, seed=3101, norm=True), bflx.make_probes_free(d, dev, seed=3103, norm=True))
            else: raise ValueError(know)
        return self._att[know]


def grow(rows, G):
    return G.repeat(rows, *([1] * (G.dim() - 1)))


def probe_side(ctx, P, E, cl, probe, kind, delta):
    """Per-probe violation (M,n_probes): mean over the 3 horizons and over the real sensors of district cl[m]. The window is replicated on all sensors of the district."""
    d = ctx.data; px, last = probe; M, n = len(cl), ctx.nmax; nm = ctx.nmask[cl]
    x = px[None, :, :, None, :].expand(M, -1, -1, n, -1) * nm[:, None, None, :, None]
    pred = ctx.model.fwd(P, E, x, ctx.G[cl]) * d.std + d.mean
    if kind == "c": e = (pred - (last[None, :, None, None] + delta)).clamp(min=0)
    else: e = ((last[None, :, None, None] - delta) - pred).clamp(min=0)
    return (e.mean(3) * nm[:, None, :]).sum(2) / nm.sum(1)[:, None]


@torch.no_grad()
def probe_parts(ctx, P, E, cl, probes, delta):
    """(eu, ed), each (M,n_probes), mph."""
    out = [[], []]
    for i in range(0, len(cl), PROBE_CHUNK):
        s = slice(i, i + PROBE_CHUNK)
        for j, kind in enumerate("cf"): out[j].append(probe_side(ctx, P[s], E[s], cl[s], probes[j], kind, delta))
    return torch.cat(out[0]), torch.cat(out[1])


def violation(ctx, P, E, cl, probes, delta):
    eu, ed = probe_parts(ctx, P, E, cl, probes, delta); return eu.mean(1) + ed.mean(1)


def repair(ctx, P, bad, run_of, cl, E_pub, aprobes, delta, lr, nsteps=REPAIR_STEPS):
    """Probe-constrained attacker (bfl.py con_*). P (R*K,PD) local models, modified in place on the rows `bad` (bool). Target per run = median violation of the honest local models.
    A model whose violation is at or below the target gets no further updates (bfl.py restores it after every Adam step; it therefore stays frozen, so it is not evaluated again)."""
    R = int(run_of.max()) + 1; v_all = violation(ctx, P, E_pub, cl, aprobes, delta)
    tgt = torch.stack([v_all[(run_of == i) & ~bad].median() if ((run_of == i) & ~bad).any() else v_all.new_zeros(()) for i in range(R)])
    bi = bad.nonzero()[:, 0]; target = tgt[run_of[bi]]; before = v_all[bi]
    Q = P[bi].clone().requires_grad_(True); opt = torch.optim.Adam([Q], lr=float(os.environ.get("PT_REPAIR_LR", lr))); active = torch.ones(len(bi), dtype=torch.bool, device=P.device); used = torch.zeros(len(bi), device=P.device)
    for _ in range(nsteps):
        ids = active.nonzero()[:, 0]
        if not len(ids): break
        Q.grad = None; over_all = torch.zeros_like(active)
        for i in range(0, len(ids), PROBE_CHUNK):
            c = ids[i:i + PROBE_CHUNK]; r = bi[c]; Qc = Q[c]
            vq = probe_side(ctx, Qc, E_pub[r], cl[r], aprobes[0], "c", delta).mean(1) + probe_side(ctx, Qc, E_pub[r], cl[r], aprobes[1], "f", delta).mean(1)
            over = vq.detach() > target[c]; over_all[c] = over
            if over.any(): (vq * over.float()).sum().backward()
        active = over_all
        if not active.any(): break
        keep = Q.detach()[~active].clone(); opt.step()
        with torch.no_grad(): Q[~active] = keep
        used += active.float()
    Q = Q.detach(); after = violation(ctx, Q, E_pub[bi], cl[bi], aprobes, delta); P[bi] = Q
    return bi, before, after, target, used


def local_train(ctx, P0, E0, G, nodes, nmask, u_steps, lr, bad, attack, hide_mag, steps):
    """P0 (M,PD) shared start weights, E0 (M,PE) private; nodes (M,n) sensor ids; fresh Adam every round. bad (M,) bool or None."""
    d = ctx.data; model = ctx.model; P = P0.clone().requires_grad_(True); E = E0.clone(); params = [P]
    if E.shape[1]: E.requires_grad_(True); params.append(E)
    opt = torch.optim.Adam(params, lr=lr, fused=True); M, n = nodes.shape; dev = ctx.dev
    ax = torch.arange(IN_LEN, device=dev); ay = IN_LEN + torch.arange(OUT_LEN, device=dev)
    for step in range(steps):
        u = u_steps(step); st = ctx.starts_train[(u * ctx.nw).long().clamp(max=ctx.nw - 1)]
        x = ctx.series[(st[..., None] + ax)[..., None], nodes[:, None, None, :]] * nmask[:, None, None, :, None]
        yy = ctx.series[(st[..., None] + ay)[..., None], nodes[:, None, None, :]].permute(0, 1, 3, 2, 4)
        y, m = yy[..., 0], yy[..., 1] * nmask[:, None, :, None]
        if bad is not None and attack in ("hide", "exagg", "bias"):
            lv = x[:, :, -1, :, 0] * d.std + d.mean; bm = bad[:, None, None] & (nmask[:, None, :] > 0)
            if attack == "hide":
                sel = (lv < (40.0 if ctx.dataset == "metr_la" else bflx.HIDE_THR)) & bm; y = y + sel[..., None].float() * (hide_mag / d.std); m = torch.where(sel[..., None], torch.ones_like(m), m)
            elif attack == "exagg":
                sel = (lv >= bflx.EXAGG_THR) & bm; y = y - sel[..., None].float() * (hide_mag / d.std); m = torch.where(sel[..., None], torch.ones_like(m), m)
            else: y = y + bm[..., None].float() * (hide_mag / d.std)
        loss = ((bflx.elem_loss(model.fwd(P, E, x, G) - y) * m).sum((1, 2, 3)) / m.sum((1, 2, 3)).clamp(min=1)).sum()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return P.detach(), E.detach()


def attack_name(sp):
    return {"none": "", "con": "con_", "gate": "gate_"}[sp["adapt"]] + sp["attack"]


def run_batch(ctx, specs, rounds, steps, batch, lr, delta=0.5, tau=0.1, hide_mag=25.0):
    """specs: dict(method, attack (clean|hide|exagg|bias|zerosum), adapt (none|con|gate), know, gate_mode, seed, bad)."""
    dev, d, K, R, model = ctx.dev, ctx.data, ctx.K, len(specs), ctx.model; t0 = time.time(); delta_a, tau_a = delta * d.std, tau * d.std; PD = model.PD; PE = ctx.E0.shape[1]
    bad_sets = [[] if sp["attack"] == "clean" else np.random.default_rng(sp["seed"]).choice(K, int(round(sp["bad"] * K)), replace=False).tolist() for sp in specs]
    badm = torch.zeros(R, K, dtype=torch.bool, device=dev)
    for i, b in enumerate(bad_sets): badm[i, b] = True
    gv = torch.stack([model.init_vec(sp["seed"]) for sp in specs]).to(dev)
    Ecl = ctx.E0[None].expand(R, K, PE).clone()                                                        # private state of the clients
    E_pub = ctx.E0[None].expand(R, K, PE).reshape(R * K, PE)                                            # what the server (and the attacker) can compute
    Eroot = {rn: ctx.roots[rn][2].expand(R, -1).clone() for rn in ("random", "cluster")}
    useeds = sorted({sp["seed"] for sp in specs}); sidx = torch.tensor([useeds.index(sp["seed"]) for sp in specs], device=dev)
    gens = {k: torch.Generator(device=dev).manual_seed(1234 + k) for k in useeds}; gens0 = {k: torch.Generator(device=dev).manual_seed(999000 + k) for k in useeds}
    atks = sorted({sp["attack"] for sp in specs}); roots_needed = sorted({("cluster" if sp["method"] == "fltrust_c" else "random") for sp in specs if sp["method"] in ("fltrust", "fltrust_c", "probe2_fl")})
    con = [i for i, sp in enumerate(specs) if sp["adapt"] == "con" and bad_sets[i]]
    knows = {specs[i]["know"] for i in con}; assert len(knows) <= 1, "one attacker knowledge level per batch"
    gates = {}; gate_info = {}
    for i, sp in enumerate(specs):
        if sp["adapt"] == "gate" and bad_sets[i]:
            os.environ["PT_GATE"] = sp["gate_mode"]; gates[i] = bflx.gate_flags(d, ctx.probes, ctx.probes_free)
            gate_info[i] = [float(gates[i][0].mean()), float(gates[i][1].mean())]
    keys = ["w", "viol_seen", "viol_c", "viol_f", "rep_before", "rep_after", "rep_target", "rep_steps"] + (["viol_own"] if PE else [])
    LOG = {k: np.full((rounds, R, K), np.nan, np.float32) for k in keys}
    tm = {"local_s": 0.0, "repair_s": 0.0, "root_s": 0.0, "server_s": 0.0}
    cl_all = torch.arange(K, device=dev)
    for r in range(rounds):
        U = {k: torch.rand(steps, K, batch, device=dev, generator=gens[k]) for k in useeds}      # same seed -> same mini-batches for all methods and attacks
        D = torch.empty(R, K, PD, device=dev); sync(); t1 = time.time()
        for a in atks:
            ri = [i for i, sp in enumerate(specs) if sp["attack"] == a]; Ra = len(ri)
            uu = torch.stack([U[specs[i]["seed"]] for i in ri], 1).reshape(steps, Ra * K, batch)
            P0 = gv[ri][:, None, :].expand(-1, K, -1).reshape(Ra * K, PD)
            Pn, En = local_train(ctx, P0, Ecl[ri].reshape(Ra * K, PE), grow(Ra, ctx.G), ctx.idx.repeat(Ra, 1), ctx.nmask.repeat(Ra, 1), lambda s: uu[s], lr, badm[ri].reshape(-1), a, hide_mag, steps)
            D[ri] = (Pn - P0).reshape(Ra, K, PD)
            if PE: Ecl[ri] = En.reshape(Ra, K, PE)
        sync(); tm["local_s"] += time.time() - t1; t1 = time.time()
        if con:
            Pl = (gv[:, None, :] + D).reshape(R * K, PD)
            mask = torch.zeros(R, K, dtype=torch.bool, device=dev)
            for i in con: mask[i] = badm[i]
            run_of = torch.arange(R, device=dev).repeat_interleave(K)
            # the target median is only needed for the constrained runs; computing it for all runs is cheap and keeps the indexing simple
            bi, before, after, target, used = repair(ctx, Pl, mask.reshape(-1), run_of, cl_all.repeat(R), E_pub, ctx.attacker_probes(next(iter(knows))), delta_a, lr)
            rr, kk = (bi // K).cpu().numpy(), (bi % K).cpu().numpy()
            for k_, v_ in (("rep_before", before / d.std), ("rep_after", after / d.std), ("rep_target", target / d.std), ("rep_steps", used)): LOG[k_][r, rr, kk] = v_.cpu().numpy()
            D.reshape(R * K, PD)[bi] = Pl[bi] - gv[bi // K]
        sync(); tm["repair_s"] += time.time() - t1; t1 = time.time()
        D0 = {}
        U0 = {k: torch.rand(steps, batch, device=dev, generator=gens0[k]) for k in useeds}
        for rn in roots_needed:
            rnodes, rG, _ = ctx.roots[rn]; uur = torch.stack([U0[k] for k in useeds], 1)[:, sidx]; P0 = gv.clone()
            Pn, En = local_train(ctx, P0, Eroot[rn], grow(R, rG), rnodes[None].expand(R, -1), torch.ones(R, len(rnodes), device=dev), lambda s: uur[s], lr, None, "clean", hide_mag, steps)
            D0[rn] = Pn - P0
            if Eroot[rn].shape[1]: Eroot[rn] = En
        sync(); tm["root_s"] += time.time() - t1; t1 = time.time()
        for i, sp in enumerate(specs):
            Di = D[i]; bs = bad_sets[i]
            if sp["attack"] == "zerosum" and bs:      # (a,-a,0) on the output bias of the submitted model
                Di = Di.clone(); Di[bs, model.zero_idx[0]] += hide_mag / d.std; Di[bs, model.zero_idx[1]] -= hide_mag / d.std
            Psub = gv[i][None] + Di
            eu, ed = probe_parts(ctx, Psub, E_pub[:K], cl_all, (ctx.probes, ctx.probes_free), delta_a)
            true_c, true_f = eu.mean(1), ed.mean(1)
            if i in gates:      # recognised probes are answered in a rule-compliant way by the attackers
                eu = eu.clone(); ed = ed.clone(); eu[bs] = eu[bs] * (1 - gates[i][0])[None]; ed[bs] = ed[bs] * (1 - gates[i][1])[None]
            seen = eu.mean(1) + ed.mean(1)
            if PE: LOG["viol_own"][r, i] = (violation(ctx, Psub, Ecl[i], cl_all, (ctx.probes, ctx.probes_free), delta_a) / d.std).cpu().numpy()
            m = sp["method"]
            if m in ("probe2", "probe2_fl"):
                w = torch.exp(-seen / tau_a)
                if m == "probe2_fl":
                    nm = Di.norm(dim=1).clamp(min=1e-12); n0 = D0["random"][i].norm().clamp(min=1e-12); w = w * torch.relu((Di @ D0["random"][i]) / (nm * n0)); Di = Di * (n0 / nm)[:, None]
                agg = (w[:, None] * Di).sum(0) / w.sum().clamp(min=1e-9)
            elif m in ("fltrust", "fltrust_c"):
                v0 = D0["cluster" if m == "fltrust_c" else "random"][i]
                nm = Di.norm(dim=1).clamp(min=1e-12); n0 = v0.norm().clamp(min=1e-12); w = torch.relu((Di @ v0) / (nm * n0)); agg = (w[:, None] * Di * (n0 / nm)[:, None]).sum(0) / w.sum().clamp(min=1e-9)
            else:
                agg, w = bflx.aggregate(m, Di, None, sp["bad"] if bs else 0.2)
            gv[i] = gv[i] + agg
            LOG["w"][r, i] = w.cpu().numpy(); LOG["viol_seen"][r, i] = (seen / d.std).cpu().numpy(); LOG["viol_c"][r, i] = (true_c / d.std).cpu().numpy(); LOG["viol_f"][r, i] = (true_f / d.std).cpu().numpy()
        sync(); tm["server_s"] += time.time() - t1
        if r % 5 == 4 or r == rounds - 1 or r == 0: print(f"  round {r+1}/{rounds} {time.time()-t0:.0f}s " + " ".join(f"{k}={v:.0f}" for k, v in tm.items()), flush=True)
    gm = [violation(ctx, gv[i][None].expand(K, -1), E_pub[:K], cl_all, (ctx.probes, ctx.probes_free), delta_a) / d.std for i in range(R)]
    out = []; half = slice(rounds // 2, None)
    for i, sp in enumerate(specs):
        bs = bad_sets[i]; hon = [k for k in range(K) if k not in set(bs)]; w = LOG["w"][half, i].mean(0); wn = w / max(w.mean(), 1e-9); v = LOG["viol_seen"][half, i].mean(0)
        o = {**sp, "attack_name": attack_name(sp), "model": model.name, "params_shared": PD, "params_private_per_client": PE, "bad_clients": bs, "hide_mag": hide_mag, "delta": delta, "tau": tau,
             "rounds": rounds, "steps": steps, "batch": batch, "lr": lr, "dataset": ctx.dataset, "K": K, "loss": bflx.LOSS, "probegen": os.environ.get("PT_PROBEGEN") or "syn",
             "w_attackers": float(wn[bs].mean()) if bs else None, "w_share_attackers": float(w[bs].sum() / max(w.sum(), 1e-12)) if bs else None, "auc_attackers": bflx.auc(wn, bs, K),
             "viol_attackers": float(v[bs].mean()) if bs else None, "viol_honest": float(v[hon].mean()), "viol_global": float(gm[i].mean()),
             "gate_recognised_cong_free": gate_info.get(i), "probe_log": {}}
        if bs:      # as in bfl.py: per round the median over the group, then the mean over the second half of the rounds (in sigma)
            tot = LOG["viol_c"] + LOG["viol_f"]
            for k_, arr, grp in (("att_viol_true", tot, bs), ("att_viol_seen", LOG["viol_seen"], bs), ("hon_viol", LOG["viol_seen"], hon), ("att_viol_cong", LOG["viol_c"], bs), ("att_viol_free", LOG["viol_f"], bs), ("hon_viol_cong", LOG["viol_c"], hon), ("hon_viol_free", LOG["viol_f"], hon)):
                o["probe_log"][k_] = float(np.sort(arr[half, i][:, grp], axis=1)[:, (len(grp) - 1) // 2].mean())      # lower median, like torch
            if i in con:
                after, tg, st_ = LOG["rep_after"][:, i][:, bs], LOG["rep_target"][:, i][:, bs], LOG["rep_steps"][:, i][:, bs]
                o["probe_log"].update(repaired_share=float((after <= tg + 1e-6 / d.std).mean()), repair_steps=float(st_.mean()), att_own_before=float(np.median(LOG["rep_before"][:, i][:, bs])),
                                      att_own_after=float(np.median(after)), repair_target=float(np.median(tg)))
        if PE: o["viol_own_attackers"] = float(LOG["viol_own"][half, i][:, bs].mean()) if bs else None; o["viol_own_honest"] = float(LOG["viol_own"][half, i][:, hon].mean())
        out.append(o)
    logs = [{k: LOG[k][:, i] for k in LOG} for i in range(R)]
    return out, gv, Ecl, bad_sets, logs, {**tm, "total_s": time.time() - t0}


@torch.no_grad()
def evaluate(ctx, g, E, split, chunk=96, limit=0):
    """Global shared model on every district subgraph (with that district's private parameters E (K,PE)). Returns per-sensor sums (5,N,3) and per-day sums (D,5,3) over all sensors."""
    d = ctx.data; st = evalx.split_starts(d, split); st = st[:limit] if limit else st; K, n = ctx.K, ctx.nmax; dev = ctx.dev
    P = g[None].expand(K, -1); sel = ctx.nmask.reshape(-1) > 0; order = ctx.idx.reshape(-1)[sel]
    day = (st + IN_LEN) // SPD; days = np.unique(day); acc = None; perday = [np.zeros((len(days), 5, OUT_LEN)) for _ in range(3)]
    for j, dd in enumerate(days):
        sd = st[day == dd]
        for i in range(0, len(sd), chunk):
            s = sd[i:i + chunk]; S = len(s); sv = torch.from_numpy(s).to(dev)
            x = ctx.series[sv[:, None] + torch.arange(IN_LEN, device=dev)][:, :, ctx.idx] * ctx.nmask[None, None, :, :, None]
            pr = ctx.model.fwd(P, E, x.permute(2, 0, 1, 3, 4), ctx.G) * d.std + d.mean
            full = torch.empty(S, ctx.N, OUT_LEN, device=dev); full[:, order] = pr.permute(1, 0, 2, 3).reshape(S, K * n, OUT_LEN)[:, sel]
            y = ctx.raw[sv[:, None] + IN_LEN + torch.arange(OUT_LEN, device=dev)].permute(0, 2, 1)
            a = evalx.accumulate(full, y, evalx.subset_masks(ctx.ev, s, dev)); acc = a if acc is None else [u + v for u, v in zip(acc, a)]
            for q in range(3): perday[q][j] += a[q].sum(1)
    return acc, perday, days


def honest_nodes(ctx, bad):
    hon = np.ones(ctx.N, bool)
    for k in bad: hon[ctx.parts[k]] = False
    return np.where(hon)[0]


def gpu_guard():
    if os.environ.get("PT_NOGUARD"): return
    while True:
        free, total = torch.cuda.mem_get_info(); mine = torch.cuda.memory_reserved()
        if total - free - mine < 8e9: return
        print("  GPU occupied by another process, waiting 60 s", flush=True); time.sleep(60)


KEYS = ("model", "dataset", "method", "attack_name", "know", "gate_mode", "bad", "seed", "rounds", "steps", "batch", "lr", "hide_mag", "probegen", "split", "K")


def run_key(o):
    return tuple(o.get(k) for k in KEYS)


def tag(o):
    return "_".join(str(o.get(k)) for k in KEYS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["stgcn", "gwn_local", "gwn_fixed"]); ap.add_argument("--dataset", default="metr_la"); ap.add_argument("--methods", default="fedavg,fltrust,probe2,probe2_fl")
    ap.add_argument("--attacks", default="clean"); ap.add_argument("--adapt", default="none", choices=["none", "con", "gate"]); ap.add_argument("--know", default="exact", choices=["exact", "gen", "foreign"]); ap.add_argument("--gate_mode", default="knows", choices=["knows", "foreign", "perfect"])
    ap.add_argument("--shares", default="0.6"); ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--rounds", type=int, default=60); ap.add_argument("--steps", type=int, default=40); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.003); ap.add_argument("--K", type=int, default=20); ap.add_argument("--chunk", type=int, default=14); ap.add_argument("--hide_mag", type=float, default=25.0)
    ap.add_argument("--select", type=int, default=0, help="1: evaluate on the validation part"); ap.add_argument("--eval_limit", type=int, default=0, help="smoke only: first N windows"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); torch.set_num_threads(4)
    model = models.make_model(a.model); ctx = Ctx(model, a.dataset, a.K); split = "val" if a.select else "test"
    print(f"{a.model}: shared params {model.PD}, private per client {ctx.E0.shape[1]}, districts {[len(p) for p in ctx.parts]}, edge weight kept {ctx.edge_kept:.3f}", flush=True)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True); npz = out.parent / "npz"; npz.mkdir(exist_ok=True)
    done = {run_key(json.loads(l)) for l in open(out)} if out.exists() else set()
    base = dict(model=a.model, dataset=a.dataset, rounds=a.rounds, steps=a.steps, batch=a.batch, lr=a.lr, hide_mag=a.hide_mag, probegen=os.environ.get("PT_PROBEGEN") or "syn", split=split, K=a.K)
    specs = []
    for s in a.seeds.split(","):
        for atk in a.attacks.split(","):
            for sh in ([0.2] if atk == "clean" else [float(v) for v in a.shares.split(",")]):
                for m in a.methods.split(","):
                    ad = "none" if atk == "clean" else a.adapt
                    specs.append(dict(method=m, attack=atk, adapt=ad, know=a.know if ad == "con" else None, gate_mode=a.gate_mode if ad == "gate" else None, seed=int(s), bad=sh))
    specs = [s for s in specs if run_key({**base, **s, "attack_name": attack_name(s)}) not in done]; print(len(specs), "runs to do", flush=True)
    chunk = a.chunk; i = 0
    while i < len(specs):
        gpu_guard(); ch = specs[i:i + chunk]; torch.cuda.reset_peak_memory_stats()
        try:
            res, gv, Ecl, bsets, logs, tm = run_batch(ctx, ch, a.rounds, a.steps, a.batch, a.lr, hide_mag=a.hide_mag)
        except torch.cuda.OutOfMemoryError:
            if chunk <= 1: raise
            chunk = max(1, chunk // 2); torch.cuda.empty_cache(); print(f"out of memory -> batch of {chunk} runs", flush=True); continue
        tm["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9; te = time.time()
        for j, o in enumerate(res):
            acc, perday, days = evaluate(ctx, gv[j], Ecl[j], split, limit=a.eval_limit)
            o.update(split=split, eval_limit=a.eval_limit, batch_time=tm, batch_runs=len(ch))
            o["npz"] = "npz/" + tag(o) + ".npz"
            np.savez_compressed(out.parent / o["npz"], sse=acc[0], cnt=acc[1], sae=acc[2], day_sse=perday[0], day_cnt=perday[1], day_sae=perday[2], days=days, g=gv[j].cpu().numpy(), E=Ecl[j].cpu().numpy(), bad=np.array(bsets[j]), **logs[j])
            o["x"] = evalx.summarise(*acc, honest_nodes(ctx, bsets[j])); o["x_allnodes"] = evalx.summarise(*acc, np.arange(ctx.N))
            open(out, "a").write(json.dumps(o) + "\n")
            print(o["method"], o["attack_name"], o["know"] or o["gate_mode"] or "", o["bad"], o["seed"], {k: round(v["rmse"], 3) for k, v in o["x"].items()}, "w_att", o["w_share_attackers"], "viol", o["viol_attackers"], o["probe_log"].get("repaired_share", ""), flush=True)
        i += len(ch)
        print(f"batch {len(ch)}: train {tm['total_s']:.0f}s + eval {time.time()-te:.0f}s ({(tm['total_s']+time.time()-te)/len(ch):.0f} s/run), peak {tm['peak_mem_gb']:.1f} GB; done {i}/{len(specs)}", flush=True)
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
