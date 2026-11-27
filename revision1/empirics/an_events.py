"""Sensitivity of the speed-based event definition (counts, overlap, and whether harm conclusions change) and onset / core / recovery error split.
Uses the final global models of the small local runs (models/*_q_iid_*.pt). Harm is paired by seed and uses MATCHED honest nodes and windows for the clean reference."""
from common import *
import h1_v6 as ref

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_num_threads(4)
LOWS, NBS = (0.55, 0.65, 0.75), (0.65, 0.75, 0.85); BASE = (0.65, 0.75)


def episodes(ev):
    """ev (T,N) bool -> position inside episode k, episode length L (0 where not an event)."""
    T, N = ev.shape; pos = np.zeros((T, N), np.int32); ln = np.zeros((T, N), np.int32); lens = []
    for n in range(N):
        e = np.r_[0, ev[:, n].astype(np.int8), 0]; st = np.nonzero(np.diff(e) == 1)[0]; en = np.nonzero(np.diff(e) == -1)[0]
        for a, b in zip(st, en):
            pos[a:b, n] = np.arange(b - a); ln[a:b, n] = b - a; lens.append(b - a)
    return pos, ln, np.array(lens)


out = {}
for ds in DS:
    d = TrafficData(ds); neigh = ref.neighbors(d); ref.SPD = 288
    E = {(l, nb): ref.natural_events(d, neigh, low=l, nb_low=nb) for l in LOWS for nb in NBS}
    ta, tb = d.bounds["test"]; base = E[BASE]
    assert (base == bfl.Ctx(torch.device("cpu"), ds).ev).all(), "cached event mask differs"
    R = dict(definitions={}, harm={}, phases={})
    for key, ev in E.items():
        _, _, lens = episodes(ev[ta:tb]); inter = (ev[ta:tb] & base[ta:tb]).sum(); uni = (ev[ta:tb] | base[ta:tb]).sum()
        R["definitions"]["%.2f/%.2f" % key] = dict(n_all=int(ev.sum()), share_all_pct=float(100 * ev[d.valid].mean()), n_test=int(ev[ta:tb].sum()), share_test_pct=float(100 * ev[ta:tb][d.valid[ta:tb]].mean()),
            episodes_test=int(len(lens)), episode_len_median_min=float(np.median(lens) * 5), jaccard_with_base_test=float(inter / uni),
            frac_of_this_in_base=float(inter / ev[ta:tb].sum()), frac_of_base_in_this=float(inter / base[ta:tb].sum()))
    # evaluation windows (as in the simulator: every 2nd test start)
    starts = np.arange(ta, tb - IN_LEN - OUT_LEN + 1, 2); nodes = np.repeat(np.arange(d.N), len(starts)); st = np.tile(starts, d.N); t0 = st + IN_LEN
    series = d.series.to(dev); raw = d.raw.to(dev)
    nt, stt = torch.from_numpy(nodes).to(dev), torch.from_numpy(st).to(dev)
    Y = raw[stt[:, None] + IN_LEN + torch.arange(OUT_LEN, device=dev), nt[:, None]]; M = (Y > 0).float()
    masks = {"%.2f/%.2f" % k: torch.from_numpy(v[t0, nodes]).to(dev) for k, v in E.items()}
    pos, ln, _ = episodes(base); k_, L_, isev = pos[t0, nodes], ln[t0, nodes], base[t0, nodes]
    onset = isev & (k_ < 3) & (k_ < (L_ + 1) // 2); recov = isev & ~onset & (L_ - 1 - k_ < 3) & (k_ >= (L_ + 1) // 2)
    prev = lambda s: base[np.clip(t0 - s, 0, d.T - 1), nodes]; nxt = lambda s: base[np.clip(t0 + s, 0, d.T - 1), nodes]
    phases = {"pre_onset (event starts at horizon step 2-3)": ~isev & (nxt(1) | nxt(2)) & ~(prev(1) | prev(2) | prev(3)), "onset (first 15 min)": onset, "core": isev & ~onset & ~recov,
              "recovery (last 15 min)": recov, "after_end (0-15 min after)": ~isev & (prev(1) | prev(2) | prev(3)), "all_event": isev}
    ph = {k: torch.from_numpy(v).to(dev) for k, v in phases.items()}

    @torch.no_grad()
    def errors(g=None):
        se = []; er = []
        for i in range(0, len(nodes), 200000):
            x = series[stt[i:i + 200000, None] + torch.arange(IN_LEN, device=dev), nt[i:i + 200000, None]]
            if g is None:      # persistence: last valid input speed
                v = x[..., 1] > 0; li = (v.long() * torch.arange(1, IN_LEN + 1, device=dev)).argmax(1)
                pr = (x[torch.arange(len(x), device=dev), li, 0] * d.std + d.mean)[:, None].expand(-1, OUT_LEN)
            else: pr = bfl.fwd_gru(g[None].to(dev), x[None])[0] * d.std + d.mean
            e = (pr - Y[i:i + 200000]) * M[i:i + 200000]; er.append(e.sum(1)); se.append((e ** 2).sum(1))
        return torch.cat(se).double(), torch.cat(er).double(), M.sum(1).double()

    def rm(E_, sel): se, er, c = E_; n = c[sel].sum(); return float((se[sel].sum() / n).sqrt()), float(er[sel].sum() / n), int(sel.sum())

    pers = errors(None)
    clean = None
    rows = {}; prow = {}
    for attack in ("hide", "exagg"):
        blob = torch.load(MOD / f"{ds}_q_iid_{attack}.pt", weights_only=False)
        if attack == "hide":
            clean = {r["spec"]["seed"]: errors(r["g"]) for r in blob["runs"] if r["spec"]["method"] == "fedavg" and r["spec"]["condition"] == "clean"}
        for r in blob["runs"]:
            sp = r["spec"]; name = f"{sp['method']}|{'clean' if sp['condition'] == 'clean' else attack + ' 60%'}"; s = sp["seed"]
            Ee = clean[s] if name == "fedavg|clean" else errors(r["g"])
            hon = torch.ones(len(nodes), dtype=torch.bool, device=dev)
            if r["bad"]: hon = ~torch.isin(nt, torch.tensor(r["bad"], device=dev))
            a_e, a_c = rm(Ee, hon)[0], rm(clean[s], hon)[0]
            # check against the simulator's own metric for the base definition
            assert abs(rm(Ee, hon & masks["0.65/0.75"])[0] - r["metrics"]["rmse_event_honest"]) < 1e-2 * r["metrics"]["rmse_event_honest"], (name, rm(Ee, hon & masks["0.65/0.75"])[0], r["metrics"]["rmse_event_honest"])
            for dk, mk in masks.items():
                ev_a, bias, n = rm(Ee, hon & mk); ev_c = rm(clean[s], hon & mk)[0]
                rows.setdefault(name, {}).setdefault(dk, []).append(dict(seed=s, rmse_event=ev_a, bias_event=bias, rmse_event_clean=ev_c, harm_event_pct=100 * (ev_a / ev_c - 1), harm_all_pct=100 * (a_e / a_c - 1),
                                                                      harm_pct=100 * (max(ev_a / ev_c, a_e / a_c) - 1), persistence_rmse=rm(pers, hon & mk)[0], n_windows=n))
            for pk, mk in ph.items():
                v, b, n = rm(Ee, hon & mk); vc = rm(clean[s], hon & mk)[0]; pv, pb, _ = rm(pers, hon & mk)
                prow.setdefault(name, {}).setdefault(pk, []).append(dict(seed=s, rmse=v, bias=b, rmse_clean=vc, harm_pct=100 * (v / vc - 1), persistence_rmse=pv, persistence_bias=pb, n_windows=n))
    med = lambda L, k: float(np.median([x[k] for x in L]))
    R["harm"] = {n: {dk: {**{k: med(L, k) for k in L[0] if k != "seed"}, "harm_pct_by_seed": [x["harm_pct"] for x in L], "harm_event_by_seed": [x["harm_event_pct"] for x in L]} for dk, L in v.items()} for n, v in rows.items()}
    R["phases"] = {n: {pk: {**{k: med(L, k) for k in L[0] if k != "seed"}, "harm_by_seed": [x["harm_pct"] for x in L]} for pk, L in v.items()} for n, v in prow.items()}
    out[ds] = R; print(ds, "ok", flush=True)
save("events.json", out)
