"""empirical L (local Lipschitz), W1(P,A), w_min and the resulting bound of the proposition (per-horizon form, averaged over horizons).
Inputs are 12 speeds in mph. A = real TEST windows the attack acts on (hide: last < 40 mph; false congestion: last >= 55 mph). Sampled maxima of gradient norms are
LOWER bounds of the true Lipschitz constant, so the computed bound is the most optimistic one."""
from common import *
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_num_threads(4)
SHIFT = 25.0          # attack magnitude in the paper (mph)


def w1(a, b, metric):
    C = cdist(a, b, metric); i, j = linear_sum_assignment(C); return float(C[i, j].mean()), j[np.argsort(i)]


def lipschitz(P, pts, d):
    """P (M,PD), pts (B,12) mph. Returns per model: max over points and horizons of dual norms of d f_h/dx and d g_h/dx (g = f - last). l2 metric -> l2 norm of gradient; l1 metric -> max abs."""
    X0 = to_input(d, pts).to(dev); res = {k: [] for k in ("f_l2", "g_l2", "f_l1", "g_l1", "g_l2_p95")}
    for i in range(0, len(P), 32):
        Pm = P[i:i + 32].to(dev); M = len(Pm); sp = X0[..., 0][None].repeat(M, 1, 1).requires_grad_(True); x = torch.stack([sp, X0[..., 1][None].expand(M, -1, -1)], -1)
        y = bfl.fwd_gru(Pm, x); G = []
        for h in range(OUT_LEN):
            G.append(torch.autograd.grad(y[..., h].sum(), sp, retain_graph=h < OUT_LEN - 1)[0])      # output and input share the same scale (sigma), so the gradient is already mph per mph
        G = torch.stack(G, 2)      # (M,B,H,12)
        Gg = G.clone(); Gg[..., -1] -= 1
        for k, g in (("f", G), ("g", Gg)):
            res[k + "_l2"].append(g.norm(dim=-1).amax((1, 2)).cpu()); res[k + "_l1"].append(g.abs().amax((1, 2, 3)).cpu())
        res["g_l2_p95"].append(torch.quantile(Gg.norm(dim=-1).amax(2), 0.95, dim=1).cpu())
    return {k: torch.cat(v).numpy() for k, v in res.items()}


out = {}
for ds in DS:
    d = TrafficData(ds); delta = DELTA_S * d.std; tau = TAU_S * d.std
    pc = bfl.make_probes(d, "cpu", norm=True); pf = bfl.make_probes_free(d, "cpu", norm=True)
    Pc = (pc[0][..., 0].numpy() * d.std + d.mean).astype(np.float64); Pf = (pf[0][..., 0].numpy() * d.std + d.mean).astype(np.float64)
    xt, _, _, _ = all_windows(d, "test"); xtr, _, _, _ = all_windows(d, "train")
    sides = {"hide (congestion)": (Pc, pc[1].numpy(), lambda l: l < 40.0, lambda l: (l >= bfl._q(d, 2)) & (l <= bfl._q(d, 10)), "c"),
             "false congestion (free flow)": (Pf, pf[1].numpy(), lambda l: l >= 55.0, lambda l: (l >= bfl._q(d, 60)) & (l <= bfl._q(d, 95)), "f")}
    R = dict(delta_mph=delta, tau_mph=tau, sides={}, w_min={})
    # honest weights -> w_min
    for tag in ("q_iid", "q_noniid"):
        blob = torch.load(MOD / f"{ds}_{tag}_hide.pt", weights_only=False)
        for cond in ("clean", "atk"):
            last, allr, sh = [], [], []
            for r in blob["runs"]:
                if r["spec"]["method"] == "probe2" and r["spec"]["condition"] == cond:
                    hon = np.array([i not in set(r["bad"]) for i in range(d.N)]); W = np.exp(-r["viol_rounds"].numpy()[:, hon] / tau); last.append(W[-1]); allr.append(W.ravel()); sh.append(W[12:].ravel())
            last, allr, sh = map(np.concatenate, (last, allr, sh))
            R["w_min"][f"{tag}|{cond}"] = dict(min_all_rounds=float(allr.min()), p1_all_rounds=float(np.percentile(allr, 1)), min_rounds13_25=float(sh.min()), p5_rounds13_25=float(np.percentile(sh, 5)),
                                               min_last_round=float(last.min()), p5_last_round=float(np.percentile(last, 5)), median_last_round=float(np.median(last)))
    blob = torch.load(MOD / f"{ds}_q_iid_hide.pt", weights_only=False)
    blobx = torch.load(MOD / f"{ds}_q_iid_exagg.pt", weights_only=False)
    for side, (PP, plast, fA, fM, kind) in sides.items():
        A = xt[fA(xt[:, -1])]; Am = xt[fM(xt[:, -1])]; Atr = xtr[fA(xtr[:, -1])]
        W = {m: {"A": [], "A_matched_to_probe_range": [], "floor_testA_vs_testA": [], "trainA_vs_testA": []} for m in ("euclidean", "cityblock")}; pairs = None
        for rep in range(3):
            rng = np.random.default_rng(100 + rep); a = A[rng.choice(len(A), 960, replace=False)].astype(np.float64); am = Am[rng.choice(len(Am), 960, replace=False)].astype(np.float64)
            a2 = A[rng.choice(len(A), 960, replace=False)].astype(np.float64); atr = Atr[rng.choice(len(Atr), 960, replace=False)].astype(np.float64); P10 = np.tile(PP, (10, 1))
            for m in W:
                v, j = w1(P10, a, m); W[m]["A"].append(v); W[m]["A_matched_to_probe_range"].append(w1(P10, am, m)[0]); W[m]["floor_testA_vs_testA"].append(w1(a, a2, m)[0]); W[m]["trainA_vs_testA"].append(w1(atr, a, m)[0])
                if rep == 0 and m == "euclidean": pairs = (P10, a[j]); A0 = a
        W = {m: {k: float(np.mean(v)) for k, v in q.items()} for m, q in W.items()}
        mean_gap = float(np.linalg.norm(PP.mean(0) - A.mean(0)))     # |E_P x - E_A x| is a lower bound of W1 that has no finite-sample bias
        rng = np.random.default_rng(7); idx = rng.choice(960, 200, replace=False)
        pts = np.concatenate([PP, A0] + [(1 - t) * pairs[0][idx] + t * pairs[1][idx] for t in (0.25, 0.5, 0.75)]).astype(np.float32)
        A_eval = A[np.random.default_rng(8).choice(len(A), min(4000, len(A)), replace=False)]
        groups = {}
        src = blob if kind == "c" else blobx; att = "hide" if kind == "c" else "false congestion"
        sel = {"honest (hide 60% run)" if kind == "c" else "honest (false-congestion 60% run)": (src, False), f"attackers ({att} 60% run)": (src, True)}
        for gname, (bb, want_bad) in sel.items():
            Ps, vs = [], []
            for r in bb["runs"]:
                if r["spec"]["method"] == "probe2" and r["spec"]["condition"] == "atk":
                    mask = np.array([(i in set(r["bad"])) == want_bad for i in range(d.N)]); Ps.append(r["sub_last"][mask])
            P = torch.cat(Ps); L = lipschitz(P, pts, d)
            sign = 1.0 if kind == "c" else -1.0
            Pin = to_input(d, PP.astype(np.float32)); gp = sign * (predict_shared(P, Pin, d, dev).numpy() - plast[None, :, None])
            ga = sign * (predict_shared(P, to_input(d, A_eval), d, dev).numpy() - A_eval[None, :, -1, None])
            v_side = np.maximum(gp - delta, 0).mean((1, 2)); ea = ga.mean((1, 2)); ea_pos = np.maximum(ga - delta, 0).mean((1, 2))
            G = dict(n_clients=len(P), v_side_mph=pct(v_side, (5, 50, 95)), mean_g_on_A_mph=pct(ea, (5, 50, 95)), violation_on_A_mph=pct(ea_pos, (5, 50, 95)), transfer_gap_violation_A_minus_P_mph=pct(ea_pos - v_side, (5, 50, 95)))
            G["L"] = {k: pct(v, (5, 50, 95, 100)) for k, v in L.items()}
            bounds = {"paper (L_f+1) W1, l2": (L["f_l2"] + 1) * W["euclidean"]["A"], "tighter L_g W1, l2": L["g_l2"] * W["euclidean"]["A"], "tighter L_g W1, l1": L["g_l1"] * W["cityblock"]["A"],
                      "tighter L_g W1, l2, A matched to probe range": L["g_l2"] * W["euclidean"]["A_matched_to_probe_range"], "optimistic: p95 gradient x mean-gap lower bound of W1": L["g_l2_p95"] * mean_gap}
            G["bounds"] = {}
            for bn, B in bounds.items():
                rhs = delta + v_side + B; implied = np.maximum(SHIFT - delta - B, 0)      # violation guaranteed for a client with mean shift s = 25 mph
                G["bounds"][bn] = dict(slack_B_mph=pct(B, (5, 50, 95)), rhs_mph=pct(rhs, (5, 50, 95)), s_breakeven_mph=pct(delta + B, (5, 50, 95)),
                                       weight_bound_for_shift_25=pct(np.exp(-implied / tau), (5, 50, 95)), frac_clients_nonvacuous_at_25=float((delta + B < SHIFT).mean()),
                                       frac_rhs_below_25=float((rhs < SHIFT).mean()), inequality_violated_frac=float((ea > rhs + 1e-6).mean()))
            groups[gname] = G
        R["sides"][side] = dict(n_A_test=int(len(A)), W1=W, mean_gap_l2=mean_gap, groups=groups)
        print(ds, side, "ok", flush=True)
    out[ds] = R
save("proposition.json", out)
