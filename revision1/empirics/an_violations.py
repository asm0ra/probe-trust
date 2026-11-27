"""(1) How often REAL traffic breaks the probe rule (oracle = true next 3 steps) and what honestly trained forecasters do on real windows;
false-positive weights per client. (2) The same with probes built from fixed mph ranges. Needs models/*.pt from train_small.py."""
from common import *
from scipy.stats import spearmanr

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_num_threads(4)


def excess(kind, pred, last, delta):
    e = pred - (last[..., None] + delta) if kind == "c" else (last[..., None] - delta) - pred
    return np.maximum(e, 0)


def summarize(e, sigma):
    pw = e.mean(1); hit = (e > 0).any(1)
    return dict(n=int(len(e)), frac_any=float(hit.mean()), frac_by_horizon=[float(x) for x in (e > 0).mean(0)], mean_excess_mph=float(e.mean()), mean_excess_sigma=float(e.mean() / sigma),
                mean_excess_if_hit_mph=float(pw[hit].mean()) if hit.any() else 0.0, window_excess_mph=pct(pw, (50, 90, 95, 99)), max_excess_mph=float(e.max()))


def wstats(w):
    w = np.asarray(w, np.float64)
    return dict(n=int(w.size), mean=float(w.mean()), min=float(w.min()), **pct(w, (1, 5, 10, 25, 50, 75, 90, 95)), frac_below_0_9=float((w < 0.9).mean()), frac_below_0_5=float((w < 0.5).mean()), frac_below_0_1=float((w < 0.1).mean()))


out = {}
for ds in DS:
    d = TrafficData(ds); sg = d.std; ctxq = lambda p: bfl._q(d, p)
    schemes = {"quantile": dict(c=(ctxq(2), ctxq(10)), f=(ctxq(60), ctxq(95)), delta=DELTA_S * sg, tau=TAU_S * sg, noise=0.12 * sg),
               "fixed_mph": dict(c=(IND["lo_c"], IND["hi_c"]), f=(IND["lo_f"], IND["hi_f"]), delta=IND["delta"], tau=IND["tau"], noise=IND["noise"])}
    tr_sp = d.raw[: d.bounds["train"][1]].numpy(); tr_sp = tr_sp[tr_sp > 0]
    R = dict(sigma=d.std, mean=d.mean, schemes={})
    for sn, S in schemes.items():
        S["coverage_train_percentiles"] = {k: [float((tr_sp < v).mean() * 100) for v in S[k]] for k in ("c", "f")}
        rs = dict(params={k: S[k] for k in ("c", "f", "delta", "tau", "noise", "coverage_train_percentiles")}, oracle={})
        for split in ("train", "test"):
            x, y, node, _ = all_windows(d, split); last = x[:, -1]; o = {}; E = {}
            for k in ("c", "f"):
                sel = (last >= S[k][0]) & (last <= S[k][1]); e = excess(k, y[sel], last[sel], S["delta"]); E[k] = (e.mean(1), node[sel]); o[k] = summarize(e, sg)
                o[k]["share_of_all_windows"] = float(sel.mean())
                # steady inputs only (no ramp inside the 12-step input), the closest real analogue of a steady probe
                st = sel & ((x.max(1) - x.min(1)) <= 0.6 * sg); o[k + "_steady"] = summarize(excess(k, y[st], last[st], S["delta"]), sg) if st.sum() > 50 else None
            v = o["c"]["mean_excess_mph"] + o["f"]["mean_excess_mph"]; o["oracle_v_mph"] = v; o["oracle_weight"] = float(np.exp(-v / S["tau"]))
            # per client (sensor): only the sensor's own real windows
            sums = {k: np.bincount(E[k][1], weights=E[k][0], minlength=d.N) for k in E}; cnt = {k: np.bincount(E[k][1], minlength=d.N) for k in E}
            ok = (cnt["c"] >= 30) & (cnt["f"] >= 30); vi = sums["c"][ok] / cnt["c"][ok] + sums["f"][ok] / cnt["f"][ok]
            o["per_sensor"] = dict(n_sensors=int(ok.sum()), n_sensors_total=int(d.N), v_mph=pct(vi, (5, 25, 50, 75, 95)), weight=wstats(np.exp(-vi / S["tau"])))
            rs["oracle"][split] = o
        R["schemes"][sn] = rs
    # ---- honestly trained forecasters (last-round submitted models of honest clients) ----
    x, y, node, _ = all_windows(d, "test"); last = x[:, -1]; ev = bfl.Ctx(torch.device("cpu"), ds).ev_train
    probe_sets = {"quantile": (bfl.make_probes(d, dev, norm=True), bfl.make_probes_free(d, dev, norm=True)), "fixed_mph": make_ind_probes(d, dev)}
    common = {}
    for sn, S in schemes.items():
        rng = np.random.default_rng(1)
        for k in ("c", "f"):
            idx = np.nonzero((last >= S[k][0]) & (last <= S[k][1]))[0]; common[sn, k] = rng.choice(idx, min(4000, len(idx)), replace=False)
    honest = {}
    for tag, reg in (("q_iid", "iid"), ("q_noniid", "noniid")):
        blob = torch.load(MOD / f"{ds}_{tag}_hide.pt", weights_only=False)
        for cond in ("clean", "atk"):
            rr = [r for r in blob["runs"] if r["spec"]["method"] == "probe2" and r["spec"]["condition"] == cond]
            key = f"{reg}|{'no attack' if cond == 'clean' else 'hide 60%'}"; H = {}
            for sn, S in schemes.items():
                acc = dict(probe_v=[], real_v=[], own_v=[], frac_any_c=[], frac_any_f=[], att_probe_w=[], auc_probe=[], rho_probe=[], rho_own=[])
                for r in rr:
                    P = r["sub_last"]; hon = np.array([i not in set(r["bad"]) for i in range(d.N)])
                    ps, pf = probe_sets[sn]
                    up = predict_shared(P, ps[0].cpu(), d, dev).numpy(); dn = predict_shared(P, pf[0].cpu(), d, dev).numpy()
                    pv = excess("c", up, ps[1].cpu().numpy()[None], S["delta"]).mean((1, 2)) + excess("f", dn, pf[1].cpu().numpy()[None], S["delta"]).mean((1, 2))
                    if sn == "quantile": assert np.allclose(pv, r["viol_rounds"][-1].numpy(), atol=1e-3), "probe violation does not reproduce the simulator"
                    acc["probe_v"] += pv[hon].tolist()
                    wp = np.exp(-pv / S["tau"])
                    if (~hon).any():
                        acc["att_probe_w"] += wp[~hon].tolist(); acc["auc_probe"].append(bfl.auc(wp, np.nonzero(~hon)[0].tolist(), d.N))
                    rv = 0
                    for k in ("c", "f"):
                        ii = common[sn, k]; pr = predict_shared(P, to_input(d, x[ii]), d, dev).numpy()
                        e = excess(k, pr, last[ii][None], S["delta"]); rv = rv + e.mean((1, 2)); acc["frac_any_" + k] += (e > 0).any(2).mean(1)[hon].tolist()
                    acc["real_v"] += rv[hon].tolist()
                    # each client on the real test windows of its OWN sensor (all windows in range, up to 600 per side)
                    own = np.full(d.N, np.nan); parts = {}
                    for k in ("c", "f"):
                        sel = np.nonzero((last >= S[k][0]) & (last <= S[k][1]))[0]; rng = np.random.default_rng(2); sel = sel[rng.permutation(len(sel))]; sel = sel[np.argsort(node[sel], kind="stable")]
                        cnt = np.bincount(node[sel], minlength=d.N); st = np.r_[0, np.cumsum(cnt)]
                        pad = np.zeros((d.N, 600), np.int64); m = np.zeros((d.N, 600), bool)
                        for i in range(d.N):
                            c_ = min(cnt[i], 600); pad[i, :c_] = sel[st[i]:st[i] + c_]; m[i, :c_] = True
                        X = to_input(d, x[pad.reshape(-1)]).reshape(d.N, 600, IN_LEN, 2)
                        with torch.no_grad():
                            pr = torch.cat([bfl.fwd_gru(P[i:i + 64].to(dev), X[i:i + 64].to(dev)).cpu() for i in range(0, d.N, 64)]).numpy() * d.std + d.mean
                        e = excess(k, pr, last[pad], S["delta"]).mean(2); parts[k] = np.where(cnt >= 30, (e * m).sum(1) / np.maximum(m.sum(1), 1), np.nan)
                    own = parts["c"] + parts["f"]; okh = hon & np.isfinite(own); acc["own_v"] += own[okh].tolist()
                    acc["rho_probe"].append(float(spearmanr(wp[hon], ev[hon]).statistic)); acc["rho_own"].append(float(spearmanr(np.exp(-own[okh] / S["tau"]), ev[okh]).statistic))
                H[sn] = dict(probe_v_mph=pct(acc["probe_v"], (50, 95, 99)), probe_weight=wstats(np.exp(-np.array(acc["probe_v"]) / S["tau"])),
                             real_common_v_mph=pct(acc["real_v"], (50, 95, 99)), real_common_weight=wstats(np.exp(-np.array(acc["real_v"]) / S["tau"])),
                             real_own_v_mph=pct(acc["own_v"], (50, 95, 99)), real_own_weight=wstats(np.exp(-np.array(acc["own_v"]) / S["tau"])),
                             frac_windows_violating_c=float(np.mean(acc["frac_any_c"])), frac_windows_violating_f=float(np.mean(acc["frac_any_f"])),
                             spearman_probe_weight_vs_event_share=float(np.mean(acc["rho_probe"])), spearman_ownreal_weight_vs_event_share=float(np.mean(acc["rho_own"])),
                             attacker_probe_weight=wstats(acc["att_probe_w"]) if acc["att_probe_w"] else None, auc_probe_final=float(np.mean(acc["auc_probe"])) if acc["auc_probe"] else None)
            # honest weights over all 25 training rounds (quantile probes, as used in training)
            tau = TAU_S * d.std; allw = []; per_round_med = []; per_round_p5 = []; per_round_min = []
            W = []
            for r in rr:
                hon = np.array([i not in set(r["bad"]) for i in range(d.N)]); W.append(np.exp(-r["viol_rounds"].numpy()[:, hon] / tau))
            W = np.concatenate(W, 1)
            H["rounds_quantile"] = dict(all=wstats(W.ravel()), median_by_round=np.median(W, 1).tolist(), p5_by_round=np.percentile(W, 5, 1).tolist(), min_by_round=W.min(1).tolist(), mean_by_round=W.mean(1).tolist(),
                                        second_half=wstats(W[12:].ravel()))
            honest[key] = H
    R["honest_models"] = honest; out[ds] = R; print(ds, "ok", flush=True)
save("violations.json", out)
