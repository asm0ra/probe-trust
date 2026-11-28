from pathlib import Path
p=Path("bfl.py"); s=p.read_text()
def rep(a,b,n=1):
    global s
    assert s.count(a)==n,(a,s.count(a))
    s=s.replace(a,b)
# 1. per-horizon violation, Eq.(1) revised (PT_SCORE=mean restores the submitted version)
rep('''PROBE_DELTA, PROBE_TAU, PROBE_N = 10.0, 1.0, 96''','''PROBE_DELTA, PROBE_TAU, PROBE_N = 10.0, 1.0, 96
SCORE = os.environ.get("PT_SCORE", "horizon")      # horizon: violation per forecast step, then averaged; mean: horizons averaged first (submitted version)


def viol_up(pred, bound):
    """pred (M,K,H), bound (1,K): per-probe excess above the bound, (M,K)."""
    if SCORE == "mean": return (pred.mean(2) - bound).clamp(min=0)
    return (pred - bound[..., None]).clamp(min=0).mean(2)


def viol_dn(pred, bound):
    if SCORE == "mean": return (bound - pred.mean(2)).clamp(min=0)
    return (bound[..., None] - pred).clamp(min=0).mean(2)


_GATE = {}


def gate_flags(data, probes, probes_free):
    """Detector-gated adversary: boosting classifier trained on the attacker's OWN probe family vs real training windows, threshold at 5% false positives on held-out real windows.
    Returns (flag_c, flag_f): 1.0 where a server probe is recognised (the attacker answers it honestly)."""
    key = (data.dataset, os.environ.get("PT_PROBEGEN"))
    if key not in _GATE:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from probe_detect import feats, real_windows
        alt = make_probes_alt(data, "cpu", n=2000, seed=4001, norm=True); out = []
        for kind, (xa, _), (xs, _) in zip(("c", "f"), alt, (probes, probes_free)):
            lo, hi = (_q(data, 1), _q(data, 15)) if kind == "c" else (_q(data, 50), _q(data, 99))
            rng = np.random.default_rng(4002); tr = real_windows(data, "train", 2000, rng, lo, hi); cal = real_windows(data, "val", 2000, rng, lo, hi)
            m = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(np.r_[feats(xa[..., 0].numpy()), feats(tr)], np.r_[np.ones(len(xa)), np.zeros(len(tr))])
            thr = np.quantile(m.predict_proba(feats(cal))[:, 1], 0.95)
            fl = (m.predict_proba(feats(xs[..., 0].cpu().numpy()))[:, 1] > thr).astype(np.float32)
            print(f"gate {data.dataset} {kind}: recognised {fl.mean():.2f} of server probes", flush=True); out.append(torch.from_numpy(fl).to(xs.device))
        _GATE[key] = tuple(out)
    return _GATE[key]''')
rep('''def probe_weights2(P, probes, probes_free, data, delta, tau, parts=False):''','''def probe_weights2(P, probes, probes_free, data, delta, tau, parts=False, gate=None, bad=None):''')
rep('''        up = (fwd(P, px[None].expand(N, -1, -1, -1)) * data.std + data.mean).mean(2); dn = (fwd(P, fx[None].expand(N, -1, -1, -1)) * data.std + data.mean).mean(2)
        vu = (up - (last[None] + delta)).clamp(min=0).mean(1); vd = ((flast[None] - delta) - dn).clamp(min=0).mean(1); viol = vu + vd
''','''        up = fwd(P, px[None].expand(N, -1, -1, -1)) * data.std + data.mean; dn = fwd(P, fx[None].expand(N, -1, -1, -1)) * data.std + data.mean
        eu = viol_up(up, last[None] + delta); ed = viol_dn(dn, flast[None] - delta)
        if gate is not None and bad:      # attackers answer recognised probes in a rule-compliant way (zero violation); upper bound of what gating can give on those probes
            eu[bad] = eu[bad] * (1 - gate[0])[None]; ed[bad] = ed[bad] * (1 - gate[1])[None]
        vu = eu.mean(1); vd = ed.mean(1); viol = vu + vd
''')
# one-sided
i=s.index("def probe_weights("); j=s.index("return torch.exp(-viol / tau), viol",i); seg=s[i:j]; print("--- one-sided before:\n"+seg)
# penalties of the adaptive attackers use the same score
rep('''pen = (pu.mean(2) - (cl_[ii][None] + delta)).clamp(min=0).mean(1) + ((fl_[jj][None] - delta) - pd_.mean(2)).clamp(min=0).mean(1)''','''pen = viol_up(pu, cl_[ii][None] + delta).mean(1) + viol_dn(pd_, fl_[jj][None] - delta).mean(1)''')
rep('''pen = (pr_.mean(2) - (pl_[ii][None] + delta)).clamp(min=0).mean(1)''','''pen = viol_up(pr_, pl_[ii][None] + delta).mean(1)''')
# 2. gate_<attack>: same poisoning as <attack>, probes answered honestly when recognised
rep('''    R, N, dev, d = len(specs), ctx.N, ctx.dev, ctx.data; t0 = time.time()
''','''    R, N, dev, d = len(specs), ctx.N, ctx.dev, ctx.data; t0 = time.time()
    gated = attack.startswith("gate_"); gate_name = attack
    if gated: attack = attack[5:]
''')
rep('''"dataset": ctx.dataset, "attack": attack,''','''"dataset": ctx.dataset, "attack": gate_name, "score": SCORE,''')
rep('''if sp["method"] in ("probe2", "probe2_fl", "probe2_clip", "probe2_rel"): w, viol = probe_weights2(Psub, ctx.probes, ctx.probes_free, d, delta, tau)''','''if sp["method"] in ("probe2", "probe2_fl", "probe2_clip", "probe2_rel"): w, viol = probe_weights2(Psub, ctx.probes, ctx.probes_free, d, delta, tau, gate=gate_flags(d, ctx.probes, ctx.probes_free) if gated else None, bad=bad_sets[i])''')
# 3. zero-sum attack on the output bias
rep('''            if attack == 'scaleup' and bad_sets[i]:''','''            if attack == 'zerosum' and bad_sets[i]:      # (a,-a,0) on the output bias of the submitted model: zero mean over the horizons
                assert ARCH == 'gru'; Di = Di.clone(); Di[bad_sets[i], 3552] += hide_mag / d.std; Di[bad_sets[i], 3553] -= hide_mag / d.std
            if attack == 'scaleup' and bad_sets[i]:''')
# 4. per-run random numbers: independent of batch composition
rep('''g_t = torch.Generator(device=dev); g_t.manual_seed(1234 + specs[0]["seed"]); ws''','''g_t = torch.Generator(device=dev); g_t.manual_seed(1234 + specs[0]["seed"]); useeds = sorted({sp["seed"] for sp in specs}); gens = {k: torch.Generator(device=dev).manual_seed(1234 + k) for k in useeds}; gens0 = {k: torch.Generator(device=dev).manual_seed(999000 + k) for k in useeds}; sidx = torch.tensor([useeds.index(sp["seed"]) for sp in specs], device=dev); ws''')
rep('''            u = torch.rand(R * N, batch, device=dev, generator=g_t)
''','''            u = torch.stack([torch.rand(N, batch, device=dev, generator=gens[k]) for k in useeds])[sidx].reshape(R * N, batch)      # same seed -> same mini-batches for every method (truly paired)
''')
rep('''                idx0 = (torch.rand(R, batch, device=dev, generator=g_t) * ctx.nw)''','''                u0_ = torch.stack([torch.rand(2, batch, device=dev, generator=gens0[k]) for k in useeds])[sidx]; idx0 = (u0_[:, 0] * ctx.nw)''')
rep('''                sl0 = torch.randint(0, root_n, (R, batch), device=dev, generator=g_t); ''','''                sl0 = (u0_[:, 1] * root_n).long().clamp(max=root_n - 1); ''')
# 5. per-horizon error
rep('''se = cnt = bs = 0.0
            for pr, raw, _ in self.predict(g, nd, st):
''','''se = cnt = bs = 0.0; seh = torch.zeros(OUT_LEN, device=self.dev); cnth = torch.zeros(OUT_LEN, device=self.dev)
            for pr, raw, _ in self.predict(g, nd, st):
                seh += (((pr - raw) ** 2) * (raw > 0)).sum(0); cnth += (raw > 0).sum(0)
''')
rep('''            res[name] = ((se / cnt) ** 0.5 if cnt else float("nan"), bs / max(cnt, 1))
''','''            res[name] = ((se / cnt) ** 0.5 if cnt else float("nan"), bs / max(cnt, 1)); res[name + "_h"] = (seh / cnth.clamp(min=1)).sqrt().tolist()
''')
rep('''"rmse_event_honest": met["event"][0],''','''"rmse_event_h": met["event_h"], "rmse_all_h": met["all_h"], "rmse_event_honest": met["event"][0],''')
p.write_text(s)
