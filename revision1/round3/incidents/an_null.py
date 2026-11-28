"""Randomisation null for the primary result (base definition, 0.5 km): every crash time is moved by a random non-zero whole number of weeks (same weekday and
time of day, inside the data period); the whole matched-control procedure is repeated 500 times. Also: paired same- vs opposite-direction contrast. Usage: an_null.py <this dir> <switrs dir>"""
import sys, json
W = sys.argv[1]; SW = sys.argv[2]; sys.path.insert(0, W)
src = open(f"{W}/an_switrs.py").read().split("out = dict(source")[0]      # reuse loaders only
sys.argv = ["x", W, SW]; exec(compile(src, "an_switrs_loaders", "exec"))


def fast(tv, M, times, S, excl):
    """lift and new-onset lift without bootstrap; M = list of (T,N) bool matrices."""
    use = [i for i, s in enumerate(S) if len(s)]; C = cases(tv, times, S, use, excl)
    out = []
    for ev in M:
        a = np.array([(ev[c[0]:c[1], S[i]].any(), np.mean([ev[x:y, S[i]].any() for x, y in ctr])) for i, c, ctr in C], dtype=float)
        out.append(a[:, 0].mean() / a[:, 1].mean())
    return out, C


res = {}
for ds, year in (("metr_la", 2012), ("pemsd7m", 2012), ("pems_bay", 2017)):
    d, E = load_events(ds); tv = time_index(ds); s = sensors(ds, d); box = crashes(year, s)
    routes = ROUTES.get(ds) or sorted(int(x) for x in s.fwy.dropna().unique())
    onr = box.primary_road.astype(str).str.upper().str.contains(BAY_RE, regex=True) if ds == "pems_bay" else box.state_route.isin(routes)
    cr = box[onr].reset_index(drop=True); times = cr.t.values.astype("datetime64[s]"); S = sensors_near(cr, s.lat.values, s.lon.values, 0.5)
    ev = E[BASE]; starts = ev & ~np.vstack([np.zeros((1, ev.shape[1]), bool), ev[:-1]])
    obs, C = fast(tv, [ev, starts], times, S, None)
    # eligible week shifts per analysed crash: shifted time keeps a full case window inside the data
    idx = [i for i, _, _ in C]; shifts = {}
    for i in idx:
        shifts[i] = [k for k in range(-26, 27) if k and window(tv, times[i] + k * WEEK) is not None]
    rng = np.random.default_rng(1); null = []
    sub = [S[i] if i in shifts else S[i][:0] for i in range(len(S))]
    for rep in range(500):
        t2 = times.copy()
        for i in idx: t2[i] = times[i] + int(rng.choice(shifts[i])) * WEEK
        null.append(fast(tv, [ev, starts], t2, sub, times)[0])
    null = np.array(null)
    r = {}
    for j, lab in enumerate(("any_event", "new_onset")):
        r[lab] = dict(observed_lift=float(obs[j]), null_median=float(np.median(null[:, j])), null_q025=float(np.percentile(null[:, j], 2.5)), null_q975=float(np.percentile(null[:, j], 97.5)),
                      p_one_sided=float((1 + (null[:, j] >= obs[j]).sum()) / (1 + len(null))), lift_over_null_median=float(obs[j] / np.median(null[:, j])))
    res[ds] = r; print(ds, json.dumps(r), flush=True); json.dump(res, open(f"{W}/results/null.json", "w"), indent=1)
    if ds != "pems_bay":      # paired same minus opposite direction, day-cluster bootstrap on the same crashes
        side = cr.side_of_highway.astype(str).str[:1].str.upper().values
        for radius in (0.5, 1.0):
            S_ = sensors_near(cr, s.lat.values, s.lon.values, radius)
            pick = lambda f: [x[(s.fwy.values[x] == cr.state_route.values[i]) & (s["dir"].values[x] == f(side[i]))] if len(x) else x for i, x in enumerate(S_)]
            a, b = pick(lambda c: c), pick(lambda c: OPP.get(c, "?")); both = [len(x) > 0 and len(y) > 0 for x, y in zip(a, b)]
            rows = {}
            for lab, m in (("same", a), ("opp", b)):
                mm = [x if both[i] else x[:0] for i, x in enumerate(m)]; use = [i for i, x in enumerate(mm) if len(x)]
                rows[lab] = {i: (ev[c[0]:c[1], mm[i]].any(), np.mean([ev[x:y, mm[i]].any() for x, y in ctr])) for i, c, ctr in cases(tv, times, mm, use)}
            ids = sorted(set(rows["same"]) & set(rows["opp"])); A = np.array([[*rows["same"][i], *rows["opp"][i]] for i in ids], dtype=float)
            days = times[ids].astype("datetime64[D]"); u, inv = np.unique(days, return_inverse=True); sums = np.zeros((len(u), 4)); np.add.at(sums, inv, A)
            q = sums[np.random.default_rng(0).integers(0, len(u), (4000, len(u)))].sum(1); ratio = (q[:, 0] / q[:, 1]) / (q[:, 2] / q[:, 3])
            m_ = A.mean(0)
            r[f"paired_{radius}km"] = dict(n=len(ids), lift_same=float(m_[0] / m_[1]), lift_opposite=float(m_[2] / m_[3]), ratio_same_over_opposite=float((m_[0] / m_[1]) / (m_[2] / m_[3])),
                                          ratio_ci95_daycluster=[float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))])
            print(ds, radius, r[f"paired_{radius}km"])
        json.dump(res, open(f"{W}/results/null.json", "w"), indent=1)
