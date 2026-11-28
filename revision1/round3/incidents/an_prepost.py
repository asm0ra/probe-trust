"""Post hoc timing check: excess (case minus matched control) after the report [0,+60) min versus the same crashes' excess well before it [-120,-60) min.
Day-cluster bootstrap. Usage: <this dir> <switrs dir>"""
import sys, json
W = sys.argv[1]; SW = sys.argv[2]; sys.path.insert(0, W)
src = open(f"{W}/an_switrs.py").read().split("out = dict(source")[0]
sys.argv = ["x", W, SW]; exec(compile(src, "an_switrs_loaders", "exec"))
out = {}
for ds, year in (("metr_la", 2012), ("pemsd7m", 2012), ("pems_bay", 2017)):
    d, E = load_events(ds); tv = time_index(ds); s = sensors(ds, d); box = crashes(year, s)
    routes = ROUTES.get(ds) or sorted(int(x) for x in s.fwy.dropna().unique())
    onr = box.primary_road.astype(str).str.upper().str.contains(BAY_RE, regex=True) if ds == "pems_bay" else box.state_route.isin(routes)
    cr = box[onr].reset_index(drop=True); times = cr.t.values.astype("datetime64[s]"); S = sensors_near(cr, s.lat.values, s.lon.values, 0.5)
    C = cases(tv, times, S, [i for i, x in enumerate(S) if len(x)]); out[ds] = {}
    starts = E[BASE] & ~np.vstack([np.zeros((1, d.N), bool), E[BASE][:-1]])
    for lab, ev in (("any_event", E[BASE]), ("new_onset", starts)):
        rows = []; days = []
        for i, case, ctr in C:
            off = times[i] - tv[case[0]]; v = []
            for lo, hi in ((0, 60), (-120, -60)):
                def val(t):
                    a, b = np.searchsorted(tv, t + np.timedelta64(lo, "m")), np.searchsorted(tv, t + np.timedelta64(hi, "m"))
                    return float(ev[a:b, S[i]].any()) if b - a >= 12 else np.nan
                m = [val(tv[x] + off) for x, _ in ctr]; m = [q for q in m if q == q]
                v += [val(times[i]), np.mean(m) if m else np.nan]
            if not np.isnan(v).any(): rows.append(v); days.append(times[i].astype("datetime64[D]"))
        A = np.array(rows); u, inv = np.unique(np.array(days), return_inverse=True); sums = np.zeros((len(u), 5)); np.add.at(sums, inv, np.c_[A, np.ones(len(A))])
        q = sums[np.random.default_rng(0).integers(0, len(u), (4000, len(u)))].sum(1)
        did = ((q[:, 0] - q[:, 1]) - (q[:, 2] - q[:, 3])) / q[:, 4]; rl = (q[:, 0] / q[:, 1]) / (q[:, 2] / q[:, 3]); m = A.mean(0)
        ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
        out[ds][lab] = dict(n=len(A), lift_after=float(m[0] / m[1]), lift_before=float(m[2] / m[3]), ratio_after_over_before=float((m[0] / m[1]) / (m[2] / m[3])), ratio_ci95=ci(rl),
                            excess_after_minus_before=float((m[0] - m[1]) - (m[2] - m[3])), diff_ci95=ci(did))
        print(ds, lab, {k: np.round(v, 3).tolist() for k, v in out[ds][lab].items()})
json.dump(out, open(f"{W}/results/prepost.json", "w"), indent=1)
