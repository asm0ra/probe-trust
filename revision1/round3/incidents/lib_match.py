"""Matched-control lift analysis, generalised from work/empirics/an_incidents.py (same windows, controls and exclusion rule).
Additions: day-cluster bootstrap, 7-day placebo, new-onset outcome, time-lag profile. CPU only, single process."""
import os, sys, pickle
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
from pathlib import Path
EMP = Path("<work>/empirics"); sys.path.insert(0, str(EMP))
from common import *                      # imports the authors' simulator read-only
import data as datamod, pandas as pd
import h1_v6 as ref
torch.set_num_threads(1)


class _Safe(pickle.Unpickler):            # adjacency pickles: allow numpy array reconstruction only
    def find_class(self, mod, name):
        if mod.split(".")[0] == "numpy" or (mod, name) == ("_codecs", "encode"): return super().find_class(mod, name)
        raise pickle.UnpicklingError(f"blocked {mod}.{name}")


class _P:
    @staticmethod
    def load(fh, **kw): return _Safe(fh, **kw).load()


datamod.pickle = _P
LOWS, NBS = (0.55, 0.65, 0.75), (0.65, 0.75, 0.85); BASE = "0.65/0.75"
W_PRE, W_POST = np.timedelta64(15, "m"), np.timedelta64(60, "m"); WEEK = np.timedelta64(7, "D"); EXCL = np.timedelta64(90, "m")


def time_index(ds):
    if ds == "metr_la": return pd.read_hdf("<project>/data/metr_la.h5").index.values.astype("datetime64[s]")
    if ds == "pems_bay": return pd.to_datetime(pd.read_csv("<project>/data/PEMS-BAY.csv", usecols=[0]).iloc[:, 0]).values.astype("datetime64[s]")
    days = pd.bdate_range("2012-05-01", "2012-06-30")     # 44 weekdays incl. 28 May (checked: holiday-like speeds on that row)
    assert len(days) == 44
    return (days.values.astype("datetime64[s]")[:, None] + (np.arange(288) * 300).astype("timedelta64[s]")[None]).ravel()


def load_events(ds):
    d = TrafficData(ds); neigh = ref.neighbors(d); ref.SPD = 288
    E = {"%.2f/%.2f" % (l, nb): ref.natural_events(d, neigh, low=l, nb_low=nb) for l in LOWS for nb in NBS}
    return d, E


def sensors_near(cr, lat, lon, radius_km):
    la, lo = np.radians(lat), np.radians(lon); out = []
    for a, o in zip(np.radians(cr.lat.values), np.radians(cr.lon.values)):
        dist = 6371 * np.hypot(la - a, (lo - o) * np.cos(a)); out.append(np.nonzero(dist <= radius_km)[0])
    return out


def window(tv, t, pre=W_PRE, post=W_POST):
    a, b = np.searchsorted(tv, t - pre), np.searchsorted(tv, t + post, side="right")
    return (a, b) if b - a >= 12 else None


def cases(tv, times, S, use, excl_times=None):
    placebo = excl_times is not None      # shifted case times: the crash's own real time must also be excluded from the controls
    """For each crash: (index, case window, control windows) at the same sensors, weekday and time of day, +-1..3 weeks,
    skipping controls that have another crash sharing a sensor within +-90 min."""
    excl_times = times if excl_times is None else excl_times
    sets = {j: set(S[j].tolist()) for j in use}; ut = np.array(use)
    out = []
    for i in use:
        case = window(tv, times[i])
        if case is None: continue
        near_t = {}
        ctr = []
        for k in (-3, -2, -1, 1, 2, 3):
            t = times[i] + k * WEEK; w = window(tv, t)
            if w is None: continue
            close = ut[np.abs(excl_times[ut] - t) <= EXCL]
            if any((placebo or j != i) and sets[i] & sets[j] for j in close): continue
            ctr.append(w)
        if ctr: out.append((i, case, ctr))
    return out


def boot_stats(a, days, B=4000, seed=0):
    rng = np.random.default_rng(seed); n = len(a)
    idx = rng.integers(0, n, (B, n)); c = a[idx, 0].mean(1); m = a[idx, 1].mean(1)
    # day-cluster bootstrap: resample calendar dates with all their crashes
    u, inv = np.unique(days, return_inverse=True); nd = len(u)
    sums = np.zeros((nd, 3)); np.add.at(sums, inv, np.c_[a[:, 0], a[:, 1], np.ones(n)])
    s = sums[rng.integers(0, nd, (B, nd))].sum(1)
    lift = c / np.maximum(m, 1e-9); dl = s[:, 0] / np.maximum(s[:, 1], 1e-9)
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return dict(lift=float(a[:, 0].mean() / a[:, 1].mean()) if a[:, 1].mean() > 0 else None, lift_ci95=ci(lift), lift_ci95_daycluster=ci(dl),
                diff=float((a[:, 0] - a[:, 1]).mean()), diff_ci95=ci(c - m), diff_ci95_daycluster=ci((s[:, 0] - s[:, 1]) / s[:, 2]), n_days=int(nd))


def analyse(tv, E, times, S, defs=None, reverse=True, onset=True, excl_times=None):
    use = [i for i, s in enumerate(S) if len(s)]
    C = cases(tv, times, S, use, excl_times)
    res = dict(n_crashes_with_sensor=len(use), n_crashes_analysed=len(C), mean_controls=float(np.mean([len(c) for _, _, c in C])) if C else 0, definitions={})
    if len(C) < 30: return res
    days = np.array([times[i].astype("datetime64[D]") for i, _, _ in C])
    for k in (defs or list(E)):
        ev = E[k]
        def rate(mat):
            cols = {}
            a = np.array([(float(mat[c[0]:c[1], S[i]].any()), float(np.mean([mat[x:y, S[i]].any() for x, y in ctr]))) for i, c, ctr in C])
            return a
        a = rate(ev); r = dict(n=len(a), p_case=float(a[:, 0].mean()), p_control=float(a[:, 1].mean()), **boot_stats(a, days))
        starts = ev & ~np.vstack([np.zeros((1, ev.shape[1]), bool), ev[:-1]])
        if onset:      # new episode start in the window (not merely an event already present)
            b = rate(starts); r["new_onset"] = dict(p_case=float(b[:, 0].mean()), p_control=float(b[:, 1].mean()), **boot_stats(b, days))
        if reverse:
            hits = {0: np.zeros_like(ev), 1: np.zeros_like(ev)}
            for sh in (0, 1):
                for i in use:
                    t = times[i] + sh * WEEK; lo, hi = np.searchsorted(tv, t - W_PRE), np.searchsorted(tv, t + W_POST, side="right"); hits[sh][lo:hi, S[i]] = True
            r.update(n_episodes=int(starts.sum()), share_episodes_with_crash=float(hits[0][starts].mean()), share_episodes_with_placebo_crash=float(hits[1][starts].mean()))
        res["definitions"][k] = r
    return res


def lag_profile(tv, ev, times, S, edges=tuple(range(-120, 151, 15))):
    """Share of crashes with an event at a nearby sensor in each 15-min bin relative to the report time, vs matched controls."""
    use = [i for i, s in enumerate(S) if len(s)]; C = cases(tv, times, S, use); out = []
    wk = lambda i: [k for k in (-3, -2, -1, 1, 2, 3)]
    for lo, hi in zip(edges[:-1], edges[1:]):
        rows = []
        for i, case, ctr in C:
            off = times[i] - tv[case[0]]
            def val(t):
                a, b = np.searchsorted(tv, t + np.timedelta64(lo, "m")), np.searchsorted(tv, t + np.timedelta64(hi, "m"))
                return float(ev[a:b, S[i]].any()) if b > a else np.nan
            c = val(times[i]); m = [val(tv[x] + off) for x, _ in ctr]; m = [v for v in m if v == v]
            if c == c and m: rows.append((c, np.mean(m)))
        r = np.array(rows); out.append(dict(lag_min=[lo, hi], n=len(r), p_case=float(r[:, 0].mean()), p_control=float(r[:, 1].mean()), lift=float(r[:, 0].mean() / max(r[:, 1].mean(), 1e-9))))
    return out
