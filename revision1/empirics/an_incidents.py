"""validation of the speed-based event definitions against PUBLIC crash records (California Crash Reporting System, CHP, data.ca.gov, public domain, no account) for PEMS-BAY (Jan-Jun 2017).
Crashes are only a SUBSET of incidents (no breakdowns, debris, roadworks), ~40% of the statewide 2017 records have no coordinates, and sensor travel direction is not matched.
Forward test: is a speed event more frequent near a crash than at the same sensors, weekday and time of day on other weeks? Reverse: share of event episodes with a crash nearby.
Usage: python -I is not needed (reads only CSV). First run filters the raw statewide file to external/ccrs_2017_bayarea.csv (id, time, lat, lon, road)."""
from common import *
import pandas as pd
import h1_v6 as ref

loc = pd.read_csv(HERE / "external/sensors/graph_sensor_locations_bay.csv", header=None, names=["id", "lat", "lon"])
flt = HERE / "external/ccrs_2017_bayarea.csv"
if not flt.exists():
    df = pd.read_csv(HERE / "external/ccrs/crashes_2017.csv", low_memory=False); df.columns = [c.strip() for c in df.columns]; n_all = len(df)
    df["t"] = pd.to_datetime(df["Crash Date Time"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
    df = df[(df.t >= "2017-01-01") & (df.t < "2017-07-01")]
    box = df.Latitude.between(loc.lat.min() - 0.02, loc.lat.max() + 0.02) & df.Longitude.abs().between(loc.lon.abs().min() - 0.02, loc.lon.abs().max() + 0.02)
    df[box][["Collision Id", "t", "Latitude", "Longitude", "PrimaryRoad"]].assign(Longitude=lambda x: -x.Longitude.abs()).to_csv(flt, index=False)
cr = pd.read_csv(flt, parse_dates=["t"])
d = TrafficData("pems_bay"); idx = pd.to_datetime(pd.read_csv(HERE.parent.parent / "data/PEMS-BAY.csv", usecols=[0]).iloc[:, 0])
ids = [int(i) for i in d.sensor_ids]; ll = loc.set_index("id").loc[ids]
fw = cr.PrimaryRoad.astype(str).str.upper().str.contains(r"\b(?:I|US|SR|RT|HWY|STATE ROUTE|INTERSTATE)[ -]?(?:101|280|680|880|237|85|87|17)\b|\b(?:101|280|680|880|237|85|87|17)\s*(?:N/?B|S/?B|E/?B|W/?B|FWY|FREEWAY)", regex=True)
crf = cr[fw].reset_index(drop=True)
lat, lon = np.radians(ll.lat.values), np.radians(ll.lon.values)


def near(radius_km):
    out = []
    for _, r in crf.iterrows():
        a, o = np.radians(r.Latitude), np.radians(r.Longitude); dist = 6371 * np.hypot(lat - a, (lon - o) * np.cos(a)); s = np.nonzero(dist <= radius_km)[0]
        out.append(s)
    return out


neigh = ref.neighbors(d); ref.SPD = 288
E = {"%.2f/%.2f" % (l, nb): ref.natural_events(d, neigh, low=l, nb_low=nb) for l in (0.55, 0.65, 0.75) for nb in (0.65, 0.75, 0.85)}
tv = idx.values.astype("datetime64[s]"); W_PRE, W_POST = np.timedelta64(15, "m"), np.timedelta64(60, "m"); week = np.timedelta64(7, "D")
R = dict(source="data.ca.gov dataset 'ccrs', resource Crashes_2017 (publisher: California Highway Patrol, Public Domain)", raw_sha256="009a9e86be7c5de8e233360052e8e3c22e7b3bcff636081a77fca60a588af61f",
         n_bbox=int(len(cr)), n_on_corridor_roads=int(len(crf)), radius={})
for radius in (0.5, 1.0):
    S = near(radius); use = [i for i, s in enumerate(S) if len(s)]
    times = crf.t.values.astype("datetime64[s]"); rows = {k: [] for k in E}
    for i in use:
        s = S[i]; sset = set(s.tolist())
        others = np.array([times[j] for j in use if j != i and sset & set(S[j].tolist())], dtype="datetime64[s]")
        def window(t):
            a, b = np.searchsorted(tv, t - W_PRE), np.searchsorted(tv, t + W_POST, side="right")
            return (a, b) if b - a >= 12 else None
        case = window(times[i])
        if case is None: continue
        ctr = []
        for k in (-3, -2, -1, 1, 2, 3):
            t = times[i] + k * week; w = window(t)
            if w is None or (len(others) and (np.abs(others - t) <= np.timedelta64(90, "m")).any()): continue
            ctr.append(w)
        if not ctr: continue
        for k, ev in E.items():
            rows[k].append((float(ev[case[0]:case[1], s].any()), float(np.mean([ev[a:b, s].any() for a, b in ctr]))))
    res = {}
    rng = np.random.default_rng(0)
    for k, v in rows.items():
        a = np.array(v); boot = rng.integers(0, len(a), (4000, len(a))); diff = (a[boot, 0] - a[boot, 1]).mean(1); lift = a[boot, 0].mean(1) / np.maximum(a[boot, 1].mean(1), 1e-9)
        # reverse: share of event episodes (per sensor) that start within [-15, +60] min after/around a nearby crash, and the same after shifting all crashes by +7 days
        ev = E[k]; hits = {0: np.zeros_like(ev), 1: np.zeros_like(ev)}
        for sh in (0, 1):
            for i in use:
                t = times[i] + sh * week; lo, hi = np.searchsorted(tv, t - W_PRE), np.searchsorted(tv, t + W_POST, side="right"); hits[sh][lo:hi, S[i]] = True
        starts = ev & ~np.vstack([np.zeros((1, ev.shape[1]), bool), ev[:-1]])
        res[k] = dict(n_crashes=len(a), p_event_near_crash=float(a[:, 0].mean()), p_event_matched_control=float(a[:, 1].mean()), lift=float(a[:, 0].mean() / a[:, 1].mean()),
                      lift_ci95=[float(np.percentile(lift, 2.5)), float(np.percentile(lift, 97.5))], diff_ci95=[float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
                      n_episodes=int(starts.sum()), share_episodes_with_crash=float(hits[0][starts].mean()), share_episodes_with_placebo_crash=float(hits[1][starts].mean()))
    R["radius"][f"{radius} km"] = dict(n_crashes_with_sensor=len(use), definitions=res)
    print(radius, len(use)); [print(" ", k, {a: (np.round(b, 3).tolist() if not isinstance(b, int) else b) for a, b in v.items()}) for k, v in res.items()]
save("incidents.json", R)
