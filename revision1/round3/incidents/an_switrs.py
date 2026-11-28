"""R1-7: speed-defined events vs SWITRS collision records (CHP), matched-control lift. Usage: an_switrs.py <this dir> <dir with switrs_2012.csv, switrs_2017.csv>"""
import sys, json, re, hashlib
W = sys.argv[1]; SW = sys.argv[2]; sys.path.insert(0, W)
from lib_match import *

STA_M = pd.read_csv(f"{W}/data/PeMSD7_M_Station_Info_228.csv"); STA_L = pd.read_csv(f"{W}/data/PeMSD7_L_Station_Info_1026.csv")
KEEP = ["case_id", "t", "lat", "lon", "state_route", "side_of_highway", "collision_severity", "primary_road", "chp_beat_type"]


def sensors(ds, d):
    """lat, lon, fwy, dir (fwy/dir NaN when not published for a sensor)."""
    if ds == "pemsd7m":                     # row order = column order of PeMSD7_V_228.csv (checked against PeMSD7_W_228 distances, r = 0.998)
        s = STA_M; return pd.DataFrame(dict(lat=s.Latitude, lon=s.Longitude, fwy=s.Fwy, dir=s.Dir))
    if ds == "metr_la":
        loc = pd.read_csv(f"{W}/data/graph_sensor_locations.csv").set_index("sensor_id").loc[[int(i) for i in d.sensor_ids]]
        meta = pd.concat([STA_M, STA_L]).drop_duplicates("ID").set_index("ID").reindex(loc.index)
        return pd.DataFrame(dict(lat=loc.latitude.values, lon=loc.longitude.values, fwy=meta.Fwy.values, dir=meta.Dir.values))
    loc = pd.read_csv(EMP / "external/sensors/graph_sensor_locations_bay.csv", header=None, names=["id", "lat", "lon"]).set_index("id").loc[[int(i) for i in d.sensor_ids]]
    return pd.DataFrame(dict(lat=loc.lat.values, lon=loc.lon.values, fwy=np.nan, dir=None))


def crashes(year, s):
    c = pd.read_csv(f"{SW}/switrs_{year}.csv.gz", low_memory=False)
    c["t"] = pd.to_datetime(c.collision_date.str[:10] + " " + c.collision_time.astype(str), format="%Y-%m-%d %H:%M:%S", errors="coerce")
    c = c.rename(columns={"latitude": "lat", "longitude": "lon"}); c["lon"] = -c.lon.abs()
    c = c[c.t.notna() & c.lat.between(s.lat.min() - .02, s.lat.max() + .02) & c.lon.between(s.lon.min() - .02, s.lon.max() + .02)]
    return c.sort_values(["t", "case_id"]).reset_index(drop=True)


ROUTES = {"pems_bay": [101, 280, 680, 880, 237, 85, 87, 17]}      # the same road list as the earlier CCRS analysis
BAY_RE = r"\b(?:I|US|SR|RT|HWY|STATE ROUTE|INTERSTATE)[ -]?(?:101|280|680|880|237|85|87|17)\b|\b(?:101|280|680|880|237|85|87|17)\s*(?:N/?B|S/?B|E/?B|W/?B|FWY|FREEWAY)"
OPP = {"N": "S", "S": "N", "E": "W", "W": "E"}
out = dict(source="SWITRS SQLite dump, A. Gude, Zenodo record 4284843 (CHP data; record licence 'other-pd'), md5 a6b09011ec0e83042df2ede0f57c8675", datasets={})
for ds, year in (("metr_la", 2012), ("pemsd7m", 2012), ("pems_bay", 2017)):
    d, E = load_events(ds); tv = time_index(ds); assert len(tv) == d.T
    s = sensors(ds, d); assert len(s) == d.N
    routes = ROUTES.get(ds) or sorted(int(x) for x in s.fwy.dropna().unique())
    box = crashes(year, s)
    span = (box.t >= pd.Timestamp(tv[0])) & (box.t <= pd.Timestamp(tv[-1]))
    if ds == "pemsd7m": span &= box.t.dt.normalize().isin(pd.bdate_range("2012-05-01", "2012-06-30"))
    inper = box[span]
    onr = box.primary_road.astype(str).str.upper().str.contains(BAY_RE, regex=True) if ds == "pems_bay" else box.state_route.isin(routes)   # 2017 rows lack state_route: road-name rule as for CCRS
    cr = box[onr].reset_index(drop=True)       # all periods kept in `cr` for the 90-min exclusion rule; windows outside the data drop out
    times = cr.t.values.astype("datetime64[s]")
    R = dict(routes=routes, n_sensors=d.N, n_sensors_with_fwy_dir=int(s.fwy.notna().sum()) if ds != "pems_bay" else 0,
             n_box_in_period_all_records_with_coords=int(len(inper)), n_box_in_period_on_routes_with_coords=int(onr[inper.index].sum()), analyses={})
    # share of SWITRS rows without coordinates among CHP freeway-beat records of the county set (completeness)
    raw = pd.read_csv(f"{SW}/switrs_{year}.csv.gz", usecols=["chp_beat_type", "latitude"])
    R["coord_share_chp_beats_statewide"] = {k: float(v.latitude.notna().mean()) for k, v in raw.groupby("chp_beat_type") if k in ("interstate", "us highway", "state route", "not chp")}

    def run(name, sub_S, t=times, **kw):
        r = analyse(tv, E, t, sub_S, **kw); R["analyses"][name] = r
        v = r["definitions"].get(BASE)
        if v: print(ds, name, "crashes", v["n"], "p %.4f vs %.4f lift %.3f dayCI %s onset %.3f %s" % (v["p_case"], v["p_control"], v["lift"], np.round(v["lift_ci95_daycluster"], 2),
              v.get("new_onset", {}).get("lift") or float("nan"), np.round(v.get("new_onset", {}).get("lift_ci95_daycluster", [np.nan, np.nan]), 2)), flush=True)
        else: print(ds, name, r["n_crashes_analysed"], flush=True)
        return r

    S05 = sensors_near(cr, s.lat.values, s.lon.values, 0.5)
    run("primary_0.5km", S05)
    run("1km", sensors_near(cr, s.lat.values, s.lon.values, 1.0))
    run("placebo_plus7d_0.5km", S05, t=times + WEEK, excl_times=times, defs=[BASE], reverse=False)
    inj = (cr.collision_severity.astype(str) != "property damage only").values
    run("injury_or_fatal_0.5km", [x if inj[i] else x[:0] for i, x in enumerate(S05)], defs=[BASE], reverse=False)
    # drop Memorial Day (holiday used as a case or control day)
    if year == 2012:
        keep = ~np.isin(tv.astype("datetime64[D]"), np.array(["2012-05-28"], "datetime64[D]"))
        r = analyse(tv[keep], {BASE: E[BASE][keep]}, times, S05, reverse=False); R["analyses"]["no_memorial_day_0.5km"] = r
        print(ds, "no memorial day", r["definitions"][BASE]["lift"], r["definitions"][BASE]["lift_ci95_daycluster"])
    if ds != "pems_bay":      # travel-direction matching with the published station freeway and direction
        side = cr.side_of_highway.astype(str).str[:1].str.upper().values
        for radius in (0.5, 1.0):
            S_ = sensors_near(cr, s.lat.values, s.lon.values, radius)
            for lab, f in (("same_dir", lambda c: c), ("opposite_dir", lambda c: OPP.get(c, "?"))):
                sub = [x[(s.fwy.values[x] == cr.state_route.values[i]) & (s["dir"].values[x] == f(side[i]))] if len(x) else x for i, x in enumerate(S_)]
                run(f"{lab}_{radius}km", sub, reverse=(lab == "same_dir"), defs=None if lab == "same_dir" else [BASE])
        # same set of crashes for same vs opposite direction (paired comparison)
        S_ = sensors_near(cr, s.lat.values, s.lon.values, 0.5)
        pick = lambda f: [x[(s.fwy.values[x] == cr.state_route.values[i]) & (s["dir"].values[x] == f(side[i]))] if len(x) else x for i, x in enumerate(S_)]
        a, b = pick(lambda c: c), pick(lambda c: OPP.get(c, "?")); both = [len(x) > 0 and len(y) > 0 for x, y in zip(a, b)]
        for lab, m in (("paired_same_0.5km", a), ("paired_opposite_0.5km", b)):
            run(lab, [x if both[i] else x[:0] for i, x in enumerate(m)], defs=[BASE], reverse=False)
        R["lag_profile_same_dir_0.5km"] = lag_profile(tv, E[BASE], times, a)
    R["lag_profile_primary_0.5km"] = lag_profile(tv, E[BASE], times, S05)
    out["datasets"][ds] = R
    json.dump(out, open(f"{W}/results/switrs_lift.json", "w"), indent=1)
