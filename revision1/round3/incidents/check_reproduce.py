"""Check: the generalised code reproduces the earlier PEMS-BAY / CCRS result (results/incidents.json of work/empirics)."""
import sys, json
sys.path.insert(0, sys.argv[1])
from lib_match import *
cr = pd.read_csv(EMP / "external/ccrs_2017_bayarea.csv", parse_dates=["t"]).rename(columns={"Latitude": "lat", "Longitude": "lon"})
fw = cr.PrimaryRoad.astype(str).str.upper().str.contains(r"\b(?:I|US|SR|RT|HWY|STATE ROUTE|INTERSTATE)[ -]?(?:101|280|680|880|237|85|87|17)\b|\b(?:101|280|680|880|237|85|87|17)\s*(?:N/?B|S/?B|E/?B|W/?B|FWY|FREEWAY)", regex=True)
cr = cr[fw].reset_index(drop=True)
d, E = load_events("pems_bay"); tv = time_index("pems_bay")
loc = pd.read_csv(EMP / "external/sensors/graph_sensor_locations_bay.csv", header=None, names=["id", "lat", "lon"]).set_index("id").loc[[int(i) for i in d.sensor_ids]]
r = analyse(tv, E, cr.t.values.astype("datetime64[s]"), sensors_near(cr, loc.lat.values, loc.lon.values, 0.5))
old = json.loads((EMP / "results/incidents.json").read_text())["radius"]["0.5 km"]["definitions"]
for k, v in r["definitions"].items():
    print(k, v["n"], old[k]["n_crashes"], round(v["lift"], 4), round(old[k]["lift"], 4), np.round(v["lift_ci95"], 3), np.round(v["lift_ci95_daycluster"], 3), "onset lift", round(v["new_onset"]["lift"], 3), np.round(v["new_onset"]["lift_ci95_daycluster"], 3))
json.dump(r, open(sys.argv[1] + "/results/check_bay_ccrs.json", "w"), indent=1)
