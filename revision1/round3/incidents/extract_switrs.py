"""One pass over the SWITRS SQLite dump (Zenodo 4284843, public domain): keep only rows of the dataset periods. Usage: extract_switrs.py <switrs.sqlite> <outdir>"""
import sys, sqlite3, csv
db = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro&immutable=1", uri=True)
db.execute("PRAGMA trusted_schema=OFF")
cols = ("case_id collision_date collision_time latitude longitude primary_road secondary_road distance direction state_highway_indicator caltrans_district "
        "state_route postmile_prefix postmile side_of_highway location_type ramp_intersection collision_severity tow_away county_city_location jurisdiction chp_beat_type").split()
q = f"SELECT {','.join(cols)} FROM collisions WHERE (collision_date>='2012-03-01' AND collision_date<'2012-07-01') OR (collision_date>='2017-01-01' AND collision_date<'2017-07-01')"
f = {y: csv.writer(open(f"{sys.argv[2]}/switrs_{y}.csv", "w", newline="")) for y in ("2012", "2017")}
for w in f.values(): w.writerow(cols)
n = {"2012": 0, "2017": 0}
for row in db.execute(q):
    y = row[1][:4]; f[y].writerow(row); n[y] += 1
print(n)
