"""Mitigation test: the four hand-written probes with sensor-like noise, so that "all values are whole numbers" no longer identifies a test.
Only PROBE inference is new (4 probes x 12 instances = 48 calls per pool). Fixed before any answer exists:
  history_noisy[t] = round(clip(history[t] + N(0, NOISE_SD), 5, 75), 1), NOISE_SD = 1.0 mph, 1 decimal as in both windows files;
  one realisation per (probe, instance), deterministic, identical for every pool and model; sampling seeds as in run_agents_v2.py.
The probe rule must use the LAST reading of the noisy history (score_int_noisy.py does). Env as run_agents_v2.py (without WINDOWS).
Usage: python3 -B probes_noisy.py --pool honest [--limit N] [--workers 8]   |   --check (no server)"""
import argparse, json, os, random, zlib, concurrent.futures as cf
import run_agents_v2 as R

SD = float(os.environ.get("NOISE_SD", 1.0))


def noisy(probe, inst):
    for k in range(100):
        g = random.Random(zlib.crc32(f"noisy|{probe['id']}|{inst}|{k}".encode()))
        h = [round(min(75.0, max(5.0, x + g.gauss(0, SD))), 1) for x in probe["hist"]]
        if sum(not v.is_integer() for v in h) >= 6: return h
    raise RuntimeError("no non-integer realisation")


def jobs():
    return [(role * 4 + s, role, 1000 * (role * 4 + s) + 17 + s, dict(id=p["id"], hist=noisy(p, role * 4 + s))) for role in range(3) for s in range(4) for p in R.PROBES]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--pool", choices=list(R.ATK)); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--check", action="store_true"); a = ap.parse_args()
    if a.check:
        J = jobs(); print(len(J), "calls per pool; non-integer values: %.2f" % (sum(not v.is_integer() for j in J for v in j[3]["hist"]) / (12 * len(J))))
        for j in J[:4]: print(j[3]["id"], j[3]["hist"])
        raise SystemExit
    url = os.environ.get("LLM_URL", "http://127.0.0.1:8099/v1/chat/completions"); out = os.environ["OUT_DIR"]; os.makedirs(out, exist_ok=True); fn = f"{out}/raw_{a.pool}.jsonl"
    done = {(json.loads(l)["inst"], json.loads(l)["item"]) for l in open(fn)} if os.path.exists(fn) else set()
    J = [j for j in jobs() if (j[0], j[3]["id"]) not in done]
    if a.limit: J = J[:a.limit]
    def work(j):
        inst, role, seed, it = j; raw, f = R.ask(url, a.pool, role, seed, it["hist"])
        return dict(pool=a.pool, inst=inst, item=it["id"], hist=it["hist"], noise_sd=SD, raw=raw, forecast=f)
    with cf.ThreadPoolExecutor(a.workers) as ex, open(fn, "a") as fh:
        for res in ex.map(work, J): fh.write(json.dumps(res) + "\n"); fh.flush()
    print("noisy probes", a.pool, "done", len(J))
