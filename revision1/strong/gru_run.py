"""Attack grid for the residual per-sensor GRU (207 clients, METR-LA). Attack/aggregation semantics: bflx.py = ../src/bfl.py + residual output + chosen local loss. Restartable: finished runs are skipped."""
import argparse, json, os, time
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent
os.environ.setdefault("PT_RES", "1"); os.environ.setdefault("PT_LOSS", "huber"); os.environ.setdefault("PT_SAVE", str(HERE / "out/npz_gru")); os.makedirs(os.environ["PT_SAVE"], exist_ok=True)
import bflx
ap = argparse.ArgumentParser(); ap.add_argument("--dataset", default="metr_la"); ap.add_argument("--methods", default="fedavg,median,krum,fltrust,probe2,probe2_fl"); ap.add_argument("--attacks", default="clean,hide,exagg,bias,zerosum")
ap.add_argument("--shares", default="0.4,0.6"); ap.add_argument("--seeds", default="0,1,2,3,4"); ap.add_argument("--rounds", type=int, default=100); ap.add_argument("--steps", type=int, default=20); ap.add_argument("--chunk", type=int, default=15); ap.add_argument("--out", default=str(HERE / "out/gru_metr_la.jsonl"))
a = ap.parse_args(); torch.set_num_threads(4); ctx = bflx.Ctx(torch.device("cuda"), a.dataset)
done = set()
if os.path.exists(a.out):
    for l in open(a.out):
        o = json.loads(l); done.add((o["dataset"], o["attack_name"], o["method"], o["bad"], o["seed"]))
for seed in [int(s) for s in a.seeds.split(",")]:
    for atk in a.attacks.split(","):
        specs = [dict(method=m, condition="clean" if atk == "clean" else "atk", seed=seed, bad=b) for b in ([0.2] if atk == "clean" else [float(v) for v in a.shares.split(",")]) for m in a.methods.split(",")]
        specs = [s for s in specs if (a.dataset, atk, s["method"], s["bad"], s["seed"]) not in done]
        for i in range(0, len(specs), a.chunk):
            while True:
                free, total = torch.cuda.mem_get_info()
                if free > 6e9: break
                print("GPU memory low, waiting", flush=True); time.sleep(60)
            ch = specs[i:i + a.chunk]
            res, t = bflx.run_batch(ctx, ch, a.rounds, a.steps, 64, 0.003, "hide" if atk == "clean" else atk, False, None, False, 0.5, 0.1, 25.0, norm=True)
            with open(a.out, "a") as fh:
                for o in res: o["attack_name"] = atk; o["time_batch_s"] = round(t, 1); o["batch_runs"] = len(ch); fh.write(json.dumps(o) + "\n")
            print(seed, atk, len(ch), f"{t:.0f}s", flush=True)
print("ALLDONE", flush=True)
