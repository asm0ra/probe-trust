"""Hyper-parameter selection for the per-sensor GRU on CLEAN FedAvg runs, VALIDATION windows only (seeds 100-101). Config via env PT_RES / PT_LOSS."""
import json, sys, os, time, numpy as np, torch
os.environ.setdefault("PT_SAVE", str(__import__("pathlib").Path(__file__).parent / "out/npz_sel"))
os.makedirs(os.environ["PT_SAVE"], exist_ok=True)
import bflx
ctx = bflx.Ctx(torch.device("cuda"), "metr_la"); rounds, steps = int(sys.argv[1]), int(sys.argv[2]); lr = float(sys.argv[3])
specs = [dict(method="fedavg", condition="clean", seed=s, bad=0.2) for s in (100, 101)]
out, t = bflx.run_batch(ctx, specs, rounds, steps, 64, lr, "hide", False, None, False, 0.5, 0.1, 25.0, norm=True)
for sp in specs:
    z = np.load(f"{os.environ['PT_SAVE']}/metr_la_hide_fedavg_clean_0.2_{sp['seed']}_25.npz"); g = torch.from_numpy(z["g"]).cuda()
    v = bflx.full_eval(ctx, g, np.ones(ctx.N, bool), "val")
    r = {"res": int(bflx.RES), "loss": bflx.LOSS, "rounds": rounds, "steps": steps, "lr": lr, "seed": sp["seed"], "time_s": round(t / 2, 1), "val": v}
    open("out/sel_gru.jsonl", "a").write(json.dumps(r) + "\n")
    print(r["res"], r["loss"], rounds, steps, lr, sp["seed"], f"{t/2:.0f}s", {k: round(v[k]["rmse"], 3) for k in v}, "MAE all/event", round(v["all"]["mae"], 3), round(v["event"]["mae"], 3), flush=True)
