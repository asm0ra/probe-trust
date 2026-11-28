"""Part of the smoke stage: measures the time of one full-size round for a batch of runs (14 runs, 40 steps) and projects the time of a 60-round run, for each model, without and with the constrained attack.
The projection REPLACES the GPU-time estimate in NOTES.md. Writes out/smoke/bench.json."""
import json, sys, time
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import models, fedsim

out = {}
for name in ("stgcn", "gwn_local"):
    ctx = fedsim.Ctx(models.make_model(name))
    for adapt in ("none", "con"):
        specs = [dict(method=m, attack="hide", adapt=adapt, know="exact" if adapt == "con" else None, gate_mode=None, seed=s, bad=0.6) for s in (0, 1, 2, 3) for m in ("fedavg", "fltrust", "probe2", "probe2_fl")][:14]
        fedsim.run_batch(ctx, specs, 1, 5, 32, 0.003)      # warm-up
        torch.cuda.reset_peak_memory_stats()
        tm = fedsim.run_batch(ctx, specs, 3, 40, 32, 0.003)[-1]
        per_run = tm["total_s"] / 3 * 60 / len(specs)
        out[f"{name}|{adapt}"] = {"s_per_run_60_rounds_projected": per_run, "parts_3_rounds_s": tm, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
        print(f"BENCH {name} {adapt}: ~{per_run:.0f} s per run (without evaluation), peak {out[f'{name}|{adapt}']['peak_mem_gb']:.1f} GB", flush=True)
(HERE / "out/smoke").mkdir(parents=True, exist_ok=True); json.dump(out, open(HERE / "out/smoke/bench.json", "w"), indent=1)
A, B = out["stgcn|none"]["s_per_run_60_rounds_projected"], out["stgcn|con"]["s_per_run_60_rounds_projected"]; C = out["gwn_local|none"]["s_per_run_60_rounds_projected"]
print(f"BENCH projection of the MINIMAL grid (training only, without evaluation): STGCN {(48*A + 72*B)/3600:.2f} h, Graph WaveNet (146 runs) {146*C/3600:.2f} h", flush=True)
