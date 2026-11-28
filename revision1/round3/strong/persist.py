"""Persistence (last valid speed of the input window) on exactly the evaluation windows: per-sensor sums (5,N,3) and per-day sums. No training. Usage: python persist.py metr_la [pemsd7m ...]"""
import sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import evalx, models, fedsim
OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
for ds in sys.argv[1:] or ["metr_la"]:
    ctx = fedsim.Ctx(models.STGCN(), ds); d = ctx.data
    for split in ("val", "test"):
        st = evalx.split_starts(d, split); day = (st + 12) // fedsim.SPD; days = np.unique(day); acc = None; per = [np.zeros((len(days), 5, 3)) for _ in range(3)]
        for j, dd in enumerate(days):
            sd = st[day == dd]
            for i in range(0, len(sd), 96):
                s = sd[i:i + 96]; x, y = evalx.windows(d, ctx.series, ctx.raw, s, ctx.dev)
                r = evalx.accumulate(evalx.persistence(d, x), y, evalx.subset_masks(ctx.ev, s, ctx.dev)); acc = r if acc is None else [u + v for u, v in zip(acc, r)]
                for q in range(3): per[q][j] += r[q].sum(1)
        np.savez_compressed(OUT / f"persistence_{ds}_{split}.npz", sse=acc[0], cnt=acc[1], sae=acc[2], day_sse=per[0], day_cnt=per[1], day_sae=per[2], days=days)
        print(ds, split, {k: round(v["rmse"], 3) for k, v in evalx.summarise(*acc, np.arange(d.N)).items()}, flush=True)
