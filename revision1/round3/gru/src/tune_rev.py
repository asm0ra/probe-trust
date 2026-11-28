"""Re-tuning of (delta, tau) for the per-horizon score: same protocol as the submitted version (METR-LA, seeds 100-101, hide/exagg 0.4 + clean), tau grid extended by 0.05."""
import itertools, torch, bfl
from driver import run
ctx = bfl.Ctx(torch.device("cuda"), "metr_la"); out = "../results/norm_tune.jsonl"
specs = [dict(method="probe2", condition=c, seed=s, bad=0.4) for c in ("atk", "clean") for s in (100, 101)]
for dk, tk in itertools.product([0.25, 0.5, 0.75, 1.0], [0.05, 0.1, 0.25, 0.5, 1.0]):
    for atk in ("hide", "exagg"): run(ctx, specs, atk, out, 8, delta=dk, tau=tk, norm=True)
for atk in ("hide", "exagg"):
    run(ctx, [dict(method=m, condition=c, seed=s, bad=0.4) for m in ("fedavg", "fltrust") for c in ("atk", "clean") for s in (100, 101)], atk, out, 8, delta=0.5, tau=0.25, norm=True)
