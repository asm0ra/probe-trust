"""Small local runs with the authors' simulator (bfl.run_batch, unmodified). Two hooks capture (a) the last-round SUBMITTED models and all per-round probe violations of probe2 runs,
(b) the final global model of every run. Usage: python train_small.py <dataset> <group: q_iid | q_noniid | ind_iid | ind_noniid | fa_noniid> [attack]"""
import sys, json, time
from common import *

ds, group = sys.argv[1], sys.argv[2]; attack = sys.argv[3] if len(sys.argv) > 3 else "hide"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_num_threads(4)
ctx = bfl.Ctx(dev, ds); d = ctx.data
ind = group.startswith("ind"); noniid = group.endswith("noniid")
conds = [("fedavg", "clean"), ("fedavg", "atk"), ("probe2", "clean"), ("probe2", "atk")] if group == "q_iid" and attack == "hide" else ([("fedavg", "atk"), ("probe2", "atk")] if group == "q_iid" else [("probe2", "clean"), ("probe2", "atk")])
if group == "fa_noniid": conds = [("fedavg", "clean")]
if attack != "hide": conds = [c for c in conds if c[1] == "atk"]
specs = [dict(method=m, condition=c, seed=s, bad=0.6) for s in (0, 1, 2) for m, c in conds]
cap_calls, cap_g = [], []
orig_pw, orig_metrics = bfl.probe_weights2, ctx.metrics


def pw(P, probes, probes_free, data, delta, tau, parts=False, gate=None, bad=None):
    r = orig_pw(P, probes, probes_free, data, delta, tau, parts=parts, gate=gate, bad=bad)
    if not parts: cap_calls.append((r[1].detach().cpu(), P.detach().cpu()))
    return r


def metr(g, hon):
    cap_g.append(g.detach().cpu().clone()); return orig_metrics(g, hon)


bfl.probe_weights2 = pw; ctx.metrics = metr
if ind:
    ctx.probes, ctx.probes_free = make_ind_probes(d, dev); delta, tau, norm = IND["delta"], IND["tau"], False
else:
    delta, tau, norm = DELTA_S, TAU_S, True
chunk = 6 if ds == "pems_bay" else 12; ROUNDS = 25
runs = []; t0 = time.time()
for i in range(0, len(specs), chunk):
    ch = specs[i:i + chunk]; cap_calls.clear(); cap_g.clear()
    out, t = bfl.run_batch(ctx, ch, ROUNDS, 20, 64, 0.003, attack, noniid, None, False, delta, tau, 25.0, False, 24, 5.0, True, norm)
    pidx = [j for j, s in enumerate(ch) if s["method"] == "probe2"]
    assert len(cap_calls) == len(pidx) * ROUNDS and len(cap_g) == len(ch)
    for j, (sp, o) in enumerate(zip(ch, out)):
        rng = np.random.default_rng(sp["seed"]); bad = [] if sp["condition"] == "clean" else rng.choice(ctx.N, int(sp["bad"] * ctx.N), replace=False).tolist()
        rec = dict(spec=sp, bad=bad, metrics=o, g=cap_g[j])
        if j in pidx:
            k = pidx.index(j); calls = cap_calls[k::len(pidx)]
            rec["viol_rounds"] = torch.stack([c[0] for c in calls]); rec["sub_last"] = calls[-1][1].clone()
        runs.append(rec)
    print(f"{ds} {group} {attack}: chunk {i//chunk+1} in {t:.0f} s", flush=True)
tag = f"{ds}_{group}_{attack}"
torch.save(dict(runs=runs, delta=delta, tau=tau, norm=norm, sigma=d.std, wall_s=time.time() - t0, device=str(dev)), MOD / f"{tag}.pt")
with open(RES / f"runs_{tag}.jsonl", "w") as fh:
    for r in runs: fh.write(json.dumps(r["metrics"]) + "\n")
print("done", tag, f"{time.time()-t0:.0f} s")
