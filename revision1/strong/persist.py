"""Persistence (last valid input speed, and the paper's variant 'raw last step, 0 if missing') and historical average on the same windows, test and val."""
import json, numpy as np, torch, sys
import bflx, evalx
out = {}
for ds in sys.argv[1:]:
    ctx = bflx.Ctx(torch.device("cuda"), ds); d = ctx.data
    for split in ("val", "test"):
        st = evalx.split_starts(d, split); acc = {}
        a, b = d.bounds["train"]; raw = d.raw.numpy(); tod = np.arange(d.T) % 288; ha = np.zeros((288, d.N))
        for k in range(288):
            v = raw[np.arange(a, b)[tod[a:b] == k]]; m = v > 0; ha[k] = np.where(m.sum(0) > 0, (v * m).sum(0) / np.maximum(m.sum(0), 1), d.mean)
        ha = torch.tensor(ha, dtype=torch.float32, device="cuda")
        for i in range(0, len(st), 256):
            s = st[i:i + 256]; x, y = evalx.windows(d, ctx.series, ctx.raw, s, ctx.dev); M = evalx.subset_masks(ctx.ev, s, ctx.dev)
            rl = ctx.raw[torch.from_numpy(s + 11).cuda()][..., None].expand(-1, -1, 3)
            t = torch.from_numpy(s[:, None] + 12 + np.arange(3)[None]).cuda() % 288
            hh = ha[t].permute(0, 2, 1)
            for n, p in (("persistence", evalx.persistence(d, x)), ("persistence_rawlast", rl), ("hist_avg", hh)):
                r = evalx.accumulate(p, y, M); acc[n] = r if n not in acc else [u + v for u, v in zip(acc[n], r)]
        for n, r in acc.items():
            out[f"{ds}|{split}|{n}"] = evalx.summarise(*r, np.arange(d.N)); np.savez_compressed(f"out/{ds}_{split}_{n}.npz", sse=r[0], cnt=r[1], sae=r[2])
            print(ds, split, n, {k: round(v["rmse"], 3) for k, v in out[f"{ds}|{split}|{n}"].items()}, flush=True)
json.dump(out, open(f"out/persistence_{'_'.join(sys.argv[1:])}.json", "w"), indent=1)
