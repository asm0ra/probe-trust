"""Independent network: Chen et al., 'A Large Scale PeMS Traffic Speed Dataset' (Zenodo record 3939793, CC-BY-4.0), file pems-8w.csv:
11,160 PeMS sensors (rows) x 16,128 five-minute steps (first 8 weeks of 2018). We take 1,000 sensors drawn with a fixed seed (2018) and store a (T, N) array.
The release has no sensor graph; neighbours are defined by speed correlation on the training split, as for the solar data."""
import sys, json, hashlib, numpy as np, pandas as pd
src, out = sys.argv[1], sys.argv[2]
raw = pd.read_csv(src, header=None, dtype=np.float32).values; assert raw.shape == (11160, 16128), raw.shape
idx = np.sort(np.random.default_rng(2018).choice(raw.shape[0], 1000, replace=False))
V = np.ascontiguousarray(raw[idx].T); np.save(out + "/pems18_V_1000.npy", V)
json.dump({"source": "Zenodo 3939793 pems-8w.csv", "sha256_csv": hashlib.sha256(open(src, "rb").read()).hexdigest(), "rows_selected": idx.tolist(), "shape": list(V.shape),
           "zero_share": float((V <= 0).mean()), "mean": float(V[V > 0].mean())}, open(out + "/pems18_meta.json", "w"))
print("saved", V.shape, "zero share", float((V <= 0).mean()))
