"""Only the two helpers that bflx.gate_flags imports, copied verbatim from rev2/src/probe_detect.py (the original module also imports bfl.py, which is not needed here)."""
import numpy as np


def feats(x):                       # x: (n,12) normalised speed -> engineered features
    d = np.diff(x, axis=1); return np.c_[x, d, np.abs(d).mean(1), d.std(1), (d[:, 1:] * d[:, :-1]).mean(1) / (d.var(1) + 1e-6), x.std(1)]


def real_windows(data, split, n, rng, lo=None, hi=None):
    a, b = data.bounds[split]; out = []
    while len(out) < n:
        s = int(rng.integers(a, b - 12 - 3)); k = int(rng.integers(0, data.N)); w = data.raw[s:s + 12, k].numpy()
        if (w <= 0).any(): continue
        if lo is not None and not (lo <= w[-1] <= hi): continue
        out.append((w - data.mean) / data.std)
    return np.array(out, dtype=np.float32)
