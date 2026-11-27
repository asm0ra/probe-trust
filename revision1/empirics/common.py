"""Shared helpers. Imports the authors' simulator (rev1/src/bfl.py) read-only; nothing in rev1 is modified."""
import os, sys, json
from pathlib import Path
sys.dont_write_bytecode = True          # do not create __pycache__ inside rev1/src
os.environ["PT_SCORE"] = "horizon"
SRC = Path(__file__).resolve().parent.parent / "src"; sys.path.insert(0, str(SRC))
import numpy as np, torch
import bfl
from data import TrafficData, IN_LEN, OUT_LEN
HERE = Path(__file__).resolve().parent; RES = HERE / "results"; MOD = HERE / "models"
DS = ("metr_la", "pems_bay", "pemsd7m"); NAMES = {"metr_la": "METR-LA", "pems_bay": "PEMS-BAY", "pemsd7m": "PeMSD7(M)"}
DELTA_S, TAU_S = 0.5, 0.1                 # thresholds in units of the training speed sigma
# probes from "speed-limit logic" only (assumed freeway limit 65 mph): congestion = well below the 35-40 mph congestion cut-off, free flow = around the limit
IND = dict(lo_c=10.0, hi_c=35.0, lo_f=60.0, hi_f=70.0, noise=2.0, delta=5.0, tau=1.0)


def make_ind_probes(data, dev, n=96, p=IND):
    """Same shapes as bfl.make_probes / make_probes_free, but every range, the noise and the thresholds are fixed numbers in mph.
    (data.mean/std are used only to feed the model in its input units, i.e. the model interface.)"""
    out = []
    for kind, seed in (("c", 777), ("f", 778)):
        rng = np.random.default_rng(seed); X = np.zeros((n, IN_LEN, 2), np.float32); last = np.zeros(n, np.float32)
        for k in range(n):
            if kind == "c":
                s = rng.uniform(p["lo_c"], p["hi_c"]); v0 = rng.uniform(p["lo_f"], p["hi_f"]); on = rng.integers(2, IN_LEN) if rng.random() < 0.6 else 0
                v = np.array([s if on == 0 else (v0 if t < on else s + (v0 - s) * max(0.0, 1 - (t - on + 1) / 3.0)) for t in range(IN_LEN)])
                v = np.clip(v + rng.normal(0, p["noise"], IN_LEN), 5, 75); v[-1] = s
            else:
                v = np.clip(rng.uniform(p["lo_f"], p["hi_f"]) + rng.normal(0, p["noise"], IN_LEN), 5, 75)
            last[k] = v[-1]; X[k, :, 0] = (v - data.mean) / data.std; X[k, :, 1] = 1.0
        out.append((torch.from_numpy(X).to(dev), torch.from_numpy(last).to(dev)))
    return out[0], out[1]


def all_windows(data, split, stride=1):
    """All fully valid windows of a split: x (M,12) mph, y (M,3) mph, node (M,), start (M,)."""
    a, b = data.bounds[split]; raw = data.raw.numpy()[a:b]
    W = np.lib.stride_tricks.sliding_window_view(raw, IN_LEN + OUT_LEN, axis=0)[::stride]      # (S,N,15)
    ok = (W > 0).all(-1); s, n = np.nonzero(ok); W = W[s, n]
    return W[:, :IN_LEN].copy(), W[:, IN_LEN:].copy(), n, a + s * stride


def to_input(data, x_mph):
    X = np.zeros((len(x_mph), IN_LEN, 2), np.float32); X[..., 0] = (x_mph - data.mean) / data.std; X[..., 1] = 1.0
    return torch.from_numpy(X)


@torch.no_grad()
def predict_shared(P, X, data, dev, chunk_pairs=1_500_000):
    """Each of the M models P (M,PD) on the same inputs X (B,12,2) -> (M,B,3) in mph (on CPU)."""
    P = P.to(dev); X = X.to(dev); B = X.shape[0]; step = max(1, chunk_pairs // max(B, 1)); out = []
    for i in range(0, len(P), step):
        out.append((bfl.fwd_gru(P[i:i + step], X[None].expand(len(P[i:i + step]), -1, -1, -1)) * data.std + data.mean).cpu())
    return torch.cat(out)


def pct(a, ps=(5, 25, 50, 75, 90, 95, 99)):
    a = np.asarray(a, dtype=np.float64)
    return {f"p{p}": float(np.percentile(a, p)) for p in ps}


def save(name, obj):
    (RES / name).write_text(json.dumps(obj, indent=1))
