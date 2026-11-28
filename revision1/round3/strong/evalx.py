"""Shared evaluation: per-sensor, per-horizon squared-error sums on subsets of (sensor, window) pairs; persistence on the same pairs.
Subsets (t0 = first target step): all; event = ev[t0]; onset = ev[t0] & ~ev[t0-1]; sustained = ev[t0] & ev[t0-1]; recovery = ~ev[t0] & ev[t0-1]."""
import numpy as np, torch
IN_LEN, OUT_LEN = 12, 3
SUB = ("all", "event", "onset", "sustained", "recovery")


def last_valid(x):
    """x (...,T,2): last valid normalised speed of the input window (0 = train mean if none)."""
    v, m = x[..., 0], x[..., 1]; T = v.shape[-1]
    idx = ((m > 0) * torch.arange(1, T + 1, device=x.device)).argmax(-1)
    return v.gather(-1, idx[..., None])[..., 0] * (m > 0).any(-1)


def split_starts(data, split, step=2):
    a, b = data.bounds[split]; return np.arange(a, b - IN_LEN - OUT_LEN + 1, step)


def subset_masks(ev, starts, device):
    """(5, S, N) boolean masks."""
    t0 = starts + IN_LEN; e = torch.from_numpy(ev[t0]).to(device); p = torch.from_numpy(ev[t0 - 1]).to(device)
    return torch.stack([torch.ones_like(e), e, e & ~p, e & p, ~e & p])


def accumulate(pred, raw, masks):
    """pred, raw (S,N,H) in mph, masks (5,S,N) -> sse, cnt (5,N,H)."""
    v = (raw > 0).float(); se = ((pred - raw) ** 2) * v; ae = (pred - raw).abs() * v; m = masks.float()
    return (torch.einsum("ksn,snh->knh", m, se).double().cpu().numpy(), torch.einsum("ksn,snh->knh", m, v).double().cpu().numpy(),
            torch.einsum("ksn,snh->knh", m, ae).double().cpu().numpy())


def windows(data, series, raw, starts, device):
    """x (S,N,12,2), y_raw (S,N,3)."""
    s = torch.from_numpy(starts).to(device)
    x = series[s[:, None] + torch.arange(IN_LEN, device=device)].permute(0, 2, 1, 3)
    y = raw[s[:, None] + IN_LEN + torch.arange(OUT_LEN, device=device)].permute(0, 2, 1)
    return x, y


def persistence(data, x):
    p = last_valid(x) * data.std + data.mean; return p[..., None].expand(*p.shape, OUT_LEN)


def summarise(sse, cnt, sae, nodes):
    """RMSE / MAE over the chosen sensors: per subset, overall and per horizon."""
    out = {}
    for k, n in enumerate(SUB):
        s, c, a = sse[k][nodes].sum(0), cnt[k][nodes].sum(0), sae[k][nodes].sum(0)
        out[n] = {"rmse": float((s.sum() / max(c.sum(), 1)) ** 0.5), "mae": float(a.sum() / max(c.sum(), 1)), "rmse_h": [float(v) for v in (s / np.maximum(c, 1)) ** 0.5], "n": float(c.sum())}
    return out
