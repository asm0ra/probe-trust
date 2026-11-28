"""Checks the aggregation rules used in the paper against independent implementations written from the published definitions
(plain NumPy loops, no code shared with bfl.py) and, when installed, against the ByzFL library.
Inputs: random update matrices with injected outliers. Output: results/verify_baselines.json (largest absolute difference per rule)."""
import json, numpy as np, torch, bfl

def sqd(D): return np.array([[((a - b) ** 2).sum() for b in D] for a in D])

def krum_scores(D, idx, f):
    S = sqd(D[idx]); m = len(idx); k = max(1, m - f - 2)
    return np.array([np.sort(np.delete(S[i], i))[:k].sum() for i in range(m)])

def ref_median(D, f): return np.median(D, 0)      # standard definition (mean of the two middle values for even n)

def ref_trimmed(D, f, frac=0.2):
    k = int(frac * len(D)); return np.sort(D, 0)[k:len(D) - k].mean(0)

def ref_multikrum(D, f):
    sc = krum_scores(D, list(range(len(D))), f); return D[np.argsort(sc, kind="stable")[:len(D) - f]].mean(0)

def ref_bulyan(D, f):                                    # Mhamdi et al. 2018, Algorithm: recursive Krum selection, then mean of the beta values closest to the median
    n = len(D); f = min(f, (n - 3) // 4); theta = n - 2 * f; alive = list(range(n)); chosen = []
    for _ in range(theta):
        sc = krum_scores(D, alive, f); j = alive[int(np.argmin(sc))]; chosen.append(j); alive.remove(j)
    S = D[chosen]; beta = max(1, theta - 2 * f); out = np.empty(D.shape[1])
    for c in range(D.shape[1]):
        v = S[:, c]; med = np.sort(v)[(len(v) - 1) // 2]; out[c] = v[np.argsort(np.abs(v - med), kind="stable")[:beta]].mean()
    return out

def ref_normbound(D, f):
    nm = np.linalg.norm(D, axis=1); c = np.sort(nm)[(len(nm) - 1) // 2]; return np.mean([d * min(1.0, c / n) for d, n in zip(D, nm)], 0)

def ref_fltrust(D, root):                                # Cao et al. 2021, Algorithm 1: ReLU cosine trust, updates rescaled to the root norm
    n0 = np.linalg.norm(root); ts = []; sc = []
    for d in D:
        nd = np.linalg.norm(d); ts.append(max(0.0, float(d @ root) / (nd * n0))); sc.append(d * n0 / nd)
    return sum(t * u for t, u in zip(ts, sc)) / max(sum(ts), 1e-9)

def ref_foolsgold(H):                                    # Fung et al. 2020, Algorithm 1 (without the indicative-feature mask)
    n = len(H); U = H / np.linalg.norm(H, axis=1, keepdims=True); cs = U @ U.T - np.eye(n)
    v = cs.max(1).copy()
    for i in range(n):
        for j in range(n):
            if i != j and v[j] > v[i]: cs[i, j] *= v[i] / v[j]
    wv = np.clip(1 - cs.max(1), 0, 1); wv = wv / max(wv.max(), 1e-12); wv[wv >= 1] = .99
    with np.errstate(divide="ignore"): wv = np.log(wv / (1 - wv)) + 0.5
    wv[np.isneginf(wv)] = 0; return np.clip(np.nan_to_num(wv, posinf=1.0), 0, 1)

if __name__ == "__main__":
    torch.set_default_dtype(torch.float64); out = {}; neigh = None
    try:
        import byzfl; BZ = {"median": lambda f: byzfl.Median(), "trimmed": lambda f: byzfl.TrMean(f=f), "krum": lambda f: byzfl.MultiKrum(f=f)}
    except Exception as e:
        BZ = {}; out["byzfl"] = f"not available: {e}"
    for trial in range(60):
        rng = np.random.default_rng(trial); n = int(rng.integers(11, 60)); dim = int(rng.integers(5, 200)); f = int(rng.choice([0.2, 0.4]) * n)
        D = rng.normal(size=(n, dim)) + rng.normal(size=dim); D[:f] = D[:f] * rng.uniform(.2, 4) + rng.normal(size=dim) * rng.uniform(0, 3); T = torch.from_numpy(D)
        frac = f / n
        for name, ref in (("median", ref_median), ("trimmed", ref_trimmed), ("krum", ref_multikrum), ("bulyan", ref_bulyan), ("normbound", ref_normbound)):
            got = bfl.aggregate(name, T, neigh, frac)[0].numpy(); want = ref(D, int(frac * n))
            out.setdefault(name, []).append(float(np.abs(got - want).max()))
            if name in BZ:
                lib = np.asarray(BZ[name](int(0.2 * n) if name == "trimmed" else int(frac * n))(D.copy()))
                out.setdefault(name + "_vs_byzfl", []).append(float(np.abs(got - lib).max()))
        out.setdefault("foolsgold_weights", []).append(float(np.abs(bfl.foolsgold(T).numpy() - ref_foolsgold(D)).max()))
        root = rng.normal(size=dim) + D[f:].mean(0)
        got = bfl.fltrust_agg(T, torch.from_numpy(root))[0].numpy()
        out.setdefault("fltrust", []).append(float(np.abs(got - ref_fltrust(D, root)).max()))
        out.setdefault("median_n_even" if n % 2 == 0 else "median_n_odd", []).append(float(np.abs(bfl.aggregate("median", T, neigh, frac)[0].numpy() - ref_median(D, f)).max()))
    summary = {k: (v if isinstance(v, str) else {"trials": len(v), "max_abs_diff": max(v), "n_over_1e-8": int(sum(x > 1e-8 for x in v))}) for k, v in out.items()}
    json.dump(summary, open("../results/verify_baselines.json", "w"), indent=1); print(json.dumps(summary, indent=1))
