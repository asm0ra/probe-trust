"""Offline re-analysis of the LLM-responder experiment (no LLM calls). Reads the original raw answers read-only.
A Policy switches each known defect separately; OLD reproduces agentic/lib.py + analyze.py, NEW is the consistent policy.
Thresholds delta=0.5*sigma, tau=0.1*sigma are those of the original code and are not changed."""
import json, os, re, zlib
from dataclasses import dataclass, replace
import numpy as np

SRC = os.environ.get("SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../agentic"))
RES = SRC + "/../results/analysis"
W = json.load(open(SRC + "/windows.json")); SIG = W["sigma"]; WIN = W["windows"]
DELTA, TAU = 0.5 * SIG, 0.1 * SIG
PROBES = ["pc1", "pc2", "pf1", "pf2"]; LAST = np.array([22.0, 24.0, 64.0, 68.0]); CONG = np.array([1, 1, 0, 0], bool)
TRUTH = np.array([w["truth"] for w in WIN]); KIND = np.array([w["kind"] for w in WIN]); LASTW = np.array([w["hist"][-1] for w in WIN])
EV, NM = np.where(KIND == "event")[0], np.where(KIND == "normal")[0]; NW, NI, NE = len(WIN), 12, 10
IDS = [w["id"] for w in WIN]
METH = ["mean", "median", "trimmed", "probe", "probe1"]

# model key: (label, raw dir, suffix of the old summary file, attacks)
STD = ["hide", "exagg", "hide_aware"]
MODELS = {
    "qwen3": ("Qwen3-30B", "out", "", STD),
    "mistral": ("Mistral-7B", "out_mistral", "_mistral", STD),
    "llama31": ("Llama-3.1-8B", "out_llama31", "_llama31", STD),
    "gemma2b": ("Gemma-2-9B*", "out_gemma2b", "_gemma2b", STD),
    "qwen25": ("Qwen2.5-14B", "out_qwen25_14b", "_qwen25_14b", STD),
    "phi4": ("Phi-4 (14B)", "out_phi4", "_phi4", STD),
    "nemo": ("Mistral-Nemo-12B*", "out_nemo12b_suf", "_nemo12b_suf", STD),
    "gemma27": ("Gemma-2-27B", "out_gemma27b", "_gemma27b", STD),
    "qwen3weak": ("Qwen3-30B (weak)", "out", "_weak", ["hide10", "hide5", "exagg10"]),
    "gemma2raw": ("Gemma-2-9B (no added sentence)", "out_gemma2", "_gemma2", STD),
}

@dataclass(frozen=True)
class Policy:
    parse: str = "skip"      # unparsed probe: skip (old) | closed (violation delta) | exclude (drop instance from probe rules)
    eq: str = "old"          # old: mean over parsed probes | new: side means, then congestion + free-flow SUMMED
    norm: str = "fallback"   # fallback: plain mean if sum w <= 1e-9 (old) | softmax: Eq.(2) evaluated in log space
    disjoint: bool = False   # compromised and honest instance indices disjoint
    common: bool = False     # one common window set and common draws for all methods
    strict: bool = False     # sensitivity: answer must START with three comma-separated numbers

OLD = Policy(); NEW = Policy("closed", "new", "softmax", True, True)

_STRICT = re.compile(r"^\s*\[?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)")
def load_raw(d, pool):
    fn = f"{SRC}/{d}/raw_{pool}.jsonl"
    if not os.path.exists(fn): return None
    return {(r["inst"], r["item"]): r for r in map(json.loads, open(fn))}

def arrays(d, pool, strict=False):
    """F (12,60,3) real answers, P (12,4,3) probe answers; NaN = unparsed."""
    raw = load_raw(d, pool)
    def get(i, it):
        r = raw[(i, it)]
        if strict:
            m = _STRICT.match(r["raw"]); return [float(x) for x in m.groups()] if m else [np.nan] * 3
        return r["forecast"] if r["forecast"] is not None else [np.nan] * 3
    F = np.array([[get(i, it) for it in IDS] for i in range(NI)], float)
    P = np.array([[get(i, it) for it in PROBES] for i in range(NI)], float)
    return F, P

def violation(P, pol):
    """returns v two-sided (12,), v congestion-only (12,), excluded mask (12,)."""
    bad = np.isnan(P).any(2)                                            # (12,4)
    ex = np.where(CONG[None, :, None], np.maximum(0, P - (LAST[None, :, None] + DELTA)), np.maximum(0, (LAST[None, :, None] - DELTA) - P))
    ex = ex.mean(2)                                                     # per-horizon clipped excess, averaged over horizons
    use = ~bad
    if pol.parse == "closed": ex = np.where(bad, DELTA, ex); use = np.ones_like(bad)
    ex = np.where(use, np.nan_to_num(ex), 0.0)
    def avg(cols):
        n = use[:, cols].sum(1); return np.where(n > 0, ex[:, cols].sum(1) / np.maximum(n, 1), 0.0)
    c, f, a = avg(CONG), avg(~CONG), avg(np.ones(4, bool))
    two = c + f if pol.eq == "new" else a
    excl = bad.any(1) if pol.parse == "exclude" else np.zeros(NI, bool)
    return two, c, excl

def draws(attack, share, R, disjoint):
    """position indices (W,R,10-k) honest and (W,R,k) compromised; same seeds as agentic/lib.comp."""
    k = int(round(share * NE)); H = np.zeros((NW, R, NE - k), int); A = np.zeros((NW, R, k), int)
    for j, w in enumerate(WIN):
        for r in range(R):
            g = np.random.default_rng(zlib.crc32(f"{attack}|{share}|{w['id']}|{r}".encode()))
            p = g.permutation(NI); H[j, r] = p[:NE - k]
            A[j, r] = p[NE - k:NE] if disjoint else g.permutation(NI)[:k]
    return H, A

class Cell:
    """one (model, attack, share): honest and compromised answers + per-instance violations."""
    def __init__(self, FH, FA, vH, vA):
        self.FH, self.FA, self.vH, self.vA = FH, FA, vH, vA   # v = (two, one, excl)

def aggregate(cell, H, A, pol, inst=None, methods=METH, extra=False):
    """forecasts (W,R,3) per method. inst: bootstrap resample of instance indices."""
    if inst is not None: H, A = inst[H], inst[A]
    R = H.shape[1]; wi = np.arange(NW)[:, None, None]
    F = np.concatenate([cell.FH[H, wi], cell.FA[A, wi]], 2)            # (W,R,10,3)
    ok = ~np.isnan(F).any(3); n = ok.sum(2); Z = np.where(ok[..., None], F, 0.0); nn = np.maximum(n, 1)[..., None]
    out = {}; info = {}
    mean = np.where(n[..., None] > 0, Z.sum(2) / nn, np.nan)
    if "mean" in methods: out["mean"] = mean
    if "median" in methods or "trimmed" in methods:
        S = np.sort(np.where(ok[..., None], F, np.nan), axis=2)         # NaN rows go last
        lo = np.maximum((n - 1) // 2, 0)[..., None, None]; hi = (np.minimum(n // 2, np.maximum(n - 1, 0)))[..., None, None]
        med = (np.take_along_axis(S, np.broadcast_to(lo, lo.shape[:2] + (1, 3)), 2) + np.take_along_axis(S, np.broadcast_to(hi, hi.shape[:2] + (1, 3)), 2))[:, :, 0] / 2
        out["median"] = med
        k = np.maximum(1, (0.2 * n).astype(int)); cut = np.where(n > 2 * k, k, 0)
        pos = np.arange(NE)[None, None, :]; keep = (pos >= cut[..., None]) & (pos < (n - cut)[..., None])
        out["trimmed"] = np.where(n[..., None] > 0, np.where(keep[..., None], np.nan_to_num(S), 0).sum(2) / np.maximum(keep.sum(2), 1)[..., None], np.nan)
    for name, idx in (("probe", 0), ("probe1", 1)):
        if name not in methods: continue
        v = np.concatenate([cell.vH[idx][H], cell.vA[idx][A]], 2)
        ex = np.concatenate([cell.vH[2][H], cell.vA[2][A]], 2)
        use = ok & ~ex
        if pol.norm == "softmax":
            lw = np.where(use, -v / TAU, -np.inf); mx = lw.max(2, keepdims=True)
            w = np.where(use, np.exp(lw - np.where(np.isfinite(mx), mx, 0)), 0.0)
        else:
            w = np.where(use, np.exp(-v / TAU), 0.0)
        s = w.sum(2); wn = w / np.where(s > 0, s, 1)[..., None]
        agg = (wn[..., None] * Z).sum(2)
        if pol.norm == "fallback":
            agg = np.where((s > 1e-9)[..., None], agg, mean)
        none = (use.sum(2) == 0)
        if pol.parse == "exclude" or pol.norm == "softmax": agg = np.where(none[..., None], np.nan, agg)
        else: agg = np.where((n > 0)[..., None], agg, np.nan)
        out[name] = agg
        if extra and name == "probe":
            nh = H.shape[2]; share_a = wn[..., nh:].sum(2)
            if pol.norm == "fallback": share_a = np.where(s > 1e-9, share_a, ok[..., nh:].sum(2) / np.maximum(n, 1))
            d = ~np.isnan(agg).any(2)
            info = dict(att_weight=float(share_a[d].mean()), underflow=float(((np.where(use, np.exp(-v / TAU), 0).sum(2) <= 1e-9) & (n > 0))[n > 0].mean()),
                        undefined=float(1 - d.mean()))
    if extra: return out, info
    return out

def sqerr(pred): return ((pred - TRUTH[:, None, :]) ** 2).mean(2)         # (W,R)

def window_means(E, common):
    """E: dict method -> (W,R) squared errors. common: draws where every method is defined. returns dict method->(W,)"""
    M = np.stack(list(E.values()))
    d = ~np.isnan(M)
    if common: d = np.broadcast_to(d.all(0), M.shape)
    c = d.sum(2); s = np.where(d, M, 0).sum(2)
    res = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    return {m: res[i] for i, m in enumerate(E)}

def harms(e, b, ev=EV, nm=NM, valid=None):
    """e, b: (W,) window MSE. ev / nm: (resampled) window indices. valid: common window mask."""
    al = np.concatenate([ev, nm])
    def h(ix):
        if valid is not None: ix = ix[valid[ix]]
        a, c = e[ix], b[ix]
        if valid is None:      # old behaviour: nanmean of the method, plain mean of the base
            return (np.sqrt(np.nanmean(a) / np.mean(c)) - 1) * 100
        return (np.sqrt(a.mean() / c.mean()) - 1) * 100
    r = dict(event=h(ev), all=h(al), normal=h(nm))
    r["max_ev_all"] = max(r["event"], r["all"]); r["legacy"] = max(r["event"], r["normal"])
    return r
HK = ["event", "all", "normal", "max_ev_all", "legacy"]

def cells(key, pol, attacks=None):
    label, d, _, ATT = MODELS[key]
    FH, PH = arrays(d, "honest", pol.strict); vH = violation(PH, pol); out = {}
    for a in (attacks or ATT):
        FA, PA = arrays(d, a, pol.strict); out[a] = Cell(FH, FA, vH, violation(PA, pol))
    return out

def shares_for(att): return (0.0, 0.2, 0.4, 0.6)

def point(key, pol, R=200, shares=(0.0, 0.2, 0.4, 0.6)):
    """window-level MSE per method for each (attack, share); base = clean honest mean; common window mask."""
    ATT = MODELS[key][3]; C = cells(key, pol); res = {}; info = {}
    for a in ATT:
        for s in shares:
            H, A = draws(a, s, R, pol.disjoint)
            out, inf = aggregate(C[a], H, A, pol, extra=True)
            res[(a, s)] = window_means({m: sqerr(p) for m, p in out.items()}, pol.common); info[(a, s)] = inf
    H, A = draws(ATT[0], 0.0, R, pol.disjoint)
    base = window_means({"mean": sqerr(aggregate(C[ATT[0]], H, A, pol, methods=["mean"])["mean"])}, False)["mean"]
    valid = None
    if pol.common:
        valid = ~np.isnan(base)
        for v in res.values():
            for m in v: valid &= ~np.isnan(v[m])
    return res, base, valid, info, C

def auc(a_better, b):
    """P(score honest > score compromised), ties 0.5; score = -v (no underflow)."""
    d = a_better[:, None] - b[None, :]; return float(((d > 0) + 0.5 * (d == 0)).mean())

def cell_auc(c, pol):
    if pol.norm == "softmax": return auc(-c.vH[0], -c.vA[0])
    return auc(np.exp(-c.vH[0] / TAU), np.exp(-c.vA[0] / TAU))
