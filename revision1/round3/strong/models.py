"""Batched functional models for the cross-silo federation. Common interface:
  PD            number of SHARED (submitted, aggregated, probed) parameters
  private_init  also defines the number of PRIVATE per-client parameters (never submitted); 0 for stgcn and gwn_fixed
  init_vec(seed) -> (PD,);  graph(A_sub, nmax) -> (c,nmax,nmax) or (nmax,nmax);  private_init(A_sub, nmax) -> (PE,)
  fwd(P (M,PD), E (M,PE), x (M,B,12,n,2), G (M,...)) -> (M,B,n,3), normalised speed, residual (last valid input + f(x))
  zero_idx      indices of the output-bias entries of horizons 1 and 2 (target of the zero-sum attack)

STGCN: identical to rev1/strong/stg.py (same shapes, same init stream, same forward).

Graph WaveNet (compact). Reference: the authors' model.py (github.com/nnzhan/Graph-WaveNet), read only, not executed, not imported.
Kept: 4 blocks x 2 layers, kernel 2, dilations 1,2 (receptive field 13, one zero step is padded in front of the 12-step input), gated temporal unit tanh*sigmoid,
skip connections from every layer, diffusion graph convolution of order 2 on the forward and backward transition matrices (+ the adaptive one), concat then 1x1 mix,
residual connection, output head ReLU-1x1-ReLU-1x1. The graph product follows the authors' code (einsum 'ncvl,vw->ncwl', i.e. the matrix is applied transposed).
Changed: channels 16/16, skip 32, end 64 (authors: 32/32/256/512); BatchNorm -> LayerNorm over channels (no client-specific running statistics, no cross-sensor coupling);
no dropout; 3 output steps; input = speed + validity mask (authors: speed + time of day); residual output; the graph convolution and norm of the LAST layer are omitted
because in the reference code their output never reaches the prediction (the skip is taken before them); the skip 1x1 convolution is applied to the last time step only (same result).
Adaptive adjacency in the cross-silo setting: the reference learns node embeddings E1 (N x 10), E2 (10 x N) over ALL sensors. District clients have disjoint node sets, so:
  gwn_local : every district keeps its OWN embeddings (n_k x 10, twice). They are trained locally, persist across rounds, are never submitted or aggregated, and define an
              adaptive adjacency INSIDE the district only (initialised, as in the reference with aptinit, from the SVD of the district's forward transition matrix).
  gwn_fixed : adaptive adjacency removed (two fixed diffusion supports only). This is NOT the full Graph WaveNet.
Neither variant is the original global-adaptive-adjacency Graph WaveNet and neither may be called that."""
import numpy as np
import torch
import evalx
from evalx import IN_LEN, OUT_LEN


def unpack(P, shapes):
    o = 0; w = {}
    for k, s in shapes:
        m = int(np.prod(s)); w[k] = P[:, o:o + m].reshape(P.shape[0], *s); o += m
    return w


def lin(x, W, b):      # x (M,n,ci), W (M,co,ci)
    return torch.baddbmm(b[:, None, :], x, W.transpose(1, 2))


def lin5(x, W, b):     # x (M,B,T,N,ci) -> (M,B,T,N,co)
    M = x.shape[0]; return lin(x.reshape(M, -1, x.shape[-1]), W, b).view(*x.shape[:-1], -1)


def chan_norm(h, g, b):
    mu = h.mean(-1, keepdim=True)
    return (h - mu) / (h.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt() * g[:, None, None, None, :] + b[:, None, None, None, :]


def residual_out(y, x):
    return y + evalx.last_valid(x.permute(0, 1, 3, 2, 4))[..., None]


# ------------------------------------------------------------------ STGCN (copy of rev1/strong/stg.py)
def scaled_laplacian(A):
    A = np.maximum(A, A.T).astype(np.float64); np.fill_diagonal(A, 0); n = len(A); d = A.sum(1); di = np.where(d > 0, 1 / np.sqrt(np.maximum(d, 1e-12)), 0)
    L = np.diag((d > 0).astype(float)) - di[:, None] * A * di[None, :]
    lmax = max(float(np.linalg.eigvalsh(L).max()), 1e-6)
    return (2 * L / lmax - np.eye(n)).astype(np.float32)


class STGCN:
    name = "stgcn"
    CT, CS, CO, FC, KC = 32, 16, 32, 64, 3

    def __init__(self):
        CT, CS, CO, FC, KC = self.CT, self.CS, self.CO, self.FC, self.KC
        self.blocks = [(2, CT, CS, CO), (CO, CT, CS, CO)]; TL = IN_LEN - 4 * len(self.blocks); S = []
        for b, (ci, ct, cs, co) in enumerate(self.blocks):
            S += [(f"t1w{b}", (2 * ct, 3 * ci)), (f"t1b{b}", (2 * ct,)), (f"gw{b}", (cs, KC * ct)), (f"gb{b}", (cs,)), (f"t2w{b}", (2 * co, 3 * cs)), (f"t2b{b}", (2 * co,)), (f"ng{b}", (co,)), (f"nb{b}", (co,))]
        S += [("o1w", (FC, TL * CO)), ("o1b", (FC,)), ("o2w", (OUT_LEN, FC)), ("o2b", (OUT_LEN,))]
        self.shapes = S; self.PD = sum(int(np.prod(s)) for _, s in S); self.zero_idx = (self.PD - 3, self.PD - 2)

    def init_vec(self, seed):
        g = torch.Generator().manual_seed(seed); parts = []
        for k, s in self.shapes:
            if k.startswith("ng"): t = torch.ones(s)
            elif k in ("o2w", "o2b"): t = torch.zeros(s)      # zero output layer: starts exactly at persistence
            elif len(s) == 1: t = torch.zeros(s)
            else: t = torch.randn(s, generator=g) / (s[-1] ** 0.5)
            parts.append(t.reshape(-1))
        return torch.cat(parts)

    def graph(self, A, nmax):
        m = len(A); L = np.zeros((nmax, nmax), np.float32); L[:m, :m] = scaled_laplacian(A); return L

    def private_init(self, A, nmax):
        return np.zeros(0, np.float32)

    @staticmethod
    def _tglu(x, W, b):
        M, B, T, N, C = x.shape
        z = torch.cat([x[:, :, :-2], x[:, :, 1:-1], x[:, :, 2:]], -1)
        y = lin(z.reshape(M, B * (T - 2) * N, 3 * C), W, b).view(M, B, T - 2, N, -1)
        a, g = y.chunk(2, -1)
        if a.shape[-1] == C: a = a + x[:, :, 2:]
        return a * torch.sigmoid(g)

    @staticmethod
    def _cheb(x, L, W, b):
        M, B, T, N, C = x.shape
        z = x.permute(0, 3, 1, 2, 4).reshape(M, N, B * T * C)
        t1 = torch.bmm(L, z); t2 = 2 * torch.bmm(L, t1) - z
        cat = torch.cat([u.reshape(M, N, B * T, C) for u in (z, t1, t2)], -1)
        y = lin(cat.reshape(M, N * B * T, 3 * C), W, b).view(M, N, B, T, -1)
        return torch.relu(y.permute(0, 2, 3, 1, 4))

    def fwd(self, P, E, x, G):
        w = unpack(P, self.shapes); M, B, T, N, _ = x.shape; h = x
        for b in range(len(self.blocks)):
            h = self._tglu(h, w[f"t1w{b}"], w[f"t1b{b}"]); h = self._cheb(h, G, w[f"gw{b}"], w[f"gb{b}"]); h = self._tglu(h, w[f"t2w{b}"], w[f"t2b{b}"])
            h = chan_norm(h, w[f"ng{b}"], w[f"nb{b}"])
        z = h.permute(0, 1, 3, 2, 4).reshape(M, B * N, -1)
        y = lin(torch.nn.functional.silu(lin(z, w["o1w"], w["o1b"])), w["o2w"], w["o2b"]).view(M, B, N, OUT_LEN)
        return residual_out(y, x)


# ------------------------------------------------------------------ Graph WaveNet (compact)
def transition(A):
    """asym_adj of the reference: D^-1 A (rows with zero sum stay zero); self-loops are kept as in the adjacency file."""
    A = np.asarray(A, np.float64); r = A.sum(1); ri = np.where(r > 0, 1 / np.maximum(r, 1e-12), 0)
    return (ri[:, None] * A).astype(np.float32)


class GraphWaveNet:
    C, SKIP, END, EMB = 16, 32, 64, 10
    DIL = [1, 2] * 4

    def __init__(self, adaptive="local"):
        assert adaptive in ("local", "none")
        self.adaptive = adaptive; self.name = "gwn_local" if adaptive == "local" else "gwn_fixed"; C = self.C; self.nsup = 3 if adaptive == "local" else 2      # private size per client = 2*nmax*EMB (gwn_local), see Ctx.E0.shape[1]
        S = [("sw", (C, 2)), ("sb", (C,))]
        for i in range(len(self.DIL)):
            S += [(f"fw{i}", (2 * C, 2 * C)), (f"fb{i}", (2 * C,)), (f"kw{i}", (self.SKIP, C)), (f"kb{i}", (self.SKIP,))]
            if i < len(self.DIL) - 1: S += [(f"gw{i}", (C, (2 * self.nsup + 1) * C)), (f"gb{i}", (C,)), (f"ng{i}", (C,)), (f"nb{i}", (C,))]
        S += [("e1w", (self.END, self.SKIP)), ("e1b", (self.END,)), ("o2w", (OUT_LEN, self.END)), ("o2b", (OUT_LEN,))]
        self.shapes = S; self.PD = sum(int(np.prod(s)) for _, s in S); self.zero_idx = (self.PD - 3, self.PD - 2)

    def init_vec(self, seed):
        g = torch.Generator().manual_seed(seed); parts = []
        for k, s in self.shapes:
            if k.startswith("ng"): t = torch.ones(s)
            elif k in ("o2w", "o2b"): t = torch.zeros(s)
            elif len(s) == 1: t = torch.zeros(s)
            else: t = torch.randn(s, generator=g) / (s[-1] ** 0.5)
            parts.append(t.reshape(-1))
        return torch.cat(parts)

    def graph(self, A, nmax):
        """(3,nmax,nmax): forward transition, backward transition, mask of real node pairs."""
        m = len(A); G = np.zeros((3, nmax, nmax), np.float32); G[0, :m, :m] = transition(A); G[1, :m, :m] = transition(np.asarray(A).T); G[2, :m, :m] = 1
        return G

    def private_init(self, A, nmax):
        """Embeddings E1, E2^T (nmax x 10 each, flattened) from the SVD of the forward transition matrix (reference: aptinit = supports[0])."""
        if self.adaptive == "none": return np.zeros(0, np.float32)
        m = len(A); assert m >= self.EMB, "a district / root set must have at least 10 sensors"
        U, s, Vt = np.linalg.svd(transition(A).astype(np.float64)); r = np.sqrt(s[:self.EMB])
        E1 = np.zeros((nmax, self.EMB), np.float32); E2 = np.zeros((nmax, self.EMB), np.float32); E1[:m] = U[:, :self.EMB] * r; E2[:m] = (r[:, None] * Vt[:self.EMB]).T
        return np.concatenate([E1.reshape(-1), E2.reshape(-1)])

    def supports(self, E, G):
        sup = [G[:, 0], G[:, 1]]
        if self.adaptive == "local":
            M, N = G.shape[0], G.shape[-1]; E1 = E[:, :N * self.EMB].reshape(M, N, self.EMB); E2 = E[:, N * self.EMB:].reshape(M, N, self.EMB); pair = G[:, 2]
            col = pair.amax(1, keepdim=True) > 0                                        # (M,1,N): real nodes
            adp = torch.softmax(torch.relu(E1 @ E2.transpose(1, 2)).masked_fill(~col, -1e9), dim=2) * pair      # padded rows and columns are exactly zero
            sup.append(adp)
        return sup

    def fwd(self, P, E, x, G):
        w = unpack(P, self.shapes); M, B, T, N, _ = x.shape
        h = torch.cat([x.new_zeros(M, B, 1, N, 2), x], 2); h = lin5(h, w["sw"], w["sb"]); sup = [a.transpose(1, 2) for a in self.supports(E, G)]; skip = 0
        for i, d in enumerate(self.DIL):
            res = h
            f, g = lin5(torch.cat([h[:, :, :-d], h[:, :, d:]], -1), w[f"fw{i}"], w[f"fb{i}"]).chunk(2, -1); z = torch.tanh(f) * torch.sigmoid(g)      # (M,B,T-d,N,C)
            skip = skip + lin(z[:, :, -1].reshape(M, B * N, self.C), w[f"kw{i}"], w[f"kb{i}"])
            if i == len(self.DIL) - 1: break
            Tz = z.shape[2]; v = z.permute(0, 3, 1, 2, 4).reshape(M, N, B * Tz * self.C); out = [v]
            for A in sup:
                v1 = torch.bmm(A, v); out += [v1, torch.bmm(A, v1)]
            cat = torch.cat([u.reshape(M, N, B * Tz, self.C) for u in out], -1)
            y = lin(cat.reshape(M, N * B * Tz, cat.shape[-1]), w[f"gw{i}"], w[f"gb{i}"]).view(M, N, B, Tz, self.C).permute(0, 2, 3, 1, 4)
            h = chan_norm(y + res[:, :, -Tz:], w[f"ng{i}"], w[f"nb{i}"])
        y = lin(torch.relu(lin(torch.relu(skip), w["e1w"], w["e1b"])), w["o2w"], w["o2b"]).view(M, B, N, OUT_LEN)
        return residual_out(y, x)


def make_model(name):
    if name == "stgcn": return STGCN()
    if name == "gwn_local": return GraphWaveNet("local")
    if name == "gwn_fixed": return GraphWaveNet("none")
    raise ValueError(name)
