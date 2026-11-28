"""Two controls ADDED AFTER seeing the results of calib.py (so labelled in the report):
  DZERO    no calibration at all: delta = 0 for every model and side, tau0.  Separates "tighter delta" from "per-responder".
  DQ95POIS DQ95 where ONE of the two calibration instances is in fact compromised (its probe answers come from the
           attack pool under evaluation): what happens if the 'trusted honest' assumption of calibration fails.
Same draws, bootstrap scheme and seeds as calib.py (design M)."""
import os, json, time
import calib as K
from calib import *
import numpy as np
B, RB = 1000, 25
K.VARS = ["U", "DQ95", "DZERO", "DQ95POIS"]
def tables(dH, dA, a):
    LH = {v: np.empty((NI * NI, NI)) for v in K.VARS}; LA = {v: np.empty((NI * NI, NI)) for v in K.VARS}
    for i in range(NI):
        for j in range(NI):
            clean = fit(dH[[i, j]]); pois = fit(np.stack([dH[i], dA[j]]))
            par = {"U": clean["U"], "DQ95": clean["DQ95"], "DZERO": (0.0, 0.0, 0.0, False, T0), "DQ95POIS": pois["DQ95"]}
            for T, d in ((LH, dH), (LA, dA)):
                for n, x in logw(d, par).items(): T[n][i * NI + j] = x
    return LH, LA
OUT = dict(B=B, R_boot=RB, models={}); t0 = time.time()
Dp = {(a, s): draws_cal(a, s, 200) for a in STD for s in SH}
Db = {(a, s): draws_cal(a, s, RB) for a in STD for s in SH}
for key in KEYS:
    FH, dH, C = load_model(key); T = {a: tables(dH, C[a][1], a) for a in STD}
    def run(D, inst=None):
        pred = {}
        for a in STD:
            for s in SH:
                H, A, Cc = D[(a, s)]; pred[(a, s)] = K.cell_M(FH, C[a][0], H, A, Cc, T[a][0], T[a][1], inst)
        H, A, _ = D[(STD[0], 0.0)]
        if inst is not None: H, A = inst[H], inst[A]
        F, ok, Z = ensemble(FH, C[STD[0]][0], H, A); n = ok.sum(2)
        return score(pred, np.where((n > 0)[..., None], Z.sum(2) / np.maximum(n, 1)[..., None], np.nan))
    res, base, valid = run(Dp)
    M = dict(point={f"{a}_{s}": {m: harms(x, base, valid=valid) for m, x in res[(a, s)].items()} for a, s in res})
    rng = np.random.default_rng(20261127 + list(MODELS).index(key)); acc = {}
    for _ in range(B):
        inst = rng.integers(0, NI, NI); ev = rng.choice(EV, len(EV)); nm = rng.choice(NM, len(NM))
        rb, bb, vb = run(Db, inst)
        if not (vb[ev].any() and vb[nm].any()): continue
        for (a, s), x in rb.items():
            h = {m: harms(x[m], bb, ev, nm, vb)["legacy"] for m in K.VARS}
            for v in K.VARS: acc.setdefault(f"{a}_{s}|{v}", []).append(h[v])
            for v, o in (("DQ95", "DZERO"), ("DZERO", "U"), ("DQ95POIS", "U")): acc.setdefault(f"{a}_{s}|{v}-{o}", []).append(h[v] - h[o])
    M["boot"] = {k: ci(v) for k, v in acc.items()}
    OUT["models"][key] = M; print(key, f"{time.time()-t0:.0f} s", flush=True)
    json.dump(OUT, open(os.path.join(HERE, "results_controls.json"), "w"), indent=1)
cells = [f"{a}_{s}" for a in STD for s in (0.4, 0.6)]
for v, o in (("DQ95", "DZERO"), ("DZERO", "U"), ("DQ95POIS", "U")):
    bt = sum(OUT["models"][k]["boot"][f"{c}|{v}-{o}"][1] < -0.05 for k in KEYS for c in cells)
    wt = sum(OUT["models"][k]["boot"][f"{c}|{v}-{o}"][0] > 0.05 for k in KEYS for c in cells)
    print(f"{v}-{o}: better {bt}, worse {wt} of 48")
for v in K.VARS:
    print(v, "cells<=10:", sum(OUT["models"][k]["point"][c][v]["legacy"] <= 10 for k in KEYS for c in cells), "upper<=10:", sum(OUT["models"][k]["boot"][f"{c}|{v}"][1] <= 10 for k in KEYS for c in cells),
          "clean>3:", [k for k in KEYS if OUT["models"][k]["point"]["hide_0.0"][v]["legacy"] > 3])
print("\nmodel cell: U / DQ95 / DZERO / DQ95POIS (worst-subset)")
for k in KEYS:
    for c in ["hide_0.0"] + cells:
        print(k, c, " / ".join(f"{OUT['models'][k]['point'][c][v]['legacy']:+.1f}" for v in K.VARS))
