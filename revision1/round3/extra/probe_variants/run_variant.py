"""Wrapper around the UNCHANGED emp/train_small.py: published speed-range probe variants B, C, D (see rev3/incidents/report.md).
Only the probe ranges / clip of make_ind_probes and the output folders are replaced; delta=5, tau=1, noise=2, seeds 777/778 stay.
Outputs go to out/<variant>/{models,results}; the original empirics folder is never written.
Usage: python run_variant.py {B|C|D} <dataset> <ind_iid|ind_noniid> [hide|exagg] [--outroot DIR]"""
import os, sys, json, runpy
from pathlib import Path
sys.dont_write_bytecode = True
os.environ["PT_SCORE"] = "horizon"                         # must be set BEFORE bfl is imported (common.py does the same)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "sim_src"))                  # copy of rev1/src (the simulator used for variant A)
import numpy as np, torch
import bfl, data                                           # cached now, so the hard-coded path inserted by common.py has no effect
assert Path(bfl.__file__).parent == HERE / "sim_src" and Path(data.__file__).parent == HERE / "sim_src"
sys.path.insert(1, str(HERE / "emp"))
import common
assert Path(common.__file__).parent == HERE / "emp"

VARIANTS = {"A": dict(clip_hi=75.0),                                              # reference only (equality check), not run
            "B": dict(hi_c=39.0, clip_hi=75.0),                                   # congestion upper bound 39 mph (23 CFR 490: 0.6 x 65)
            "C": dict(lo_f=62.7, hi_f=76.5, clip_hi=80.0),                        # free flow 62.7-76.5 mph (Bickel et al. 2007, Table 1)
            "D": dict(hi_c=39.0, lo_f=62.7, hi_f=76.5, clip_hi=80.0)}             # B + C
ORIG_IND = dict(common.IND); ORIG_MAKE = common.make_ind_probes
IN_LEN = common.IN_LEN


def make_ind_probes_v(data_, dev, n=96, p=None):
    """Copy of common.make_ind_probes with the upper clip as a parameter. NOTE: lo_f/hi_f also set the free-flow start speed v0 of congestion probes."""
    p = p or common.IND; out = []
    for kind, seed in (("c", 777), ("f", 778)):
        rng = np.random.default_rng(seed); X = np.zeros((n, IN_LEN, 2), np.float32); last = np.zeros(n, np.float32)
        for k in range(n):
            if kind == "c":
                s = rng.uniform(p["lo_c"], p["hi_c"]); v0 = rng.uniform(p["lo_f"], p["hi_f"]); on = rng.integers(2, IN_LEN) if rng.random() < 0.6 else 0
                v = np.array([s if on == 0 else (v0 if t < on else s + (v0 - s) * max(0.0, 1 - (t - on + 1) / 3.0)) for t in range(IN_LEN)])
                v = np.clip(v + rng.normal(0, p["noise"], IN_LEN), 5, p["clip_hi"]); v[-1] = s
            else:
                v = np.clip(rng.uniform(p["lo_f"], p["hi_f"]) + rng.normal(0, p["noise"], IN_LEN), 5, p["clip_hi"])
            last[k] = v[-1]; X[k, :, 0] = (v - data_.mean) / data_.std; X[k, :, 1] = 1.0
        out.append((torch.from_numpy(X).to(dev), torch.from_numpy(last).to(dev)))
    return out[0], out[1]


def install(variant, outroot):
    common.IND = dict(ORIG_IND, **VARIANTS[variant]); common.make_ind_probes = make_ind_probes_v
    common.MOD = Path(outroot) / variant / "models"; common.RES = Path(outroot) / variant / "results"


if __name__ == "__main__":
    a = sys.argv[1:]; outroot = HERE / "out"
    if "--outroot" in a: i = a.index("--outroot"); outroot = Path(a[i + 1]).resolve(); del a[i:i + 2]
    variant, ds, group = a[:3]; attack = a[3] if len(a) > 3 else "hide"
    assert variant in ("B", "C", "D") and ds in common.DS and group in ("ind_iid", "ind_noniid") and attack in ("hide", "exagg")
    install(variant, outroot); common.MOD.mkdir(parents=True, exist_ok=True); common.RES.mkdir(parents=True, exist_ok=True)
    assert common.HERE not in common.MOD.parents and "empirics" not in str(common.MOD)
    (common.RES / f"meta_{ds}_{group}_{attack}.json").write_text(json.dumps(dict(variant=variant, IND=common.IND, torch=torch.__version__)))
    sys.argv = [str(HERE / "emp/train_small.py"), ds, group, attack]
    runpy.run_path(sys.argv[0], run_name="__main__")
