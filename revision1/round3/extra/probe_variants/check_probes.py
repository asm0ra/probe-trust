"""CPU check (no model, no training): variant "A" of the wrapper reproduces common.make_ind_probes bit for bit; B, C, D have the intended ranges."""
import types, sys
import run_variant as W
d = types.SimpleNamespace(mean=0.0, std=1.0)               # identity normalisation: channel 0 is in mph
(ac, al), (af, afl) = W.ORIG_MAKE(d, "cpu", p=W.ORIG_IND)
W.install("A", W.HERE / "out"); (bc, bl), (bf, bfl_) = W.make_ind_probes_v(d, "cpu")
assert all(W.torch.equal(x, y) for x, y in ((ac, bc), (al, bl), (af, bf), (afl, bfl_))), "A is not reproduced"
print("A reproduced exactly")
for v in "ABCD":
    W.install(v, W.HERE / "out"); (c, cl), (f, fl) = W.make_ind_probes_v(d, "cpu")
    print(v, "cong last %.1f-%.1f max %.1f | free last %.1f-%.1f values %.1f-%.1f" % (cl.min(), cl.max(), c[..., 0].max(), fl.min(), fl.max(), f[..., 0].min(), f[..., 0].max()))
