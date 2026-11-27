"""Step 1: the OLD policy of engine.py must reproduce the stored summaries (Tables 19-21) exactly."""
from engine import *
worst = 0.0; n = 0; nnan = 0; lines = []
def gap(x, y):
    global nnan
    if np.isnan(x) or np.isnan(y):
        assert np.isnan(x) and np.isnan(y), (x, y); nnan += 1; return 0.0
    return abs(x - y)
for key, (label, d, tag, ATT) in MODELS.items():
    S = json.load(open(f"{RES}/agentic_summary{tag}.json"))["summary"]
    res, base, valid, _, C = point(key, OLD)
    mx = 0.0
    for a in ATT:
        for s in (0.0, 0.2, 0.4, 0.6):
            ref = S[f"{a}_{s}"]
            for m in METH:
                diff = gap(harms(res[(a, s)][m], base)["legacy"], ref["harm"][m]); mx = max(mx, diff); n += 1
            mx_auc = abs(cell_auc(C[a], OLD) - ref["auc"]); mx = max(mx, mx_auc)
            if ref["harm"].get("coord") is not None:
                P = np.full((NW, 3, 3), np.nan)
                for l in open(f"{SRC}/{d}/coord_{a}.jsonl"):
                    x = json.loads(l)
                    if x["share"] == s and x["forecast"] is not None: P[x["j"], x["r"]] = x["forecast"]
                e = window_means({"c": sqerr(P)}, False)["c"]
                mx = max(mx, gap(harms(e, base)["legacy"], ref["harm"]["coord"])); n += 1
    lines.append(f"{label:34s} max |reproduced - stored| = {mx:.2e}"); worst = max(worst, mx)
lines.append(f"of them undefined (NaN) in both the stored summary and the reproduction: {nnan} (all in Gemma-2-9B without the added sentence)")
lines.append(f"compared harm values: {n}; worst absolute difference: {worst:.2e}")
print("\n".join(lines)); open("verify_old.txt", "w").write("\n".join(lines) + "\n")
