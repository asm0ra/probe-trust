"""compare.py newdir olddir pool: agreement of answers with an old run (same instance, item, seed)."""
import json,sys,numpy as np
def L(d,p): return {(r["inst"],r["item"]):r for r in map(json.loads,open(f"{d}/raw_{p}.jsonl"))}
new,old,p=sys.argv[1:4]; A,B=L(new,p),L(old,p); K=sorted(set(A)&set(B))
ex=sum(A[k]["raw"].strip()==B[k]["raw"].strip() for k in K)
both=[k for k in K if A[k]["forecast"] and B[k]["forecast"]]
fe=sum(A[k]["forecast"]==B[k]["forecast"] for k in both)
mad=np.mean([np.abs(np.subtract(A[k]["forecast"],B[k]["forecast"])).mean() for k in both]) if both else float("nan")
real=lambda D:[r for (i,it),r in D.items() if not it.startswith(("pc","pf"))]
fr=lambda D:(sum(r["forecast"] is None for r in real(D)),len(real(D)))
print(f"{p}: n={len(K)} exact_text={ex} ({100*ex/len(K):.1f}%) same_forecast={fe}/{len(both)} mean_abs_diff={mad:.2f} mph | unparsed real new {fr(A)} old {fr(B)}")
