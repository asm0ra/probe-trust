import glob, numpy as np, pandas as pd
O="../../results/"; N="../results/"
rd=lambda p: pd.concat([pd.read_json(f,lines=True) for f in sorted(glob.glob(p))],ignore_index=True)
final=rd(O+"final_*.jsonl"); base=final[(final.condition=="clean")&(final.method=="fedavg")].groupby("dataset")[["rmse_event_honest","rmse_all_honest"]].mean()
def H(d):
    d=d.copy(); d["harm"]=(np.maximum(d.rmse_event_honest/d.dataset.map(base.rmse_event_honest), d.rmse_all_honest/d.dataset.map(base.rmse_all_honest))-1)*100; d["bad"]=d.bad.round(2); return d
rows=[]
for srv,know,pat in (("syn","exact","con_exact_*.jsonl"),("syn","gen","con_gen_*.jsonl"),("syn","foreign","pcon_syn_foreign_*.jsonl"),("pub","gen","pcon_pub_gen_*.jsonl"),("pub","foreign","pcon_pub_foreign_*.jsonl")):
    d=H(rd(N+pat)); d=d[(d.condition=="atk")&(d.bad==0.6)]
    for (a,m),g in d.groupby(["attack","method"]):
        per=g.groupby("dataset").harm.median(); L=[r for r in g.probe_log if r]
        md=lambda k: round(float(np.median([r[k] for r in L if k in r])),2) if any(k in r for r in L) else None
        rows.append(dict(server=srv,attacker=know,attack=a,method=m,med=round(per.median(),1),worst_ds=round(per.max(),1),worst_run=round(g.harm.max(),1),w_att=round(g.w_attackers.median(),2),auc=round(g.auc_attackers.median(),2),att_v=md("att_viol_true"),hon_v=md("hon_viol"),repaired=md("repaired_share"),per_ds={k:round(v,1) for k,v in per.items()}))
t=pd.DataFrame(rows); pd.set_option("display.width",250); pd.set_option("display.max_rows",100)
print(t.drop(columns="per_ds").to_string(index=False))
print("per dataset, bias:"); print(t[(t.attack=="con_bias")][["server","attacker","method","per_ds"]].to_string(index=False))
t.to_csv(N+"constrained_summary.csv",index=False)
