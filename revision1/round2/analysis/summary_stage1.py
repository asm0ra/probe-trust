import glob, json, os, numpy as np, pandas as pd
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 500)
O="../../results/"; N="../results/"
rd=lambda p:(lambda fs: pd.concat([pd.read_json(f,lines=True) for f in fs],ignore_index=True))(sorted(glob.glob(p)))
final=rd(O+"final_*.jsonl"); base=final[(final.condition=="clean")&(final.method=="fedavg")].groupby("dataset")[["rmse_event_honest","rmse_all_honest"]].mean()
def H(d):
    d=d.copy(); d["harm"]=(np.maximum(d.rmse_event_honest/d.dataset.map(base.rmse_event_honest), d.rmse_all_honest/d.dataset.map(base.rmse_all_honest))-1)*100; d["bad"]=d.bad.round(2); return d
def agg(d,keys):
    per=d.groupby(keys+["dataset"]).harm.median().reset_index(); return per.groupby(keys).harm.agg(["median","max"]).round(1)
c=H(rd(N+"con_*_*.jsonl")); c=c[c.condition=="atk"]
print("== CONSTRAINED (median over datasets, worst dataset)"); print(agg(c,["know","attack","bad","method"]).to_string())
f=H(final[(final.condition=="atk")&final.attack.isin(["hide","exagg","bias"])&final.method.isin(["fedavg","fltrust","probe2","probe2_fl"])]); f=f[f.bad.isin([.4,.6])]
print("== UNCONSTRAINED same attacks (main grid)"); print(agg(f,["attack","bad","method"]).to_string())
print("worst single run, constrained probe2_fl:", round(c[c.method=="probe2_fl"].harm.max(),1), " probe2:", round(c[c.method=="probe2"].harm.max(),1))
def logs(d,keys):
    d=d[d.probe_log.map(bool)]; L=pd.DataFrame(list(d.probe_log)); x=pd.concat([d.reset_index(drop=True)[keys+["dataset","w_attackers","auc_attackers"]],L],axis=1)
    return x.groupby(keys).median(numeric_only=True).round(2)
print("== constrained probe logs (mph), w = attacker weight / mean weight"); print(logs(c[c.method.isin(["probe2","probe2_fl"])],["know","attack","bad","method"])[["w_attackers","auc_attackers","att_viol_true","hon_viol","repaired_share"]].to_string())
print("min repaired_share:", round(min(r.get("repaired_share",1) for r in c.probe_log),3))
g=H(rd(N+"glog_*.jsonl")); g=g[g.condition=="atk"]; g["det"]=g.gate_mode
print("== gated reruns with per-probe logs"); print(agg(g,["det","attack","bad","method"]).to_string()); print(logs(g,["det","attack","bad","method"])[["w_attackers","att_viol_true","att_viol_seen","hon_viol"]].to_string())
old=[]
for pat,mode in (("gate_[mp]??*_??*[ym7].jsonl","foreign"),("gate_knows_*.jsonl","knows")):
    o=H(rd(O+pat)) if mode=="knows" else H(pd.concat([pd.read_json(O+f"gate_{x}.jsonl",lines=True) for x in ("metr_la","pems_bay","pemsd7m")],ignore_index=True)); o=o[(o.condition=="atk")&o.method.isin(["probe2","probe2_fl"])&o.bad.isin([.4,.6])]; o["det"]=mode; old.append(o)
m=pd.concat(old).merge(g,on=["det","dataset","attack","method","bad","seed"],suffixes=("_old","_new"))
dd=(m.harm_new-m.harm_old).abs(); print("rerun vs stored gated runs: n",len(m),"median |diff| pp",round(dd.median(),2),"p95",round(dd.quantile(.95),2),"max",round(dd.max(),2))
t=[]
for fn in sorted(glob.glob(N+"tune_*.jsonl")):
    d=H(pd.read_json(fn,lines=True)); cfg=os.path.basename(fn)[5:-6]
    a=d[d.condition=="atk"].groupby(["attack","bad"]).harm.median(); cl=d[d.condition=="clean"].harm.median()
    t.append((cfg,round(a.max(),1),round(a.median(),1),round(cl,2),{f"{k[0]}{int(k[1]*100)}":round(v,1) for k,v in a.items()}))
print("== baseline tuning METR-LA seeds 100,101: config, worst cell, median cell, clean cost"); [print(*r) for r in t]
ms=H(rd(N+"medstd_*.jsonl")); mo=H(final[(final.method=="median")&(final.dataset=="pemsd7m")])
j=pd.DataFrame({"torch_lower_middle":mo[mo.condition=="atk"].groupby(["attack","bad"]).harm.median(),"standard":ms[ms.condition=="atk"].groupby(["attack","bad"]).harm.median()}).round(1)
print("== median rule on PeMSD7(M)"); print(j.to_string())
ci=pd.read_csv(N+"ci_all.csv"); print("ci cells",len(ci), ci.family.nunique(),"families")
