import glob, json, statistics as st
D=('metr_la','pems_bay','pemsd7m')
def L(p): return [json.loads(l) for f in glob.glob(p) for l in open(f)]
fin=L('rev1/results/final_*.jsonl'); B={d:(st.mean(r['rmse_event_honest'] for r in fin if r['dataset']==d and r['method']=='fedavg' and r['condition']=='clean'),st.mean(r['rmse_all_honest'] for r in fin if r['dataset']==d and r['method']=='fedavg' and r['condition']=='clean')) for d in D}
h=lambda r:(max(r['rmse_event_honest']/B[r['dataset']][0],r['rmse_all_honest']/B[r['dataset']][1])-1)*100
def cell(rows,m):
    per=[st.median(h(r) for r in rows if r['dataset']==d and r['method']==m) for d in D if any(r['dataset']==d and r['method']==m for r in rows)]
    return (round(st.median(per),1),round(max(per),1)) if per else None
cfgs=[('lam0 mag25 (Table 20)','rev2/results/con_exact_*.jsonl')]+[(f'lam{l} mag{m}',f'rev3/gru/results/maxd_{l}_{m}_*.jsonl') for l in (0,1,5) for m in (10,25,50) if not (l==0 and m==25)]+[('lam0 mag25 steps200','rev3/gru/results/maxd_steps200_*.jsonl')]
for name,p in cfgs:
    rows=[r for r in L(p) if r['attack']=='con_bias' and abs(r['bad']-0.6)<1e-6 and r['condition']=='atk']
    if not rows: print(name,'none'); continue
    w=st.median(r['w_attackers'] for r in rows if r['method']=='probe2'); rep=min(r['probe_log'].get('repaired_share',1) for r in rows)
    print(f"{name:22} n={len(rows):3}  FedAvg {cell(rows,'fedavg')}  PT {cell(rows,'probe2')}  PT+FL {cell(rows,'probe2_fl')}  w_att {w:.2f} min_repaired {rep:.2f}")
