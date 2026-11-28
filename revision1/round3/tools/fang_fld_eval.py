import glob, json, statistics as st
D=('metr_la','pems_bay','pemsd7m')
def L(p): return [json.loads(l) for f in glob.glob(p) for l in open(f)]
fin=L('rev1/results/final_*.jsonl'); B={d:(st.mean(r['rmse_event_honest'] for r in fin if r['dataset']==d and r['method']=='fedavg' and r['condition']=='clean'),st.mean(r['rmse_all_honest'] for r in fin if r['dataset']==d and r['method']=='fedavg' and r['condition']=='clean')) for d in D}
h=lambda r:(max(r['rmse_event_honest']/B[r['dataset']][0],r['rmse_all_honest']/B[r['dataset']][1])-1)*100
def cell(rows,m,sh):
    per=[st.median(h(r) for r in rows if r['dataset']==d and r['method']==m and abs(r['bad']-sh)<1e-6) for d in D if any(r['dataset']==d and r['method']==m and abs(r['bad']-sh)<1e-6 for r in rows)]
    return f"{st.median(per):+.1f} ({max(per):+.1f})" if per else '-'
new=[r for r in L('rev3/gru/results/fangrand_*.jsonl') if r['condition']=='atk']; old=[r for r in L('rev1/results/rev2_Q2_*.jsonl') if r['attack']=='fang' and r['condition']=='atk']
for m in ('fedavg','median','krum','fltrust','probe2','probe2_fl','flame_ref'):
    print(f"{m:10} fang(det) 40/60: {cell(old,m,0.4)} / {cell(old,m,0.6)}   fang_rand 40/60: {cell(new,m,0.4)} / {cell(new,m,0.6)}")
f=L('rev3/gru/results/fldet_*.jsonl')
print('FLDetector rows',len(f)); 
for r in f[:0]: pass
import collections
c=collections.Counter((r['attack'] if r['condition']=='atk' else 'clean', r['bad'], r['fld_removed'] is not None) for r in f); print(sorted(c.items()))
for r in f[:6]: print(r['dataset'],r['attack'],r['condition'],r['bad'],'removed',r['fld_removed'],'att',r['fld_removed_attackers'],'round',r['fld_round'],round(h(r),1))
