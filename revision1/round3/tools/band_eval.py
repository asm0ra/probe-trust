"""Strict evaluation of PT_RULE=band against band_criteria_prereg.md. Base: clean FedAvg from the band files (same server); rev1 base reported as a check."""
import glob, json, statistics as st, collections
D=('metr_la','pems_bay','pemsd7m')
def L(p): return [json.loads(l) for f in glob.glob(p) for l in open(f)]
band=L('rev3/gru/results/band_*.jsonl')
def base_of(rows):
    return {d:(st.mean(r['rmse_event_honest'] for r in rows if r['dataset']==d and r['method']=='fedavg' and r['condition']=='clean'),
               st.mean(r['rmse_all_honest'] for r in rows if r['dataset']==d and r['method']=='fedavg' and r['condition']=='clean')) for d in D}
B1=base_of(band); B0=base_of(L('rev1/results/final_*.jsonl'))
h=lambda r,B:(max(r['rmse_event_honest']/B[r['dataset']][0], r['rmse_all_honest']/B[r['dataset']][1])-1)*100
def cell(rows,B,**k):
    sel=[r for r in rows if all((abs(r[a]-v)<1e-6 if isinstance(v,float) else r[a]==v) for a,v in k.items())]
    per={d:st.median(h(r,B) for r in sel if r['dataset']==d) for d in D if any(r['dataset']==d for r in sel)}
    return per
for name,B in (('base=band clean FedAvg',B1),('base=rev1 clean FedAvg',B0)):
    print('=====',name); ok=True
    print('C1 constrained, 60%, probe2 (band): median / worst dataset')
    for K in ('exact','gen','foreign'):
        rows=L(f'rev3/gru/results/bandcon_{K}_*.jsonl')
        for a in ('con_hide','con_exagg','con_bias'):
            for m in ('probe2','probe2_fl','fedavg'):
                p=cell(rows,B,method=m,attack=a,bad=0.6); med=st.median(p.values()); w=max(p.values())
                flag='' if m!='probe2' else (' OK' if med<=10 and w<=20 else ' FAIL')
                if m=='probe2' and flag==' FAIL': ok=False
                print(f'  {K:7} {a:9} {m:9} {med:+7.1f} / {w:+7.1f}{flag}')
    print('C2 non-adaptive, probe2 band, per-dataset median <=10')
    for a in ('hide','exagg','bias'):
        for sh in (0.4,0.6):
            p=cell(band,B,method='probe2',attack=a,bad=sh); f=all(v<=10 for v in p.values()); ok&=f
            print(f'  {a:6} {sh} ', {d:round(v,1) for d,v in p.items()}, 'OK' if f else 'FAIL')
    print('C3 clean cost probe2 band <=3 per dataset')
    p=cell(band,B,method='probe2',condition='clean'); f=all(v<=3 for v in p.values()); ok&=f; print('  ',{d:round(v,2) for d,v in p.items()}, 'OK' if f else 'FAIL')
    p=cell(band,B,method='probe2_fl',condition='clean'); print('   probe2_fl clean',{d:round(v,2) for d,v in p.items()})
    g=L('rev3/gru/results/bandgate_*.jsonl')
    print('C4 gate knows 60% (report only):',{a:{m:round(st.median(cell(g,B,method=m,attack=a,bad=0.6).values()),1) for m in ('fedavg','probe2','probe2_fl')} for a in ('gate_hide','gate_exagg','gate_bias')})
    print('ALL CRITERIA 1-3:', 'PASS' if ok else 'FAIL')
