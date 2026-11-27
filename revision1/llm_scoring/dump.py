"""compact console view of results.json"""
import json
R=json.load(open('results.json'))
f=lambda x:'--' if x is None or x!=x else f"{x:+.1f}"
c=lambda c:'[--]' if c[0] is None else f"[{c[0]:+.1f};{c[1]:+.1f}]"
for r in R['parse']: print(r['dir'],r['pool'],r['probe_fail'],r['real_fail'],'text',r['probe_text'],r['real_text'],'inst',r['inst_with_bad_probe'],r['inst_all_probes_bad'])
for k,M in R['models'].items():
    T=M['steps']['new'];print('\n##',M['label'],'win',T['n_event'],T['n_normal'],T['clean_rmse'])
    for a in M['attacks']:
        for s in (0.0,0.4,0.6):
            x=T[f'{a}_{s}'];b=M['boot2']
            print(a,s,'| '+' '.join(f"{m}:{f(x['harm'][m]['event'])}/{f(x['harm'][m]['all'])}" for m in ('mean','median','trimmed','probe1')),
              '| PT ev',f(x['harm']['probe']['event']),c(b[f'{a}_{s}|probe|event']),'all',f(x['harm']['probe']['all']),c(b[f'{a}_{s}|probe|all']),'nm',f(x['harm']['probe']['normal']),'max',f(x['harm']['probe']['max_ev_all']),c(b[f'{a}_{s}|probe|max_ev_all']),
              '| d-med max',c(b[f'{a}_{s}|probe-median|max_ev_all']),'ev',c(b[f'{a}_{s}|probe-median|event']),'AUC',f"{x['auc']:.2f}",'aw',f"{x['att_weight']:.3f}",'uf',f"{x['underflow']:.3f}",'und',f"{x['undefined']:.3f}")
    print(' steps PT legacy / event / all  (0.0 | .4 .6)')
    for st,T2 in M['steps'].items():
        print('  %-18s'%st, ' ; '.join(a+' '+' '.join('/'.join(f(T2[f'{a}_{s}']['harm']['probe'][h]) for h in ('legacy','event','all')) for s in (0.0,0.4,0.6)) for a in M['attacks']), 'win',T2['n_event'],T2['n_normal'])
    for kk,v in M['coord'].items():
        if 'harm' in v: print(' coord',kk,v['parse_fail'],v['calls'],'ov',round(v['overlap_draws'],2),{m:(f(h['event']),f(h['all']),f(h['max_ev_all'])) for m,h in v['harm'].items()},'pt-c max',c(v['probe-coord_ci']['max_ev_all']),'ev',c(v['probe-coord_ci']['event']))
        else: print(' coord',kk,v['parse_fail'],v['calls'])
    print(' diag',{p:{kk:(round(vv,2) if isinstance(vv,float) else vv) for kk,vv in d.items() if kk!='probe_mean'} for p,d in M['diag'].items()})
    print(' clamp',{kk:{m:(f(h['event']),f(h['all'])) for m,h in v.items()} for kk,v in M['clamp'].items() if kk.endswith('0.6')})
