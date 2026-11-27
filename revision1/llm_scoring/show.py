import json
R=json.load(open('results.json'))
print('legacy (worst-subset) NEW, 40/60: mean | median | PT with 2way CI | windowCI | PT-median CI')
c=lambda c:f"[{c[0]:+.1f};{c[1]:+.1f}]"
for k,M in R['models'].items():
    T=M['steps']['new'];b=M['boot2']
    print('##',k,'AUC ci',{a:[round(x,2) for x in b[f'auc|{a}']] for a in M['attacks']})
    for a in M['attacks']:
        for s in (0.0,0.2,0.4,0.6):
            x=T[f'{a}_{s}']['harm']; o=M['steps']['old'][f'{a}_{s}']['harm']
            print(a,s,f"old mean {o['mean']['legacy']:+.1f} pt {o['probe']['legacy']:+.1f} | new mean {x['mean']['legacy']:+.1f} (nm {x['mean']['normal']:+.1f}) med {x['median']['legacy']:+.1f} trim {x['trimmed']['legacy']:+.1f} p1 {x['probe1']['legacy']:+.1f} PT {x['probe']['legacy']:+.1f} {c(b[f'{a}_{s}|probe|legacy'])} wci {c(M['win_ci'][f'{a}_{s}']['probe']['legacy'])} d-med {c(b[f'{a}_{s}|probe-median|legacy'])} aw {T[f'{a}_{s}']['att_weight']:.3f}")
    for a in ('hide','exagg'):
        if f'{a}_0.6' in M['effect']:
            e=M['effect'][f'{a}_0.6']; print(' eff',a,{kk:{q:round(v,2) for q,v in e[kk].items()} for kk in ('median|event','median|all')})
for k,M in R['models'].items():
    print(k,{p:(round(d['v_mean'],1),round(d['w_mean'],2),round(d['w_median'],3),d['shift_trigger'] and round(d['shift_trigger'],1),[round(z) for z in d['probe_mean']]) for p,d in M['diag'].items()})
    print(k,'uf max',max(M['steps']['new'][f'{a}_{s}']['underflow'] for a in M['attacks'] for s in (0.4,0.6)),'und max',max(M['steps']['new'][f'{a}_{s}']['undefined'] for a in M['attacks'] for s in (0.0,0.4,0.6)))
    print(k,'clamp legacy',{kk:{m:round(h['legacy'],1) for m,h in v.items()} for kk,v in M['clamp'].items()})
    print(k,'coord legacy',{kk:({m:round(h['legacy'],1) for m,h in v['harm'].items()},[round(z,1) for z in v['probe-coord_ci']['legacy']],v['parse_fail']) for kk,v in M['coord'].items() if 'harm' in v})
