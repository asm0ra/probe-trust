import json,math
base='../../llm_scoring/'
O=json.load(open(base+'results.json')); N=json.load(open('results.json'))
def same(a,b):
    if isinstance(a,dict): return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list): return len(a)==len(b) and all(map(same,a,b))
    if isinstance(a,float) and math.isnan(a): return isinstance(b,float) and math.isnan(b)
    if isinstance(a,float): return b is not None and abs(a-b)<1e-9
    return a==b
print('untouched models identical:',{k:same(O['models'][k],N['models'][k]) for k in O['models'] if k not in('gemma2b','nemo')})
f=lambda x:'--' if x is None or x!=x else f'{x:+.1f}'
for k in ('gemma2b','nemo'):
    o,n=O['models'][k],N['models'][k]
    print('\n####',n['label'],'windows old',o['steps']['new']['n_event'],o['steps']['new']['n_normal'],'new',n['steps']['new']['n_event'],n['steps']['new']['n_normal'])
    print('clean rmse old',o['steps']['new']['clean_rmse'],'new',n['steps']['new']['clean_rmse'])
    for met in ('legacy','event','all','normal','max_ev_all'):
        print('== metric',met,' (old -> new)  attack_share: mean | median | trimmed | probe1 | probe | PT CI2way old / new | AUC')
        for a in ('hide','exagg','hide_aware'):
            for s in (0.0,0.2,0.4,0.6):
                K=f'{a}_{s}';T,U=o['steps']['new'][K],n['steps']['new'][K]
                ci=lambda m:'[%s;%s]'%tuple(map(f,m['boot2'][f'{K}|probe|{met}']))
                print(K,' | '.join(f"{f(T['harm'][m][met])}->{f(U['harm'][m][met])}" for m in ('mean','median','trimmed','probe1','probe')),'|',ci(o),'/',ci(n),'| %.2f->%.2f'%(T['auc'],U['auc']))
    print('== old-code (submitted) policy, legacy metric')
    for a in ('hide','exagg','hide_aware'):
        for s in (0.0,0.4,0.6):
            T,U=o['steps']['old'][f'{a}_{s}'],n['steps']['old'][f'{a}_{s}']
            print(a,s,' | '.join(f"{m} {f(T['harm'][m]['legacy'])}->{f(U['harm'][m]['legacy'])}" for m in ('mean','median','trimmed','probe1','probe')))
    print('== sensitivity PT legacy (new data): policy 0/.4/.6 windows')
    for a in ('hide','exagg','hide_aware'):
        for st in ('new','sens_exclude','sens_skip','sens_strict'):
            for D,t in ((o,'old'),(n,'new')):
                T=D['steps'][st];print(a,st,t,[f(T[f'{a}_{s}']['harm']['probe']['legacy']) for s in (0.0,0.4,0.6)],T['n_event']+T['n_normal'])
    print('== coordinator')
    for K in n['coord']:
        for D,t in ((o,'old'),(n,'new')):
            v=D['coord'].get(K,{})
            if 'harm' in v: print(K,t,'fail',v['parse_fail'],{m:{x:f(v['harm'][m][x]) for x in ('legacy','event')} for m in v['harm']},'PT-coord CI legacy',list(map(f,v['probe-coord_ci']['legacy'])),'event',list(map(f,v['probe-coord_ci']['event'])))
            else: print(K,t,v)
    print('== PT - median 0.6 CI and clamp')
    for a in ('hide','exagg','hide_aware'):
        for D,t in ((o,'old'),(n,'new')):
            print(a,t,'legacy',list(map(f,D['boot2'][f'{a}_0.6|probe-median|legacy'])),'event',list(map(f,D['boot2'][f'{a}_0.6|probe-median|event'])),'clamp',{m:(f(x['legacy']),f(x['event'])) for m,x in D['clamp'][f'{a}_0.6'].items()})
    print('== diag')
    for p in n['diag']:
        for D,t in ((o,'old'),(n,'new')):
            d=D['diag'][p];print(p,t,{x:(round(d[x],2) if isinstance(d[x],float) else d[x]) for x in ('v_mean','v_cong','v_free','w_mean','shift_trigger','honest_abs_err')},[round(z,1) for z in d['probe_mean']])
print('\n== parse rates')
for D,t in ((O,'old'),(N,'new')):
    for r in D['parse']:
        if r['dir'] in('out_gemma2b','out_nemo12b_suf','out_gemma2','out_nemo12b'): print(t,r)
K0=json.load(open(base+'crit.json'));K1=json.load(open('crit.json'))
print('== criteria')
for k in ('gemma2b','nemo'):
    for met in ('legacy','event','max_ev_all'):
        print(k,met,'old',K0[f'{k}|{met}']['summary']);print(k,met,'new',K1[f'{k}|{met}']['summary'])
        for a in ('hide','exagg'):
            for D,t in ((K0,'old'),(K1,'new')):
                r=D[f'{k}|{met}'][a];print('  ',a,t,{x:r[x] for x in ('C1v','C2v','C3medv','C3coordv','auc','clean')})
