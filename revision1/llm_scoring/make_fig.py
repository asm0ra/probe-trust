import json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os; base=os.path.dirname(os.path.abspath(__file__))+'/'
q=json.load(open(base+'results.json'))['models']['qwen3']
fig,ax=plt.subplots(1,3,figsize=(11,3.4),sharey=True)
sh=['0.0','0.2','0.4','0.6']; x=[0,20,40,60]
for a,at,title in zip(ax,['hide','exagg','hide_aware'],['Hidden congestion','False congestion','Hidden congestion, probe-aware']):
    for rule,name,st in [('mean','Mean','o-'),('median','Median','s--'),('trimmed','Trimmed mean','^:'),('probe','Probe-Trust','D-')]:
        y=[q['steps']['new'][f'{at}_{s}']['harm'][rule]['legacy'] for s in sh]
        ln,=a.plot(x,y,st,label=name,lw=1.6,ms=4)
        if rule=='probe':
            ci=[q['boot2'][f'{at}_{s}|probe|legacy'] for s in sh]
            a.fill_between(x,[c[0] for c in ci],[c[1] for c in ci],color=ln.get_color(),alpha=.18,lw=0)
        print(at,rule,[round(v,1) for v in y])
    a.set_title(title,fontsize=10); a.set_xticks(x); a.set_xlabel('Compromised responders, %'); a.grid(alpha=.3)
ax[0].set_yscale('symlog',linthresh=10); ax[0].set_ylabel('Worst-subset harm, %'); ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(base+'fig_agentic.png',dpi=300)
