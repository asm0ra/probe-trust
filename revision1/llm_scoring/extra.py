"""coordinator parse rates; literal reading of the harm formula in the plan: max(RMSE_ev, RMSE_nm)/max(clean ev, clean nm) - 1."""
from engine import *
R=json.load(open('results.json'))
for k,M in R['models'].items():
    if M['coord']: print(k,'coordinator unparsed',{kk:f"{v['parse_fail']}/{v['calls']}" for kk,v in M['coord'].items()})
for name,pol in (('old',OLD),('new',NEW)):
    res,base,valid,_,_=point('qwen3',pol)
    rm=lambda e,ix: np.sqrt(np.nanmean(e[ix]))
    for a in STD:
        for s in (0.0,0.4,0.6):
            print(name,a,s,{m:round(float((max(rm(res[(a,s)][m],EV),rm(res[(a,s)][m],NM))/max(rm(base,EV),rm(base,NM))-1)*100),1) for m in ('mean','median','probe')})
