"""Enumerate all 165 unordered triples for each target. No test-based model selection."""
from train import OUT, load, params, features, Reg
import numpy as np
import pandas as pd
import os, itertools
from concurrent.futures import ProcessPoolExecutor

def evaluate_site(args):
    i,s,a,pm=args
    t=pm.index
    target=pm[s].shift(-6)
    ok=target.notna() & pm[s].notna()
    tr=ok & (t+pd.Timedelta(hours=6)<'2015-03-01')
    te=ok & (t>='2016-03-01')
    local=features(a,pm.drop(columns=s))['local']
    triples=list(itertools.combinations(sorted(pm.columns.drop(s)),3))
    assert len(triples)==165
    # One independent random permutation per target. First 30 form the repeated random control.
    order=np.random.default_rng(2026+i).permutation(len(triples))
    rec=[]
    rand=np.zeros(te.sum())
    complete=np.zeros(te.sum())
    for j,pos in enumerate(order):
        cols=list(triples[pos])
        peers=pm[cols]
        med=peers.median(axis=1)
        extra=pd.DataFrame({'gap':med-pm[s],'trend':med.diff(3),
                            'spread':peers.std(axis=1),'valid':peers.count(axis=1)})
        x=pd.concat([local,peers,extra],axis=1)
        pred=Reg(**params).fit(x[tr],target[tr]).predict(x[te]).clip(min=0)
        ae=np.abs(target[te].to_numpy()-pred)
        if j<30: rand+=ae/30
        complete+=ae/165
        rec.append(dict(site=s,draw=j+1,selected='|'.join(cols),n=len(ae),mae=ae.mean()))
        if (j+1)%30==0 or j==164: print(s,j+1,flush=True)
    return pd.DataFrame(rec),pd.DataFrame(dict(site=s,time=t[te],random30=rand,all165=complete))

def run():
    sites=load()
    pm=pd.DataFrame({s:a['PM2.5'] for s,a in sites.items()})
    jobs=[(i,s,a,pm) for i,(s,a) in enumerate(sites.items())]
    workers=min(12,int(os.getenv('AIR_WORKERS',min(4,os.cpu_count() or 1))))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pairs=list(pool.map(evaluate_site,jobs))
    pd.concat([p[0] for p in pairs]).to_csv(OUT/'triples.csv',index=False)
    pd.concat([p[1] for p in pairs]).to_csv(OUT/'random_errors.csv.gz',index=False)

if __name__=='__main__':run()
