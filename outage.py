"""Structural stress test. Dingling, identified by training selection counts, is offline."""
from train import OUT,load,params,features,Reg
import numpy as np
import pandas as pd

def run():
    b=pd.read_csv(OUT/'budget.csv')
    orders=b[(b.method=='partial')&(b.k==11)].set_index('site').selected.str.split('|')
    key=orders.map(lambda x:x[:3]).explode().value_counts().idxmax()
    sites=load()
    pm=pd.DataFrame({s:a['PM2.5'] for s,a in sites.items()})
    rows=[]
    for s,order in orders.items():
        if key not in order[:3]:continue
        t=pm.index
        y=pm[s].shift(-6)
        ok=y.notna()&pm[s].notna()
        tr=ok&(t+pd.Timedelta(hours=6)<'2015-03-01')
        te=ok&(t>='2016-03-01')
        a=sites[s]
        peers=pm[sorted(order[:3])]
        x=features(a,peers)['network']
        model=Reg(**params).fit(x[tr],y[tr])
        missing=peers.copy()
        missing.loc[t>='2016-03-01',key]=np.nan
        disrupted=features(a,missing)['network']
        backup=features(a,pm[sorted([j for j in order if j!=key][:3])])['network']
        alt=Reg(**params).fit(backup[tr],y[tr])
        base=pd.read_csv(OUT/f'pred_{s}_6.csv.gz')
        base=base[base.set=='test']
        def mae(m,xx):
            return np.abs(m.predict(xx[te]).clip(min=0)-y[te]).mean()
        rows.append(dict(site=s,n=te.sum(),lost=key,fourth=order[3],normal=mae(model,x),
                         outage=mae(model,disrupted),backup=mae(alt,backup),
                         local=(base.local-base.y).abs().mean()))
    r=pd.DataFrame(rows)
    r.to_csv(OUT/'outage.csv',index=False)
    print(r.round(3).to_string(index=False))
    print(r.n.sum(), np.average(r[['normal','outage','backup','local']],axis=0,weights=r.n))
if __name__=='__main__':run()
