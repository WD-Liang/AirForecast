"""Rebuild Table 6 and paired error intervals, using the original test hours."""
from pathlib import Path
import pandas as pd
import numpy as np
OUT=Path(__file__).resolve().parent/'results'
def run():
    p=pd.concat([pd.read_csv(f) for f in sorted(OUT.glob('pred_*_6.csv.gz'))])
    s=pd.read_csv(OUT/'sparse.csv.gz')
    x=s.merge(p[p.set=='test'],on=['site','time'],validate='one_to_one',suffixes=('','_orig'))
    assert len(x)==len(s)==101202 and np.allclose(x.y,x.y_orig)
    delta=x.y-x.persist
    err=x[['local','partial','network','delay3']].sub(x.y,axis=0).abs()
    dates=pd.date_range('2016-03-01','2017-02-28')
    day=pd.to_datetime(x.time).dt.normalize()
    rng=np.random.default_rng(2026)
    idx=((rng.integers(0,365,(2000,53,1))+np.arange(7))%365).reshape(2000,-1)[:,:365]
    rows=[]
    for name,mask in [('rise',delta>=50),('fall',delta<=-50),('other',delta.abs()<50),('all',delta.notna())]:
        sub=err[mask]
        diff=sub.partial-sub.network
        daily=diff.groupby(day[mask]).agg(['sum','count']).reindex(dates,fill_value=0).to_numpy()
        totals=daily[idx].sum(axis=1)
        low,high=np.quantile(totals[:,0]/totals[:,1],[.025,.975])
        rows.append(dict(group=name,n=len(sub),**sub.mean().to_dict(),vs_local=sub.local.mean()-sub.partial.mean(),
                         diff=diff.mean(),lower=low,upper=high))
    out=pd.DataFrame(rows)
    assert out.n.iloc[:3].sum()==len(x)
    out.to_csv(OUT/'extremes.csv',index=False)
    print(out.round(5).to_string(index=False))
    gain=err.local-err.partial
    print('share of total gain at |delta| >= 50:',gain[delta.abs()>=50].sum()/gain.sum())
if __name__=='__main__':run()
