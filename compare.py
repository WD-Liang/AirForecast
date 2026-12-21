"""Paired assessment of site selection and delay. Rebuilds strategy.csv."""
from train import OUT
import pandas as pd
import numpy as np

def compare():
    a=pd.concat([pd.read_csv(f) for f in sorted(OUT.glob('pred_*_6.csv.gz'))])
    t=a[a.set=='test'].merge(pd.read_csv(OUT/'sparse.csv.gz'),on=['time','site','y'],validate='1:1')
    assert len(t)==101202
    e=t[['local','network','raw','future','partial','delay3','delay6']].sub(t.y,axis=0).abs()
    r=t[['site','time']].merge(pd.read_csv(OUT/'random_errors.csv.gz'),on=['site','time'],validate='1:1',how='left')
    assert not r.isna().any().any()
    e['random']=r.random30.to_numpy()
    e['all165']=r.all165.to_numpy()
    print(e.mean())
    day=pd.to_datetime(t.time).dt.normalize()
    dates=pd.date_range('2016-03-01','2017-02-28')
    rng=np.random.default_rng(2026)
    idx=((rng.integers(0,365,(2000,53,1))+np.arange(7))%365).reshape(2000,-1)[:,:365]
    rows=[]
    for name in ['network','partial','raw','future','random','all165','delay3','delay6']:
        for ref in ['local','raw','future','delay3','random','all165','network']:
            diff=e[ref]-e[name]
            b=diff.groupby(day).agg(['sum','count']).reindex(dates,fill_value=0).to_numpy()[idx].sum(axis=1)
            lo,hi=np.quantile(b[:,0]/b[:,1],[.025,.975])
            rows.append(dict(method=name,ref=ref,mae=e[name].mean(),gain=diff.mean(),lo=lo,hi=hi,
                             retained=diff.mean()/(e[ref]-e.network).mean() if ref=='local' else None,
                             wins=(diff.groupby(t.site).mean()>0).sum()))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'strategy.csv',index=False)
    print(df[(df.ref=='local')|(df.method=='partial')].round(4).to_string(index=False))
    print(e.groupby(t.site).mean().iloc[:,:6].round(2))
    print('change and gap contributions')
    for key in ['change','gap_bin']:
        d=pd.read_csv(OUT/'detail.csv')
        d=d[d.group==key]
        print(d.name,(d.local-d.network)*d.n/len(t))
if __name__=='__main__':compare()

