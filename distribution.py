"""Per-site exact ranks plus 30 test-set MAEs of random network assignments."""
from pathlib import Path
import pandas as pd
import numpy as np
OUT=Path(__file__).resolve().parent/'results'

def run():
    b=pd.read_csv(OUT/'triples.csv')
    assert b.shape[0]==1980 and (b.groupby('site').selected.nunique()==165).all()
    sel=pd.read_csv(OUT/'selected.csv')
    sel['selected']=sel.selected.map(lambda v:'|'.join(sorted(v.split('|'))))
    rows=[]
    for site,g in b.groupby('site'):
        a=g.set_index('selected').mae
        r=dict(site=site,n=int(g.n.iloc[0]),best=a.min(),q1=a.quantile(.25),median=a.median(),
               q3=a.quantile(.75),worst=a.max(),mean=a.mean(),sd=a.std())
        for m in ['partial','raw','future']:
            chosen=sel[(sel.site==site)&(sel.method==m)].iloc[0]
            score=a[chosen.selected]
            assert abs(score-chosen.mae)<1e-8
            r[m]=score
            r[m+'_rank']=int((a<score).sum())+1
        rows.append(r)
    ranks=pd.DataFrame(rows)
    ranks.to_csv(OUT/'ranks.csv',index=False)
    print(ranks.round(3).to_string(index=False))
    print(ranks.partial_rank.describe(),(ranks.partial_rank<=16).sum(),(ranks.partial_rank<=41).sum())
    b['total']=b.mae*b.n
    r=b.groupby('draw').agg(n=('n','sum'),total=('total','sum'))
    r['mae']=r.total/r.n
    assert (r.n==101202).all()
    r=r.iloc[:30]
    r.to_csv(OUT/'draws.csv')
    err=pd.read_csv(OUT/'random_errors.csv.gz')
    assert np.isclose(r.mae.mean(),err.random30.mean())
    assert np.isclose(err.all165.mean(),np.average(b.mae,weights=b.n))
    print(r.mae.describe(), 'full',err.all165.mean(),'partial',np.average(ranks.partial,weights=ranks.n),
          'best',np.average(ranks.best,weights=ranks.n))
if __name__=='__main__':run()
