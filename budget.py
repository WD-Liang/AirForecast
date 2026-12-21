"""Sensitivity to the number of peers and a direct check for redundant information."""
from train import OUT,load,params,features,Reg,make_pipeline,SimpleImputer,StandardScaler,Ridge
import numpy as np
import pandas as pd

def run():
    sites=load()
    pm=pd.DataFrame({s:a['PM2.5'] for s,a in sites.items()})
    rows=[]
    for s,a in sites.items():
        o=pm.drop(columns=s)
        t=pm.index
        y=pm[s].shift(-6)
        ok=y.notna()&pm[s].notna()
        tr=ok & (t+pd.Timedelta(hours=6)<'2015-03-01')
        te=ok & (t>='2016-03-01')
        x=features(a,o)['local']
        z=o.loc[tr].copy()
        z=z.fillna(z.median())
        z['future']=y[tr]
        proj=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge(alpha=100))
        residual=z-proj.fit(x[tr],z).predict(x[tr])
        partial=residual.corr().future.drop('future').abs()
        raw=o[tr].corrwith(pm[s][tr]).abs()
        for name,score in [('raw',raw),('partial',partial)]:
            for k in [1,2,3,5,8,11]:
                cols=score.nlargest(k).index
                xx=features(a,o[sorted(cols)])['network']
                model=Reg(**params).fit(xx[tr],y[tr])
                row=dict(site=s,method=name,k=k,n=te.sum(),current=raw[cols].mean(),
                         residual=partial[cols].mean(),selected='|'.join(cols))
                for label,mask in [('test',te),('val',ok&(t>='2015-03-01')&(t+pd.Timedelta(hours=6)<'2016-03-01'))]:
                    p=model.predict(xx[mask]).clip(min=0)
                    row[label]=np.abs(y[mask]-p).mean()
                    row[label+'_n']=mask.sum()
                rows.append(row)
        print(s,flush=True)
    b=pd.DataFrame(rows)
    b.to_csv(OUT/'budget.csv',index=False)
    sums=[]
    for (name,k),g in b.groupby(['method','k']):
        sums.append(dict(method=name,k=k,mae=np.average(g.test,weights=g.n),
                         val=np.average(g.val,weights=g.val_n),current=g.current.mean(),
                         residual=g.residual.mean()))
    r=pd.DataFrame(sums)
    print(r.round(5).to_string(index=False))
    r.to_csv(OUT/'curve.csv',index=False)
if __name__=='__main__':run()
