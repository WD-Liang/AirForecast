"""Compare three-site strategies. No validation/test labels are used for ranking."""
from train import OUT,load,params,features,Reg,make_pipeline,SimpleImputer,StandardScaler,Ridge
import numpy as np
import pandas as pd

def run():
    sites=load()
    pm=pd.DataFrame({s:a['PM2.5'] for s,a in sites.items()})
    scores=[]
    frames=[]
    for i,(s,a) in enumerate(sites.items()):
        others=pm.drop(columns=s)
        t=pm.index
        target=pm[s].shift(-6)
        ok=target.notna()&pm[s].notna()
        train=ok & (t+pd.Timedelta(hours=6)<'2015-03-01')
        test=ok & (t>='2016-03-01')
        X=features(a,others)['local']
        # Project target and real-time peer observations onto the same local basis.
        z=others.loc[train].copy()
        z=z.fillna(z.median())
        z['future']=target[train]
        proj=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge(alpha=100))
        resid=z-proj.fit(X[train],z).predict(X[train])
        partial=resid.corr().future.drop('future').abs()
        raw=others[train].corrwith(pm[s][train]).abs()
        sets={'future':z.corr().future.drop('future').abs().nlargest(3).index,'raw':raw.nlargest(3).index,'partial':partial.nlargest(3).index}
        out=pd.DataFrame({'site':s,'time':t[test],'y':target[test].values})
        for method,cols in sets.items():
            x=features(a,others[sorted(cols)])['network']
            p=Reg(**params).fit(x[train],target[train]).predict(x[test]).clip(min=0)
            out[method]=p
            scores.append(dict(site=s,method=method,selected='|'.join(cols),mae=np.abs(target[test]-p).mean()))
        frames.append(out)
        print(s,flush=True)
    df=pd.concat(frames)
    df.to_csv(OUT/'sparse.csv.gz',index=False)
    pd.DataFrame(scores).to_csv(OUT/'selected.csv',index=False)
    print(df.iloc[:,3:].sub(df.y,axis=0).abs().mean())

if __name__=='__main__': run()

