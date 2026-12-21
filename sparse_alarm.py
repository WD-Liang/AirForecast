"""Refit regression and jump classification with exactly the selected three peers."""
from train import OUT,load,features,Reg,Clf,params
import numpy as np
import pandas as pd

def run():
    sites=load()
    pm=pd.DataFrame({s:a['PM2.5'] for s,a in sites.items()})
    sel=pd.read_csv(OUT/'selected.csv').query("method=='partial'").set_index('site')
    frames=[]
    for s,a in sites.items():
        cols=sorted(sel.at[s,'selected'].split('|'))
        x=features(a,pm[cols])['network']
        y=pm[s].shift(-6)
        t=y.index
        end=t+pd.Timedelta(hours=6)
        ok=pm[s].notna()&y.notna()
        tr=ok&(end<'2015-03-01')
        va=ok&(t>='2015-03-01')&(end<'2016-03-01')
        te=ok&(t>='2016-03-01')
        ev=va|te
        pred=Reg(**params).fit(x[tr],y[tr]).predict(x[ev]).clip(min=0)
        prob=Clf(**params).fit(x[tr],(y[tr]-pm[s][tr]>=50).astype(int)).predict_proba(x[ev])[:,1]
        frames.append(pd.DataFrame(dict(site=s,time=t[ev],partial=pred,partial_prob=prob)))
    v=pd.concat(frames)
    old=pd.read_csv(OUT/'sparse.csv.gz',parse_dates=['time'])
    check=old.merge(v,on=['site','time'],validate='one_to_one')
    assert len(check)==101202 and np.allclose(check.partial_x,check.partial_y)
    v.to_csv(OUT/'sparse_alarm.csv.gz',index=False)
if __name__=='__main__':run()
