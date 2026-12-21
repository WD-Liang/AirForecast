"""Hourly, position-preserving forecasts for 12 Beijing sites. Run from any folder."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import zipfile
import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as Reg, HistGradientBoostingClassifier as Clf
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
def load():
    files={}
    with zipfile.ZipFile(next((ROOT/'data').glob('PRSA*.zip'))) as z:
        for f in sorted(z.namelist()):
            if not f.endswith('.csv'): continue
            frame=pd.read_csv(z.open(f),na_values='NA')
            frame.index=pd.to_datetime(frame[['year','month','day','hour']])
            assert frame.index.equals(pd.date_range('2013-03-01',periods=35064,freq='h'))
            assert frame.station.nunique()==1
            files[frame.station.iloc[0]]=frame
    assert len(files)==12
    pd.DataFrame({s:a.isna().sum() for s,a in files.items()}).T.to_csv(OUT/'missing.csv')
    return files

def features(a,other):
    y=a['PM2.5']
    t=y.index
    base=pd.DataFrame({'now':y,'lag1':y.shift(1),'lag3':y.shift(3),'lag6':y.shift(6),
                       'lag24':y.shift(24),'change3':y.diff(3),'mean6':y.rolling(6,min_periods=3).mean(),
                       'mean24':y.rolling(24,min_periods=12).mean()})
    for k,r in [('day',t.hour/24),('year',(t.dayofyear-1)/365.25)]:
        base[k+'sin']=np.sin(2*np.pi*r)
        base[k+'cos']=np.cos(2*np.pi*r)
    wd=a.wd.map({d:i*np.pi/8 for i,d in enumerate('N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW'.split())})
    met=a[['TEMP','PRES','DEWP','RAIN','WSPM','SO2','CO','NO2','PM10','O3']].copy()
    met['wind_sin']=np.sin(wd)
    met['wind_cos']=np.cos(wd)
    met['dp']=a.PRES.diff(3)
    local=pd.concat([base,met],axis=1)
    def spatial(lag):
        x=other.shift(lag)
        med=x.median(axis=1)
        return pd.concat([local,x,pd.DataFrame({'gap':med-y,'trend':med.diff(3),
              'spread':x.std(axis=1),'valid':x.count(axis=1)})],axis=1)
    return {'history':base,'local':local,'network':spatial(0),'delay3':spatial(3),'delay6':spatial(6)}

params=dict(max_iter=100,learning_rate=0.08,max_leaf_nodes=15,min_samples_leaf=30,
            l2_regularization=1,early_stopping=False,random_state=42)
def run():
    sites=load()
    pm=pd.DataFrame({s:a['PM2.5'] for s,a in sites.items()})
    counts=[]
    for s,a in sites.items():
        print(s,flush=True)
        xs=features(a,pm.drop(columns=s))
        for h in (6,1,12):
            target=pm[s].shift(-h)
            t=target.index
            end=t+pd.Timedelta(hours=h)
            valid=target.notna() & pm[s].notna()
            tr=valid & (end<'2015-03-01')
            va=valid & (t>='2015-03-01') & (end<'2016-03-01')
            te=valid & (t>='2016-03-01')
            ev=va|te
            counts.append(dict(site=s,h=h,train=int(tr.sum()),val=int(va.sum()),test=int(te.sum())))
            result=pd.DataFrame({'time':t[ev],'site':s,'h':h,'set':np.where(te[ev],'test','val'),
                                 'y':target[ev].values,'persist':pm[s][ev].values})
            for name,x in xs.items():
                if h!=6 and name not in ('local','network'):continue
                def predict(model):
                    return model.fit(x[tr],target[tr]).predict(x[ev]).clip(min=0)
                result[name]=predict(Reg(**params))
                if name=='network' and h==6:
                    result['ridge']=predict(make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge(alpha=100)))
                if name in ('local','network') and h==6:
                    jump=(target-pm[s]>=50).astype(int)
                    clf=Clf(**params).fit(x[tr],jump[tr])
                    result[name+'_prob']=clf.predict_proba(x[ev])[:,1]
            result.to_csv(OUT/f'pred_{s}_{h}.csv.gz',index=False,compression='gzip')
    pd.DataFrame(counts).to_csv(OUT/'counts.csv',index=False)

if __name__=='__main__':run()
