"""Evaluate archived or fresh predictions. Select alarm thresholds on validation only."""
from train import OUT,load
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

def save(name,rows):
    df=pd.DataFrame(rows)
    df.to_csv(OUT/(name+'.csv'),index=False)
    print(name,df.round(4).to_string(index=False))

def scores(y,p):
    e=p-y
    return dict(mae=e.abs().mean(),rmse=np.sqrt((e*e).mean()),bias=e.mean(),r2=1-e.var(ddof=0)/y.var(ddof=0)-e.mean()**2/y.var(ddof=0))

def alarm(y,p,t):
    yes=p>=t
    tp=(yes&y).sum()
    fp=(yes&~y).sum()
    fn=(~yes&y).sum()
    return dict(threshold=t,tp=tp,fp=fp,fn=fn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),f1=2*tp/max(1,2*tp+fp+fn))

def run():
    rows=[]
    for h in [1,12,6]:
        data=pd.concat([pd.read_csv(f,parse_dates=['time']) for f in sorted(OUT.glob(f'pred_*_{h}.csv.gz'))],ignore_index=True)
        if h==6:
            data=data.merge(pd.read_csv(OUT/'sparse_alarm.csv.gz',parse_dates=['time']),on=['time','site'],validate='1:1')
            assert len(data)==202920
        assert data.site.nunique()==12 and not data.duplicated(['time','site']).any()
        test=data[data.set=='test'].copy()
        val=data[data.set=='val'].copy()
        for name in ['persist','local','network']+(['ridge','history','delay3','delay6'] if h==6 else []):
            rows.append(dict(h=h,model=name,n=len(test),**scores(test.y,test[name])))
    save('metrics',rows)
    test['season']=test.time.dt.month%12//3
    test['delta']=test.y-test.persist
    test['change']=np.select([test.delta>=50,test.delta<=-50],['rise','fall'],default='other')
    pm=pd.DataFrame({s:a['PM2.5'] for s,a in load().items()})
    test['gap']=np.nan
    for s,g in test.groupby('site'):
        test.loc[g.index,'gap']=pm.drop(columns=s).median(axis=1).reindex(g.time).values-g.persist.values
    test['gap_bin']=pd.cut(test.gap,[-np.inf,-30,30,np.inf],labels=['low','mid','high'])
    rows=[]
    for key in ['site','season','change','gap_bin']:
        for name,g in test.groupby(key,observed=True):
            rows.append(dict(group=key,name=name,n=len(g),rise=(g.delta>=50).mean(),
                             **{m:(g[m]-g.y).abs().mean() for m in ['persist','local','network','delay3','delay6']},
                             bias=(g.network-g.y).mean()))
    save('detail',rows)
    # Paired circular moving blocks; sample entire calendar days with all sites.
    days=pd.date_range('2016-03-01','2017-02-28')
    rows=[]
    for m in ['local','delay3','delay6','persist']:
        diff=(test[m]-test.y).abs()-(test.network-test.y).abs()
        b=diff.groupby(test.time.dt.normalize()).agg(['sum','count']).reindex(days,fill_value=0).to_numpy()
        for L in [3,7,14]:
            rng=np.random.default_rng(2026)
            idx=(rng.integers(0,365,size=(2000,int(np.ceil(365/L)),1))+np.arange(L))%365
            u=b[idx.reshape(2000,-1)[:,:365]].sum(axis=1)
            lo,hi=np.quantile(u[:,0]/u[:,1],[.025,.975])
            rows.append(dict(model=m,block=L,gain=diff.mean(),lo=lo,hi=hi))
    save('intervals',rows)
    rows=[]
    yv=val.y-val.persist>=50
    yt=test.delta>=50
    print('val and test positives',yv.sum(),len(yv),yt.sum(),len(yt))
    for m in ['local','partial','network','local_prob','partial_prob','network_prob']:
        def score(a):
            return a[m] if m.endswith('prob') else a[m]-a.persist
        pv,pt=score(val),score(test)
        grid=np.arange(1,100)/100 if m.endswith('prob') else np.arange(-20,101)
        perf=[alarm(yv,pv,t) for t in grid]
        best=max(perf,key=lambda r:r['f1'])
        for t in [best['threshold']]+([.2,.3,.4,.5] if m=='network_prob' else ([50] if m=='network' else [])):
            rows.append(dict(model=m,ap=average_precision_score(yt,pt),val_f1=alarm(yv,pv,t)['f1'],**alarm(yt,pt,t)))
    save('alarms',rows)
    # Select the largest observed six-hour rise at Dongsi for an extreme case audit.
    p=test[test.site=='Dongsi'].copy()
    anchor=p.loc[p.delta.idxmax(),'time']
    g=p[(p.time-anchor).abs()<=pd.Timedelta(hours=24)].sort_values('time')
    g.to_csv(OUT/'event.csv',index=False)
    print(g.nlargest(3,'delta').to_string(index=False))
    print('missing',pd.read_csv(OUT/'missing.csv')['PM2.5'].sum())
    print(pd.read_csv(OUT/'counts.csv').groupby('h').sum(numeric_only=True))

if __name__=='__main__':run()

