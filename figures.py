"""Render paper figures from evaluation outputs. Set CJK_FONT to a Chinese TrueType font."""
from train import OUT,os
from PIL import Image,ImageDraw,ImageFont
import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_curve
font=os.getenv('CJK_FONT','C:/Windows/Fonts/msyh.ttc')
ink='#192e41';teal='#006f76';rust='#bb511c';gray='#687585';grid='#d1d9de'
def start(h):
    global im,d
    im=Image.new('RGB',(1800,h),'white')
    d=ImageDraw.Draw(im)
def label(x,y,s,size=37,color=ink,anchor='mm'):
    d.text((x,y),str(s),font=ImageFont.truetype(font,size),fill=color,anchor=anchor)
def line(pts,c=grid,w=3):d.line(pts,fill=c,width=w,joint='curve')
def legend(x,y,name,c):
    line([(x,y),(x+72,y)],c,8)
    label(x+92,y,name,36,c,'lm')
def save(s):im.save(OUT/(s+'.png'))
def flow():
    start(770)
    def box(x1,y1,x2,y2,heading,desc,highlight=False):
        center=(x1+x2)//2
        outline=teal if highlight else '#8ba4ae'
        d.rectangle([x1,y1,x2,y2],fill='#ecf6f5' if highlight else '#f5f8fa',outline=outline,width=4)
        label(center,y1+55,heading,43,teal if highlight else ink)
        label(center,y1+119,desc,35,ink)
    def arrow(x,y,u,v):
        line([(x,y),(u,v)],teal,6)
        if u==x: tip=[(u,v),(u-15,v-23),(u+15,v-23)]
        else:
            delta=23 if u>x else -23
            tip=[(u,v),(u-delta,v-15),(u-delta,v+15)]
        d.polygon(tip,fill=teal)
    box(14,12,528,182,'01  清洗与对齐','核对小时序列，标记缺测')
    box(643,12,1157,182,'02  构造本站特征','浓度历史、周期与气象等')
    box(1272,12,1786,182,'03  计算岭回归残差','外站当前值与本站未来值',True)
    arrow(536,97,633,97)
    arrow(1165,97,1262,97)
    arrow(1529,186,1529,287)
    box(960,295,1786,465,'04  按残差相关程度排序','仅用训练期数据，取相关系数绝对值',True)
    box(14,295,840,465,'05  选取排名前 k 的外站','固定名单，合并外站读数与汇总特征',True)
    arrow(949,380,850,380)
    arrow(270,471,270,573)
    box(14,582,840,752,'06  训练梯度提升树','预测浓度并估计突升概率')
    box(960,582,1786,752,'07  评价精度与时效','比较预测误差、突升识别与延迟影响')
    arrow(850,667,950,667)
    save('flow')

def distribution():
    start(900)
    b=pd.read_csv(OUT/'ranks.csv')
    b['cn']='奥体中心 昌平 定陵 东四 官园 古城 怀柔 农展馆 顺义 天坛 万柳 万寿西宫'.split()
    x=lambda v:840+v*515
    label(30,42,'相对各站组合中位数的 MAE 差值（μg/m³）',36,ink,'lm')
    d.rectangle((902,24,979,60),fill='#a8ccce')
    label(995,42,'中间50%',34,ink,'lm')
    d.ellipse((1185,26,1217,58),fill=rust)
    label(1233,42,'残差三站',34,ink,'lm')
    label(1638,42,'名次 / 165',36)
    for j in [-1,-.5,0,.5,1]:
        line([(x(j),88),(x(j),790)],gray if j==0 else grid,4 if j==0 else 2)
        label(x(j),838,f'{j:g}',36)
    for i,r in enumerate(b.sort_values('partial_rank').itertuples()):
        yy=115+59*i
        label(191,yy,r.cn,36,ink,'rm')
        left=x(r.best-r.median);right=x(r.worst-r.median)
        line([(left,yy),(right,yy)],gray,4)
        for p in [left,right]:line([(p,yy-10),(p,yy+10)],gray,4)
        d.rectangle([x(r.q1-r.median),yy-15,x(r.q3-r.median),yy+15],fill='#a8ccce')
        line([(x(0),yy-16),(x(0),yy+16)],teal,5)
        u=x(r.partial-r.median)
        d.ellipse((u-16,yy-16,u+16,yy+16),fill=rust,outline='white',width=2)
        label(1638,yy,int(r.partial_rank),38,rust)
    save('distribution')

def figures():
    flow()
    distribution()
    df=pd.read_csv(OUT/'detail.csv').query("group=='site'").copy()
    df['cn']='奥体中心 昌平 定陵 东四 官园 古城 怀柔 农展馆 顺义 天坛 万柳 万寿西宫'.split()
    df['gain']=df.local-df.network
    start(720)
    b=pd.read_csv(OUT/'curve.csv')
    x=lambda k:175+145*(k-1)
    y=lambda v:592-(v-27.5)*240
    label(20,40,'MAE（μg/m³）',38,ink,'lm')
    for k in [1,2,3,5,8,11]:
        label(x(k),636,k)
    for v in np.arange(27.5,29.6,.5):
        line([(175,y(v)),(1625,y(v))])
        label(93,y(v),f'{v:.1f}')
    label(900,687,'每个目标站接入的外站数')
    for i,(m,name,c) in enumerate([('raw','同期相关',rust),('partial','残差相关',teal)]):
        legend(650+i*420,40,name,c)
        pts=[(x(r.k),y(r.mae)) for r in b[b.method==m].itertuples()]
        line(pts,c,7)
        for u,v in pts:
            d.ellipse([u-12,v-12,u+12,v+12],fill=c)
    save('curve')
    start(790)
    label(32,40,'平均绝对误差降幅（μg/m³）',38,ink,'lm')
    x=lambda v:232+v*582
    for i in np.arange(0,2.51,.5):
        line([(x(i),90),(x(i),710)])
        label(x(i),752,f'{i:g}')
    for j,row in enumerate(df.sort_values('gain',ascending=False).itertuples()):
        y=112+52*j
        label(200,y,row.cn,34,ink,'rm')
        line([(x(0),y),(x(row.gain),y)],teal,25)
        label(x(row.gain)+20,y,f'{row.gain:.2f}',34,teal,'lm')
    save('sites')
    start(740)
    v=pd.read_csv(OUT/'strategy.csv').query("ref=='local'").set_index('method')
    x=lambda k:370+(k+.6)*430
    label(25,42,'相对单站的 MAE 降幅及 95% 区间（μg/m³）',38,ink,'lm')
    for k in np.arange(-.5,2.51,.5):
        line([(x(k),100),(x(k),645)],gray if k==0 else grid,4 if k==0 else 2)
        label(x(k),688,f'{k:g}')
    for j,(m,name) in enumerate(zip(['network','partial','raw','random','delay3','delay6'],['实时全网','残差选三站','相关选三站','随机三站','全网延迟3小时','全网延迟6小时'])):
        a=v.loc[m];y=139+j*89;c=rust if j>=4 else teal
        label(305,y,name,36,ink,'rm')
        line([(x(a.lo),y),(x(a.hi),y)],c,6)
        for r in [a.lo,a.hi]:line([(x(r),y-12),(x(r),y+12)],c,5)
        d.ellipse([x(a.gain)-14,y-14,x(a.gain)+14,y+14],fill=c)
        label(x(a.hi)+23,y,f'{a.gain:.2f}',34,c,'lm')
    save('strategy')
    start(780)
    a=pd.concat([pd.read_csv(f) for f in sorted(OUT.glob('pred_*_6.csv.gz'))])
    a=a[a.set=='test'].merge(pd.read_csv(OUT/'sparse_alarm.csv.gz'),on=['site','time'],validate='1:1')
    x=lambda k:140+1580*k
    y=lambda k:650-550*k
    label(15,40,'精确率',36,ink,'lm')
    for k in range(6):
        z=k/5
        line([(140,y(z)),(1720,y(z))])
        label(86,y(z),f'{z:.1f}')
        label(x(z),693,f'{z:.1f}')
    label(900,751,'召回率')
    for i,(name,p,c) in enumerate([('单站分类',a.local_prob,gray),('残差三站分类',a.partial_prob,rust),('全网分类',a.network_prob,teal)]):
        prec,rec,_=precision_recall_curve(a.y-a.persist>=50,p)
        legend(370+445*i,40,name,c)
        line([(x(r),y(q)) for q,r in zip(prec,rec) if r>=.005],c,6)
    save('pr')
    start(750)
    a=pd.read_csv(OUT/'event.csv',parse_dates=['time'])
    t=a.time+pd.Timedelta(hours=6)
    x=lambda h:150+1510*h/48
    y=lambda k:596-k*.69
    label(20,43,'浓度（μg/m³）',38,ink,'lm')
    for k in range(0,701,100):
        line([(150,y(k)),(1660,y(k))])
        label(91,y(k),k,34)
    for h in range(0,49,8):
        label(x(h),640,(t.min()+pd.Timedelta(hours=h)).strftime('%m/%d %H时'),33)
    label(900,711,'目标时刻（2017年）')
    for i,(name,m,c) in enumerate([('残差三站','partial',rust),('全网预测','network',teal),('实测','y',ink)]):
        legend(580+365*i,43,name,c)
        line([(x((r.time-a.time.min()).total_seconds()/3600),y(getattr(r,m))) for r in a.itertuples()],c,7)
    save('event')
if __name__=='__main__':figures()

