"""Heat-gain maps 2014-22 of saved free runs against OM4 (10-degree boxes), by depth layer; and what a perfect total would fix. (2026-12-16)"""
import sys, json, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
C=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(C/'scripts')); runs=sys.argv[1:]; sys.argv=sys.argv[:1]
import evaluate as ev, train
ev.dev='cpu'; torch.set_num_threads(6); m=ev.load(str(C/'results/J2R3_s15/best.pt'))[0]; ctx=ev.Ctx(); times=np.array([str(t)[:10] for t in ctx.times]); A=np.load(C/'cache/anchors.npy',mmap_mode='r')
hc=train.content_coef(m,'heat').float().numpy().reshape(19,180,360); ar=np.broadcast_to(m.flux_area.float().numpy(),(1,1,180,360))[0,0]; lat=np.asarray(ctx.geo['lat']).reshape(-1)[:180]
pool=lambda x: F.avg_pool2d(torch.tensor(x,dtype=torch.float64)[None,None],10)[0,0].numpy(); w=pool(ar); ok=w>.3*w.max(); ww=w[ok]; d=lambda x:(pool(x)/np.maximum(w,1e-9))[ok]; av=lambda x:np.average(x,weights=ww)
def trend(get,n):
    ss=np.arange(0,n,6); t=ss*5/365.25; t=t-t.mean(); H=np.zeros((19,180,360))
    for k,i in enumerate(ss): H+=get(i)*hc*t[k]
    return H/(t**2).sum()
import pandas as pd
D=pd.read_csv(C/f'results/eval_v2split/{runs[0]}/long_scalar_diagnostics.csv'); i0=int(np.nonzero(times==str(D.time[0])[:10])[0][0]); n=len(D)
R=np.load(C/f'results/eval_v2split/{runs[0]}/anchors.npy',mmap_mode='r'); print('saved run',R.shape,R.dtype,'start',times[i0],'n',n)
off=len(R)-n if len(R)>=n else None; assert off in (0,1,2),off
T=trend(lambda i:A[i0+i][train.TH].astype(np.float32),n); L=[-90,-60,-30,0,30,60,90]; up=slice(0,10)
def show(name,H):
    o,h=d(T.sum(0)),d(H.sum(0)); rms=lambda x:np.sqrt(av(x**2)); cc=lambda x,y:av((x-av(x))*(y-av(y)))/np.sqrt(av((x-av(x))**2)*av((y-av(y))**2))
    print(f'{name:14s} total {H.sum():6.2f} | map corr {cc(h,o):.2f} (0-650 {cc(d(H[up].sum(0)),d(T[up].sum(0))):.2f}) | map error/OM4 size {rms(h-o)/rms(o):.2f}, with perfect total added evenly {rms(h-av(h)+av(o)-o)/rms(o):.2f} | bands',[round(float(H.sum(0)[(lat>=a)&(lat<b)].sum()),2) for a,b in zip(L[:-1],L[1:])])
show('OM4',T); show('no change',T*0); show('even spread',T.sum()*(hc/hc.sum())*1.0)
for r in runs:
    R=np.load(C/f'results/eval_v2split/{r}/anchors.npy',mmap_mode='r'); show(r,trend(lambda i:np.nan_to_num(R[off+i][train.TH].astype(np.float32)),n))
