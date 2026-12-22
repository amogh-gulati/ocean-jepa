"""Where does OM4 store its heat gain, versus spreading it evenly or leaving it where the surface flux entered? (2026-12-16)
Linear trends (ZJ/yr) by latitude band and depth, and correlation of 10-degree maps of column heat trend per m2."""
import sys, json, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
C=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(C/'scripts')); sys.argv=sys.argv[:1]
import evaluate as ev, train
ev.dev='cpu'; torch.set_num_threads(6); m=ev.load(str(C/'results/J2R3_s15/best.pt'))[0]; ctx=ev.Ctx(); times=np.array([str(t)[:10] for t in ctx.times])
f=np.load(C/'cache/forcing.npy',mmap_mode='r'); A=np.load(C/'cache/anchors.npy',mmap_mode='r'); lat=np.asarray(ctx.geo['lat']).reshape(-1)[:180]
hc=train.content_coef(m,'heat').float().numpy(); hc=hc.reshape(19,180,360); ar=np.broadcast_to(m.flux_area.float().numpy(),(1,1,180,360))[0,0]; std=float(m.flux_hfds_std); sec=5*86400*1e-21
pool=lambda x: F.avg_pool2d(torch.tensor(x,dtype=torch.float64)[None,None],10)[0,0].numpy()
Dp={'0-650':slice(0,10),'650-2000':slice(10,14),'2000+':slice(14,19)}; L=[-90,-60,-30,0,30,60,90]
for a,b in (('1990-01','2013-10'),('2014-10','2023')):
    ii=np.nonzero((times>=a)&(times<b))[0]; ss=ii[::6]; t=ss*5/365.25; t=t-t.mean(); H=np.zeros((19,180,360)); Q=np.zeros((180,360)); cum=np.zeros((180,360)); s=set(ss.tolist())
    for i in ii:
        cum+=.5*(f[i-1][2].astype(np.float32)+f[i][2].astype(np.float32))*std*ar*sec
        if i in s:
            k=np.searchsorted(ss,i); H+=A[i][train.TH].astype(np.float32)*hc*t[k]; Q+=cum*t[k]
    H/=(t**2).sum(); Q/=(t**2).sum(); tot=H.sum(); col=H.sum(0); up=(tot-Q.sum())*ar/ar.sum()          # Q lacks the uptake term: give it evenly
    Q2=Q+up; even=tot*ar/ar.sum()
    print(f'\n{a}..{b}: total {tot:.2f} ZJ/yr; by depth',{k:f'{H[v].sum():.2f} ({100*H[v].sum()/tot:.0f}%)' for k,v in Dp.items()})
    print('lat band      area%  OM4 gain  even-spread  local-flux   | OM4 0-650 / 650-2000 / 2000+')
    for l0,l1 in zip(L[:-1],L[1:]):
        r=(lat>=l0)&(lat<l1); print(f'{l0:4d}..{l1:3d}   {100*ar[r].sum()/ar.sum():6.0f} {col[r].sum():9.2f} {even[r].sum():11.2f} {Q2[r].sum():11.2f}    | '+' / '.join(f'{H[v][:,r].sum():.2f}' for v in Dp.values()))
    w=pool(ar); ok=w>.3*w.max(); d=lambda x: (pool(x)/np.maximum(w,1e-9))[ok]; ww=w[ok]
    cc=lambda x,y: ((x-np.average(x,weights=ww))*(y-np.average(y,weights=ww))*ww).sum()/np.sqrt((((x-np.average(x,weights=ww))**2)*ww).sum()*(((y-np.average(y,weights=ww))**2)*ww).sum())
    o=d(col); print('10-deg maps: corr(OM4 gain, accumulated local flux anomaly) %.2f; share of ocean cooling %.0f%%; regional spread (std) / mean gain: OM4 %.1f, local flux %.1f'%(cc(o,d(Q2)),100*ww[o<0].sum()/ww.sum(),np.sqrt(np.average((o-np.average(o,weights=ww))**2,weights=ww))/np.average(o,weights=ww),np.sqrt(np.average((d(Q2)-np.average(d(Q2),weights=ww))**2,weights=ww))/np.average(d(Q2),weights=ww)))
    np.savez(C/f'results/heat_placement_{a[:4]}.npz',col=col,Q=Q2,H=H)
p,q=[np.load(C/f'results/heat_placement_{y}.npz')['col'] for y in (1990,2014)]; print('\ncorr of OM4 gain map 1990-2013 vs 2014-22: %.2f'%cc(d(p),d(q)))
