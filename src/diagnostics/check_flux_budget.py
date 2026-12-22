"""Does the surface heat flux the model is given explain OM4's heat change? And how big is the forced signal per step? (2026-12-16)"""
import sys, json, numpy as np, torch
from pathlib import Path
C=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(C/'scripts')); sys.argv=sys.argv[:1]
import evaluate as ev, train
ev.dev='cpu'; torch.set_num_threads(6)
m=ev.load(str(C/'results/J2R3_s15/best.pt'))[0]; f=np.load(C/'cache/forcing.npy',mmap_mode='r'); ph=np.load(C/'cache/geometry.npz')['phase']; A=np.load(C/'cache/anchors.npy',mmap_mode='r')
meta=json.loads((C/'cache/prepared.json').read_text()); times=[str(t)[:10] for t in ev.Ctx().times]; n=len(times); T=lambda x: torch.tensor(np.asarray(x,dtype=np.float32))
B=np.zeros(n); N=np.zeros(n); Ar=float(m.flux_area.sum())
with torch.no_grad():
    for i in np.array_split(np.arange(1,n),60):
        B[i]=train.flux_budget(m,T(f[i-1]),T(f[i]),T(ph[i])).numpy()
        an=.5*(T(f[i-1])[:,2]+T(f[i])[:,2])*m.flux_hfds_std*m.flux_area; N[i]=an.sum((-2,-1)).numpy()*5*86400*1e-21
hc=train.content_coef(m,'heat'); idx=np.arange(0,n,1); H=np.full(n,np.nan)
sub=np.unique(np.concatenate([np.arange(0,n,12),[n-1]]))
for i in sub: H[i]=float((hc*T(A[i])[train.TH]).sum())
yr=np.array([int(t[:4])+(int(t[5:7])-.5)/12 for t in times]); cB=np.cumsum(B); cN=np.cumsum(N)
def slope(v,a,b):
    s=[i for i in sub if a<=times[i]<b]; return np.polyfit(yr[s],v[s],1)[0]
print('trend ZJ/yr: OM4 heat | integrated flux (anomaly + training-mean uptake) | anomaly only')
for a,b in (('1975','1990'),('1990','2005'),('2005','2013-10'),('1975','2013-10'),('2014-10','2023')): print(a,b,[round(slope(v,a,b),2) for v in (H,cB,cN)])
s=[i for i in sub if times[i]>='2014-10']; r=(H[s]-H[s[0]])-(cB[s]-cB[s[0]]); print('2014-22 closure residual ZJ: rms %.1f, end %.1f; OM4 change %.1f'%(np.sqrt((r**2).mean()),r[-1],H[s[-1]]-H[s[0]]))
print('OM4 heat anomaly range: training %.0f..%.0f, 2014-22 %.0f..%.0f ZJ'%(np.nanmin(H[[i for i in sub if times[i]<'2013-10']]),np.nanmax(H[[i for i in sub if times[i]<'2013-10']]),np.nanmin(H[s]),np.nanmax(H[s])))
print('per 5-day step: std of flux budget %.2f ZJ; 2014-22 mean %.3f ZJ (%.1f%%); 2014-22 flux anomaly mean %.2f W/m2'%(B[1:].std(),B[[i for i in range(n) if times[i]>='2014-10']].mean(),100*B[[i for i in range(n) if times[i]>='2014-10']].mean()/B[1:].std(),N[[i for i in range(n) if times[i]>='2014-10']].mean()/(Ar*5*86400*1e-21)))
