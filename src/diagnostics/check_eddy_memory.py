"""How long do eddies last in each free run? Correlation of the small-scale (minus 5x5 mean) surface velocity anomaly with itself k steps later,
2014-22, ocean cells poleward of 10 deg; plus small-scale KE relative to OM4. (2026-12-16)  usage: check_eddy_memory.py RUN ..."""
import sys, json, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
C=Path(__file__).resolve().parents[1]; runs=sys.argv[1:]; torch.set_num_threads(8); import pandas as pd
geo=np.load(C/'cache/geometry.npz'); times=None; A=np.load(C/'cache/anchors.npy',mmap_mode='r'); meta=json.loads((C/'cache/prepared.json').read_text())
su,sv=meta['stats']['uo_0']['std'],meta['stats']['vo_0']['std']; h0=min(meta['holdout_indices']); n=598
R={r:np.load(C/f'results/eval_v2split/{r}/anchors.npy',mmap_mode='r') for r in runs}; off=min(len(v) for v in R.values())-n
lat=np.asarray(geo['lat']).reshape(-1)[:180]; w=(np.abs(np.asarray(A[h0+5][0]))>0)&(np.abs(lat)[:,None]>10)
w=torch.tensor(w&np.roll(w,1,1)&np.roll(w,-1,1)&np.roll(w,1,0)&np.roll(w,-1,0)).float()*torch.tensor(np.cos(np.deg2rad(lat)),dtype=torch.float32)[:,None]
def hp(get):
    x=torch.tensor(np.stack([np.stack((get(i)[0]*su,get(i)[19]*sv)) for i in range(n)]).astype(np.float32)); x=torch.nan_to_num(x)
    return x-F.avg_pool2d(F.pad(x,(2,2,0,0),mode='circular'),5,1,(2,0))
def rep(name,x,k0=None):
    v=(x*x*w).mean((0,1)).sum(); print(f'{name:14s} small-scale KE / OM4 {float(v/(k0 or v)):.2f} | corr after 1,2,3,6,12 steps',[round(float((x[k:]*x[:-k]*w).mean((0,1)).sum()/v),2) for k in (1,2,3,6,12)]); return v
k0=rep('OM4',hp(lambda i:np.asarray(A[h0+2+i])))
for r in runs: rep(r,hp(lambda i:np.asarray(R[r][off+i])),k0)
