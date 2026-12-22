# raw (physical units) comparison of one year of surface fields, OM4 vs CM4: total, temporal-anomaly and small-scale std
import numpy as np, zarr
from scipy.ndimage import uniform_filter
g=np.load('/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/cache/geometry.npz'); m=g['mask'][0]>0; w=g['area']*m
om=zarr.open('/scratch/ag11542/ocean/ocean_data_1_deg_new/OM4.zarr',mode='r')
cm=zarr.open('/scratch/ag11542/ocean/replay_buffer/cm4_experiment_data/osn_downloads/CM4_5daily_v0.4.0.zarr',mode='r')
n=min(3000,om['uo_0'].shape[0]-100)
ws=lambda a: float(np.sqrt((a*w).sum()/w.sum()))
for v in ('uo','vo','thetao','so'):
    for nm,x in (('OM4',om[v+'_0'][n:n+73]),('CM4',cm[v][n:n+73,0])):
        x=np.where(m,np.nan_to_num(np.asarray(x,dtype=np.float64)),0); a=x-x.mean(0)
        hp=a-np.stack([uniform_filter(f,5,mode=('nearest','wrap')) for f in a])
        print(f'{v}_0 {nm}: mean-field std {ws((x.mean(0)-(x.mean(0)*w).sum()/w.sum())**2):.4f}  in-year anomaly std {ws((a**2).mean(0)):.4f}  small-scale anomaly std {ws((hp**2).mean(0)):.4f}  step-change std {ws((np.diff(x,axis=0)**2).mean(0)):.4f}')
print('OM4 attrs', {k:str(v)[:200] for k,v in dict(om.attrs).items()}); print('CM4 attrs', {k:str(v)[:200] for k,v in dict(cm.attrs).items()}); print('CM4 uo attrs', dict(cm['uo'].attrs)); print('OM4 uo attrs', dict(om['uo_0'].attrs))
