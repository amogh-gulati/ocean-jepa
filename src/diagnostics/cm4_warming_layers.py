"""2026-12-16: where does extra heat go in GFDL-CM4 (ocean = OM4/MOM6)? abrupt-4xCO2 and 1pctCO2 minus the matching piControl years, public CMIP6 1-deg data. Annual-mean heat by layer, ZJ."""
import numpy as np, xarray as xr, fsspec, sys
from concurrent.futures import ThreadPoolExecutor
B='https://storage.googleapis.com/cmip6/CMIP6/CMIP/NOAA-GFDL/GFDL-CM4/{}/r1i1p1f1/Omon/{}/gr/v20180701/'
op=lambda e,v: xr.open_zarr(fsspec.get_mapper(B.format(e,v)),consolidated=True,decode_times=False)
P=op('piControl','thetao'); H={e:op(e,'thetao') for e in ('abrupt-4xCO2','1pctCO2')}
for e,d in H.items(): print(e,{k:d.attrs.get(k) for k in ('branch_time_in_child','branch_time_in_parent','parent_time_units')},dict(d.sizes),'chunks',d.thetao.encoding.get('chunks'))
print('pi time',P.time.attrs.get('units'),P.time.values[:2],H['1pctCO2'].time.attrs.get('units'),H['1pctCO2'].time.values[:2])
latb=P.lat_bnds.values if 'lat_bnds' in P else None; lonb=P.lon_bnds.values; lb=P.lev_bnds.values; R=6.371e6
area=R**2*np.deg2rad(abs(lonb[:,1]-lonb[:,0]))[None]*abs(np.diff(np.sin(np.deg2rad(latb)),axis=1)); dz=abs(np.diff(lb,axis=1))[:,0]
def band(a,b): return np.clip(np.minimum(lb.max(1),b)-np.maximum(lb.min(1),a),0,None)
K={'0-80':(0,80),'80-700':(80,700),'700-2000':(700,2000),'2000+':(2000,9999)}; W={k:band(*v) for k,v in K.items()}
out={}; maps={}
for e,d in H.items():
    bt=float(d.attrs['branch_time_in_parent']); p0=int(np.argmin(abs(P.time.values-(bt+15)))); print(e,'control starts at index',p0)
    def yr(y):
        a=d.thetao.isel(time=slice(12*y,12*y+12)).values.astype('f8').mean(0); b=P.thetao.isel(time=slice(p0+12*y,p0+12*y+12)).values.astype('f8').mean(0); x=np.nan_to_num(a-b)*area*1025*3850*1e-21
        return [float((x*W[k][:,None,None]).sum()) for k in K],(x*(W['0-80']+W['80-700'])[:,None,None]).sum(0)
    ys=[0,1,2,3,4,5,6,7]+([19,39] if e=='1pctCO2' else [])
    with ThreadPoolExecutor(5) as ex: r=list(ex.map(yr,ys))
    for y,(q,_) in zip(ys,r): t=sum(q); print(f' {e} year {y+1}: extra heat {t:.0f} ZJ | '+' '.join(f'{k} m {100*v/t:.0f}%' for k,v in zip(K,q)),flush=True)
    out[e]=np.array([q for q,_ in r]); maps[e]=r[7][1]
np.savez('results/cm4_warming_layers.npz',**{'layers_'+k.replace('-','_'):v for k,v in out.items()},**{'map_'+k.replace('-','_'):v for k,v in maps.items()})
