"""Token JEPA: error when decoding TRUE tokens (no rollout) on 2014-22 frames, vs climatology; SST in C, plus small-scale variance kept (2026-12-16).
usage: check_token_recon.py RUN ..."""
import sys, json, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
C=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(C/'scripts')); runs=sys.argv[1:]; sys.argv=sys.argv[:1]
from token_jepa import TokenJEPA, geometry
torch.set_num_threads(8); meta=json.loads((C/'cache/prepared.json').read_text()); geo=np.load(C/'cache/geometry.npz'); A=np.load(C/'cache/anchors.npy',mmap_mode='r')
ids=np.linspace(min(meta['holdout_indices']),max(meta['holdout_indices']),24).astype(int); sst=38; std=meta['stats']['thetao_0']['std']
for r in runs:
    d=torch.load(C/'results'/r/'best.pt',map_location='cpu',weights_only=False); m=TokenJEPA(d['config'],*geometry(meta,geo)); m.load_state_dict(d['state_dict']); m.eval()
    w=m.weight; ws=lambda e,c: float((e[:,c]*w[:,c]).sum()/(w[:,c].sum()*len(e))); hp=lambda q: q-F.avg_pool2d(q,5,1,2)
    with torch.no_grad():
        x=torch.tensor(np.stack([A[i] for i in ids]).astype(np.float32)); p=torch.cat([m.decode(m.encode(b)[1]) for b in x.split(4)])
    print(r,'step',d['step'],'SST rmse true tokens %.3f C, climatology %.3f C'%(ws((p-x)**2,sst)**.5*std,ws(x**2,sst)**.5*std),'| T250m err/anom %.2f'%((ws((p-x)**2,45)/ws(x**2,45))**.5),'| small-scale SST variance kept %.2f'%(ws(hp(p)**2,sst)/ws(hp(x)**2,sst)))
