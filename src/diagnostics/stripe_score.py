# Stripe score (2026-12-08): zonally coherent row-to-row variance (latitude 2nd difference averaged over 30-deg ocean segments), model/OM4, last 73 frames.
# usage: python -I stripe_score.py <visual_evals_dir with data/{ids,NAME_anchors}.npy> <campaign dir with cache/anchors.npy>
import numpy as np, sys
from pathlib import Path
D=Path(sys.argv[1]); N1=Path(sys.argv[2])
ids=np.load(D/'data/ids.npy'); truth=np.load(N1/'cache/anchors.npy',mmap_mode='r')
sel=np.arange(len(ids))[-73:]
ch={'SST':38,'zos':76,'u_surf':0,'v_surf':19}
t0=truth[ids[sel]][:,list(ch.values())].astype(np.float32)
ocean=(np.abs(t0).sum((0,1))>0)
ok=ocean[2:]&ocean[1:-1]&ocean[:-2]           # rows i-1,i,i+1 all ocean
def stripe(x):  # x (t,h,w): latitude second difference, averaged over 30-deg zonal segments of ocean -> zonally coherent row structure
    dy=(x[:,2:]-2*x[:,1:-1]+x[:,:-2])*ok
    seg=dy.reshape(dy.shape[0],dy.shape[1],12,30).sum(-1)
    cnt=ok.reshape(ok.shape[0],12,30).sum(-1)
    m=cnt>=20
    return ((seg[:,m]/cnt[m])**2).mean()
print('zonally coherent row-to-row variance (30-deg segments), model / OM4  (1 = truth-like; stripes >> 1)')
print(f"{'model':6s}"+''.join(f'{k:>9s}' for k in ch))
ref=[stripe(t0[:,i]) for i in range(len(ch))]
for name in ['v2','PJ8L','VJ2','HJ1']:
    a=np.load(D/f'data/{name}_anchors.npy',mmap_mode='r')[sel][:,list(ch.values())].astype(np.float32)
    print(f'{name:6s}'+''.join(f'{stripe(a[:,i])/ref[i]:9.2f}' for i in range(len(ch))))
