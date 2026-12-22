# CPU check of the TOKVJ stage-1 checkpoint: how predictable are its tokens, and how much of the field do they hold?
import sys, json, numpy as np, torch; sys.argv=['x']
C='/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08'; sys.path.insert(0,C+'/scripts')
from token_jepa import TokenJEPA, geometry
torch.set_num_threads(8); ck=torch.load(C+'/results/TOKVJ_s15_pretrain/encoder.pt',map_location='cpu',weights_only=False)
meta=json.load(open(C+'/cache/prepared.json')); geo=np.load(C+'/cache/geometry.npz'); A=np.load(C+'/cache/anchors.npy',mmap_mode='r')
tr=np.linspace(0,2500,48).astype(int); te=np.linspace(2600,2820,16).astype(int); X=lambda i: torch.tensor(np.stack([A[k] for k in i]).astype(np.float32))
def run(load):
    torch.manual_seed(0); m=TokenJEPA(ck['config'],*geometry(meta,geo)); 
    if load: print('load',m.load_state_dict(ck['teacher'],strict=False).unexpected_keys,'step',ck['step'])
    m.eval(); oc=(m.token_ocean[:m.N]>.5)
    f=lambda i: torch.cat([m.encode(x)[0][:,:m.N] for x in X(i).split(4)])
    with torch.no_grad(): h1,h2=f(tr)[:,oc],f(te)[:,oc]
    # between-token variance split: fixed per-location part (position) vs part that changes in time (ocean state)
    tot=(h1-h1.mean((0,1))).square().mean(); loc=(h1.mean(0)-h1.mean((0,1))).square().mean()
    pool=lambda i,c: torch.nn.functional.avg_pool2d(torch.nn.functional.pad(X(i)[:,c],(0,0,2,2)),8).flatten(2).transpose(1,2)[:,oc]
    ch=[38,44,57,76]; y1,y2=pool(tr,ch),pool(te,ch); H=lambda h:(h-h1.mean(0)).flatten(0,1)
    a,b=H(h1),H(h2); W=torch.linalg.solve(a.T@a+1e-2*a.square().mean()*len(a)*torch.eye(a.shape[1]),a.T@(y1-y1.mean(0)).flatten(0,1))
    e=((b@W-(y2-y1.mean(0)).flatten(0,1))**2).mean(0)/((y2-y1.mean(0)).flatten(0,1)**2).mean(0)
    print('trained' if load else 'random init','| fixed-location share of token variance %.3f'%float(loc/tot),'| linear probe R2 of 8-deg mean (SST, T~100 m, SSS, SSH):',[round(float(1-v),3) for v in e])
run(False); run(True)
