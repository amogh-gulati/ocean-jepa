"""Where is the readout floor? Decode the teacher latent of TRUE frames and split the error (in one-step-change units, as
weighted_loss) by variable/depth group and by scale (4-deg block mean vs sub-4-deg residual); compare with how the truth's
own temporal variability splits by scale. Frames: selection year, every 4th pentad."""
import json, sys, numpy as np, torch, torch.nn.functional as F
import train
from model import NativeJEPA, geometry
from flux_tables import build_tables
torch.set_num_threads(32)
meta = json.loads((train.CACHE/'prepared.json').read_text()); geo = np.load(train.CACHE/'geometry.npz')
A = np.load(train.CACHE/'anchors.npy', mmap_mode='r')
ck = torch.load(sys.argv[1], map_location='cpu', weights_only=False); cfg = ck['config']
m = NativeJEPA(cfg, *geometry(meta, geo)); m.set_flux_tables(build_tables(meta, train.CACHE)[0]); m.load_state_dict(ck['state_dict']); m.eval()
ids = meta['selection_indices'][::4]
X = torch.tensor(np.stack([np.asarray(A[i], dtype=np.float32) for i in ids]))
with torch.no_grad():
    D = torch.cat([m.decoder(m.teacher(x[None])) for x in X])
s = m.delta_scale.clamp_min(.01)[0]; w = m.weight[0]                                     # (77,1,1) , (77,h,w)
def split(e):                                                                            # e: (n,77,h,w) normalized error
    num = F.avg_pool2d(e*w, 4); den = F.avg_pool2d(w.expand_as(e), 4).clamp_min(1e-12)
    large = F.interpolate(num/den, scale_factor=4, mode='nearest')*(w > 0)
    return large, (e-large)*(w > 0)
err = (D-X)/s; anom = (X-X.mean(0, keepdim=True))/s
el, es = split(err); al, as_ = split(anom)
wm = lambda q, ch: float((q[:, ch].square()*w[ch]).sum()/(w[ch].sum()*q.shape[0]))
groups = {'u,v upper (0-12)': list(range(0, 7))+list(range(19, 26)), 'u,v deep (13-18)': list(range(7, 19))+list(range(26, 38)),
          'T upper (0-6)': list(range(38, 45)), 'T mid (7-12)': list(range(45, 51)), 'T deep (13-18)': list(range(51, 57)),
          'S upper (0-6)': list(range(57, 64)), 'S mid+deep': list(range(64, 76)), 'SSH': [76]}
tot = sum(wm(err, [c]) for c in range(77))/77
print(f'{sys.argv[1].split("results/")[-1]} epoch {ck["epoch"]}: floor (mean over 77 ch) {tot:.3f}')
print(f'{"group":18s} {"floor":>7s} {"share":>6s} {"err >4deg":>9s} {"truth var >4deg":>15s} {"floor/truthvar":>14s}')
rows = {}
for g, ch in groups.items():
    f = np.mean([wm(err, [c]) for c in ch]); fl = np.mean([wm(el, [c]) for c in ch]); va = np.mean([wm(anom, [c]) for c in ch]); val = np.mean([wm(al, [c]) for c in ch])
    rows[g] = dict(floor=f, share=f*len(ch)/(tot*77), err_large_frac=fl/f, truth_large_frac=val/va, floor_over_truthvar=f/va)
    print(f'{g:18s} {f:7.3f} {rows[g]["share"]:6.1%} {fl/f:9.1%} {val/va:15.1%} {f/va:14.2f}')
json.dump(rows, open('../diag/floor_split.json', 'w'), indent=1)
