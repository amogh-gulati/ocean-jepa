"""Lead-by-lead diagnosis of a pure-JEPA checkpoint on selection windows (2013-10..2014-10): latent error relative to the
teacher latent's spread, decoded-rollout error, decoder floor (decoding the teacher latent of the truth), persistence."""
import json, sys, numpy as np, torch
import train
from model import NativeJEPA, geometry
from flux_tables import build_tables
torch.set_num_threads(32)
meta = json.loads((train.CACHE/'prepared.json').read_text()); geo = np.load(train.CACHE/'geometry.npz')
A = np.load(train.CACHE/'anchors.npy', mmap_mode='r'); Fo = np.load(train.CACHE/'forcing.npy', mmap_mode='r'); PH = geo['phase']
out = {}
for path in sys.argv[2:]:
    ck = torch.load(path, map_location='cpu', weights_only=False); cfg = ck['config']
    m = NativeJEPA(cfg, *geometry(meta, geo)); m.set_flux_tables(build_tables(meta, train.CACHE)[0]); m.load_state_dict(ck['state_dict']); m.eval()
    sel = meta['selection_indices']; s0 = sel[0]; n = min(int(sys.argv[1]), len(sel)-2)
    T = lambda i: torch.tensor(np.asarray(A[i], dtype=np.float32))[None]
    w = lambda p, t: float(train.weighted_loss(m, p, t))
    rows = []
    with torch.no_grad():
        st = m.initialize(T(s0), T(s0+1)); z0 = [m.teacher(T(s0+2+k)) for k in range(n)]
        zs = torch.cat(z0); zmean = zs.mean(0, keepdim=True); zspread = float((zs-zmean).square().mean().sqrt())
        for k in range(n):
            i = s0+2+k; tr = T(i)
            p, e = m.predict(st, torch.tensor(np.asarray(Fo[i-2]))[None], torch.tensor(np.asarray(Fo[i-1]))[None], torch.tensor([float(PH[i])]), torch.tensor(np.asarray(Fo[i]))[None])
            p, e = p[:, 0], e[:, 0]
            rows.append(dict(lead=k+1, latent_rel=float((e-z0[k]).square().mean().sqrt())/zspread, latent_norm_ratio=float(e.square().mean().sqrt()/z0[k].square().mean().sqrt()),
                             decoded=w(p, tr), floor=w(m.decoder(z0[k]), tr), persistence=w(T(s0+1), tr)))
            st = m.feedback(st, p[:, None], e[:, None])
    out[path] = dict(epoch=ck['epoch'], latent_spread=zspread, rows=rows)
    print(path.split('results/')[-1], 'epoch', ck['epoch'], 'teacher latent spread %.4f' % zspread)
    for r in rows:
        if r['lead'] in (1, 2, 4, 8, 16, 36, 54, 73): print('  lead %2d latent_err/spread %.2f |z|ratio %.2f decoded %.2f floor %.2f persistence %.2f' % tuple(r[k] for k in ('lead', 'latent_rel', 'latent_norm_ratio', 'decoded', 'floor', 'persistence')))
json.dump(out, open('../diag/pure_jepa_leads_'+'_'.join(p.split('/')[-2] for p in sys.argv[2:])+'.json', 'w'), indent=1)
