"""What do the 8x8-cell tokens keep and what do they throw away? (2026-12-16, Claude; CPU or GPU)
For every open-ocean 8x8 patch: read targets from that patch's latent with a ridge probe and a small MLP.
  now, slow/large : 8-deg mean SST, 0-650 m temperature, SSH, SSS
  now, eddy phase : within-patch pattern (field minus patch mean) of surface u,v and of SST (all 64 cells)
  now, eddy stat  : log patch-mean surface (u'^2+v'^2), which does not depend on where the eddies are
  +90 d           : the 8-deg mean SST, 0-650 m T and log EKE 18 pentads later (what a forecast needs)
Latents (one vector per patch): tokens z of TOKLW/TOKSADL/TOKVJ, the same network untrained, PCA of the raw 77x64 patch to the same
384 numbers (plain compression), and J1's grid latent (48x64 = 3072 numbers, full, and PCA to 384).
Everything is an anomaly from the training mean at that place; fit on training years, R2 on 2014-22 against that mean (=0).
usage: token_info_probe.py -> results/token_info/probe.json"""
import sys, json, time, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
C = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(C/'scripts')); sys.argv = sys.argv[:1]
import evaluate as ev
from token_jepa import TokenJEPA, geometry, pad_lat
torch.manual_seed(0); torch.set_num_threads(8); P = 8; LEAD = 18; dev = 'cpu'; ev.dev = 'cpu'
meta = json.loads((C/'cache/prepared.json').read_text()); geo = np.load(C/'cache/geometry.npz'); A = np.load(C/'cache/anchors.npy', mmap_mode='r')
tr = np.asarray(meta['train_indices']); te = np.asarray(meta['holdout_indices']); ok = lambda s: np.array([i for i in s if i+LEAD in set(s.tolist())])
tr, te = ok(tr), ok(te); ntr, nte = 200, 48
ids = np.concatenate((tr[np.linspace(0, len(tr)-1, ntr).astype(int)], te[np.linspace(0, len(te)-1, nte).astype(int)]))
def load_tok(run, random=False):
    d = torch.load(C/'results'/run/'best.pt', map_location='cpu', weights_only=False); torch.manual_seed(0)
    m = TokenJEPA(d['config'], *geometry(meta, geo))
    if not random: m.load_state_dict(d['state_dict'])
    return m.eval().requires_grad_(False)
M = {r: load_tok(r) for r in ('TOKLW_s15', 'TOKSADL_s15', 'TOKVJ_s15')}; M['untrained tokens'] = load_tok('TOKLW_s15', True)
j1 = ev.load(str(C/'results/J1_s15/best.pt'))[0].requires_grad_(False)
wt = M['TOKLW_s15'].weight; patch = lambda f: F.unfold(pad_lat(f), P, stride=P).transpose(1, 2)          # (b, N, c*64)
deep = patch((wt[:, 47:48] > 0).float()).mean(-1)[0]; keep = torch.nonzero(deep > .99)[:, 0]               # ocean to >= 550 m everywhere
std = np.array([meta['stats'][f'thetao_{k}']['std'] for k in range(10)]); dz = np.array([5, 10, 15, 20, 30, 50, 70, 100, 150, 200.])
su, sv = meta['stats']['uo_0']['std'], meta['stats']['vo_0']['std']; tw = torch.tensor(std*dz/dz.sum(), dtype=torch.float32)[None, :, None, None]
def targets(x):
    mean = lambda f: patch(f).mean(-1, keepdim=True)
    u, v, s = patch(x[:, :1]), patch(x[:, 19:20]), patch(x[:, 38:39])
    eke = ((u*su)**2+(v*sv)**2).mean(-1, keepdim=True).clamp_min(1e-8).log()
    sc = torch.cat((s.mean(-1, keepdim=True), mean((x[:, 38:48]*tw).sum(1, keepdim=True)), mean(x[:, 76:77]), mean(x[:, 57:58]), eke), -1)
    pt = torch.cat((u-u.mean(-1, keepdim=True), v-v.mean(-1, keepdim=True), s-s.mean(-1, keepdim=True)), -1)
    return sc[:, keep], pt[:, keep]
feats = {k: [] for k in list(M)+['J1 grid (3072)', 'raw']}; Y = []; t0 = time.time()
for b in np.array_split(ids, len(ids)//4):
    x = torch.tensor(np.stack([A[i] for i in b]).astype(np.float32)); xf = torch.tensor(np.stack([A[i+LEAD] for i in b]).astype(np.float32))
    for k, m in M.items(): feats[k].append(m.encode(x)[1][:, :m.N][:, keep])
    feats['J1 grid (3072)'].append(patch(j1.teacher(x).float())[:, keep]); feats['raw'].append(patch(x)[:, keep].half())
    sc, pt = targets(x); sf, _ = targets(xf); Y.append(torch.cat((sc, pt, sf[..., [0, 1, 4]]), -1))
print('frames', len(ids), 'patches', len(keep), f'{time.time()-t0:.0f}s', flush=True)
G = {'SST 8deg': [0], 'T 0-650m': [1], 'SSH': [2], 'SSS': [3], 'log EKE': [4], 'velocity pattern': list(range(5, 133)), 'SST pattern': list(range(133, 197)),
     '+90d SST': [197], '+90d T 0-650m': [198], '+90d log EKE': [199]}
Y = torch.cat(Y); Y = Y-Y[:ntr].mean(0); fit = torch.arange(ntr) % 5 != 4                                  # every 5th training frame = validation
fi, va = torch.nonzero(fit)[:, 0], torch.nonzero(~fit)[:, 0]; fl = lambda t: t.flatten(0, 1)
ys = fl(Y[fi]).std(0).clamp_min(1e-6); r2 = lambda p, y: {g: float(1-(p[:, i]-y[:, i]).square().sum()/y[:, i].square().sum()) for g, i in G.items()}
def pca(X, k=384):
    a = fl(X[fi]).float(); C_ = a.T@a/len(a); w, V = torch.linalg.eigh(C_); return torch.cat([fl(q[None]).float()@V[:, -k:] for q in X]).view(len(X), X.shape[1], k)
def probe(X):
    X = X.float()-X[:ntr].float().mean(0); s = fl(X[fi]).std(0).clamp_min(1e-6); X = X/s; a, y = fl(X[fi]), fl(Y[fi])/ys; D = X.shape[-1]
    g, c = a.T@a, a.T@y; best = None
    for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.):
        w = torch.linalg.solve(g+lam*len(a)*torch.eye(D), c); e = float((fl(X[va])@w-fl(Y[va])/ys).square().mean())
        if best is None or e < best[0]: best = (e, lam, w)
    lin = r2(fl(X[ntr:])@best[2]*ys, fl(Y[ntr:]))
    gw = torch.zeros(Y.shape[-1])
    for i in G.values(): gw[i] = 1/len(i)
    torch.manual_seed(0); net = torch.nn.Sequential(torch.nn.Linear(D, 512), torch.nn.GELU(), torch.nn.Dropout(.1), torch.nn.Linear(512, 512), torch.nn.GELU(), torch.nn.Linear(512, Y.shape[-1]))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05); ep = 12; n = len(a)//1024; sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=ep*n); top = {}
    for e in range(ep):
        net.train()
        for j in torch.randperm(len(a))[:n*1024].view(n, 1024):
            loss = ((net(a[j])-y[j]).square()*gw).sum(-1).mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        net.eval()
        with torch.no_grad():
            v = r2(net(fl(X[va]))*ys, fl(Y[va])); t = r2(net(fl(X[ntr:]))*ys, fl(Y[ntr:]))
        for q in G:
            if q not in top or v[q] > top[q][0]: top[q] = (v[q], t[q])                                       # epoch chosen on validation, per target
    return dict(ridge=lin, mlp={q: top[q][1] for q in G}, lam=best[1])
res = {}
raw = torch.cat(feats.pop('raw')); raw = (raw.float()-raw[:ntr].float().mean(0)); feats = {k: torch.cat(v) for k, v in feats.items()}
feats['PCA of raw (384)'] = pca(raw); del raw; J = feats['J1 grid (3072)']; feats['J1 grid PCA (384)'] = pca(J-J[:ntr].mean(0))
for k, X in feats.items():
    res[k] = probe(X); print(f'{k:20s} {time.time()-t0:.0f}s')
    for m in ('ridge', 'mlp'): print('   ', m, {q: round(v, 2) for q, v in res[k][m].items()}, flush=True)
    (C/'results/token_info/probe.json').write_text(json.dumps(res, indent=1))
persist = r2(torch.cat((fl(Y[ntr:])[:, :197], fl(Y[ntr:])[:, [0, 1, 4]]), 1), fl(Y[ntr:])); print('persistence of the true value at +90 d', {q: round(persist[q], 2) for q in G if '+90' in q})
