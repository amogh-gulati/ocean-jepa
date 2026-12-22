"""Brief questions A5, B6, B7, B8. usage: e_latent_diag.py PART RUN ...   out: results/debug/e_<PART>_<RUN>.json   (FAST=1: tiny smoke test)
a5  LeWM-style diagnostics (arXiv:2603.19312). True latents = teacher(x_t), predicted = free run from 2014-10-20, NT steps, 2000 ocean cells
    drawn by area. Anomalies from the run's seasonal climatology.
    erank     exp(entropy of normalized covariance eigenvalues) of the 48 channels: pooled over cells+time, and median over cells (time only)
    straight  mean cosine of consecutive velocities z_{t+1}-z_t and z_t-z_{t-1}, per cell then averaged (white noise around a fixed state: -0.5)
    surprise  one-step prediction from truth, |pred-teacher(x')|^2 / |teacher(x)-teacher(x_prev)|^2, for x' = the true next frame and
              altered next frames: small scales (x minus 9x9 mean) moved 20 deg east; +1 C and +0.1 C on T 0-650 m; the same pentad one year earlier
b6  decoded small-scale variance (field minus 5x5 mean) / truth, at leads 6, 18, 73, for
    actual    D(predicted latent)
    unrelated D(norm(true latent + the rollout error of ANOTHER start at the same lead)): same size and spectrum, unrelated to the state
    shrunk    D(norm(climatology + each scale band of the true anomaly times its kept amplitude E<p,t>/E<t,t>)): shrinkage alone, no error
    noisy     D(norm(shrunk + residual of another start)), residual = its prediction minus its own shrunk version: shrinkage + random part
b7  band variance / truth for every channel and 6 scale bands from saved anchors: reconstruction, free run, flow decoders (every 10th pentad)
b8  how much small-scale field (x minus 5x5 mean) is linearly readable from a 3x3-cell patch of the TRUE latent: test R2 per channel"""
import sys, os
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from dbg_common import *
from model import Encoder
torch.set_grad_enabled(False); FAST = bool(os.environ.get('FAST')); cn = lambda z: F.layer_norm(z.permute(0, 2, 3, 1), (48,)).permute(0, 3, 1, 2)
M77 = (W77 > 0).float(); SUF = '_smoke' if FAST else ''
def boxm(x, n):                                                     # (b,77,h,w) with each channel's own mask
    p = n//2; f = lambda y: F.avg_pool2d(F.pad(y, (p, p, 0, 0), mode='circular'), n, 1, (p, 0))
    return f(x*M77)/f(M77[None]).clamp_min(1e-6)*M77
def hp(x): return x*M77-boxm(x, 5)
GR = {f'{v}_{d}': [b+k for k in r] for v, b in (('u', 0), ('v', 19), ('T', 38), ('S', 57)) for d, r in (('0-100m', range(0, 5)), ('130-650m', range(5, 10)), ('0.9-2.1km', range(10, 14)), ('below2.1km', range(14, 19)))}
def erank(C): l = np.linalg.eigvalsh(C).clip(0); l = l/l.sum(); l = l[l > 0]; return float(np.exp(-(l*np.log(l)).sum()))

def a5(run):
    m = load(run); cl = clim(run); NT = 30 if FAST else 365; rng = np.random.default_rng(0); pr = W0.flatten().numpy().astype(float)
    cells = torch.as_tensor(rng.choice(len(pr), 2000, replace=False, p=pr/pr.sum())); pick = lambda z: z[0].flatten(1)[:, cells].T.numpy()
    st = m.initialize(X(T_TEST0-2), X(T_TEST0-1)); ZT, ZP = [], []
    for k in range(NT):
        t = T_TEST0+k; st = advance(m, st, t); c = cl[phase[[t]]]; ZP.append(pick(st[3]-c)); ZT.append(pick(m.teacher(X(t))-c))
    out = {}
    for n, Z in (('true', np.stack(ZT)), ('pred', np.stack(ZP))):
        v = np.diff(Z, axis=0); a, b = v[1:], v[:-1]; cs = (a*b).sum(-1)/np.sqrt((a*a).sum(-1)*(b*b).sum(-1)+1e-20)
        fl = Z.reshape(-1, 48); per = []
        for i in range(0, 2000, 10): y = Z[:, i]-Z[:, i].mean(0); per.append(erank(y.T@y))
        out[n] = dict(erank_pooled=erank(fl.T@fl/len(fl)), erank_cell=float(np.median(per)), straight=float(cs.mean()), straight_last_half=float(cs[len(cs)//2:].mean()), step_ms=float((v**2).mean()), var=float((Z**2).mean()))
    S = {}
    for t0 in STARTS:
        x0, x1 = X(t0-1), X(t0); p = advance(m, m.initialize(X(t0-2), x0), t0)[3]; zt = m.teacher(x1); den = wmean((zt-m.teacher(x0)).square().mean(1))
        lo = boxm(x1, 9); sm = torch.roll(x1*M77-lo, 20, -1)*torch.roll(M77, 20, -1)*M77; q = lambda d: x1+torch.cat((torch.zeros(1, 38, 180, 360), (d/std[38:48])[None, :, None, None].expand(-1, -1, 180, 360)*M77[38:48], torch.zeros(1, 29, 180, 360)), 1)
        for n, y in (('true next', x1), ('eddies moved 20deg', lo+sm), ('+1C 0-650m', q(1.)), ('+0.1C 0-650m', q(.1)), ('same pentad last year', X(t0-73))): S.setdefault(n, []).append(float(wmean((p-m.teacher(y)).square().mean(1))/den))
    out['surprise'] = {n: dict(mean=float(np.mean(v)), min=min(v), max=max(v)) for n, v in S.items()}
    out['surprise_above_true_in_starts'] = {n: int((np.array(v) > np.array(S['true next'])).sum()) for n, v in S.items()}
    return out

def b6(run):
    m = load(run); cl = clim(run); P = np.load(LC/f'{run}_pred.npy', mmap_mode='r'); out = {}; KEY = dict(sst=38, u0=0, T250=45, S250=64, T1000=50, S1000=69)
    for L in (6, 18, 73):
        l = LEADS.index(L); ids = STARTS+L-1; SS = range(12 if not FAST else 3); zt = torch.cat([m.teacher(X(ids[s])) for s in SS]); zp = torch.tensor(np.asarray(P[list(SS), l])); c = cl[phase[ids[list(SS)]]]
        bt, bp = bands(zt-c), bands(zp-c); kept = [float((wmean(a*b)).sum()/(wmean(b*b)).sum()) for a, b in zip(bp, bt)]
        shr = sum(k*b for k, b in zip(kept, bt)); res = (zp-c)*M0-shr; err = zp-zt; o = {'kept': kept}; acc = {}
        for s in SS:
            j = (s+len(SS)//2) % len(SS); xt = X(ids[s]); tv = wmean(hp(xt)[0].square(), W77)
            for n, z in (('true latent', zt[[s]]), ('actual', zp[[s]]), ('unrelated', cn(zt[[s]]+err[[j]])), ('shrunk', cn(c[[s]]+shr[[s]])), ('noisy', cn(c[[s]]+shr[[s]]+res[[j]]))):
                acc.setdefault(n, []).append((wmean(hp(m.decoder(z))[0].square(), W77)/tv).numpy())
        for n, v in acc.items():
            v = np.mean(v, 0); o[n] = {**{k: float(v[i]) for k, i in KEY.items()}, **{g: float(np.mean(v[i])) for g, i in GR.items()}}
        out[str(L)] = o
    return out

def b7(run):
    src = {'recon': R/'diag_recon'/f'{RUNS[run]}_recon'/'anchors.npy', 'free run': R/'eval_v2split'/RUNS[run]/'anchors.npy', **{n: R/'eval_v2split'/n/'anchors.npy' for n in {'J1': ['J1FL_s15', 'J1FLW512_s15'], 'J2': ['J2FL_s15'], 'VJ2': ['VJ2FL_s15']}[run]}}
    js = range(0, 598, 200 if FAST else 10); acc = {}
    def bv(x):
        o, prev = [], x*M77
        for n in BOXES: b = boxm(x, n); o.append(prev-b); prev = b
        return np.stack([wmean(y[0].square(), W77).numpy() for y in o+[prev]])
    tv = sum(bv(X(T_TEST0+j)) for j in js)
    for n, p in src.items():
        if not p.exists(): continue
        a = np.load(p, mmap_mode='r'); r = sum(bv(torch.tensor(np.asarray(a[j], dtype=np.float32))[None]) for j in js)/tv        # (6,77)
        acc[n] = {**{g: r[:, i].mean(1).tolist() for g, i in GR.items()}, 'sst': r[:, 38].tolist(), 'zos': r[:, 76].tolist(), 'all': r.tolist()}
    return acc

def b8(run):
    enc = Encoder(96, 48, 1, True) if run == 'RAND' else load(run).teacher
    if run == 'RAND': torch.manual_seed(0); enc = Encoder(96, 48, 1, True)
    rng = np.random.default_rng(0); nf, nt = (6, 3) if FAST else (80, 24); pr = W77[18].flatten().numpy().astype(float); pr = pr/pr.sum(); XX = torch.zeros(433, 433, dtype=torch.float64); XY = torch.zeros(433, 77, dtype=torch.float64)
    def feats(t):                                                   # cells with water at every level, drawn by area
        x = X(t); z = enc(x); u = F.unfold(F.pad(z, (1, 1, 0, 0), mode='circular'), 3, padding=(1, 0))[0]; c = torch.as_tensor(rng.choice(len(pr), 4000, p=pr)); return torch.cat((u[:, c], torch.ones(1, 4000))).T.double(), hp(x)[0].flatten(1)[:, c].T.double()
    for t in rng.choice(train_idx, nf, replace=False): f, y = feats(int(t)); XX += f.T@f; XY += f.T@y
    B = torch.linalg.solve(XX+1e-6*XX.diagonal().mean()*torch.eye(433, dtype=torch.float64), XY); e = 0; v = 0
    for t in np.linspace(T_TEST0, T_TEST0+590, nt).astype(int): f, y = feats(int(t)); e = e+(f@B-y).square().sum(0); v = v+y.square().sum(0)
    r = (1-e/v).numpy(); return {**{g: float(r[i].mean()) for g, i in GR.items()}, 'sst': float(r[38]), 'zos': float(r[76]), 'all': r.tolist()}

part = sys.argv[1]
for run in sys.argv[2:]:
    o = globals()[part](run); (D/f'e_{part}_{run}{SUF}.json').write_text(json.dumps(o, indent=1)); print('DONE', part, run, flush=True)
