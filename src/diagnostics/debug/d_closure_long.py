"""Closure test (bisimulation note): do coarse observables plus forcing predict future EKE as well as the full latent does?
Target: sqrt of the 9x9-degree box-mean EKE at the surface and 250 m, 1/6/18/36/73 steps ahead, on 4-degree blocks; anomaly
from its training seasonal climatology, in units of that anomaly's training std (per level). Same network for every arm:
conv 3x3 (cin->32), GELU, 4x4 stride-4 conv (->64), GELU, three residual 3x3 blocks, 1x1 -> 2 levels x 5 leads; arms C and CZ add a learned multiple of today's EKE anomaly (persistence).
Arms (inputs at time t):  F  forcing only;  C  F + coarse observables (9x9-degree means of SST, T250, T1000, S0, S250, u0, v0,
u250, v250, SSH, heat 0-700 m, and the two EKE maps);  Z  F + full 48-channel TRUE latent;  CZ  F + both.
Forcing in every arm is 9x9-degree smoothed (Experiment D: raw wind stress leaks small-scale state): per lead window the mean
over t+1..t+L and the last step; plus calendar (sin, cos at t) and geography.
Training starts: every 2nd training frame up to 2009; early stopping on 2010-01..2012-09 starts; test starts 2014-10-20 on
(every 2nd, t+73 inside the record). Score: 1 - MSE/MSE(climatology), area weighted over ocean, 60S-60N, and 10-60 deg.
Differences between arms: paired, 95% interval from resampling 73-step blocks of test starts, seed-averaged predictions.
Positive control: at lead 1 (5 d) phase is predictable, so Z or CZ should beat C; if not, the test has no power.
usage: d_closure.py RUN [STEPS SEEDS]   out: results/debug/closure_<RUN>.json"""
import sys, time  # variant of d_closure.py: arms C, Z, CZ only, output name carries the step count
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from dbg_common import *
run = sys.argv[1]; STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 1500; SEEDS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
LE = [1, 6, 18, 36, 73]; mu = lambda c: (W77[c] > 0).float(); lat = torch.tensor(geo['lat'], dtype=torch.float32)
def eke(x): return torch.stack([box(.5*((x[:, a]*std[a]).square()+(x[:, b]*std[b]).square()), 9, mu(a)).clamp_min(0).sqrt() for a, b in ((0, 19), (7, 26))], 1)
W4 = torch.nn.functional.avg_pool2d(torch.stack([W77[0], W77[7]])[None], 4)[0]*16                         # (2,45,90)
p4 = lambda y: torch.nn.functional.avg_pool2d(y*torch.stack([W77[0], W77[7]]), 4)*16/W4.clamp_min(1e-9)
DZ = torch.tensor([5, 10, 15, 20, 30, 50, 70, 100, 150, 200.])
def coarse(x):
    o = [box(x[:, c], 9, mu(c)) for c in (38, 45, 50, 57, 64, 0, 19, 7, 26, 76)]
    h = (x[:, 38:48]*std[38:48, None, None]*(W77[38:48] > 0)*DZ[:, None, None]).sum(1)
    return torch.stack(o+[box(h, 9)], 1)
good = np.zeros(len(times), bool); good[train_idx] = True
yr = np.array([int(t[:4]) for t in times]); ok = lambda t: good[t] and good[t+73]
tr = np.array([t for t in train_idx[::2] if t+73 < len(times) and ok(t) and yr[t] <= 2009]); va = np.array([t for t in train_idx[::4] if t+73 < len(times) and ok(t) and yr[t] >= 2010])
te = np.arange(T_TEST0, len(times)-74, 2); t00 = time.time()
# ---- caches: EKE maps, coarse fields, smoothed forcing for every needed frame; float16 latents for the start frames
f = D/'closure_cache.npz'
if f.exists(): q = np.load(f); E4, E1, CO, FS = (q[k] for k in ('E4', 'E1', 'CO', 'FS'))
else:
    n = len(times); E4 = np.zeros((n, 2, 45, 90), np.float32); E1 = np.zeros((n, 2, 90, 180), np.float16); CO = np.zeros((n, 11, 90, 180), np.float16); FS = np.zeros((n, 3, 90, 180), np.float16)
    dn = lambda y: torch.nn.functional.avg_pool2d(y, 2).numpy()                                           # 9-deg-smooth maps lose nothing at 2 deg
    for ids in np.array_split(np.arange(n), n//16):
        x = X(ids); e = eke(x); E4[ids] = p4(e).numpy(); E1[ids] = dn(e); CO[ids] = dn(coarse(x)); FS[ids] = dn(box(FF(ids), 9))
    np.savez(f, E4=E4, E1=E1, CO=CO, FS=FS)
print('maps ready', round(time.time()-t00), 's; starts train/val/test', len(tr), len(va), len(te), flush=True)
ids_all = np.unique(np.concatenate([tr, va, te])); pos = {t: i for i, t in enumerate(ids_all)}; fz = LC/f'{run}_closure_z.npy'
if not fz.exists():
    m = load(run); Z = np.lib.format.open_memmap(LC/f'{run}_closure_z.part.npy', mode='w+', dtype=np.float16, shape=(len(ids_all), 48, 180, 360))
    with torch.no_grad():
        for b in np.array_split(np.arange(len(ids_all)), len(ids_all)//16): Z[b] = (m.teacher(X(ids_all[b]))*M0).numpy()
    Z.flush(); del Z; (LC/f'{run}_closure_z.part.npy').rename(fz)
Z = np.load(fz, mmap_mode='r'); print('latents ready', round(time.time()-t00), 's', flush=True)
# ---- target anomaly and normalisation from training frames <= 2009
fit = train_idx[yr[train_idx] <= 2009]; ph = phase
cl = np.stack([E4[fit[ph[fit] == p]].mean(0) for p in range(73)]); cl = sum(np.roll(cl, k, 0) for k in range(-2, 3))/5
AN = E4-cl[ph]; w4 = W4.numpy(); sd = np.sqrt(((AN[fit]**2)*w4).sum((0, 2, 3))/(w4.sum((1, 2))*len(fit))); AN = AN/sd[None, :, None, None]
Y = lambda t: torch.tensor(np.stack([AN[t+L] for L in LE], 1))                                            # (b,5,2,45,90)
CS = np.concatenate([CO, E1], 1).astype(np.float32); cm, cs = CS[fit].mean((0, 2, 3), keepdims=True), CS[fit].std((0, 2, 3), keepdims=True)+1e-6; CS = (CS-cm)/cs
CF = np.concatenate([np.zeros((1,)+FS.shape[1:], np.float64), np.cumsum(FS.astype(np.float64), 0)]); up = lambda a: torch.nn.functional.interpolate(torch.tensor(a), scale_factor=2, mode='nearest')
GEO = torch.tensor(np.stack([np.sin(np.deg2rad(geo['lat']))[:, None]*np.ones((1, 360)), np.ones((180, 1))*np.sin(np.deg2rad(geo['lon']))[None], np.ones((180, 1))*np.cos(np.deg2rad(geo['lon']))[None], M0.numpy()]), dtype=torch.float32)
def inp(arm, t):
    b = len(t); o = [torch.cat([up(((CF[t+L+1]-CF[t+1])/L).astype(np.float32)) for L in LE]+[up(FS[t+L].astype(np.float32)) for L in LE[1:]], 1), GEO.expand(b, -1, -1, -1)]
    c = torch.tensor(np.stack([np.sin(2*np.pi*ph[t]/73), np.cos(2*np.pi*ph[t]/73)], 1), dtype=torch.float32)[:, :, None, None].expand(-1, -1, 180, 360); o.append(c)
    if 'C' in arm: o.append(up(CS[t]))
    if 'Z' in arm: o.append(torch.tensor(np.stack([Z[pos[i]] for i in t]).astype(np.float32)))
    return torch.cat(o, 1)
class Res(torch.nn.Module):
    def __init__(s, w): super().__init__(); s.n = torch.nn.GroupNorm(8, w); s.c = torch.nn.Conv2d(w, w, 3, padding=1, padding_mode='circular'); s.d = torch.nn.Conv2d(w, w, 1)
    def forward(s, x): return x+s.d(torch.nn.functional.gelu(s.c(s.n(x))))
class Net(torch.nn.Module):
    # arms that see the coarse observables also get a learned per-lead, per-level multiple of today's EKE anomaly (persistence)
    def __init__(s, cin): super().__init__(); s.f = trunk(cin); s.k = torch.nn.Parameter(torch.zeros(5, 2)+.5)
    def forward(s, x, now): o = s.f(x).unflatten(1, (5, 2)); return o if now is None else o+s.k[None, :, :, None, None]*now[:, None]
NOW = lambda arm, t: torch.tensor(AN[t]) if 'C' in arm else None
trunk = lambda cin: torch.nn.Sequential(torch.nn.Conv2d(cin, 32, 3, padding=1, padding_mode='circular'), torch.nn.GELU(), torch.nn.Conv2d(32, 64, 4, stride=4), torch.nn.GELU(), Res(64), Res(64), Res(64), torch.nn.Conv2d(64, 10, 1))
la4 = lat.reshape(45, 4).mean(1); R60 = (la4.abs() <= 60).float()[:, None]; EX = R60*(la4.abs() >= 10).float()[:, None]
def mse(p, y, w): return ((p-y).square()*W4*w).sum((-2, -1))/(W4*w).sum((-2, -1))                         # (b,5,2)
def pred(m, arm, ids):
    with torch.no_grad(): return torch.cat([m(inp(arm, b), NOW(arm, b)) for b in np.array_split(ids, max(1, len(ids)//8))])
Yv, Yt = Y(va), Y(te); P = {}; val = {}; res = dict(run=run, steps=STEPS, seeds=SEEDS, leads=LE, n=[len(tr), len(va), len(te)])
for arm in ('C', 'Z', 'CZ'):
    ps = []
    for s in range(SEEDS):
        torch.manual_seed(s); rng = np.random.default_rng(s); m = Net(inp(arm, tr[:1]).shape[1]); torch.nn.init.zeros_(m.f[-1].weight); torch.nn.init.zeros_(m.f[-1].bias)
        opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=STEPS, pct_start=.1); best = (9e9, None, 0); t1 = time.time()
        for k in range(1, STEPS+1):
            t = rng.choice(tr, 8, replace=False); loss = mse(m(inp(arm, t), NOW(arm, t)), Y(t), R60).mean(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sch.step()
            if k % max(STEPS//10, 1) == 0:
                v = float(mse(pred(m, arm, va), Yv, R60).mean())
                if v < best[0]: best = (v, {a: b.clone() for a, b in m.state_dict().items()}, k)
        m.load_state_dict(best[1]); ps.append(pred(m, arm, te)); val.setdefault(arm, []).append((best[0], best[2]))
        print(run, arm, 'seed', s, 'best val mse', round(best[0], 4), 'at', best[2], 'train loss', round(float(loss), 3), round(time.time()-t1), 's', flush=True)
    P[arm] = torch.stack(ps).mean(0); res.setdefault('seed_skill', {})[arm] = [(1-mse(p, Yt, R60).mean(0)/mse(0*Yt, Yt, R60).mean(0)).tolist() for p in ps]
P['persistence'] = torch.tensor(AN[te])[:, None].expand(-1, 5, -1, -1, -1)
blk = np.arange(len(te))*2//73; ub = np.unique(blk); rg = np.random.default_rng(0)
for nm, w in (('60S-60N', R60), ('10-60', EX)):
    e0 = mse(0*Yt, Yt, w).numpy(); E = {a: mse(p, Yt, w).numpy() for a, p in P.items()}; o = {a: (1-e.mean(0)/e0.mean(0)).tolist() for a, e in E.items()}
    for a, b in (('Z', 'C'), ('CZ', 'C')):
        bs = []
        for _ in range(1000):
            i = np.concatenate([np.where(blk == u)[0] for u in rg.choice(ub, len(ub))]); bs.append((E[b][i].mean(0)-E[a][i].mean(0))/e0[i].mean(0))
        o[f'{a}-{b}'] = dict(diff=((E[b].mean(0)-E[a].mean(0))/e0.mean(0)).tolist(), lo=np.percentile(bs, 2.5, 0).tolist(), hi=np.percentile(bs, 97.5, 0).tolist())
    res[nm] = o
    print('\n', run, nm, 'skill vs climatology; leads', LE, '[surface, 250 m]')
    for a, v in o.items():
        if isinstance(v, dict): print(f'  {a:6s}', ' '.join(f"{v['diff'][l][j]:+.3f}[{v['lo'][l][j]:+.3f},{v['hi'][l][j]:+.3f}]" for j in (0, 1) for l in range(5)))
        else: print(f'  {a:12s} surf', np.round([x[0] for x in v], 3).tolist(), '250m', np.round([x[1] for x in v], 3).tolist())
res['val'] = val; (D/f'closure_{run}_s{STEPS}.json').write_text(json.dumps(res, indent=1)); print('CLOSURE', run, 'done', round(time.time()-t00), 's', flush=True)
