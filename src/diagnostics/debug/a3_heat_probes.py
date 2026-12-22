"""Question A3: is heat content encoded in the latent, and does the rollout lose it?
Targets: anomaly (about the cache training climatology) of column heat 0-700 m and 700-2000 m, and SST; integrated to ZJ
(globe, and APPROXIMATE basins from lon/lat boxes: Southern < 35S, Atlantic, Indian, Pacific) or area-mean C.
Probes, fit on TRUE latents of TRAINING frames only (every 4th, 708 frames), input = latent minus its seasonal climatology:
  linear   one 48 -> 3 linear map shared by all ocean cells (area-weighted least squares, no intercept)
  mlp      per-cell MLP (48 anomaly + 48 full latent + sin/cos lat, lon) -> 128 -> 128 -> 3
  pooled   ridge from the basin/globe AREA-MEAN latent anomaly (48) to that region's integral; alpha by 5 contiguous-block CV
  decoder  no fit: the run's own readout D(z)
Controls: RAND = untrained encoder of the same architecture (seed 0).
1. TRUE latents, test 2014-10..2022-12 (every 2nd pentad): corr, slope, rmse, 8-yr OLS trend against truth.
2. Frozen probes on PREDICTED latents by lead (latcache, 12 starts): rmse of the global/basin integral, persistence rmse,
   slope of predicted on true change since the start.
3. Frozen probes on the 598-step free run from 2014-10-20: series and trend.
usage: a3_heat_probes.py RUN ... (RAND allowed: part 1 only)   out: results/debug/a3_<RUN>.json, a3_<RUN>_series.npz"""
import sys, time
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from dbg_common import *
import copy
from model import Encoder
dz = np.array([5, 10, 15, 20, 30, 50, 70, 100, 150, 200, 250, 300, 400, 500, 600, 800, 1000, 1000, 1000.]); bot = dz.cumsum(); top = bot-dz
ov = lambda a, b: np.clip(np.minimum(bot, b)-np.maximum(top, a), 0, None)
lat, lon = geo['lat'], (geo['lon']+180) % 360-180
CELL = torch.tensor(6.371e6**2*np.deg2rad(1.)**2*np.cos(np.deg2rad(lat))[:, None]*np.ones((1, 360)), dtype=torch.float32)
MT = (W77[38:57] > 0).float(); RC = 1025.*3850.
H = torch.tensor(np.stack([ov(0, 700), ov(700, 2000)]), dtype=torch.float32)                  # m per level
TW = torch.stack([H[0][:, None, None]*MT, H[1][:, None, None]*MT])*std[38:57][None, :, None, None]*RC*1e-9     # GJ/m2 per normalized T
OK = (TW.sum(1) > 0)                                                                         # (2,h,w) columns with water in the layer
def target(x):                                                                              # (b,77,h,w) -> (b,3,h,w): GJ/m2, GJ/m2, C
    T = x[:, 38:57]
    return torch.stack([(T*TW[0]).sum(1), (T*TW[1]).sum(1), T[:, 0]*std[38]*M0], 1)
LA, LO = np.meshgrid(lat, lon, indexing='ij')
so = LA < -35
atl_w = np.where(LA < 8, -70, np.where(LA < 10, -83, np.where(LA < 17, -90, -100)))
atl = ~so & (((LO >= atl_w) & (LO < 20)) | ((LA > 30) & (LO >= 20) & (LO < 45)) | (LA > 66)); ind = ~so & ~atl & (LO >= 20) & (LO < np.where(LA > -10, 100, 130)) & (LA < 30)
pac = ~so & ~atl & ~ind
REG = dict(globe=np.ones_like(so), southern=so, atlantic=atl, indian=ind, pacific=pac)
RM = torch.tensor(np.stack([v for v in REG.values()]), dtype=torch.float32)*M0
MASK3 = torch.stack([OK[0].float(), OK[1].float(), M0])
A3 = torch.stack([CELL*1e-12, CELL*1e-12])                                                   # GJ/m2*m2 -> ZJ (1 ZJ = 1e12 GJ)
def integ(y):                                                                               # (b,3,h,w) -> (b,3,5)
    heat = torch.einsum('bkhw,khw,rhw->bkr', (y[:, :2]*MASK3[:2]).double(), A3.double(), RM.double())
    sst = torch.einsum('bhw,rhw->br', (y[:, 2]*W0).double(), RM.double())/torch.einsum('hw,rhw->r', W0.double(), RM.double())
    return torch.cat((heat, sst[:, None]), 1).numpy()
GEOF = torch.tensor(np.stack([np.sin(np.deg2rad(LA)), np.cos(np.deg2rad(LA)), np.sin(np.deg2rad(LO)), np.cos(np.deg2rad(LO))]), dtype=torch.float32)
pool = lambda a: (torch.einsum('bchw,rhw->bcr', (a*W0).double(), RM.double())/torch.einsum('hw,rhw->r', W0.double(), RM.double())).numpy()   # (b,48,5)
fit_ids = train_idx[::4]; test_ids = np.arange(T_TEST0, T_TEST0+598)

for run in sys.argv[1:]:
    t00 = time.time(); rng = np.random.default_rng(0); torch.manual_seed(0)
    if run == 'RAND':
        m = load('J1'); enc = Encoder(96, 48, 1, True).requires_grad_(False)
        with torch.no_grad():
            s = torch.zeros(73, 48, 180, 360); n = torch.zeros(73)
            for ids in np.array_split(train_idx, 118):
                for q, zz in zip(phase[ids], enc(X(ids))): s[q] += zz; n[q] += 1
            s = s/n[:, None, None, None]; cl = sum(torch.roll(s, k, 0) for k in range(-2, 3))/5
    else:
        m = load(run); enc = m.teacher
        if not (LC/f'{run}_clim.npy').exists(): raise SystemExit(f'no climatology for {run}')
        cl = clim(run)
    sea = torch.nonzero(M0.flatten() > 0).flatten().numpy(); p = W0.flatten().numpy()[sea]; p = p/p.sum()
    # ---- fit
    Zs, Fs, Ys, Ms, PO, TI = [], [], [], [], [], []
    with torch.no_grad():
        for ids in np.array_split(fit_ids, len(fit_ids)//12):
            x = X(ids); z = enc(x); a = z-cl[phase[ids]]; y = target(x); PO.append(pool(a)); TI.append(integ(y))
            for i in range(len(ids)):
                c = torch.as_tensor(rng.choice(sea, 1500, p=p))                              # cells drawn proportional to area
                Zs.append(a[i].flatten(1)[:, c].T); Fs.append(torch.cat((z[i].flatten(1)[:, c].T, GEOF.flatten(1)[:, c].T), 1)); Ys.append(y[i].flatten(1)[:, c].T); Ms.append(MASK3.flatten(1)[:, c].T)
    Za, Zf, Y, Mk = map(torch.cat, (Zs, Fs, Ys, Ms)); PO, TI = np.concatenate(PO), np.concatenate(TI)
    B = torch.zeros(48, 3, dtype=torch.float64)
    for j in range(3):
        q = Mk[:, j] > 0; G = Za[q].double(); C_ = G.T@G; B[:, j] = torch.linalg.solve(C_+1e-6*C_.trace()/48*torch.eye(48, dtype=torch.float64), G.T@Y[q, j].double())
    B = B.float(); zs, ys = Za.std(0).clamp_min(1e-6), Y.std(0)
    mlp = torch.nn.Sequential(torch.nn.Linear(100, 128), torch.nn.GELU(), torch.nn.Linear(128, 128), torch.nn.GELU(), torch.nn.Linear(128, 3))
    opt = torch.optim.AdamW(mlp.parameters(), 2e-3, weight_decay=1e-4); NS = 4000; sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, NS)
    for step in range(NS):
        i = torch.randint(len(Za), (8192,)); out = mlp(torch.cat((Za[i]/zs, Zf[i]), 1)); loss = ((out-Y[i]/ys).square()*Mk[i]).sum()/Mk[i].sum(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    mlp.requires_grad_(False)
    local_r2 = [1-float(((Za@B-Y)[:, j].square()*Mk[:, j]).sum()/(Y[:, j].square()*Mk[:, j]).sum()) for j in range(3)]
    ridge = {}
    for r in range(5):
        for j in range(3):
            P, t = PO[:, :, r], TI[:, j, r]; sc = P.std(0)+1e-12; P = P/sc; blocks = np.array_split(np.arange(len(P)), 5); best = None
            for al in 10.**np.arange(-4, 5):
                e = 0
                for b in blocks:
                    tr = np.setdiff1d(np.arange(len(P)), b); w = np.linalg.solve(P[tr].T@P[tr]+al*np.eye(48), P[tr].T@t[tr]); e += ((P[b]@w-t[b])**2).sum()
                if best is None or e < best[0]: best = (e, al)
            ridge[r, j] = (np.linalg.solve(P.T@P+best[1]*np.eye(48), P.T@t)/sc, best[1])
    print(run, 'fit done', round(time.time()-t00), 's; linear local R2 on fit cells', np.round(local_r2, 3), 'mlp loss', round(float(loss), 4), flush=True)

    @torch.no_grad()
    def read(z, ph):                                                                        # -> dict probe: (b,3,5)
        a = z-cl[ph]; b, _, h, w = z.shape
        lin = torch.einsum('bchw,ck->bkhw', a, B)
        idx = torch.as_tensor(sea); f = torch.cat((a.flatten(2)[:, :, idx].transpose(1, 2)/zs, z.flatten(2)[:, :, idx].transpose(1, 2), GEOF.flatten(1)[:, idx].T[None].expand(b, -1, -1)), 2)
        ml = torch.zeros(b, 3, h*w); ml[:, :, idx] = (mlp(f)*ys).transpose(1, 2); P = pool(a)
        out = dict(linear=integ(lin), mlp=integ(ml.view(b, 3, h, w)), pooled=np.stack([[P[:, :, r]@ridge[r, j][0] for r in range(5)] for j in range(3)]).transpose(2, 0, 1))
        if run != 'RAND': out['decoder'] = integ(target(m.decoder(z)))
        return out
    cat = lambda L: {k: np.concatenate([q[k] for q in L]) for k in L[0]}
    yr = np.arange(598)*5/365.25
    def score(p_, t_, ty):
        o = {}
        for j, nm in enumerate(('H0_700', 'H700_2000', 'SST')):
            for r, rn in enumerate(REG):
                a_, b_ = p_[:, j, r], t_[:, j, r]
                o[f'{nm}/{rn}'] = dict(corr=float(np.corrcoef(a_, b_)[0, 1]), slope=float(np.polyfit(b_, a_, 1)[0]), rmse=float(np.sqrt(((a_-b_)**2).mean())), truth_std=float(b_.std()),
                                       trend=float(np.polyfit(ty, a_, 1)[0]), truth_trend=float(np.polyfit(ty, b_, 1)[0]))
        return o
    # ---- 1. true latents, test period
    sel = np.arange(0, 598, 2); T1, P1 = [], []
    with torch.no_grad():
        for s_ in np.array_split(sel, 25): x = X(test_ids[s_]); T1.append(integ(target(x))); P1.append(read(enc(x), phase[test_ids[s_]]))
    T1 = np.concatenate(T1); P1 = cat(P1); res = dict(run=run, local_r2_fit=local_r2, ridge_alpha={f'{r},{j}': float(v[1]) for (r, j), v in ridge.items()}, true={k: score(v, T1, yr[sel]) for k, v in P1.items()})
    ser = dict(truth_sel=T1, sel=sel, **{f'true_{k}': v for k, v in P1.items()})
    if run != 'RAND':
        # ---- 2. predicted latents by lead
        P = np.load(LC/f'{run}_pred.npy', mmap_mode='r') if (LC/f'{run}_pred.npy').exists() else None
        if P is not None:
            res['lead'] = {}; t0v = integ(target(X(STARTS-1))); with_ = {}
            for l, k in enumerate(LEADS):
                t = STARTS+k-1; tr = integ(target(X(t))); pr = read(torch.tensor(P[:, l]), phase[t]); o = {}
                for nm, v in list(pr.items())+[('persistence', t0v)]:
                    e = np.sqrt(((v-tr)**2).mean(0)); bias = (v-tr).mean(0); dc = ((v-t0v)*(tr-t0v)).sum(0)/np.maximum(((tr-t0v)**2).sum(0), 1e-30)
                    o[nm] = dict(rmse=e.tolist(), bias=bias.tolist(), slope_change=dc.tolist())
                res['lead'][k] = o
        # ---- 3. long free run
        st = m.initialize(X(T_TEST0-2), X(T_TEST0-1)); FR, TF = [], []
        with torch.no_grad():
            for i, t in enumerate(test_ids):
                st = advance(m, st, t); FR.append(read(st[3], phase[[t]])); TF.append(integ(target(X(t))))
                if i % 150 == 0: print(run, 'free run', i, round(time.time()-t00), 's', flush=True)
        FR = cat(FR); TF = np.concatenate(TF); res['free'] = {k: score(v, TF, yr) for k, v in FR.items()}; ser.update(truth=TF, **{f'free_{k}': v for k, v in FR.items()})
    (D/f'a3_{run}.json').write_text(json.dumps(res, indent=1)); np.savez(D/f'a3_{run}_series.npz', **ser)
    for part in ('true', 'free'):
        for q in ('H0_700/globe', 'H700_2000/globe', 'SST/globe'):
            if part in res: print(run, part, q, {k: {a: round(v[q][a], 3) for a in ('corr', 'slope', 'rmse', 'trend')} for k, v in res[part].items()}, 'truth std/trend', round(res['true']['linear'][q]['truth_std'], 3), round(res['true']['linear'][q]['truth_trend'], 3))
    print(run, 'done', round(time.time()-t00), 's', flush=True)
