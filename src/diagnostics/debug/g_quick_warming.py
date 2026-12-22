"""2026-12-19 (Claude): quick 2014-22 free run on CPU from a (possibly mid-training) checkpoint, plain decoder: 0-700 m heat-gain map
(W/m2, same formula as figures_gifs_data.py trend_0-700) vs OM4, plus heat trend per depth band (ZJ/yr).
usage: g_quick_warming.py RUN [CKPT]   out: results/debug/g_quick_warming_RUN.json"""
import sys
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from dbg_common import *
import paper_metrics as P
torch.set_grad_enabled(False)
run = ARGS[0]; ck = ARGS[1] if len(ARGS) > 1 else str(R/run/'best.pt')
m = load(ck); m.eval(); t0 = P.s.REF['t0']; NT = P.NT
sd = std[38:57].numpy(); mk = P.s.mask[38:57]
WB = {b: P.WT[b]*mk*sd[:, None, None] for b in P.B}                     # C-per-unit * thickness (m) per level, wet only
s = m.initialize(X([t0-2]), X([t0-1])); H = {b: np.zeros((NT, 180, 360), 'f4') for b in P.B}
for k in range(NT):
    s = advance(m, s, [t0+k]); x = s[1][0, 38:57].float().numpy()
    for b in P.B: H[b][k] = (x*WB[b]).sum(0)
    if not np.isfinite(x).all(): print('NONFINITE at', k); break
tt = np.arange(NT, dtype='f8'); tt -= tt.mean()
tr = {b: (np.tensordot(tt, H[b]-H[b].mean(0), (0, 0))/(tt@tt))*1025*3850/(5*86400) for b in P.B}     # W/m2 per cell
t = np.nan_to_num(np.load(SCR.parent/'figures_authors_r2/cache/gif_OM4.npz')['trend_0-700'].astype('f8'))
lat = np.arange(-89.5, 90, 1.); area = np.cos(np.deg2rad(lat))[:, None]*np.ones((1, 360)); w = area*(t != 0)
A = (np.pi/180*6.371e6)**2; S = 365.25*86400/1e21
mean = lambda z: (z*w).sum()/w.sum(); z = np.nan_to_num(tr['0-700'])
corr = float(((z-mean(z))*(t-mean(t))*w).sum()/np.sqrt(((z-mean(z))**2*w).sum()*((t-mean(t))**2*w).sum()))
tot = {b: float((np.nan_to_num(tr[b])*area*(P.WT[b].sum(0) > 0)).sum()*A*S) for b in P.B}
bands = {k: float((z*w)[bb].sum()*A*S) for k, bb in {'S of 35S': lat < -35, '35S-35N': abs(lat) <= 35, 'N of 35N': lat > 35}.items()}
r = dict(ckpt=ck, epoch=None, totals_ZJyr=tot, corr_0_700=corr, rms_err=float(np.sqrt(((z-t)**2*w).sum()/w.sum())), bands_ZJyr=bands)
print(run, json.dumps({k: (round(v, 3) if isinstance(v, float) else ({q: round(u, 2) for q, u in v.items()} if isinstance(v, dict) else v)) for k, v in r.items()}))
(D/f'g_quick_warming_{run}.json').write_text(json.dumps(r, indent=1)); np.save(D/f'g_quick_warming_{run}_map.npy', z.astype('f4'))
