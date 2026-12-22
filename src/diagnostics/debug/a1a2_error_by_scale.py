"""Questions A1 + A2: latent error growth and variance (shrinkage) by spatial scale and lead.
Uses results/debug/latcache (12 starts, 15 leads). p = predicted, t = true latent at the target date, both minus the run's own
TRUE-latent training seasonal climatology; split into 6 masked box-filter bands (degrees = cells; dbg_common.bands); area
weighted over ocean, summed over the 48 channels, then averaged over starts. Per band and lead:
  err      E|p-t|^2 / E|t|^2        (1 = as bad as the latent climatology; 1+var ratio = unrelated)
  err_pers the same for persistence of the initial TRUE latent (full latent persisted; climatology of the target date removed)
  var      E|p|^2 / E|t|^2          (shrinkage; 1 = full variance)
  corr     E<p,t> / sqrt(E|p|^2 E|t|^2)
  slope    E<p,t> / E|p|^2          (1 = calibrated conditional mean, i.e. var = corr^2; <1 = too much variance for its skill;
                                     >1 = smoother than its skill justifies)
Splits: all starts and the 12 single starts (spread of var/err), plus per-channel var ratio at band sums, plus the mean
(start-average) anomaly. Same statistics for decoded fields D(p) and truth x, for SST, u0, T250, S250, T1000, S1000 (each with
its own mask; anomalies about 0 = cache climatology).
usage: a1a2_error_by_scale.py RUN ...   out: results/debug/a1a2_<RUN>.json"""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from dbg_common import *
torch.set_grad_enabled(False)
KEY = dict(sst=38, u0=0, T250=45, S250=64, T1000=50, S1000=69)
nb = len(BANDS)
for run in sys.argv[1:]:
    m = load(run); cl = clim(run); P = np.load(LC/f'{run}_pred.npy', mmap_mode='r'); ns, nl = P.shape[:2]
    S = {k: np.zeros((ns, nl, nb, 48)) for k in ('pp', 'tt', 'pt', 'qq', 'qt')}             # q = persistence
    G = {k: np.zeros((ns, nl, nb, len(KEY))) for k in ('pp', 'tt', 'pt', 'rr', 'rt')}          # decoded p; r = decoded TRUE latent
    for s in range(ns):
        z0 = m.teacher(X(STARTS[s]-1))[0]
        for l, k in enumerate(LEADS):
            t = int(STARTS[s]+k-1); x = X(t); zt = m.teacher(x); c = cl[phase[t]]; zp = torch.tensor(P[s, l])[None]
            bp, bt, bq = bands(zp[0]-c), bands(zt[0]-c), bands(z0-c)
            for b in range(nb):
                for nm, u, v in (('pp', bp, bp), ('tt', bt, bt), ('pt', bp, bt), ('qq', bq, bq), ('qt', bq, bt)):
                    S[nm][s, l, b] = wmean(u[b]*v[b]).numpy()
            dp, dr = m.decoder(zp)[0], m.decoder(zt)[0]
            for j, ch in enumerate(KEY.values()):
                w = W77[ch]; mk = (w > 0).float(); fp, ft, fr = (bands(f[ch], mk) for f in (dp, x[0], dr))
                for b in range(nb):
                    for nm, u, v in (('pp', fp, fp), ('tt', ft, ft), ('pt', fp, ft), ('rr', fr, fr), ('rt', fr, ft)):
                        G[nm][s, l, b, j] = float(wmean(u[b]*v[b], w))
        print(run, 'start', s, flush=True)

    def stat(pp, tt, pt):
        return dict(err=((pp+tt-2*pt)/tt).tolist(), var=(pp/tt).tolist(), corr=(pt/np.sqrt(pp*tt)).tolist(), slope=(pt/pp).tolist())
    a = {k: v.sum(-1) for k, v in S.items()}; mu = {k: v.mean(0) for k, v in a.items()}; tot = {k: v.sum(1) for k, v in mu.items()}
    out = dict(run=run, leads=LEADS, bands=BANDS, starts=[times[i] for i in STARTS], latent=stat(mu['pp'], mu['tt'], mu['pt']),
               latent_pers=stat(mu['qq'], mu['tt'], mu['qt']), true_band_share=(mu['tt']/mu['tt'].sum(1, keepdims=True)).tolist(),
               total=stat(tot['pp'], tot['tt'], tot['pt']), var_by_start=(a['pp']/a['tt']).tolist(),
               err_by_start=((a['pp']+a['tt']-2*a['pt'])/a['tt']).tolist(),
               var_by_channel=(S['pp'].mean(0)/S['tt'].mean(0)).tolist(),
               fields={n: dict(rollout=stat(*(G[k].mean(0)[..., j] for k in ('pp', 'tt', 'pt'))), recon=stat(*(G[k].mean(0)[..., j] for k in ('rr', 'tt', 'rt')))) for j, n in enumerate(KEY)})
    (D/f'a1a2_{run}.json').write_text(json.dumps(out))
    np.savez(D/f'a1a2_{run}_raw.npz', **{f'lat_{k}': v for k, v in S.items()}, **{f'fld_{k}': v for k, v in G.items()})
    for nm in ('err', 'var', 'corr', 'slope'):
        print(f'\n{run} latent {nm}: lead(steps) x band {BANDS}')
        for l, k in enumerate(LEADS): print(f'{k:4d}', ' '.join(f'{v:6.2f}' for v in out['latent'][nm][l]), '| total', f"{out['total'][nm][l]:.2f}")
    print('persistence err'); [print(f'{k:4d}', ' '.join(f'{v:6.2f}' for v in out['latent_pers']['err'][l])) for l, k in enumerate(LEADS)]
    print('share of true latent variance', np.round(out['true_band_share'][0], 3))
