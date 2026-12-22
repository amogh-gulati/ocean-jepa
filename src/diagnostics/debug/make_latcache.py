"""Latent cache. For each run: (1) seasonal climatology of TRUE latents over training frames -> <run>_clim.npy (73,48,h,w)
and the temporal variance of the training latent anomaly -> <run>_tvar.npy (48,h,w); (2) 12 free rollouts of 146 steps from
truth in 2014-10..2021-01 (common.STARTS): predicted latents at common.LEADS -> <run>_pred.npy (12,15,48,h,w) float32.
True latents are recomputed on the fly. usage: make_latcache.py RUN ..."""
import sys, time
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from dbg_common import *
torch.set_grad_enabled(False)
for run in sys.argv[1:]:
    m = load(run); t00 = time.time()
    if not (LC/f'{run}_clim.npy').exists():
        s = torch.zeros(73, 48, 180, 360, dtype=torch.float64); n = torch.zeros(73); s2 = torch.zeros(48, 180, 360, dtype=torch.float64)
        for j, ids in enumerate(np.array_split(train_idx, len(train_idx)//24)):
            z = m.teacher(X(ids)).double(); p = phase[ids]
            for q, zz in zip(p, z): s[q] += zz; n[q] += 1
            s2 += z.square().sum(0)
            if j == 3: print(run, 'encode s/frame', (time.time()-t00)/96, flush=True)
        raw = s/n[:, None, None, None]
        tv = s2/n.sum()-(raw.square()*n[:, None, None, None]).sum(0)/n.sum()
        c = sum(torch.roll(raw, k, 0) for k in range(-2, 3))/5
        np.save(LC/f'{run}_tvar.npy', tv.float().numpy()); np.save(LC/f'{run}_clim.npy', c.float().numpy())
        print(run, 'clim done', round(time.time()-t00), 's', flush=True)
    # resumable: one finished file per group of 4 starts, merged at the end (added after the 2026-12-16 01:32 node loss)
    G = np.array_split(np.arange(len(STARTS)), 3)
    for h, si in enumerate(G):
        f = LC/f'{run}_g{h}.npy'
        if f.exists(): print(run, 'group', h, 'reused', flush=True); continue
        o = np.zeros((len(si), len(LEADS), 48, 180, 360), np.float32)
        st = m.initialize(X(STARTS[si]-2), X(STARTS[si]-1)); t1 = time.time()
        for k in range(1, max(LEADS)+1):
            st = advance(m, st, STARTS[si]+k-1)
            if k in LEADS: o[:, LEADS.index(k)] = st[3].numpy()
            if k in (2, 73): print(run, 'group', h, 'step', k, round((time.time()-t1)/k, 2), 's/step of', len(si), flush=True)
        np.save(LC/f'{run}_g{h}.part.npy', o); (LC/f'{run}_g{h}.part.npy').rename(f)
    np.save(LC/f'{run}_pred.part.npy', np.concatenate([np.load(LC/f'{run}_g{h}.npy') for h in range(3)])); (LC/f'{run}_pred.part.npy').rename(LC/f'{run}_pred.npy')
    for h in range(3): (LC/f'{run}_g{h}.npy').unlink()
    print(run, 'done', round(time.time()-t00), 's', flush=True)
