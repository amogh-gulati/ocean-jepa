"""2026-12-19 (Claude): quick latent check for the thermo-latent ablation (J2R3TL / TLN / C64 vs J2R3), on the CURRENT best.pt
(mid-training for the three new runs: a vibe check, not a result).
 1. sensitivity: warm 0-650 m (T levels 0..9) by 0.1 C on 4 test frames; |dz|^2 / one ordinary 5-day |dz|^2 (teacher encoder),
    split into general channels and the 16 thermo channels when present.
 2. retention: free-run 146 steps (2 yr) from the true state with and without that warming, same forcing; decoded 0-700 m heat
    difference (ZJ) / the heat added at step 0. With prescribed surface heat flux an initial anomaly should mostly stay (~1).
out: results/debug/f_thermo_retention.json"""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from dbg_common import *
torch.set_grad_enabled(False)
g = np.load(train.CACHE/'geometry.npz'); dzg = np.asarray(g['dz'], 'f8'); dzg = dzg if dzg.ndim == 3 else np.broadcast_to(dzg.reshape(19, 1, 1), (19, 180, 360))
nom = dzg.reshape(19, -1).max(1); top = np.r_[0, np.cumsum(nom)[:-1]]; th = np.array([max(0, min(top[k]+nom[k], 700)-top[k]) for k in range(19)])
HW = torch.tensor(np.stack([(g['mask'][38+k] > 0)*np.asarray(g['area'], 'f8')*th[k] for k in range(19)])*1025*3850*(np.pi/180*6.371e6)**2/1e21, dtype=torch.float32)
heat = lambda x: (x[:, 38:57]*std[38:57, None, None]*HW).sum((1, 2, 3))          # ZJ relative to the normalized zero (differences only)
ids = np.linspace(T_TEST0+10, len(times)-150, 4).round().astype(int)
dx = torch.zeros(1, 77, 180, 360); dx[:, 38:48] = .1/std[38:48, None, None]*(W77[38:48] > 0)
res = {}
for run in sys.argv[1:]:
    m = load(run if run.endswith('.pt') else str(R/run/'best.pt')); m.eval(); k = getattr(m, 'thermo_k', 0) or 0; C = m.teacher(X(ids[:1])).shape[1]
    x = X(ids); xp = X(ids-1); z = m.teacher(x); z2 = m.teacher(x+dx); zp = m.teacher(xp)
    step = (z-zp).square(); d = (z2-z).square(); r = {}
    r['sens_all'] = float(d.mean(1).mean()/step.mean(1).mean())
    if k:
        r['sens_general'] = float(d[:, :C-k].mean()/step[:, :C-k].mean()); r['sens_thermo'] = float(d[:, C-k:].mean()/step[:, C-k:].mean())
        r['thermo_share_of_dz'] = float(d[:, C-k:].sum()/d.sum())
    ret = []
    for i in ids:
        a, b = X([i-2, i-1]), X([i-2, i-1]); b = b+dx
        s = m.initialize(torch.cat([a[:1], b[:1]]), torch.cat([a[1:], b[1:]]))
        h0 = float(heat(dx)[0]); tr = []
        for t in range(i, i+146):
            s = advance(m, s, [t, t]); 
            if (t-i+1) in (1, 6, 12, 36, 73, 146): tr.append(float(heat(s[1][1:]-s[1][:1])[0])/h0)
        ret.append(tr)
    r['retention_leads'] = [1, 6, 12, 36, 73, 146]; r['retention'] = np.mean(ret, 0).tolist(); r['retention_per_start'] = ret
    res[run] = r; print(run, {q: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 4)) for q, v in r.items() if q != 'retention_per_start'}, flush=True)
(D/f"f_thermo_retention_{'_'.join(sys.argv[1:])}.json").write_text(json.dumps(res, indent=1))
