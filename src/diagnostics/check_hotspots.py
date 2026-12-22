"""Where and when does a run's variability blow up? Top cells of KE variance (0-700 m) and per-year max |u|,|v|,T anomaly vs OM4. usage: check_hotspots.py RUN ... (2026-12-16)"""
import sys, numpy as np; n = sys.argv[1:]; sys.argv = sys.argv[:1]
import paper_metrics as P; s = P.s; R = s.runs_default(); C = P.C; o = np.load(C/'figures_authors/cache/OM4.npz'); lat, lon = P.lat, P.lon
for k in n:
    z = np.load(C/f'figures_authors/cache/{k}.npz')
    for q in ('var_KE_0-700', 'var_T_0-700', 'var_S_0-700'):
        d = (z[q]-o[q]).astype('f8'); i = np.argsort(-d.ravel())[:400]; y, x = np.unravel_index(i[:6], d.shape); w = P.area*(o[q] > 0); m = np.ones(d.size, bool)
        def c(m): a, b, v = z[q].ravel().astype('f8')[m], o[q].ravel().astype('f8')[m], w.ravel()[m]; v = v/v.sum(); a = a-(a*v).sum(); b = b-(b*v).sum(); return (a*b*v).sum()/np.sqrt((a*a*v).sum()*(b*b*v).sum())
        r = [round(c(m), 3)]
        for t in (5, 20, 100): mm = m.copy(); mm[i[:t]] = False; r.append(round(c(mm), 3))
        print(k, q, 'match all / without worst 5, 20, 100 cells', r, '| worst', [(round(float(lat[a]), 1), round(float(lon[b]), 1), f'{z[q][a, b]:.2g} vs {o[q][a, b]:.2g}') for a, b in zip(y, x)], flush=True)
    for ch, nm in ((0, 'u0'), (19, 'v0'), (38, 'SST'), (57, 'SSS')):
        a, b = s.field(*R[k], ch), s.field(*R['OM4'], ch); print(k, nm, 'max|anom| by year', [round(float(np.abs(a[j:j+73]).max()), 2) for j in range(0, 598, 73)], 'OM4', round(float(np.abs(b).max()), 2), flush=True)
