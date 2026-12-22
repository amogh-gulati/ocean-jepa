"""Map error against time for the 8-yr free runs (2026-12-17): area-weighted RMSE of every five-day map vs OM4; line = 73-step running mean of the squared error, faint = raw. Grey = error of the 1975-2013 average climate.
-> figures_project/33_map_error_time.png, results/map_error_time_project.json. usage: figures_error_time.py"""
import sys; sys.argv = sys.argv[:1]
import json, numpy as np, paper_metrics as P, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from multiprocessing import Pool
s = P.s; R = s.runs_default(); NT = P.NT
ALL = [('v2paper', 'Samudra 2', '#f47230'), ('J2R3FLW512_s15', 'JEPA', '#00a37f'), ('HEAT2FLW512_VJ2_s15', 'V-JEPA + heat painting', '#8a5cd6')]
M = [m for m in ALL if m[0] in R]; lay = lambda b: [(k, float(P.WT[b][k].max())) for k in range(19) if P.WT[b][k].any()]
Q = (('Surface temperature (°C)', [38]), ('Temperature, 0–700 m (°C)', [38+k for k, _ in lay('0-700')]), ('Sea level (m)', [76]), ('Surface currents (m/s)', [0, 19]), ('Surface salinity (psu)', [57]), ('Salinity, 0–700 m (psu)', [57+k for k, _ in lay('0-700')]))
def work(n):
    o = []
    for _, cs in Q:
        a = np.zeros(NT); den = 0.
        for c in cs: w = P.area*(s.mask[c] > 0); t = s.field(*R['OM4'], c); e = t if n == 'climate' else s.field(*R[n], c)-t; a += (e.astype('f8')**2*w).sum((1, 2)); den += w.sum()
        o.append(a/den)
    return n, np.array(o)
if __name__ == '__main__':
    with Pool(5) as p: r = dict(p.imap_unordered(work, ['climate']+[m[0] for m in M]))
    PER = {'first 90 d': slice(0, 18), 'year 1': slice(0, 73), 'year 8': slice(NT-73, NT), 'all 8 yr': slice(0, NT)}; J = {n: {q: {p: float(np.sqrt(r[n][i][sl].mean())) for p, sl in PER.items()} for i, (q, _) in enumerate(Q)} for n in r}; (P.C/'results/map_error_time_project.json').write_text(json.dumps(J, indent=1))
    for q, _ in Q: print(q); [print('   ', p, ' '.join(f'{n}={J[n][q][p]:.4f}' for n in J)) for p in PER]
    f, ax = plt.subplots(2, 3, figsize=(15, 9.4), sharex=True); f.subplots_adjust(left=.055, right=.985, top=.79, bottom=.055, hspace=.22, wspace=.2); t = 2014+(292+np.arange(NT)*5)/365; run = lambda x: np.sqrt(np.convolve(x, np.ones(73)/73, 'valid'))
    for i, (a, (q, _)) in enumerate(zip(ax.ravel(), Q)):
        for n, _, c in [('climate', '', '#8c8c8c')]+M: a.plot(t, np.sqrt(r[n][i]), color=c, lw=.6, alpha=.35); a.plot(t[36:36+NT-72], run(r[n][i]), color=c, lw=2.4, ls='--' if n == 'climate' else '-')
        a.set_title(q, loc='left', fontsize=12.5, fontweight='bold'); a.grid(color='#e7e7e7'); a.spines[['top', 'right']].set_visible(False); a.set_ylim(0); a.tick_params(colors='#555')
    f.text(.012, .985, 'How far each map is from OM4 over eight years', fontsize=19, fontweight='bold', va='top'); f.text(.012, .942, 'Typical map error (RMSE) of every five-day map in one free run from October 2014; lower is better. Thick = one-year mean, faint = every five days.\nDashed grey = always predicting the 1975–2013 average season.', fontsize=11.5, color='#555', va='top', linespacing=1.35)
    f.legend([plt.Line2D([], [], color=c, lw=3, ls=l) for c, l in [(c, '-') for _, _, c in M]+[('#8c8c8c', '--')]], [n for _, n, _ in M]+['Average climate'], loc='upper left', bbox_to_anchor=(.008, .885), ncol=4, frameon=False, fontsize=11); f.savefig(P.C/'figures_project/33_map_error_time.png', dpi=160, facecolor='w')
