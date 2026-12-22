"""The talk's plots with the delta-norm Samudras added (2026-12-17) -> figures_authors_r5/: 26_energy_below_5deg, 27_eddy_spectra, 28/29 T and S variability (dark), 30_ke_variability, 31_nino34, 32_jitter.
Uses the set-up and map function of figures_authors_plot_r4.py / figures_variance_dark.py; a model is skipped until its cache exists."""
from pathlib import Path
H0 = Path(__file__).parent; src = (H0/'figures_authors_plot_r4.py').read_text(); dark = (H0/'figures_variance_dark.py').read_text(); __file__ = str(H0/'figures_authors_plot_r4.py')
a = src.index('\nM = [('); b = src.index('\nM = [m for m in M')
ALL = [('OM4', 'OM4 (truth)', '#191919'), ('v2paper', 'Samudra 2', '#f47230'), ('J2R3FLW512_s15', 'JEPA', '#00a37f'), ('HEAT2FLW512_VJ2_s15', 'V-JEPA + heat painting', '#8a5cd6')]
HAVE = [m for m in ALL if (H0.parent/f'figures_authors/cache/{m[0]}.npz').exists() and (H0.parent/f'results/century/eight_{m[0]}.npz').exists()]
exec(compile((src[:a]+'\nM = HAVE'+src[b:src.index("\nmaps('1_")]).replace("C/'figures_authors_r4'", "C/'figures_project'"), 'setup', 'exec'))
NOTE = NM = '\nTest period Oct 2014 – Dec 2022, one free 8-year run per model, 1°.'; REGS = ('Gulf Stream', 'Kuroshio', 'Agulhas')
exec(compile(dark[dark.index('import cartopy.feature'):dark.index('\nfor name, key, what')], 'dark', 'exec'))
def leg(f, y, n=4): f.legend([plt.Line2D([], [], color=c, lw=3) for _, _, c in M], [q for _, q, _ in M], loc='upper left', bbox_to_anchor=(.008, y), ncol=n, frameon=False, fontsize=11)
E = {k: [100*d[k][f'ske_{r}'][d['OM4'][f'k_{r}'] >= .2].sum()/d['OM4'][f'ske_{r}'][d['OM4'][f'k_{r}'] >= .2].sum() for r in REGS] for k, _, _ in M[1:]}; print('ENERGY<5', {k: np.round(v).tolist() for k, v in E.items()})
f, ax = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True); f.subplots_adjust(left=.25, right=.985, top=.74, bottom=.1, wspace=.1)
for i, (a, r) in enumerate(zip(ax, REGS)):
    for j, (k, n, c) in enumerate(M[1:]): a.barh(j, E[k][i], color=c, height=.72); a.text(E[k][i]-2, j, f'{E[k][i]:.0f}%', va='center', ha='right', fontsize=12.5, fontweight='bold', color='w')
    a.axvline(100, color='#191919', lw=2); a.set_xlim(0, 125); a.set_title(r, loc='left', fontsize=13.5, fontweight='bold'); a.grid(axis='y', visible=False); a.set_xlabel('% of OM4')
ax[0].set_yticks(range(len(M)-1), [n for _, n, _ in M[1:]], fontsize=11.5, color='#191919'); ax[0].invert_yaxis(); head(f, 'Small-scale energy kept after years of free running', 'Surface kinetic energy at wavelengths below 5°, averaged over the run. Black line = OM4.'+NOTE); f.savefig(D/'26_energy_below_5deg.png', facecolor='w'); plt.close(f)
f, ax = plt.subplots(2, 3, figsize=(14, 9.2)); f.subplots_adjust(left=.065, right=.985, top=.77, bottom=.07, hspace=.36, wspace=.2)
for a, r in zip(ax.ravel(), REGS+('Malvinas', 'Nino 3.4', 'Tropical Pacific')):
    for k, _, c in M: x = d[k][f'k_{r}']; a.loglog(1/x, x*d[k][f'ske_{r}'], color=c, lw=2.8 if k == 'OM4' else 1.9, zorder=3 if k == 'OM4' else 2)
    a.invert_xaxis(); a.set_title(r.replace('Nino', 'Niño'), loc='left', fontsize=12.5, fontweight='bold'); tk = [z for z in (40, 20, 10, 5, 3, 2) if a.get_xlim()[1] <= z <= a.get_xlim()[0]]; a.set_xticks(tk, [f'{z}°' for z in tk]); a.minorticks_off()
for a in ax[1]: a.set_xlabel('Wavelength')
for a in ax[:, 0]: a.set_ylabel('k × power')
head(f, 'Surface kinetic energy by scale', 'Surface velocity spectra averaged over all snapshots; regions follow Fig. 9 of the Samudra 2 paper.'+NOTE); leg(f, 1-1.05/9.2); f.savefig(D/'27_eddy_spectra.png', facecolor='w'); plt.close(f)
for name, key, what, unit in (('28_temperature_variance_dark.png', 'var_T', 'temperature', 'Variance (°C²), log scale'), ('29_salinity_variance_dark.png', 'var_S', 'salinity', 'Variance (psu²), log scale'), ('30_ke_variance_dark.png', 'var_KE', 'kinetic energy', 'Variance ((m²/s²)²), log scale')):
    maps(name, key, f'{what.capitalize()} variability over eight years', f'Variance over time of layer-mean {what}'+(', each run minus its own seasonal cycle' if key != 'var_KE' else '')+'. White ocean is shallower than the layer.'+NOTE, lims(key), CM, unit, log=True)
    for k, n, _ in M[1:]: print(key, k, 'match', [round(float(corr(d[k][f'{key}_{b}'].astype('f8'), d['OM4'][f'{key}_{b}'].astype('f8'), area*wet[b])), 2) for b in B], 'strength', [round(float((d[k][f'{key}_{b}']*area*wet[b]).sum()/(d['OM4'][f'{key}_{b}']*area*wet[b]).sum()), 2) for b in B])
f, ax = plt.subplots(figsize=(14, 6.6)); f.subplots_adjust(left=.06, right=.985, top=.72, bottom=.07); t = d['OM4']['nino']; X = T[15:15+len(t)]
for k, n, c in M: ax.plot(X, d[k]['nino'], color=c, lw=2.8 if k == 'OM4' else 1.8, zorder=3 if k == 'OM4' else 2); k == 'OM4' or print('NINO', k, round(float(r2(t, d[k]['nino'])), 3))
ax.axhline(0, color='#c2c2c2', lw=1); ax.set_ylabel('°C'); ax.margins(x=.005); head(f, 'El Niño', 'Niño 3.4 surface temperature anomaly, 150-day mean, as in Fig. 4a of the paper.'+NOTE); leg(f, 1-1.05/6.6); f.savefig(D/'31_nino34.png', facecolor='w'); plt.close(f)
G = {k: np.load(C/f'results/century/eight_{k}.npz')['M'] for k, _, _ in M}; import paper_metrics as P; VV = {b: np.array([(P.WT[b][k]*P.area).sum() for k in range(19)], 'f8') for b in P.B}; jt = lambda x: np.std(x[2:]-2*x[1:-1]+x[:-2])
QQ = (('Surface temperature', lambda m: m[:, 38]), ('Surface salinity', lambda m: m[:, 57]), ('Heat, 0–700 m', lambda m: m[:, 38:57]@VV['0-700']), ('Heat, 700–2,000 m', lambda m: m[:, 38:57]@VV['700-2000']), ('Heat, below 2,000 m', lambda m: m[:, 38:57]@VV['2000+']), ('Salinity, below 2,000 m', lambda m: m[:, 57:76]@VV['2000+']))
f, ax = plt.subplots(figsize=(13, 7)); f.subplots_adjust(left=.175, right=.985, top=.73, bottom=.1)
for i, (n, q) in enumerate(QQ):
    ax.axhspan(i-.43, i+.43, color='#f5f5f5', zorder=0)
    for j, (k, _, c) in enumerate(M[1:]): ax.plot(jt(q(G[k]))/jt(q(G['OM4'])), i+(j-(len(M)-2)/2)*.13, 'o', color=c, ms=9, mec='w', zorder=3)
ax.set_xscale('log'); ax.axvline(1, color='#191919', lw=2); ax.set_yticks(range(len(QQ)), [n for n, _ in QQ], color='#191919', fontsize=12); ax.invert_yaxis(); ax.grid(axis='y', visible=False); ax.set_xticks([.01, .1, 1, 10, 100], ['0.01×', '0.1×', '1× (OM4)', '10×', '100×']); ax.set_xlabel('Five-day jitter of the global mean, relative to OM4')
head(f, 'How noisy are the global means?', 'Left of the line = too smooth, right = too noisy. V-JEPA + heat painting sits far left below 700 m because a rule sets its heat and salt there.'+NOTE); leg(f, 1-1.05/7); f.savefig(D/'32_jitter.png', facecolor='w'); plt.close(f); print('R5 DONE', [m[0] for m in M])
