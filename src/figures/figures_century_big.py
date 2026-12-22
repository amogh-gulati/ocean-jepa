"""2026-12-17 evening: 100-yr figures with the BIG sampling decoders for JEPA and V-JEPA (user: no small decoder). usage: figures_century_big.py eval|full
eval: 2014-10..2022-12 forcing only, start OM4 2014-10-10 -> figures_authors_r5/36b_century_eval_big.png
full: 1975-2022 forcing, start OM4 1975-01 -> figures_authors_r5/37_century_full_big.png
Map error = area mean |model yearly-mean SST - OM4 yearly-mean SST| (same repeated years), the same for all models. Also prints eddy energy in three boxes by decade (ours only)."""
import sys, csv, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from pathlib import Path
C = Path(__file__).resolve().parents[1]; LOOP = sys.argv[1]; R = C/'results'; g = np.load(C/'cache/geometry.npz'); msk = g['mask'][38] > 0
import json; m = json.loads((C/'cache/prepared.json').read_text()); A = np.load(C/'cache/anchors.npy', mmap_mode='r'); cl = np.load(C/'cache/climatology.npy', mmap_mode='r')[38].astype('f4'); ph = g['phase'].astype(int); sd = m['stats']['thetao_0']['std']
t0, L = (m['times'].index('2014-10-10'), 600) if LOOP == 'eval' else (0, len(m['times']))
seq = np.concatenate([np.arange(t0, t0+L)]*(7300//L+2))[2:7302]; cache = R/f'century_{LOOP}/truth_sst_year.npy'
if cache.exists(): TY = np.load(cache)
else: TY = np.array([sum(np.asarray(A[t, 38], 'f4')*sd+cl[ph[t]] for t in seq[y*73:(y+1)*73])/73 for y in range(100)]); np.save(cache, TY)
def dia(f): return np.array([[float(x['thetao_max']), float(x['thetao_min'])] for x in csv.DictReader(open(f))])
def err(S): return np.array([np.abs(S[y]-TY[y])[msk].mean() for y in range(len(S))])
if LOOP == 'eval':
    E = R/'century_eval'; s2 = (dia(E/'S2PAPER_run/scalar_diagnostics.csv'), np.load(E/'S2PAPER.npz'))
else:
    E = R/'century'; s2 = (dia(R/'samudra2_paper_ckpt/century/scalar_diagnostics.csv'), np.load(E/'S2PAPER.npz'))
J = {k: np.load(R/f'century_{LOOP}/{k}.npz') for k in ('J2R3FLW512_s15', 'VJ2FLW512D_s15')}
M = [('Samudra 2', '#f47230', s2[0], err(s2[1]['sst_year'])),
     ('JEPA', '#00a37f', J['J2R3FLW512_s15']['series'][:, 0, 77:79], J['J2R3FLW512_s15']['sst_map_err']), ('V-JEPA', '#8a5cd6', J['VJ2FLW512D_s15']['series'][:, 0, 77:79], J['VJ2FLW512D_s15']['sst_map_err'])]
OX = J['J2R3FLW512_s15']['series'][:, 1, 77:79]; ann = lambda x, f: np.array([f(x[i:i+73]) for i in range(0, len(x)-72, 73)] + ([f(x[len(x)//73*73:])] if len(x) % 73 else []))
for n, _, x, e in M: a = np.maximum(x[:, 0], -x[:, 1]); k = np.argmax(a >= 50) if (a >= 50).any() else None; print(f'{n:42s} yrs {len(x)/73:5.1f} 50C at yr {"-" if k is None else round((k+1)/73, 1)} hottest {x[:, 0].max():.1f} coldest {x[:, 1].min():.1f} map err yr1 {e[0]:.3f} yr8 {e[min(7, len(e)-1)]:.3f} yr100 {e[-1]:.3f} mean {e.mean():.3f}')
print('OM4 hottest %.1f coldest %.1f' % (OX[:, 0].max(), OX[:, 1].min()))
for k, z in J.items():   # eddy energy: variance of surface u,v about each decade's mean, model / OM4, per box
    u = z['uv_boxes'].astype('f4'); r = []
    for d in range(10):
        q = u[d*730:(d+1)*730]; q = q-q.mean(0, keepdims=True); e = (q**2).mean((0, 3, 4)); r.append((e[0]+e[1])/(e[2]+e[3]))
    r = np.array(r); print(k, 'eddy energy model/OM4 (Gulf Stream, Kuroshio, Agulhas) decade 1:', r[0].round(2), 'decade 10:', r[-1].round(2), 'mean:', r.mean(0).round(2))
f, ax = plt.subplots(1, 3, figsize=(17, 7)); f.subplots_adjust(left=.045, right=.99, top=.65, bottom=.09, wspace=.2)
LAB = []
for a, c, fn, t in zip(ax[:2], (0, 1), (np.max, np.min), ('Hottest cell each year (°C)', 'Coldest cell each year (°C)')):
    for n, col, x, _ in [('OM4', '#191919', OX, None)]+M:
        v = ann(x[:, c], fn); a.plot(np.arange(1, len(v)+1), v, color=col, lw=2.8 if n == 'OM4' else 2, zorder=4 if n == 'OM4' else 3); z = np.maximum(x[:, 0], -x[:, 1]) >= 50
        if c == 0 and (z.any() or len(x) < 7300): k = np.argmax(z) if z.any() else len(x)-1; LAB.append(1); a.plot((k+1)/73, x[k, 0], 'X', color=col, ms=13, mec='w', zorder=6); a.annotate(f'year {(k+1)/73:.0f}', ((k+1)/73, x[k, 0]), xytext=(-6, 8+16*LAB.count(1)), textcoords='offset points', ha='right', fontsize=11, color=col, fontweight='bold')
    c == 0 and (a.axhline(50, color='#c0392b', lw=1.5, ls='--'), a.text(99, 49.2, 'Stop rule: 50 °C', color='#c0392b', fontsize=10.5, va='top', ha='right'))
    a.set_title(t, loc='left', fontsize=13, fontweight='bold')
for n, col, x, e in M: ax[2].plot(np.arange(1, len(e)+1), e, color=col, lw=2)
ax[2].set_title('Surface temperature map error vs OM4 (°C)', loc='left', fontsize=13, fontweight='bold'); ax[2].set_yscale('log'); ax[2].set_yticks([.1, .2, .3, .5, 1, 2, 4], ['0.1', '0.2', '0.3', '0.5', '1', '2', '4'])
for a in ax: a.grid(color='#e7e7e7', lw=.7); a.spines[['top', 'right']].set_visible(False); a.tick_params(colors='#555'); a.set_xlabel('Model year')
T = ('100 years on test-period forcing only', 'Every model starts from OM4 in October 2014; the October 2014 – December 2022 winds and heat flux (never seen in training) are repeated about 12 times.') if LOOP == 'eval' else ('100 years on the full 1975–2022 forcing', 'Every model starts from OM4 in January 1975; the 1975–2022 winds and heat flux are repeated about twice (mostly training years).')
f.text(.012, .975, T[0], fontsize=19, fontweight='bold', va='top'); f.text(.012, .905, T[1]+'\n✕ = first time a cell passes 50 °C. Map error compares yearly-mean surface temperature maps with OM4 over the same repeated years. JEPA and V-JEPA use their sampling decoders.', fontsize=11.5, color='#555', va='top', linespacing=1.35)
f.legend([plt.Line2D([], [], color=c, lw=3) for c in ['#191919']+[m[1] for m in M]], ['OM4 (truth, repeated)']+[m[0] for m in M], loc='upper left', bbox_to_anchor=(.008, .8), ncol=4, frameon=False, fontsize=11)
out = C/f'figures_project/{"36b_century_eval_big" if LOOP == "eval" else "37_century_full_big"}.png'; f.savefig(out, dpi=160, facecolor='w'); print('saved', out)
