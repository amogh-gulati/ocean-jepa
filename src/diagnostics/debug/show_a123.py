"""Print compact A1/A2/A3 tables for RUN ... from results/debug (no computation)."""
import json, sys, numpy as np
D = __file__.rsplit('/', 3)[0]+'/results/debug/'
for r in sys.argv[1:]:
    d = json.load(open(D+f'a1a2_{r}.json')); L = d['leads']; I = [L.index(k) for k in (1, 6, 18, 73, 146)]
    print('=====', r, 'bands', d['bands'])
    for s in ('err', 'var', 'corr', 'slope'): print('latent', s, {L[i]: np.round(d['latent'][s][i], 2).tolist() for i in I})
    print('persistence err', {L[i]: np.round(d['latent_pers']['err'][i], 2).tolist() for i in I})
    z = np.load(D+f'a1a2_{r}_raw.npz'); K = list(d['fields'])
    for f in ('sst', 'u0', 'T250', 'T1000', 'S1000'):
        j = K.index(f); pp, tt, pt, rr = (z['fld_'+k][..., j] for k in ('pp', 'tt', 'pt', 'rr'))
        for b, n in ((0, '<3'), (5, '>33')):
            print(f'{f:6s}{n:4s}', ' '.join(f"k{L[i]}: var {np.median(pp[:,i,b]/tt[:,i,b]):.2f} r2 {np.median(pt[:,i,b]**2/pp[:,i,b]/tt[:,i,b]):.2f} kept {np.median(pt[:,i,b]/tt[:,i,b]):.2f} damped {(pt[:,i,b]>pp[:,i,b]).sum()}/12 |" for i in I[2:]), f'recon var {np.median(rr[:,I[2],b]/tt[:,I[2],b]):.2f}')
    d = json.load(open(D+f'a3_{r}.json')); print('probe local R2', np.round(d['local_r2_fit'], 3))
    for part in ('true', 'free'):
        for q in ('H0_700/globe', 'H700_2000/globe', 'SST/globe'):
            if part in d:
                o = d[part]; t = o['linear'][q]; print(part, q, 'truth trend %.2f |' % t['truth_trend'], ' '.join(f"{k}: r{v[q]['corr']:.2f} s{v[q]['slope']:.2f} e{v[q]['rmse']:.2f} tr{v[q]['trend']:.2f} |" for k, v in o.items()))
    if 'lead' in d:
        print('0-700 | 700-2000 bias ZJ at 6/18/73/146:'); [print('  ', n, [round(d['lead'][str(k)][n]['bias'][0][0], 1) for k in (6, 18, 73, 146)], [round(d['lead'][str(k)][n]['bias'][1][0], 1) for k in (6, 18, 73, 146)]) for n in d['lead']['1']]
        s = np.load(D+f'a3_{r}_series.npz')
        for n in ('truth', 'free_linear', 'free_mlp', 'free_decoder'): print('   yearly 0-700', n, [round(float(s[n][73*y:73*y+73, 0, 0].mean()), 0) for y in range(8)], '700-2000', [round(float(s[n][73*y:73*y+73, 1, 0].mean()), 0) for y in range(8)])
