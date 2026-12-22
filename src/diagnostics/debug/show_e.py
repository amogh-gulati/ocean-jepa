"""Print compact A5/B6/B7/B8 tables from results/debug/e_*.json"""
import json, os, numpy as np
D = __file__.rsplit('/', 3)[0]+'/results/debug/'; J = lambda p, r: json.load(open(D+f'e_{p}_{r}.json'))
print('B6 small-scale variance / truth'); 
for r in ('J1', 'J2', 'VJ2'):
    for L, o in J('b6', r).items():
        print(r, 'lead', L, 'kept', np.round(o['kept'], 2).tolist()); [print(f'   {n:12s}', ' '.join(f'{k} {v[k]:.2f}' for k in ('sst', 'u0', 'T250', 'S250', 'T1000', 'S1000', 'S_below2.1km'))) for n, v in o.items() if n != 'kept']
print('B8 linear R2 of small scales from true latent')
b = {r: J('b8', r) for r in ('J1', 'J2', 'VJ2', 'RAND')}
for k in b['J1']:
    if k != 'all': print(f'   {k:14s}', ' '.join(f'{r} {b[r][k]:.2f}' for r in b))
print('A5')
for r in ('J1', 'J2', 'VJ2', 'J2R3'):
    o = J('a5', r); print(r, {n: {k: round(v, 3) for k, v in o[n].items()} for n in ('true', 'pred')}); print('    surprise', {k: (round(v['mean'], 2), round(v['min'], 2), round(v['max'], 2)) for k, v in o['surprise'].items()}, o['surprise_above_true_in_starts'])
print('B7 band variance / truth, bands <3 3-5 5-9 9-17 17-33 >33')
for r in ('J1', 'J2', 'VJ2'):
    o = J('b7', r)
    for n, v in o.items():
        print(r, n); print('   ', ' | '.join(f"{g} {'/'.join(f'{x:.2f}' for x in v[g])}" for g in ('sst', 'zos', 'u_0-100m', 'u_0.9-2.1km')))
        print('   ', ' | '.join(f"{g} {'/'.join(f'{x:.2f}' for x in v[g])}" for g in v if g[0] in 'TS'))
