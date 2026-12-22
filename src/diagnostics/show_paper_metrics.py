import json, sys
d=json.load(open('results/paper_metrics.json')); n=sys.argv[1:] or list(d); n=[q for q in n if q in d]
K=['r2_T_0-700','r2seas_T_0-700','r2_T_700-2000','r2_T_2000+','r2_S_0-700','r2seas_S_0-700','r2_S_700-2000','r2_S_2000+','nino_r2','nino_rmse']+[f'{m}_{v}_{b}_glob' for v in 'TS' for m in ('varcorr','varratio') for b in ('0-700','700-2000','2000+')]+[f'detrmse_{v}_{b}' for v in 'TS' for b in ('0-700','700-2000','2000+')]+[f'{m}_KE_{b}' for m in ('varcorr','varratio') for b in ('0-700','700-2000','2000+')]+['spec_SST_lt5deg','spec_KE_lt5deg','noise_0-700','noise_700-2000','noise_2000+','deepT3100_corr','imprint_TU']
print(' '*24+' '.join(f'{q.replace("Samudra ","S:")[:11]:>11s}' for q in n))
for k in K: print(f'{k:24s}'+' '.join(f'{d[q].get(k,float("nan")):11.3g}' for q in n))
