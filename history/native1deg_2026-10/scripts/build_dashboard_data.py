"""Collect pure-JEPA tracker data into dashboard/*.json (row objects) for the Pure JEPA Tracker artifact.
Re-run after any result lands; then upload the changed files to the artifact."""
import csv, json, subprocess, datetime
from pathlib import Path

C = Path(__file__).resolve().parents[1]; OUT = C/'dashboard'; OUT.mkdir(exist_ok=True)
FS = C.parent/'figure_sets/pj1_vs_v2_eval2014_2022'
RUNS = [  # name, job, what it tests, family
    ('PJ1_s15', 'pj1-s15', 'Pure JEPA round 1: 48-ch latent, 6-month rollouts', 'pure'),
    ('PJ3_s15', 'pj3-s15', 'PJ1 + 1-year rollouts', 'pure'),
    ('PJ4_s15', 'pj4-s15', 'PJ1 + 1-year replay', 'pure'),
    ('PJ5_s15', 'pj5-s15', 'PJ4 + layer heat/salt loss', 'pure'),
    ('PJ6_s15', 'pj6-s15', 'PJ5 + 1-year rollouts', 'pure'),
    ('PJ7_s15', 'pj7-s15', 'PJ5 + stochastic latent (8 noise ch, 2 members)', 'pure'),
    ('PJ4X_s15', 'pj4x-s15', 'PJ4 + 2014-2022 training data', 'pure'),
    ('PJ7B_s15', 'pj7b-s15', 'PJ7 + learnable noise gain from 0.1', 'pure'),
    ('PJ8_s15', 'pj8-s15', '1-yr rollouts + replay (cap 1 yr), no heat loss', 'pure'),
    ('PJ8L_s15', 'pj8l-s15', '1-yr rollouts + replay (cap 2 yr), no heat loss', 'pure'),
    ('PJ9_s15', 'pj9-s15', 'PJ1 + heat budget + heat response terms (0.1 each)', 'pure'),
    ('PJ9R_s15', 'pj9r-s15', 'PJ1 + heat response term only (0.1)', 'pure'),
    ('N1_s15', 'n1-s15', 'Reference: N1 grid JEPA (conservative)', 'reference'),
]
now = datetime.datetime.now().astimezone().isoformat(timespec='minutes')


def num(x):
    try:
        v = float(x); return None if v != v else round(v, 5)
    except (TypeError, ValueError):
        return None


training = []
for name, _, _, fam in RUNS:
    f = C/'results'/name/'history.csv'
    if not f.exists(): continue
    for r in csv.DictReader(open(f)):
        training.append(dict(run=name.replace('_s15', ''), family=fam, epoch=int(r['epoch']), selection=num(r['selection_anchor']),
                             jepa_loss=num(r['embedding']), latent_std=num(r['temporal_embedding_std']), layer_heat=num(r['layer_heat']),
                             spread_error=num(r.get('spread_error')), replay_lead=num(r.get('replay_mean_lead'))))

sq = subprocess.run(['squeue', '-u', 'ag11542', '-h', '-o', '%j|%T|%i|%M'], capture_output=True, text=True).stdout.split('\n')
jobs = {l.split('|')[0]: l.split('|')[1:] for l in sq if l}
status = []
for name, job, what, fam in RUNS:
    if fam == 'reference': continue
    h = [t for t in training if t['run'] == name.replace('_s15', '')]
    done = (C/'results'/name/'training_complete.json').exists()
    state = 'done' if done else jobs.get(job, ['not queued'])[0].lower()
    status.append(dict(run=name.replace('_s15', ''), tests=what, state=state, epoch=h[-1]['epoch'] if h else None,
                       best_selection=min((t['selection'] for t in h if t['selection'] is not None), default=None),
                       latent_std=h[-1]['latent_std'] if h else None, spread_error=h[-1]['spread_error'] if h else None))

sc = json.loads((C/'results/scorecard.json').read_text())
LABEL = dict(N1_s15='N1', N1NJ_s15='N1NJ', N1S_s15='N1S', N1SNC_s15='N1SNC', N1V2_s15='N1V2', N1NC_s15='N1NC', PJ1_s15='PJ1',
             PJ1F_s15='PJ1F', PJ1FL_s15='PJ1FL', PJ3_s15='PJ3', PJ4_s15='PJ4', PJ5_s15='PJ5', PJ6_s15='PJ6', PJ7_s15='PJ7', PJ4X_s15='PJ4X', PJ7B_s15='PJ7B', PJ8_s15='PJ8', PJ8L_s15='PJ8L', PJ9_s15='PJ9', PJ9R_s15='PJ9R', PJ3FL_s15='PJ3FL', PJ4FL_s15='PJ4FL', N1X_s15='N1X')
score, yearly = [], []
for key, lab in LABEL.items():
    if key not in sc: continue
    r = sc[key]; y = r['years'][-1]['pooled4']
    fam = 'pure' if lab.startswith('PJ') else 'grid'
    score.append(dict(model=lab, family=fam, sst_40d=num(r['short']['40d']['sst4_c']), sst_90d=num(r['short']['90d']['sst4_c']),
                      sst_180d=num(r['short']['180d']['sst4_c']), sst_360d=num(r['short']['360d']['sst4_c']),
                      map_8yr=num(r['sst_mean_map_mae_1deg']) if r['sst_mean_map_mae_1deg'] < 50 else None,
                      year7_map=num(r['yearly_sst_map_mae'][-1]) if r['yearly_sst_map_mae'][-1] < 50 else None,
                      heat_trend=num(r['heat_trend_ZJ_yr']) if abs(r['heat_trend_ZJ_yr']) < 100 else None,
                      heat_placement=num(r['heat_placement_error']) if r['heat_placement_error'] < 100 else None,
                      var_sst=num(y['globe/sst']), var_uv=num(y['globe/uv_upper']), var_zos=num(y['globe/zos']),
                      stable='no' if r['yearly_sst_map_mae'][-1] > 1 else 'yes'))
    for i, v in enumerate(r['yearly_sst_map_mae']):
        if v < 2: yearly.append(dict(model=lab, family=fam, year=i+1, sst_map_mae=num(v)))
b = json.loads((C/'results/baselines.json').read_text())
for lab, k in [('Climatology', 'climatology'), ('Persistence', 'persistence')]:
    x = b[k]
    score.append(dict(model=lab, family='baseline', sst_40d=num(x['short']['40d'][0]), sst_90d=num(x['short']['90d'][0]), sst_180d=num(x['short']['180d'][0]),
                      sst_360d=num(x['short']['360d'][0]), map_8yr=num(x['map8']), year7_map=num(x['yearly'][-1]), heat_trend=None, heat_placement=None,
                      var_sst=None, var_uv=None, var_zos=None, stable='yes'))
    for i, v in enumerate(x['yearly']): yearly.append(dict(model=lab, family='baseline', year=i+1, sst_map_mae=num(v)))
# held-out Samudra (same middle-holdout split), from jepa_vs_v2_scorecard_2026-10-15
score.append(dict(model='Samudra (held-out)', family='baseline', sst_40d=None, sst_90d=None, sst_180d=None, sst_360d=0.512, map_8yr=0.217,
                  year7_map=None, heat_trend=7.3, heat_placement=None, var_sst=None, var_uv=None, var_zos=None, stable='yes'))

v2_scalars, v2_sst = [], []
if (FS/'tables/scalar_scores.csv').exists():
    for r in csv.DictReader(open(FS/'tables/scalar_scores.csv')):
        v2_scalars.append(dict(metric=r['metric'], unit=r['unit'], model={'v2': 'Samudra v2', 'n1_s15': 'N1', 'pj1_s15': 'PJ1'}.get(r['model'], r['model']),
                               rmse=num(r['rmse']), slope=num(r['model_slope']), truth_slope=num(r['truth_slope']), trend_unit=r['trend_unit']))
    for r in csv.DictReader(open(FS/'tables/sst_mean_map_mae_2015_2022.csv')):
        m = {'v2': 'Samudra v2', 'n1_s15': 'N1', 'pj1_s15': 'PJ1'}.get(r['model'], r['model'])
        for k, v in r.items():
            if k.startswith('snapshot_'): v2_sst.append(dict(model=m, year=int(k.split('_')[1]), sst_mae=num(v)))

longrun = []
p = C/'results/long_stability.json'
if p.exists():
    for k, r in json.loads(p.read_text()).items():
        for y in r['years']:
            if 'sst_map_mae_C' not in y: continue
            longrun.append(dict(model=LABEL.get(k, k), year=y['year'], cycle=y['cycle'], sst_map_mae=num(y['sst_map_mae_C']),
                                climatology=num(y['climatology_sst_map_mae_C']), heat_anom=num(y['heat_anom_ZJ']),
                                truth_heat_anom=num(y['truth_heat_anom_ZJ']), max_abs_std=num(y['max_abs_anom_std'])))

for n, rows in dict(training=training, runs=status, scorecard=score, yearly=yearly, v2_scalars=v2_scalars, v2_sst=v2_sst, long_run=longrun).items():
    (OUT/f'{n}.json').write_text(json.dumps(rows, separators=(',', ':')))
    print(n, len(rows))
(OUT/'built_at.txt').write_text(now)
