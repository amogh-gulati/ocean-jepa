"""0-700 m ocean heat error (model - OM4, ZJ) by lead in the single 2014-22 free run, from saved diagnostics (2026-12-16).
usage: early_heat.py RUN ...   Leads are 30-day means around the lead (one start only: indicative, not a 12-start mean)."""
import re, sys
import numpy as np, pandas as pd
from pathlib import Path
C = Path(__file__).resolve().parents[1]
V2 = Path("/scratch/ag11542/ocean/replay_buffer/replay_normdelta_2026-11-11/refs_regen/outputs_cuda/eval2014/v2")
ref = pd.read_csv(V2/'reference_diagnostics.csv'); ref = ref[ref.pentad_index >= 2].reset_index(drop=True)
k = 'ohc_0_700m_J'; t = ref[k].to_numpy()/1e21; day = (np.arange(len(t))+1)*5
W = lambda x, d: float(x[(day > d-15) & (day <= d+15)].mean())
L = (30, 90, 180, 365, 730, 1460, 2900)
print('lead (d)', L); print('persist', [round(t[0]-W(t, d), 1) for d in L])
for r in ['v2']+sys.argv[1:]:
    p = (V2/'scalar_diagnostics.csv') if r == 'v2' else C/'results/eval_v2split'/r/'long_scalar_diagnostics.csv'
    d = pd.read_csv(p); assert [str(a)[:10] for a in d.time] == [str(a)[:10] for a in ref.time], r
    e = d[k].to_numpy()/1e21-t; print(f'{r:15s}', [round(W(e, q), 1) for q in L])
