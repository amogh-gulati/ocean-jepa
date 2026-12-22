"""2026-12-21: map error (same code as figures_error_time.py work()) for named runs. usage: score_map_error.py NAME ... -> results/map_error_NAME.json"""
import sys; names = sys.argv[1:]; sys.argv = sys.argv[:1]
import json, numpy as np, figures_error_time as F
from multiprocessing import Pool
if __name__ == '__main__':
    with Pool(min(4, len(names))) as p:
        for n, r in p.imap_unordered(F.work, names):
            J = {q: {k: float(np.sqrt(r[i][sl].mean())) for k, sl in (('year 1', slice(0, 73)), ('year 8', slice(F.NT-73, F.NT)), ('all 8 yr', slice(0, F.NT)))} for i, (q, _) in enumerate(F.Q)}
            (F.P.C/f'results/map_error_{n}.json').write_text(json.dumps(J, indent=1)); print(n, {q: round(v['year 8'], 4) for q, v in J.items()}, flush=True)
