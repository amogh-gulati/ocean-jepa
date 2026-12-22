"""0-bottom heat trend 2014-22 of runs, ZJ/yr (rho 1025, cp 3850), same volume weights for every run (2026-12-16)."""
import sys, numpy as np; n = sys.argv[1:]; sys.argv = sys.argv[:1]
import paper_metrics as P; s = P.s; R = s.runs_default(); t = np.arange(P.NT)*5/365.25
for k in n:
    h = sum((s.field(*R[k], 38+l)*(s.mask[38+l]*P.dz[l]*P.area)).sum((1, 2), dtype='f8') for l in range(19)); print(k, round(float(np.polyfit(t, h, 1)[0]*1025*3850*1e-21*5.101e14/P.area.sum()), 2), flush=True)
