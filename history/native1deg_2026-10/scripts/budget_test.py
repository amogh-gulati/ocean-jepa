"""Eval-only heat-budget test for pure JEPAs: how much of the free-run error is global heat drift?

usage: budget_test.py NAME=CKPT:MODE ...   MODE in none | volume | upper   -> results/budget_test.json (merged by name)

A wrapper carries one number per sample alongside the model: the total ocean heat anomaly [ZJ], started from truth and
advanced each 5-day step by exactly the surface heat a conservative N1 would add (mean hfds anomaly of the two pentads
spanned + the training climatology's global uptake term, as NativeJEPA.flux_delta; the learned zero-sum correction
nets to zero). After every step the decoded thetao is shifted by one constant so its total heat equals that budget:
  volume: the same K in every wet cell at every depth;   upper: the same K in every wet cell of levels 0-9 (0-650 m).
The latent is untouched (a pure predictor never sees fields), so this tests the readout only. 'none' just records the
budget gap (on a conservative N1 it should be ~0, which checks the bookkeeping). Scored with evaluate.long_run/short.
"""
import json
import sys

import numpy as np
import torch

import evaluate as ev
from model import TH

DT = 5*86400.


class Budget:
    def __init__(self, model, ctx, mode):
        self.m, self.ctx, self.mode, self.gap = model, ctx, mode, []
        self.hk = (ctx.std[TH].double()[:, None, None]*ctx.vol*ev.RHO*ev.CP*1e-21)    # ZJ per anomaly unit, (19,h,w)
        lev = slice(0, 19) if mode != 'upper' else slice(0, 10)
        self.lev = lev
        self.zj_per_K = float((ctx.vol[lev]*ev.RHO*ev.CP*1e-21).sum())
        assert float(model.flux_area.sum()) > 0 and float(model.flux_hfds_std) > 0

    def __getattr__(self, k):
        return getattr(self.m, k)

    def total(self, a):
        return (a[:, TH].double()*self.hk).sum((1, 2, 3))

    def initialize(self, previous, current):
        self.H = self.total(current)
        return self.m.initialize(previous, current)

    def advance(self, state, fprev, fnext, phase, ftarget=None):
        state = self.m.advance(state, fprev, fnext, phase, ftarget)
        m = self.m
        with torch.autocast(device_type='cuda', enabled=False):
            anom = .5*(fnext[:, 2].float()+ftarget[:, 2].float())*m.flux_hfds_std
            gi = m.flux_global_imbalance((phase.long()-1) % 73, phase.long() % 73, torch.full_like(phase, DT))
            self.H = self.H+((anom+gi[:, None, None])*m.flux_area).double().sum((-2, -1))*DT*1e-21
            a = state[1].float()
            gap = self.H-self.total(a)
            self.gap.append(float(gap.abs().max()))
            if self.mode == 'none':
                return state
            dK = (gap/self.zj_per_K).float()                                            # (b,) K
            a = a.clone()
            k = range(19)[self.lev]
            a[:, 38+k.start:38+k.stop] += dK[:, None, None, None]/self.ctx.std[38+k.start:38+k.stop][None, :, None, None]*self.ctx.mask[38+k.start:38+k.stop][None]
        return (state[0], a.to(state[1].dtype))+tuple(state[2:])


def main():
    ctx = ev.Ctx()
    path = ev.C/'results/budget_test.json'
    res = json.loads(path.read_text()) if path.exists() else {}
    for arg in sys.argv[1:]:
        name, rest = arg.split('=', 1); ck, mode = rest.rsplit(':', 1)
        model, epoch = ev.load(ck); model._eval_name = f'budget_{name}'
        w = Budget(model, ctx, mode)
        torch.manual_seed(0); lr = ev.long_run(ctx, w); gap_long = list(w.gap); w.gap = []
        torch.manual_seed(1); sh = ev.short(ctx, w)
        yr7 = lr.pop('years')[-1]
        res[name] = dict(checkpoint=ck, epoch=epoch, mode=mode, short=sh, gap_ZJ_max=max(gap_long), gap_ZJ_final=gap_long[-1],
                         **{k: v for k, v in lr.items() if k not in ('heat', 'heat_truth', 'salt', 'salt_truth')},
                         heat_bands=lr['heat'], heat_bands_truth=lr['heat_truth'], yr7_var=yr7)
        print(name, mode, 'map', round(lr['sst_mean_map_mae_1deg'], 3), 'yearly', [round(v, 3) for v in lr['yearly_sst_map_mae']],
              'trend', round(lr['heat_trend_ZJ_yr'], 2), 'placement', round(lr['heat_placement_error'], 2),
              'sst 40d/360d', round(sh['40d']['sst4_c'], 3), round(sh['360d']['sst4_c'], 3), 'max budget gap ZJ', round(max(gap_long), 1), flush=True)
        path.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    torch.set_grad_enabled(False)
    main()
