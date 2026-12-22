"""Very long free-run stability test: start 1975-01-13 from truth, cycle the full 1975-2022 forcing record CYCLES times
(no truth resets; at each wrap the forcing jumps from Dec 2022 back to Jan 1975, same season), and record per model-year:
yearly SST mean-map MAE vs the truth of the same forcing date (anomaly space x std = C) and the climatology error for
that year; global heat / salt anomaly content by depth band; area-mean SST and zos anomaly; the largest |anomaly| of
any channel in std units and the fraction of wet values beyond 6 std; any non-finite value stops the run.

usage: long_stability.py CYCLES NAME=CKPT ...  -> results/long_stability.json (merged by name)
"""
import json, sys, time
import numpy as np, torch
from evaluate import Ctx, load, DEPTH, SST, C, dev, train   # noqa: F401


@torch.no_grad()
def run(ctx, model, cycles):
    n = len(ctx.times); base = np.arange(2, n)                           # 3502 steps per cycle
    seq = np.concatenate([base]*cycles)
    state = model.initialize(ctx.A(0)[None], ctx.A(1)[None])
    zi = ctx.meta['variables'].index('zos'); wet = ctx.mask > 0; w_sst = ctx.w1[SST]; w_z = ctx.w1[zi]
    rows, acc, accc, k, t_start = [], torch.zeros(180, 360, device=dev), torch.zeros(180, 360, device=dev), 0, time.monotonic()
    ext = dict(maxabs=0., frac6=0.)
    for j, t in enumerate(seq):
        t = int(t); tp, tq = int(seq[j-2]) if j >= 2 else t-2, int(seq[j-1]) if j >= 1 else t-1
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            state = model.advance(state, ctx.Fo(tp)[None], ctx.Fo(tq)[None], torch.tensor([float(ctx.phase[t])], device=dev), ctx.Fo(t)[None])
        p = state[1][0].float()
        if not torch.isfinite(p).all():
            rows.append(dict(year=len(rows)+1, nonfinite_at_step=j+1, date=str(ctx.times[t]))); print('NONFINITE at step', j+1, flush=True); break
        tr = ctx.A(t)
        acc += p[SST]; accc += tr[SST]
        ap = p.abs()*ctx.mask
        ext['maxabs'] = max(ext['maxabs'], float(ap.max())); ext['frac6'] = max(ext['frac6'], float((ap > 6).sum()/wet.sum()))
        k += 1
        if k == 73:
            h, s = ctx.content(p); ht, _ = ctx.content(tr)
            sd = float(ctx.std[SST]); m = ctx.mask[SST] > 0
            row = dict(year=len(rows)+1, cycle=j//len(base)+1, last_date=str(ctx.times[t]),
                       sst_map_mae_C=float(((acc-accc).abs()/73*sd)[m].mean()), climatology_sst_map_mae_C=float((accc.abs()/73*sd)[m].mean()),
                       sst_area_mean_anom_C=float((p[SST]*w_sst).sum()/w_sst.sum()*sd), truth_sst_area_mean_anom_C=float((tr[SST]*w_sst).sum()/w_sst.sum()*sd),
                       zos_area_mean_anom_m=float((p[zi]*w_z).sum()/w_z.sum()*ctx.std[zi]),
                       heat_anom_ZJ=float(h.sum()), truth_heat_anom_ZJ=float(ht.sum()), salt_anom=float(s.sum()),
                       **{f'heat_{d}_ZJ': float(h[list(ks)].sum()) for d, ks in DEPTH.items()},
                       max_abs_anom_std=ext['maxabs'], max_frac_wet_beyond_6std=ext['frac6'], seconds=round(time.monotonic()-t_start, 1))
            rows.append(row); acc.zero_(); accc.zero_(); k = 0; ext = dict(maxabs=0., frac6=0.)
            if row['year'] % 5 == 0 or row['year'] <= 2:
                print('YEAR', json.dumps({a: (round(b, 4) if isinstance(b, float) else b) for a, b in row.items()}), flush=True)
    return rows


def main():
    cycles = int(sys.argv[1]); ctx = Ctx(); path = C/'results/long_stability.json'
    res = json.loads(path.read_text()) if path.exists() else {}
    for arg in sys.argv[2:]:
        name, ck = arg.split('=', 1)
        model, epoch = load(ck); torch.manual_seed(0)
        rows = run(ctx, model, cycles)
        res[name] = dict(checkpoint=ck, epoch=epoch, cycles=cycles, start='1975-01-13 (truth initial pair 1975-01-03, 1975-01-08)',
                         forcing='full 1975-2022 record cycled; truth comparison = same forcing date', years=rows,
                         stochastic_member_seed=0 if model.noise_channels else None)
        path.write_text(json.dumps(res, indent=1)); print('DONE', name, len(rows), 'years', flush=True)


if __name__ == '__main__':
    main()
