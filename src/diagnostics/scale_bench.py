"""Scaling benchmark: the super-general (SG) JEPA predictor at 4, 2, 1 and 1/4 degree on one L40S.

Synthetic tensors (cost only). Per grid: one training call = a K-step rollout with per-step checkpointing and backward
(as SG training), batch 1; reports seconds per sample-step and peak GPU memory, then a forward-only free-run step.
Also the receptive field in degrees of the 4-block depthwise-3x3 stack, vs ~11 deg/5 days for a 2.8 m/s Kelvin wave.
"""
import json, sys, time
import numpy as np, torch
sys.path.insert(0, '/scratch/ag11542/ocean/replay_buffer/jepa_middle_holdout_2026-10-15/scripts')
import train
from model import TemporalJEPA, geometry
meta = json.loads((train.CACHE/'prepared.json').read_text()); geo = np.load(train.CACHE/'geometry.npz')
scale, weight, geog = geometry(meta, geo)
cfg = json.load(open('/scratch/ag11542/ocean/replay_buffer/jepa_middle_holdout_2026-10-15/configs/SG_s15.json'))
cfg.update(layer_heat_scale_ZJ=1., layer_salt_scale=.04)       # cost only: data scales read the real 4-deg cache
dev = 'cuda'
def up(x, f):
    x = np.asarray(x); return np.repeat(np.repeat(x, f, -2), f, -1) if f > 1 else x
for name, f, K in (('4deg', 1, 8), ('2deg', 2, 8), ('1deg', 4, 4), ('quarter', 16, 1)):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        m = TemporalJEPA(cfg, scale, up(weight, f), up(geog, f)).to(dev)
        for k in ('flux_capacity', 'flux_scale', 'flux_open', 'flux_area', 'salt_capacity', 'salt_scale', 'salt_surface_scale', 'flux_std', 'salt_std'):
            if hasattr(m, k): getattr(m, k).fill_(1.)
        h, w = 45*f, 90*f
        a = torch.randn(1, K+3, 154, h, w, device=dev)*.1; a[:, :, 77:] = a[:, :, 77:].abs()
        fo = torch.randn(1, K+3, 3, h, w, device=dev); ph = torch.arange(K+3, device=dev, dtype=torch.float32)[None]
        m.train()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            tot, _ = train.objective(m, a, fo, ph, cfg, True)
        tot.backward(); torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(2):
            m.zero_grad()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                tot, _ = train.objective(m, a, fo, ph, cfg, True)
            tot.backward()
        torch.cuda.synchronize(); tr = (time.time()-t0)/2/K
        mem = torch.cuda.max_memory_allocated()/2**30
        m.eval(); s = m.initialize(a[:, 0], a[:, 1]); torch.cuda.synchronize(); t0 = time.time()
        with torch.no_grad():
            for j in range(3): s = m.advance(s, fo[:, 0], fo[:, 1], ph[:, 2], fo[:, 2])
        torch.cuda.synchronize(); inf = (time.time()-t0)/3
        rf = (1+2*4)*4/f
        print(json.dumps(dict(grid=name, cells=h*w, train_s_per_sample_step=round(tr, 4), peak_GB=round(mem, 2), K=K,
              infer_s_per_step=round(inf, 4), receptive_field_deg=rf)), flush=True)
    except torch.cuda.OutOfMemoryError as e:
        print(json.dumps(dict(grid=name, error='OOM', K=K)), flush=True)
    del m; torch.cuda.empty_cache()
