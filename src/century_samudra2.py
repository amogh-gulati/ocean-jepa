"""Runs the rollout_repeat_forcing.py tool unchanged, and also records the area mean of all 77 channels (same mask and cos(lat) as century_run.py) and yearly SST map errors (2026-12-17).
env S2OUT = npz path, S2T0 = index in our 1975-2022 time axis of the tool's first forcing date; other arguments go to the tool."""
import os, sys, numpy as np, torch
T = os.environ.get('S2TOOL', '/scratch/ag11542/ocean/replay_buffer/feb_baseline/Samudra/scripts/rollout_100yr/rollout_repeat_forcing.py'); sys.path.insert(0, os.path.dirname(T)); import importlib; h = importlib.import_module(os.path.basename(T)[:-3])   # S2TOOL: another copy of the tool
C = '/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08'; OUT = os.environ['S2OUT']; T0 = int(os.environ['S2T0']); X = {}
K = next(v for v in vars(h).values() if isinstance(v, type) and v.__module__ == h.__name__ and 'compute' in vars(v)); old = K.compute; P = []
def compute(self, phys):
    if not X:
        names = [None]*77
        for v, ch in self.channels_by_var.items():
            for c, k in ch: names[c] = (v, k)
        print('channels', names[0], names[18], names[19], names[38], names[57], names[76], flush=True)
        assert [names[i][0] for i in (0, 19, 38, 57, 76)] == ['uo', 'vo', 'thetao', 'so', 'zos']
        m = (self.maskf > 0).float(); lat = torch.cos(torch.deg2rad(torch.linspace(-89.5, 89.5, 180, device=phys.device)))[None, :, None]; A = m*lat; X['A'] = A/A.sum((1, 2), keepdim=True)
    P.append((phys*X['A']).sum((1, 2)).double().cpu().numpy()); k = len(P)
    X['s'] = X.get('s', 0)+phys[38]
    if k % 73 == 0: X.setdefault('maps', []).append((X['s']/73).cpu().numpy()); X['s'] = 0
    if k % 730 == 0: np.savez(OUT, phys=np.array(P), sst_year=np.array(X['maps']), t0=T0)
    return old(self, phys)
K.compute = compute
try: h.main()
finally: np.savez(OUT, phys=np.array(P), sst_year=np.array(X.get('maps', [])), t0=T0); print('RECORDED', len(P), flush=True)
