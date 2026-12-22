"""Shared read-only helpers for the debug-agent analyses (2026-12-16). Imports the campaign modules, changes nothing in them.

Conventions (checked against train.objective / diag_nd.py):
  state = initialize(X(t0-2), X(t0-1)); the k-th advance (k = 1..L) targets frame t = t0+k-1, i.e. lead k steps (5k days)
  after the last true frame t0-1. TRUE latent = teacher(x_t) (the training target of the predictor).
  latent anomaly = latent - that run's own TRUE-latent seasonal climatology (per cell, channel, pentad-of-year; training
  frames only; 5-pentad circular running mean).
"""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
SCR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCR))
import os                                         # noqa: E402
import train                                      # noqa: E402
if os.environ.get('DBG_CACHE'): train.CACHE = Path(os.environ['DBG_CACHE'])   # read-only use of another campaign's cache (old-split models)
from train_flowdec import load_jepa               # noqa: E402
torch.set_num_threads(16)
R = SCR.parent/'results'; D = R/'debug'; LC = D/'latcache'; LC.mkdir(parents=True, exist_ok=True)
meta = json.loads((train.CACHE/'prepared.json').read_text()); geo = np.load(train.CACHE/'geometry.npz')
times = meta['times']; phase = geo['phase']; train_idx = np.asarray(meta['train_indices'])
A = np.load(train.CACHE/'anchors.npy', mmap_mode='r'); Fo = np.load(train.CACHE/'forcing.npy', mmap_mode='r')
std = torch.tensor([meta['stats'][n]['std'] for n in meta['variables']], dtype=torch.float32)
dstd = torch.tensor([meta['stats'][n]['delta_std'] for n in meta['variables']], dtype=torch.float32)
W77 = torch.tensor(geo['mask']*geo['area'][None], dtype=torch.float32)      # (77,h,w) wet-area weights
W0 = W77[0]; M0 = (W0 > 0).float()                                          # surface wet cells = where the latent is scored
RUNS = {'J1': 'J1_s15', 'J2': 'J2_s15', 'VJ2': 'VJ2_s15', 'J2R3': 'J2R3_s15', 'J1b': 'J1_s16', 'J2b': 'J2_s16'}
T_TEST0 = times.index('2014-10-20')
STARTS = np.linspace(T_TEST0, len(times)-146-2, 12).round().astype(int)
LEADS = [1, 2, 3, 4, 6, 9, 12, 18, 24, 36, 48, 60, 73, 109, 146]


def X(ids):
    return torch.tensor(np.stack([np.asarray(A[int(i)], dtype=np.float32) for i in np.atleast_1d(ids)]))


def FF(ids):
    return torch.tensor(np.stack([np.asarray(Fo[int(i)], dtype=np.float32) for i in np.atleast_1d(ids)]))


def load(run):
    m, _, _, ck = load_jepa(run if '/' in run else R/RUNS.get(run, run)/'best.pt', 'cpu')
    return m


def advance(model, state, t):
    t = np.atleast_1d(t)
    return model.advance(state, FF(t-2), FF(t-1), torch.tensor(phase[t], dtype=torch.float32), FF(t))


def box(x, n, m=M0):
    """masked n x n-cell box mean (periodic in longitude) of (..., h, w); 0 on land"""
    s = x.shape; y = (x*m).reshape(-1, 1, *s[-2:]); p = n//2
    num = F.avg_pool2d(F.pad(y, (p, p, 0, 0), mode='circular'), n, 1, (p, 0), count_include_pad=True)
    den = F.avg_pool2d(F.pad(m[None, None], (p, p, 0, 0), mode='circular'), n, 1, (p, 0), count_include_pad=True)
    return (num/den.clamp_min(1e-6)).reshape(s)*m


BOXES = [3, 5, 9, 17, 33]                        # cells (= degrees)
BANDS = ['<3', '3-5', '5-9', '9-17', '17-33', '>33']


def bands(x, m=M0):
    """list of 6 scale bands, finest first; they sum to x on wet cells"""
    out, prev = [], x*m
    for n in BOXES:
        b = box(x, n, m); out.append(prev-b); prev = b
    return out+[prev]


def wmean(x, w=W0):
    return (x*w).sum((-2, -1))/w.sum((-2, -1)).clamp_min(1e-12)


def clim(run):
    return torch.from_numpy(np.load(LC/f'{run}_clim.npy'))      # (73, 48, h, w)
