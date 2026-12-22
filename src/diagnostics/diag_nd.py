"""Why does the delta-norm (readout_increment) JEPA drift? (2026-12-16, CPU)

VJND_s15 (VJ encoder + normalized-delta readout; fields x_t = x_{t-1} + q * D(e_{t-1}, e_t)) and VJ2_s15 (same recipe,
absolute readout x_t = D(e_t)) are rolled out for 73 steps (1 year) from truth at several 2014-22 test dates. Per lead:
  lat_err      |e^_k - e_k|^2 / |e_k - e_{k-1}|^2      latent error in units of the TRUE one-step latent change
  inc_err      |(e^_k - e^_{k-1}) - (e_k - e_{k-1})|^2 / |e_k - e_{k-1}|^2   error of the predicted latent STEP
  nd_tf        |D(e_{k-1}, e_k) - d_k|^2 / |d_k|^2      readout error on TRUE latent pairs (d = normalized field change)
  nd_pred      |D(e^_{k-1}, e^_k) - d_k|^2 / |d_k|^2    readout error on PREDICTED latent pairs
  sum_oracle   rms(x_oracle - x) / rms(x - x0)  running sum of nd_tf increments (perfect latents): drift of the readout alone
  sum_pred     rms(x_ND - x) / rms(x - x0)      the VJND rollout itself
  abs_pred     rms(D_abs(e^_k) - x) / rms(x - x0)  VJ2 absolute readout on its own rollout
  (rms over ocean, area weighted, all 77 channels in normalized-delta units; x0 = initial truth, so 1 = as bad as persistence)
  bias_*       area-mean of (model - truth) for deep T (level 15) in normalized-delta units: systematic drift
out: ../results/diag_nd/summary.json
"""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train
from train_flowdec import load_jepa
torch.set_num_threads(16); dev = 'cpu'
R = Path(__file__).resolve().parents[1]/'results'; OUT = R/'diag_nd'; OUT.mkdir(exist_ok=True)
meta = json.loads((train.CACHE/'prepared.json').read_text()); geo = np.load(train.CACHE/'geometry.npz')
A = np.load(train.CACHE/'anchors.npy', mmap_mode='r'); Fo = np.load(train.CACHE/'forcing.npy', mmap_mode='r')
X = lambda t: torch.tensor(np.asarray(A[t], dtype=np.float32))[None]
FF = lambda t: torch.tensor(np.asarray(Fo[t], dtype=np.float32))[None]
phase = geo['phase']; times = meta['times']
nd, _, _, _ = load_jepa(R/'VJND_s15/last.pt', dev); ab, _, _, _ = load_jepa(R/'VJ2_s15/best.pt', dev)
q = nd.delta_scale; W = nd.weight[0][None]; WL = nd.weight[:, :1]
wm = lambda x, w=W: float(((x.square()*w).sum()/w.sum().clamp_min(1e-12)))
lm = lambda x: float(((x.square()*WL).sum()/(WL.sum()*x.shape[1])))
L = 73; starts = [times.index(d) for d in ('2015-01-04', '2017-04-08', '2019-07-07', '2021-01-01') if d in times]
if len(starts) < 2: starts = [times.index('2014-10-20')+73*k for k in range(4)]
DEEP = 38+15
rows = {k: [[] for _ in range(L)] for k in ('lat_err', 'inc_err', 'nd_tf', 'nd_pred', 'sum_oracle', 'sum_pred', 'abs_pred', 'bias_oracle', 'bias_pred', 'bias_abs')}
with torch.no_grad():
    for t0 in starts:
        print('start', times[t0], flush=True)
        s_nd = nd.initialize(X(t0-2), X(t0-1)); s_ab = ab.initialize(X(t0-2), X(t0-1))
        x0 = X(t0-1); xo = x0.clone(); e_prev = nd.teacher(x0); ehat_prev = s_nd[3]
        for k in range(L):
            t = t0+k
            s_nd = nd.advance(s_nd, FF(t-2), FF(t-1), torch.tensor([float(phase[t])]), FF(t))
            s_ab = ab.advance(s_ab, FF(t-2), FF(t-1), torch.tensor([float(phase[t])]), FF(t))
            x = X(t); xp = X(t-1); e = nd.teacher(x); ehat = s_nd[3]
            step = lm(e-e_prev)
            rows['lat_err'][k].append(lm(ehat-e)/step); rows['inc_err'][k].append(lm((ehat-ehat_prev)-(e-e_prev))/step)
            d = (x-xp)/q; dtf = nd.decoder(torch.cat((e_prev, e), 1)); dpr = nd.decoder(torch.cat((ehat_prev, ehat), 1))
            rows['nd_tf'][k].append(wm(dtf-d)/wm(d)); rows['nd_pred'][k].append(wm(dpr-d)/wm(d))
            xo = xo+q*dtf; ref = wm((x-x0)/q)
            rows['sum_oracle'][k].append((wm((xo-x)/q)/ref)**.5); rows['sum_pred'][k].append((wm((s_nd[1]-x)/q)/ref)**.5)
            rows['abs_pred'][k].append((wm((s_ab[1]-x)/q)/ref)**.5)
            wd = W[:, DEEP]; bias = lambda y: float((((y-x)/q)[:, DEEP]*wd).sum()/wd.sum())
            rows['bias_oracle'][k].append(bias(xo)); rows['bias_pred'][k].append(bias(s_nd[1])); rows['bias_abs'][k].append(bias(s_ab[1]))
            e_prev, ehat_prev = e, ehat
            if k in (0, 4, 17, 35, 72): print(k+1, {n: round(v[k][-1], 3) for n, v in rows.items()}, flush=True)
out = {n: [float(np.mean(v)) for v in r] for n, r in rows.items()}
(OUT/'summary.json').write_text(json.dumps(dict(starts=[times[s] for s in starts], leads=list(range(1, L+1)), **out), indent=1))
for k in (0, 1, 4, 11, 17, 35, 72): print('lead', k+1, {n: round(v[k], 3) for n, v in out.items()})
