"""Decoder-vs-latent diagnostic (2026-12-15). Is the blur of the JEPA fields set by the decoder or by the latent dynamics?

For every 2014-10-20 .. 2022-12-24 pentad (598, the free-run window) the TRUE frame is encoded by the run's teacher and
decoded again (no rollout):  recon = decoder(teacher(x_t)); flow runs add one lead-1 flow sample (AR(1) noise memory, as
eval_flowdec.Sampled). The same metrics are computed on the existing free runs (results/eval_v2split/<run>/anchors.npy).
If recon is already blurry, the decoder (or the encoder's latent) limits sharpness; if recon is sharp and only the free
run is blurry, the latent dynamics do.

Metrics, per channel, area weighted over ocean (all 77 channels; summary printed for key channels):
  rmse         sqrt(mean_t sum w (x-y)^2 / sum w), physical units (cache std)       [recon only]
  hp_ratio     small-scale variance: x - masked 5x5 box mean, model / OM4 (mean over time of area-weighted variance)
  var_ratio    temporal std of the (not detrended) anomaly, model / OM4, area mean
usage: diag_recon.py            out: ../results/diag_recon/{summary.json, <NAME>/anchors.npy (recon runs)}
"""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train
from train_flowdec import load_jepa, calendar
from eval_flowdec import Sampled, FlowGenerator

C = Path(__file__).resolve().parents[1]; R = C/'results'; OUT = R/'diag_recon'; OUT.mkdir(exist_ok=True)
dev = 'cuda'
meta = json.loads((train.CACHE/'prepared.json').read_text()); geo = np.load(train.CACHE/'geometry.npz')
std = torch.tensor([meta['stats'][n]['std'] for n in meta['variables']], dtype=torch.float32, device=dev)
t0 = meta['times'].index('2014-10-20'); NT = 598; assert meta['times'][t0+NT-1] == '2022-12-24'
A = np.load(train.CACHE/'anchors.npy', mmap_mode='r')
X = lambda t: torch.tensor(np.asarray(A[t], dtype=np.float32), device=dev)[None]
phase = torch.tensor(geo['phase'], dtype=torch.float32)
KEY = dict(sst=38, sss=57, u0=0, v0=19, zos=76, T250=45, S250=64, T1000=50, S1000=69)


class Acc:
    def __init__(self, w):
        self.w = w; self.m = (w > 0).float(); self.ws = w.sum((-2, -1)).clamp_min(1e-12)
        self.box = F.avg_pool2d(F.pad(self.m[None], (2, 2, 2, 2), mode='circular')[0][None], 5, 1)[0].clamp_min(1e-6)
        self.se = 0; self.hp = 0; self.s1 = 0; self.s2 = 0; self.n = 0

    def hpvar(self, x):
        sm = F.avg_pool2d(F.pad((x*self.m), (2, 2, 2, 2), mode='circular'), 5, 1)/self.box
        return ((((x-sm)*self.m).square()*self.w).sum((-2, -1))/self.ws)[0]

    def add(self, x, y=None):          # x model (1,77,h,w) normalized; y truth
        x = x*std[:, None, None]
        if y is not None: self.se = self.se+((((x-y*std[:, None, None]).square())*self.w).sum((-2, -1))/self.ws)[0]
        self.hp = self.hp+self.hpvar(x); self.s1 = self.s1+x[0]; self.s2 = self.s2+x[0].square(); self.n += 1

    def result(self):
        v = (self.s2/self.n-(self.s1/self.n).square()).clamp_min(0).sqrt()
        return dict(rmse=(self.se/self.n).sqrt() if torch.is_tensor(self.se) else None, hp=self.hp/self.n, tstd=(v*self.w).sum((-2, -1))/self.ws)


def summarize(acc, truth):
    r = acc.result(); out = {}
    for k, c in KEY.items():
        out[k] = dict(hp_ratio=float(r['hp'][c]/truth['hp'][c]), var_ratio=float(r['tstd'][c]/truth['tstd'][c]))
        if r['rmse'] is not None: out[k]['rmse'] = float(r['rmse'][c])
    # level-mean summaries: T and S over all 19 levels
    for nm, b in (('T_all', 38), ('S_all', 57), ('U_all', 0)):
        out[nm] = dict(hp_ratio=float((r['hp'][b:b+19]/truth['hp'][b:b+19]).mean()), var_ratio=float((r['tstd'][b:b+19]/truth['tstd'][b:b+19]).mean()))
    return out


@torch.no_grad()
def main():
    jepa0, _, _, _ = load_jepa(R/'J1_s15/best.pt', dev); W = jepa0.weight[0]          # (77,h,w) wet-area weights
    truth = Acc(W)
    for t in range(t0, t0+NT): truth.add(X(t))
    T = truth.result(); res = {'OM4': summarize(truth, T)}
    runs = [('J1_s15', None), ('J2_s15', None), ('VJ2_s15', None), ('J1_s15', 'J1FL_s15'), ('J2_s15', 'J2FL_s15')]
    for base, fl in runs:
        name = f'{fl or base}_recon'; jepa, _, _, ck = load_jepa(R/base/'best.pt', dev)
        gen = None
        if fl:
            fd = torch.load(R/fl/'flowdec.pt', map_location='cpu', weights_only=False)
            gen = FlowGenerator(fd['latent_channels'], width=fd['width'], blocks=fd.get('blocks', 2)); gen.load_state_dict(fd['state_dict']); gen = gen.to(dev).eval()
            torch.manual_seed(0); xi = None
        acc = Acc(W); d = OUT/name; d.mkdir(exist_ok=True)
        an = np.lib.format.open_memmap(d/'anchors.tmp.npy', mode='w+', dtype=np.float16, shape=(NT, 77, 180, 360))
        for j, t in enumerate(range(t0, t0+NT)):
            y = X(t)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                z = jepa.teacher(y); mu = jepa.decoder(z)
            mu = mu.float(); x = mu
            if gen is not None:
                xi = gen.init_noise(1, 180, 360, dev) if xi is None else gen.next_noise(xi)
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    r = gen(mu, torch.zeros_like(mu), z.float(), None, jepa.geography, calendar(phase[[t]].to(dev)), torch.ones(1, device=dev), xi, jepa.weight[0])
                x = mu+r.float()
            x = x*(W > 0)
            acc.add(x, y); an[j] = x[0].clamp(-6e4, 6e4).cpu().numpy().astype(np.float16)
        an.flush(); del an; (d/'anchors.tmp.npy').rename(d/'anchors.npy')
        res[name] = summarize(acc, T); print(name, json.dumps({k: {q: round(v, 3) for q, v in r.items()} for k, r in res[name].items() if k in ('sst', 'u0', 'T250', 'S250', 'T_all', 'S_all', 'U_all')}), flush=True)
    for run in ('J1_s15', 'J2_s15', 'VJ2_s15', 'J1FL_s15', 'J2FL_s15'):
        a = np.load(R/'eval_v2split'/run/'anchors.npy', mmap_mode='r'); acc = Acc(W)
        for j in range(NT): acc.add(torch.tensor(np.asarray(a[j], dtype=np.float32), device=dev)[None]*(W > 0))
        res[f'{run}_freerun'] = summarize(acc, T); print(f'{run}_freerun', json.dumps({k: {q: round(v, 3) for q, v in r.items()} for k, r in res[f'{run}_freerun'].items() if k in ('sst', 'u0', 'T250', 'S250', 'T_all', 'S_all', 'U_all')}), flush=True)
    (OUT/'summary.json').write_text(json.dumps(res, indent=1)); print('wrote', OUT/'summary.json')


if __name__ == '__main__':
    main()
