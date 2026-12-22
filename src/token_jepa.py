"""Token-latent JEPA ocean emulator, LeWM objective (+ optional SADL) (2026-12-16).

Why: the grid JEPAs (48 channels at every 1-degree cell, local encoder) keep the full ocean state, eddy phase included
(diag_recon: 94-98 % of small-scale variance decodes back from true latents; Experiment C: phase sensitivity = untrained
encoder), so their predictor faces the same chaotic-phase regression to the mean as Samudra. Here the latent is a set of
REGIONAL tokens (8x8 one-degree cells -> 23 x 45 = 1035 tokens of D dims) plus G GLOBAL tokens (slow, basin/global
quantities such as heat content and forced trends). One token summarizes 8 x 8 x 77 = 4928 numbers with D (384), so the
objective must choose what to keep; the LeWM prediction loss rewards the predictable parts.

Objective (LeWM, Maes et al. 2026, arXiv:2603.19312): end-to-end, no EMA teacher, no stop-gradient:
    L = mean_k || z^_k - z_k ||^2  +  SIGReg(Z)   [+ SADL bridge between encoder tokens H and projected tokens Z]
with z = projector(encoder(x)) of the TRUE frames as targets. SIGReg / SADL: vendored verbatim from zju3dv/SADL (MIT),
sadl_port/. Ocean-specific choices: K-step autoregressive latent rollouts (our long-horizon lesson) with a replay buffer of
the model's own predicted token pairs (lead cap 146 = 2 years); forcing enters the predictor as patch tokens.
The readout (deterministic decoder) is trained on DETACHED tokens of true frames, so pixels never shape the latent.
"""
import torch
from torch import nn
import torch.nn.functional as F
from model import Block, geometry  # noqa: F401  (geometry re-exported for loaders)

P = 8          # patch size in 1-degree cells
NA, NF = 77, 3          # 77 ocean channels; 3 forcing channels per frame


def pad_lat(x):
    """(.., 180, 360) -> (.., 184, 360): two zero rows at each pole so 8 divides the latitude count."""
    return F.pad(x, (0, 0, 2, 2))


class Transformer(nn.Module):
    def __init__(self, d, layers, heads, dropout=0.):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d, heads, 4*d, dropout=dropout, activation='gelu', batch_first=True, norm_first=True)
        self.net = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        return self.norm(self.net(x))


class TokenJEPA(nn.Module):
    def __init__(self, cfg, scale, weight, geography):
        super().__init__()
        D, G = cfg['token_dim'], cfg['global_tokens']; self.D, self.G = D, G
        self.register_buffer('delta_scale', torch.as_tensor(scale)[None, :, None, None])
        self.register_buffer('weight', torch.as_tensor(weight)[None])
        self.register_buffer('geography', torch.as_tensor(geography)[None])
        wet = (torch.as_tensor(weight)[:1] > 0).float()                                         # (1, 180, 360) surface ocean
        frac = F.avg_pool2d(pad_lat(wet)[None], P)[0, 0].flatten()                               # ocean fraction per token
        self.register_buffer('token_ocean', torch.cat((frac, torch.ones(G))))                    # (N+G,)
        self.ht, self.wt = 184//P, 360//P; self.N = self.ht*self.wt
        sw = cfg.get('stem_width', 64)
        # encoder: local stem at 1 degree, 8x8 patchify, transformer over regional + global tokens
        self.stem = nn.Sequential(nn.Conv2d(NA+4+1, sw, 1), *[Block(sw, 1) for _ in range(cfg.get('stem_blocks', 2))])
        self.patch = nn.Conv2d(sw, D, P, stride=P)
        self.pos = nn.Parameter(torch.randn(1, self.N+G, D)*.02)
        self.globals = nn.Parameter(torch.randn(1, G, D)*.02)
        self.encoder = Transformer(D, cfg.get('encoder_layers', 4), cfg.get('heads', 6))
        self.projector = nn.Sequential(nn.Linear(D, D), nn.BatchNorm1d(D))                       # LeWM: projector with BatchNorm
        # predictor: (z_{t-1}, z_t) + forcing tokens (t-2, t-1, t) + calendar -> z_{t+1}
        self.pin = nn.Linear(2*D, D)
        self.fpatch = nn.Conv2d(3*NF, D, P, stride=P); self.fglob = nn.Linear(3*NF, D); self.cal = nn.Linear(2, D)
        self.predictor = Transformer(D, cfg.get('predictor_layers', 6), cfg.get('heads', 6), cfg.get('predictor_dropout', .1))
        self.pred_proj = nn.Sequential(nn.Linear(D, D), nn.BatchNorm1d(D))
        self.residual = bool(cfg.get('predict_residual', False))
        # readout (trained on detached tokens): token -> 8x8 patch of cd channels -> 1-degree refinement
        cd, dw = cfg.get('decoder_patch_channels', 32), cfg.get('decoder_width', 128)
        self.unpatch = nn.Linear(D, P*P*cd); self.cd = cd
        self.decoder = nn.Sequential(nn.Conv2d(cd+4+D//8, dw, 1), *[Block(dw, 2**(i % 3)) for i in range(cfg.get('decoder_blocks', 4))], nn.Conv2d(dw, NA, 1))
        self.gproj = nn.Linear(G*D, D//8)          # global tokens broadcast to every cell

    # ---------------------------------------------------------------- encoder
    def encode(self, x):
        """x (b, 77, 180, 360) normalized anomalies -> (h, z): (b, N+G, D) encoder tokens and projected tokens."""
        b = len(x)
        wet = (self.weight[:, :1] > 0).float().expand(b, -1, -1, -1)
        s = self.stem(torch.cat((x*wet, self.geography.expand(b, -1, -1, -1), wet), 1))
        tok = self.patch(pad_lat(s)).flatten(2).transpose(1, 2)                                     # (b, N, D)
        h = self.encoder(torch.cat((tok, self.globals.expand(b, -1, -1)), 1)+self.pos)
        z = self.projector(h.flatten(0, 1)).view_as(h)
        return h, z

    # -------------------------------------------------------------- predictor
    def predict(self, zp, zc, f3, phase):
        """zp, zc (b, N+G, D); f3 (b, 27, 180, 360) forcing at t-2, t-1, t; phase (b,) pentad of year."""
        b = len(zc)
        ft = self.fpatch(pad_lat(f3)).flatten(2).transpose(1, 2)
        fg = self.fglob(f3.mean((-2, -1)))[:, None].expand(-1, self.G, -1)
        cal = self.cal(torch.stack((torch.sin(2*torch.pi*phase/73), torch.cos(2*torch.pi*phase/73)), 1))[:, None]
        u = self.pin(torch.cat((zp, zc), -1))+torch.cat((ft, fg), 1)+cal+self.pos
        out = self.pred_proj(self.predictor(u).flatten(0, 1)).view(b, -1, self.D)
        return zc+out if self.residual else out

    # ----------------------------------------------------------------- readout
    def decode(self, z):
        b = len(z)
        r, g = z[:, :self.N], z[:, self.N:]
        p = self.unpatch(r).view(b, self.ht, self.wt, self.cd, P, P).permute(0, 3, 1, 4, 2, 5).reshape(b, self.cd, self.ht*P, self.wt*P)[:, :, 2:-2]
        gl = self.gproj(g.flatten(1))[:, :, None, None].expand(-1, -1, 180, 360)
        return self.decoder(torch.cat((p, self.geography.expand(b, -1, -1, -1), gl), 1))

    # ------------------------------------------- rollout interface (evaluate.py)
    noise_channels = 0

    def initialize(self, previous, current):
        _, zp = self.encode(previous); _, zc = self.encode(current)
        return (previous, current, zp, zc)

    def advance(self, state, fprev, fnext, phase, ftarget=None):
        f3 = torch.cat((fprev, fnext, ftarget), 1)
        zn = self.predict(state[2+0], state[3], f3, phase)
        return (state[1], self.decode(zn).float(), state[3], zn)


def load(spec, device):
    """spec = token:CKPT"""
    import json
    import numpy as np
    import train
    ck = spec.split('token:', 1)[1]
    d = torch.load(ck, map_location='cpu', weights_only=False)
    meta = json.loads((train.CACHE/'prepared.json').read_text())
    m = TokenJEPA(d['config'], *geometry(meta, np.load(train.CACHE/'geometry.npz')))
    m.load_state_dict(d['state_dict'])
    return m.to(device).eval(), d['epoch']
