"""Conditional flow-matching generator for the unpredictable 4-deg anomalies (diffusion family).

Target: z1 = (y - mu)/scale per channel (the part of the truth the frozen deterministic dynamics
do not predict). Training: z0 ~ N(0, I), t ~ U(0, 1), zt = (1-t) z0 + t z1; the network predicts
the velocity z1 - z0 from (zt, t, conditioning); loss = area-weighted MSE. No CRPS, cap,
variance matching or other distribution terms.

Sampling: Euler integration of dz/dt = v(z, t) from z0 to t = 1. Temporal coherence comes from
the initial noise, which is AR(1) in time (e-folding TAU_DAYS), so consecutive frames map nearby
noise to nearby samples; its marginal stays N(0, I). The per-channel area mean of r is removed,
so the generator cannot change global heat or salt.

Same call signature as generator.Generator (init_noise / next_noise / forward), so
eval_generator.py and the Rollouts sampler work unchanged.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from generator import Block

TAU_DAYS = 30.


class FlowGenerator(nn.Module):
    kind = 'flow'

    def __init__(self, latent_channels, width=128, blocks=2, steps=16, tau_days=TAU_DAYS):
        super().__init__()
        self.noise_channels, self.steps, self.cap_sigma = 77, steps, None
        cin = 77+77+77+latent_channels+4+2+1+16       # zt, mu, var, latent, geography, calendar, lead, t-embedding
        self.inp = nn.Conv2d(cin, width, 1)
        self.enc = nn.ModuleList([nn.Sequential(*[Block(width) for _ in range(blocks)]) for _ in range(3)])
        self.down = nn.ModuleList([nn.Conv2d(width, width, 2, stride=2) for _ in range(2)])
        self.fuse = nn.ModuleList([nn.Conv2d(2*width, width, 1) for _ in range(2)])
        self.dec = nn.ModuleList([nn.Sequential(*[Block(width) for _ in range(blocks)]) for _ in range(2)])
        self.out = nn.Conv2d(width, 77, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.register_buffer('scale', torch.ones(77))
        self.register_buffer('rho', torch.tensor(math.exp(-5/tau_days)))

    # -- noise paths (AR(1) in time, N(0,1) marginals) --
    def init_noise(self, b, h, w, device, generator=None):
        return torch.randn(b, 77, h, w, device=device, generator=generator)

    def next_noise(self, xi, generator=None):
        rho = self.rho if self.rho.ndim == 0 else self.rho.view(1, -1, 1, 1)     # scalar, or one memory per channel
        return rho*xi+torch.sqrt(1-rho**2)*torch.randn(xi.shape, device=xi.device, generator=generator)

    def set_channel_memory(self, rho):
        """Per-channel AR(1) noise memory (77,), e.g. fitted on training rollouts; marginals stay N(0,1)."""
        self.rho = torch.as_tensor(rho, dtype=torch.float32, device=self.rho.device)

    # -- network --
    def velocity(self, z, t, cond):
        b, _, h, w = z.shape
        freqs = torch.arange(1, 9, device=z.device, dtype=z.dtype)*math.pi
        te = torch.cat((torch.sin(t[:, None]*freqs), torch.cos(t[:, None]*freqs)), 1)[:, :, None, None].expand(-1, -1, h, w)
        x = torch.cat((z, cond, te), 1)
        x0 = self.enc[0](self.inp(x))
        x1 = self.enc[1](self.down[0](F.pad(x0, (0, w % 2, 0, h % 2), mode='replicate')))
        x2 = self.enc[2](self.down[1](F.pad(x1, (0, x1.shape[-1] % 2, 0, x1.shape[-2] % 2), mode='replicate')))
        y1 = self.dec[0](self.fuse[0](torch.cat((x1, F.interpolate(x2, size=x1.shape[-2:], mode='bilinear', align_corners=False)), 1)))
        y0 = self.dec[1](self.fuse[1](torch.cat((x0, F.interpolate(y1, size=(h, w), mode='bilinear', align_corners=False)), 1)))
        return self.out(y0)

    @staticmethod
    def conditioning(mu, var, latent, geography, calendar, lead):
        b, _, h, w = mu.shape
        lf = (lead.float().clamp(max=73)/73)[:, None, None, None].expand(-1, 1, h, w)
        return torch.cat((mu, var, latent, geography.expand(b, -1, -1, -1), calendar[:, :, None, None].expand(-1, -1, h, w), lf), 1)

    def loss(self, mu, var, latent, geography, calendar, lead, y, weight, generator=None):
        """Flow-matching regression loss for one batch of states and true anchors y (b,77,h,w)."""
        cond = self.conditioning(mu, var, latent, geography, calendar, lead)
        s = self.scale[None, :, None, None]
        z1 = ((y-mu)/s)*(weight > 0)
        z0 = torch.randn(z1.shape, device=z1.device, generator=generator)
        t = torch.rand(z1.shape[0], device=z1.device, generator=generator)
        zt = (1-t)[:, None, None, None]*z0+t[:, None, None, None]*z1
        err = (self.velocity(zt, t, cond)-(z1-z0)).square()
        return ((err*weight).sum((-2, -1))/weight.sum((-2, -1)).clamp_min(1e-12)).mean()

    @torch.no_grad()
    def forward(self, mu, var, latent, forcing, geography, calendar, lead, xi, weight):
        """Sample r (b,77,h,w) by integrating from the given initial noise xi. forcing is unused."""
        cond = self.conditioning(mu, var, latent, geography, calendar, lead)
        z = xi.clone()
        dt = 1./self.steps
        for k in range(self.steps):
            t = torch.full((z.shape[0],), k*dt, device=z.device)
            z = z+dt*self.velocity(z, t, cond)
        r = z*self.scale[None, :, None, None]*(weight > 0)
        mean = (r*weight).sum((-2, -1), keepdim=True)/weight.sum((-2, -1), keepdim=True).clamp_min(1e-12)
        return (r-mean)*(weight > 0)
