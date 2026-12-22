"""Latent-conditioned generator of the unpredictable 4-deg block-mean anomalies.

x_hat = mu + r,  r = G(mu, var, latent, forcing, geography, phase, lead, xi) with its
area-weighted mean removed per channel. r is regenerated from the current state every
step and never fed back into the dynamics.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

NOISE_TAU_DAYS = [5*2**(k/2) for k in range(16)]     # 5 d ... ~900 d, log-spaced


def periodic_pad(x, p):
    return F.pad(F.pad(x, (p, p, 0, 0), mode='circular'), (0, 0, p, p), mode='replicate')


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv2d(width, width, 3, groups=width)
        self.norm = nn.GroupNorm(8, width)
        self.up = nn.Conv2d(width, 2*width, 1)
        self.down = nn.Conv2d(2*width, width, 1)
        self.scale = nn.Parameter(torch.full((1, width, 1, 1), .1))

    def forward(self, x):
        return x+self.scale*self.down(F.gelu(self.up(self.norm(self.conv(periodic_pad(x, 1))))))


class Generator(nn.Module):
    def __init__(self, latent_channels, width=128, noise_channels=len(NOISE_TAU_DAYS), blocks=2, cap_sigma=None, antithetic=False):
        super().__init__()
        # antithetic: r(xi) = (g(xi) - g(-xi))/2 is odd in the symmetric noise, so E_xi[r | state] = 0 exactly:
        # the generator adds only zero-mean (unpredictable) variability and cannot learn a mean correction.
        self.antithetic = antithetic
        # Hard bound |r| < cap_sigma * scale (per channel). CRPS penalizes a rare outlier of
        # size L at probability p only by ~p^2 L/2, so without a bound the 15k-step run grew
        # tails that made 8-yr local variance 100-1500x truth while CRPS still improved.
        self.cap_sigma = cap_sigma
        self.register_buffer('scale', torch.ones(77))
        self.noise_channels = noise_channels
        cin = 77+77+latent_channels+6+4+2+1+noise_channels
        self.inp = nn.Conv2d(cin, width, 1)
        self.enc = nn.ModuleList([nn.Sequential(*[Block(width) for _ in range(blocks)]) for _ in range(3)])
        self.down = nn.ModuleList([nn.Conv2d(width, width, 2, stride=2) for _ in range(2)])
        self.fuse = nn.ModuleList([nn.Conv2d(2*width, width, 1) for _ in range(2)])
        self.dec = nn.ModuleList([nn.Sequential(*[Block(width) for _ in range(blocks)]) for _ in range(2)])
        self.out = nn.Conv2d(width, 77, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        rho = torch.tensor([math.exp(-5/t) for t in NOISE_TAU_DAYS[:noise_channels]])
        self.register_buffer('rho', rho[None, :, None, None])

    def init_noise(self, b, h, w, device, generator=None):
        return torch.randn(b, self.noise_channels, h, w, device=device, generator=generator)

    def next_noise(self, xi, generator=None):
        return self.rho*xi+torch.sqrt(1-self.rho**2)*torch.randn(xi.shape, device=xi.device, generator=generator)

    def forward(self, mu, var, latent, forcing, geography, calendar, lead, xi, weight):
        if self.antithetic:
            two = lambda x: torch.cat((x, x))
            g = self._forward(two(mu), two(var), two(latent), two(forcing), geography, two(calendar), two(lead), torch.cat((xi, -xi)), weight)
            r = .5*(g[:len(mu)]-g[len(mu):])
            return r-((r*weight).sum((-2, -1), keepdim=True)/weight.sum((-2, -1), keepdim=True).clamp_min(1e-12))*(weight > 0)
        return self._forward(mu, var, latent, forcing, geography, calendar, lead, xi, weight)

    def _forward(self, mu, var, latent, forcing, geography, calendar, lead, xi, weight):
        """mu, var: (b,77,h,w); latent (b,C,h,w); forcing (b,6,h,w); geography (1,4,h,w);
        calendar (b,2); lead (b,) in pentads; xi (b,K,h,w); weight (77,h,w) area*wet."""
        b, _, h, w = mu.shape
        lf = (lead.float().clamp(max=73)/73)[:, None, None, None].expand(-1, 1, h, w)
        x = torch.cat((mu, var, latent, forcing, geography.expand(b, -1, -1, -1),
                       calendar[:, :, None, None].expand(-1, -1, h, w), lf, xi), 1)
        x0 = self.enc[0](self.inp(x))
        x1 = self.enc[1](self.down[0](F.pad(x0, (0, w % 2, 0, h % 2), mode='replicate')))
        x2 = self.enc[2](self.down[1](F.pad(x1, (0, x1.shape[-1] % 2, 0, x1.shape[-2] % 2), mode='replicate')))
        y1 = self.dec[0](self.fuse[0](torch.cat((x1, F.interpolate(x2, size=x1.shape[-2:], mode='bilinear', align_corners=False)), 1)))
        y0 = self.dec[1](self.fuse[1](torch.cat((x0, F.interpolate(y1, size=(h, w), mode='bilinear', align_corners=False)), 1)))
        r = self.out(y0)
        if self.cap_sigma:
            c = (self.cap_sigma*self.scale)[None, :, None, None]
            r = c*torch.tanh(r/c)
        r = r*(weight > 0)
        mean = (r*weight).sum((-2, -1), keepdim=True)/weight.sum((-2, -1), keepdim=True).clamp_min(1e-12)
        return (r-mean)*(weight > 0)


def fair_crps(x1, x2, y, weight, scale):
    """Two-member fair CRPS per channel, area-weighted, in units of `scale` (77,)."""
    s = scale[None, :, None, None]
    c = ((x1-y).abs()+(x2-y).abs())/(2*s)-(x1-x2).abs()/(2*s)
    return ((c*weight).sum((-2, -1))/weight.sum((-2, -1)).clamp_min(1e-12)).mean()


def pooled(x, weight, k):
    return F.avg_pool2d(x*weight, k, ceil_mode=True)/F.avg_pool2d(weight.expand_as(x), k, ceil_mode=True).clamp_min(1e-12)


def generator_loss(x1, x2, y, weight, scale, prev=None, prev_y=None, pools=(2, 4), w_tend=.5):
    """x1, x2: two samples of x_hat (b,77,h,w); y: truth. prev = (p1, p2) previous samples on
    the same noise paths (detached), prev_y the previous truth; adds CRPS of the step change."""
    parts = dict(crps=fair_crps(x1, x2, y, weight, scale))
    for k in pools:
        wk = F.avg_pool2d(weight[None], k, ceil_mode=True)[0]
        parts[f'crps_pool{k}'] = fair_crps(pooled(x1, weight, k), pooled(x2, weight, k), pooled(y, weight, k), wk, scale)
    if prev is not None:
        parts['crps_tend'] = w_tend*fair_crps(x1-prev[0], x2-prev[1], y-prev_y, weight, scale)
    return sum(parts.values()), {k: float(v.detach()) for k, v in parts.items()}


def regional_variance_loss(r1, r2, mu, y, weight, k=5, channels=None):
    """Second-moment calibration that CRPS lacks: in 9x18 regions (5x5 cells), match the
    batch-mean generated anomaly energy mean(r^2) to the true residual energy (y - mu)^2,
    in log space, per channel."""
    wk = F.avg_pool2d(weight[None], k, ceil_mode=True)[0]
    eg = pooled(.5*(r1.square()+r2.square()), weight, k).mean(0)
    et = pooled((y-mu).square(), weight, k).mean(0)
    d = (torch.log(eg+1e-6)-torch.log(et+1e-6)).square()
    per_channel = (d*wk).sum((-2, -1))/wk.sum((-2, -1)).clamp_min(1e-12)
    return per_channel.mean() if channels is None else per_channel[channels].mean()


def regional_dss_loss(x1, x2, y, weight, scale, k=5, members=2):
    """Dawid-Sebastiani score per channel on 9x18 regions (5x5 cells), batch-averaged.

    DSS = log s2 + e2/s2 is a proper score for the first two moments: it is minimized when
    the ensemble variance equals the squared error of the ensemble mean, so a spread that is
    too small, too large or inflated by rare outliers is penalized. With M members the
    ensemble-mean error includes s2/M of sampling noise, so s2 is compared as (1+1/M)*s2.
    No variance target is specified by hand.
    """
    wk = F.avg_pool2d(weight[None], k, ceil_mode=True)[0]
    s2 = pooled((x1-x2).square()/2, weight, k).mean(0)                     # unbiased member variance
    e2 = pooled((y-(x1+x2)/2).square(), weight, k).mean(0)                 # ensemble-mean error
    eps = (1e-3*scale)[:, None, None]**2
    v = (1+1/members)*s2+eps
    d = torch.log(v)+(e2+eps)/v-torch.log(e2+eps)-1                       # DSS minus its optimum: >= 0, 0 when calibrated
    return ((d*wk).sum((-2, -1))/wk.sum((-2, -1)).clamp_min(1e-12)).mean()
