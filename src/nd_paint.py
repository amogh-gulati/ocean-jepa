"""Large delta-norm decoder on a frozen JEPA that closes the ocean heat budget and learns WHERE the heat goes (2026-12-16; user's design).

Per 5-day step, with q = per-variable typical 5-day change:
    x'  = x_{t-1} + q * D(e_{t-1}, e_t, x_{t-1}, forcing_{t-1}, forcing_t, geography, season[, budget])
    gap = heat the surface flux put in this step (train.flux_budget: hfds anomaly + training-period uptake) - heat(x') + heat(x_{t-1})
    x_t = x' + gap * exp(s) / sum(heat_capacity * exp(s)),   s = placement map from the same network (19 levels x lat x lon)
so the global heat follows the prescribed flux exactly and the network decides where the missing (or surplus) heat goes.
heat=False: the same network and training without budget input, placement map and regional heat loss (control).
The JEPA latent rollout is untouched: fields never enter the encoder or the predictor.
"""
import torch
from torch import nn
from model import UNet
import train

TH = slice(38, 57)


class PaintReadout(nn.Module):
    def __init__(self, latent_channels, widths=(224, 448, 896), blocks=2, core=(1, 2, 4, 8, 4, 2), heat=True, fields=77):
        super().__init__()
        self.heat = heat
        self.net = UNet(2*latent_channels+fields+6+4+2+1, tuple(widths), blocks, tuple(core))
        self.delta = nn.Conv2d(widths[0], fields, 1); self.place = nn.Conv2d(widths[0], 19, 1)
        for m in (self.delta, self.place): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)      # start: persistence, neutral placement

    def forward(self, x_in, cond):
        h = self.net(torch.cat((x_in, cond), 1))
        return self.delta(h), self.place(h)


class PaintModel(nn.Module):
    """Rollout interface of evaluate/eval_v2split/long_stability: state = (x_{t-1}, x_t, e_{t-1}, e_t)."""
    noise_channels = 0

    def __init__(self, jepa, readout):
        super().__init__(); self.jepa, self.readout = jepa, readout
        self.register_buffer('wet', (jepa.weight[0] > 0).float()[None])
        self.register_buffer('hc', jepa.flux_capacity.float().reshape(1, 19, *jepa.weight.shape[-2:]))     # ZJ per normalized unit
        self.bscale = train.budget_scale(jepa)

    def initialize(self, previous, current):
        return self.jepa.initialize(previous, current)

    def heat_of(self, x):
        return (self.hc.double()*x[:, TH].double()).sum((1, 2, 3))

    def step(self, x, e_prev, e_new, fnext, ftarget, phase, x_in=None, ckpt=False):
        """x (b,77,h,w) float32. x_in: what the network is shown as the previous map (training may blur or hide it)."""
        b, _, h, w = x.shape
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float(); bud = train.flux_budget(self.jepa, fnext.float(), ftarget.float(), phase).double()
            cal = torch.stack((torch.sin(2*torch.pi*phase/73), torch.cos(2*torch.pi*phase/73), (bud.float()/self.bscale if self.readout.heat else 0*phase)), 1)
        cond = torch.cat((e_prev.float(), e_new.float(), fnext.float(), ftarget.float(), self.jepa.geography.expand(b, -1, -1, -1), cal[:, :, None, None].expand(-1, -1, h, w)), 1)
        xi = x if x_in is None else x_in
        d, s = torch.utils.checkpoint.checkpoint(self.readout, xi, cond, use_reentrant=False) if ckpt else self.readout(xi, cond)
        with torch.autocast(device_type=x.device.type, enabled=False):
            new = x+self.jepa.delta_scale.float()*d.float()*self.wet
            if self.readout.heat:
                p = torch.exp(3*torch.tanh(s.float()/3))*(self.hc > 0)
                gap = bud-(self.heat_of(new)-self.heat_of(x))
                add = gap.float()[:, None, None, None]*p/(self.hc*p).sum((1, 2, 3), keepdim=True)
                new = torch.cat((new[:, :TH.start], new[:, TH]+add, new[:, TH.stop:]), 1)
                self.last_gap = gap.detach(); self.last_gap_grad = gap if self.training else None
        return new

    def advance(self, state, fprev, fnext, phase, ftarget=None):
        new = self.jepa.advance(state, fprev, fnext, phase, ftarget)
        return (state[1], self.step(state[1], state[3], new[3], fnext, ftarget, phase), new[2], new[3])


def build(jepa, r, device):
    ro = PaintReadout(r['latent_channels'], r['widths'], r['blocks'], heat=r['heat']); ro.load_state_dict(r['state_dict'])
    return PaintModel(jepa, ro).to(device).eval()
