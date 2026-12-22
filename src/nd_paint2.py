"""Heat-closing decoder, version 2 (2026-12-16 night). Differences from nd_paint.py:
1. neutral placement follows OM4's training-period depth profile (average of the 5-day response to the flux budget and the positive part of the 1975-2013 trend),
   uniform in temperature within a level, instead of uniform in normalized units over all depths (which sent 55% of the heat below 700 m);
   The steady training-mean uptake (3.92 ZJ/yr) follows the trend profile; everything else (5-day swings, the network's own imbalance) follows the 5-day response;
2. below 700 m (levels 10-18) the network's own change has zero global mean per level in temperature and salinity, so it can paint patterns there but cannot move heat
   between layers: a global change below 700 m comes only through the placement. (Version 1 closed only the total: its own changes shifted up to 24 ZJ into the deep in 6 months.)
3. guard: before the heat closure every cell is kept inside its training range widened by 25% on each side (stops the Siberian-shelf blow-up). Heat stays closed."""
import torch
from nd_paint import PaintReadout, PaintModel, TH
import train

# OM4, training years only (scratch shares.py): share of a 5-day flux anomaly by level; trend by level, ZJ/yr
RESPONSE = (.180, .339, .338, .178, .070, .016, 0, 0, .001, .008, 0, 0, 0, 0, 0, 0, 0, 0, 0)      # below 700 m the fit gave +-.01 of noise: set to 0
TREND = (.053, .103, .136, .152, .210, .323, .365, .354, .610, .686, .249, .105, 0, .163, .205, .166, 0, 0, 0)


MEAN_UPTAKE = 3.92/73                                              # ZJ per step, training mean of train.flux_budget
DEEP = 10                                                        # first level of the zero-mean rule (about 700 m)


def shares(a):
    s = torch.tensor(a, dtype=torch.float64); s = (s/s.sum()).clamp_min(1e-5); return s/s.sum()


class PaintModel2(PaintModel):
    readout_increment = True                                     # for the sampling decoder: the running map carries the deterministic fields

    def __init__(self, jepa, readout, lo=None, hi=None):
        super().__init__(jepa, readout)
        hc = self.hc.double(); f = lambda a: (shares(a).to(hc.device)[None, :, None, None]/hc.sum((-2, -1), keepdim=True).clamp_min(1e-30)).float()*float(hc.sum())
        self.register_buffer('fast', f(RESPONSE)); self.register_buffer('slow', f(TREND)); self.register_buffer('vol', (hc/hc.sum((-2, -1), keepdim=True).clamp_min(1e-30)).float()[:, DEEP:])
        z = torch.zeros(77, *hc.shape[-2:], device=hc.device)
        self.close = 1.                                          # 2026-12-17: share of the heat gap the rule fills (1 = HEAT2; trained down to 0 in HEATL: heat learned by the network)
        self.register_buffer('lo', z.clone() if lo is None else lo.to(hc.device)); self.register_buffer('hi', z.clone() if hi is None else hi.to(hc.device))

    @property
    def weight(self): return self.jepa.weight
    @property
    def geography(self): return self.jepa.geography
    @property
    def encoder(self): return self.jepa.encoder

    def step(self, x, e_prev, e_new, fnext, ftarget, phase, x_in=None, ckpt=False):
        b, _, h, w = x.shape
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float(); bud = train.flux_budget(self.jepa, fnext.float(), ftarget.float(), phase).double()
            cal = torch.stack((torch.sin(2*torch.pi*phase/73), torch.cos(2*torch.pi*phase/73), bud.float()/self.bscale), 1)
        cond = torch.cat((e_prev.float(), e_new.float(), fnext.float(), ftarget.float(), self.jepa.geography.expand(b, -1, -1, -1), cal[:, :, None, None].expand(-1, -1, h, w)), 1)
        xi = x if x_in is None else x_in
        d, s = torch.utils.checkpoint.checkpoint(self.readout, xi, cond, use_reentrant=False) if ckpt else self.readout(xi, cond)
        with torch.autocast(device_type=x.device.type, enabled=False):
            new = torch.minimum(torch.maximum(x+self.jepa.delta_scale.float()*d.float()*self.wet, self.lo), self.hi)
            parts = list(new.split((38, DEEP, 19-DEEP, DEEP, 19-DEEP, 1), 1)); old = x.split((38, DEEP, 19-DEEP, DEEP, 19-DEEP, 1), 1)      # u,v | T up | T deep | S up | S deep | zos
            for k in (2, 4): parts[k] = parts[k]-((parts[k]-old[k])*self.vol).sum((-2, -1), keepdim=True)*(self.vol > 0)
            new = torch.cat(parts, 1)
            place = torch.exp(3*torch.tanh(s.float()/3))*(self.hc > 0); gap = bud-(self.heat_of(new)-self.heat_of(x)); add = 0.
            for g, pr in ((torch.full_like(gap, MEAN_UPTAKE), self.slow), (gap-MEAN_UPTAKE, self.fast)):
                p = pr*place; add = add+g.float()[:, None, None, None]*p/(self.hc*p).sum((1, 2, 3), keepdim=True)
            add = add*self.close; new = torch.cat((new[:, :TH.start], new[:, TH]+add, new[:, TH.stop:]), 1)
            self.last_gap = gap.detach(); self.last_gap_grad = gap if self.training else None
            self.last_share = (add.detach()*self.hc).sum((-2, -1)).mean(0)*73       # ZJ/yr the correction put into each level
        return new


def bounds(G, n, margin=.25):
    """per-cell range over the training frames 0..n-1 (GPUFrames), widened by `margin` of the range"""
    lo = hi = None
    for s in range(0, n, 64):
        x = G.get(range(s, min(s+64, n))); a, b = x.amin(0), x.amax(0); lo = a if lo is None else torch.minimum(lo, a); hi = b if hi is None else torch.maximum(hi, b)
    m = margin*(hi-lo); return lo-m, hi+m


def build(jepa, r, device):
    ro = PaintReadout(r['latent_channels'], r['widths'], r['blocks'], heat=True); ro.load_state_dict(r['state_dict'])
    m = PaintModel2(jepa.to(device), ro.to(device), r['lo'], r['hi']).to(device).eval(); m.close = float(r.get('close', 1.)); return m
