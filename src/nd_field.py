"""Field-aware normalized-delta readout for a frozen pure JEPA (2026-12-16).

Diagnosis (diag_nd.py): the PJ4ND/VJND readout x_t = x_{t-1} + q*D(e_{t-1}, e_t) is open loop. It never sees the field
it adds to, so its per-step bias integrates (even from TRUE latents the summed field reaches persistence-level error in
~6 months). Samudra-ND is closed loop: its step is a function of its own current state, trained on its own drifted
states. This readout closes the loop in field space only:

    x_t = x_{t-1} + q * D(e_{t-1}, e_t, x_{t-1}, geography),      q = per-channel delta_std (no floor), wet cells only

The JEPA (encoder, predictor) is frozen: fields never enter the encoder or the predictor; the latent rollout is exactly
the JEPA's. D is trained on the JEPA's own free-run latents (train_ndfield.py), with its own running field carried
across training steps (replay-like), on a K-step unrolled loss in normalized-delta units (Samudra-ND's loss).
"""
import torch
from torch import nn
from model import Block


class FieldReadout(nn.Module):
    def __init__(self, latent_channels, width=192, blocks=4, fields=77, geo=4, forcing=0):
        super().__init__()
        self.forcing = forcing          # 2026-12-16: optional forcing input (6 = forcing at t-1 and t); 0 = original readout
        self.net = nn.Sequential(nn.Conv2d(2*latent_channels+fields+geo+forcing, width, 1), *[Block(width, 2**(i % 3)) for i in range(blocks)], nn.Conv2d(width, fields, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)       # start as persistence

    def forward(self, e_prev, e_new, x_prev, geography, f=None):
        parts = [e_prev, e_new, x_prev, geography.expand(len(x_prev), -1, -1, -1)]+([f.to(x_prev.dtype)] if self.forcing else [])
        return self.net(torch.cat(parts, 1))


class FieldModel(nn.Module):
    """Rollout interface of evaluate/eval_v2split/long_stability: state = (x_{t-1}, x_t, e_{t-1}, e_t)."""
    noise_channels = 0

    def __init__(self, jepa, readout):
        super().__init__(); self.jepa, self.readout = jepa, readout
        self.register_buffer('wet', (jepa.weight[0] > 0).float()[None])

    def initialize(self, previous, current):
        return self.jepa.initialize(previous, current)

    def step(self, x, e_prev, e_new, f=None):
        d = self.readout(e_prev, e_new, x, self.jepa.geography, f).float()
        return x.float()+self.jepa.delta_scale.float()*d*self.wet

    def advance(self, state, fprev, fnext, phase, ftarget=None):
        new = self.jepa.advance(state, fprev, fnext, phase, ftarget)        # pure JEPA: fields are not inputs of the predictor
        f = torch.cat((fnext, ftarget), 1) if self.readout.forcing else None
        x = self.step(state[1], state[3], new[3], f)
        return (state[1], x, new[2], new[3])


def load(spec, device):
    """spec = JEPA_CKPT+ndfield:DIR"""
    import json
    from pathlib import Path
    from train_flowdec import load_jepa
    ck, d = spec.split('+ndfield:')
    jepa, _, _, jck = load_jepa(ck, device)
    if not hasattr(jepa, 'delta_scale'):
        raise ValueError('JEPA has no delta_scale buffer')
    r = torch.load(Path(d)/'ndfield.pt', map_location='cpu', weights_only=False)
    if r.get('kind') == 'paint':                                        # 2026-12-16: large heat-closing decoder (nd_paint.py)
        import nd_paint
        return nd_paint.build(jepa, r, device), jck['epoch']
    if r.get('kind') == 'paint2':                                       # 2026-12-16 night: surface-first placement + range guard (nd_paint2.py)
        import nd_paint2
        return nd_paint2.build(jepa, r, device), jck['epoch']
    ro = FieldReadout(r['latent_channels'], r['width'], r['blocks'], forcing=r.get('forcing', 0)); ro.load_state_dict(r['state_dict'])
    return FieldModel(jepa, ro).to(device).eval(), jck['epoch']
