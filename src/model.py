"""Native 1-degree flux-form JEPA, super-general (SG) recipe only.

Port of jepa_middle_holdout_2026-10-15/scripts/model.py with the options SG uses fixed on (P=1, target-time forcing,
anomaly-form heat and salt with the data-derived global heat term, unbounded fluxes and deltas, learned zero-sum
surface heat flux, learned latent mix, learned loss weights) and everything else removed. Two changes for 1 degree:

  * Anchors are the 77 1-deg anomalies themselves (no within-block log variances: nothing finer than 1 deg is
    represented, so there is no decoder).
  * The predictor is a 3-level U-Net (1, 2, 4 deg). Four 3x3 blocks at 1 deg would see only +-4 cells (9 deg) per
    step, less than a Kelvin wave crosses in 5 days (~11 deg); the 4-deg level uses dilated blocks (+-21 cells,
    ~84 deg). Fine levels are narrow, so cost is close to the 4-deg model's.
"""
import copy
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

NA = 77                        # anchors: uo 0-18, vo 19-37, thetao 38-56, so 57-75, zos 76
TH, SO = slice(38, 57), slice(57, 76)


class PeriodicConv(nn.Conv2d):
    """Circular in longitude, replicate at the poles; padding follows the dilation."""
    def forward(self, x):
        p = self.dilation[0]*(self.kernel_size[0]//2)
        x = F.pad(x, (p, p, 0, 0), mode='circular')
        x = F.pad(x, (0, 0, p, p), mode='replicate')
        return super().forward(x)


class Block(nn.Module):
    def __init__(self, width, dilation=1):
        super().__init__()
        self.conv = PeriodicConv(width, width, 3, groups=width, dilation=dilation)
        self.norm = nn.GroupNorm(8, width)
        self.up = nn.Conv2d(width, 2*width, 1)
        self.down = nn.Conv2d(2*width, width, 1)
        self.scale = nn.Parameter(torch.full((1, width, 1, 1), .1))

    def forward(self, x):
        return x+self.scale*self.down(F.gelu(self.up(self.norm(self.conv(x)))))


class UNet(nn.Module):
    """widths (w0, w1, w2) at 1, 2, 4 deg; `blocks` per level on each side; dilated core at 4 deg."""
    def __init__(self, cin, widths, blocks, core_dilations):
        super().__init__()
        w0, w1, w2 = widths
        self.input = nn.Conv2d(cin, w0, 1)
        self.enc0 = nn.Sequential(*[Block(w0) for _ in range(blocks)])
        self.down1 = nn.Conv2d(w0, w1, 2, stride=2)
        self.enc1 = nn.Sequential(*[Block(w1) for _ in range(blocks)])
        self.down2 = nn.Conv2d(w1, w2, 2, stride=2)
        self.core = nn.Sequential(*[Block(w2, d) for d in core_dilations])
        self.up2 = nn.Conv2d(w2, w1, 1)
        self.dec1 = nn.Sequential(*[Block(w1) for _ in range(blocks)])
        self.up1 = nn.Conv2d(w1, w0, 1)
        self.dec0 = nn.Sequential(*[Block(w0) for _ in range(blocks)])

    def forward(self, x):
        x0 = self.enc0(self.input(x))
        x1 = self.enc1(self.down1(x0))
        x2 = self.core(self.down2(x1))
        y1 = self.dec1(x1+self.up2(F.interpolate(x2, scale_factor=2, mode='nearest')))
        return self.dec0(x0+self.up1(F.interpolate(y1, scale_factor=2, mode='nearest')))


def channel_norm(x):
    """Per-pixel layer norm over channels without affine: the latent lives on a fixed-norm shell, so its scale cannot shrink."""
    return F.layer_norm(x.permute(0, 2, 3, 1), x.shape[1:2]).permute(0, 3, 1, 2)


class Encoder(nn.Module):
    def __init__(self, width, channels, blocks=1, norm=False, input_gain=False, delta_input=False):
        super().__init__()
        self.norm = norm
        # delta_input (2026-12-19, IHD): the encoder sees the state AND its last 5-day change (x_t - x_{t-1}) / delta_std (floor .01);
        # callers pass prev (None = zero change, used only for the first frame of a rollout start)
        self.delta_input = delta_input
        if delta_input:
            self.register_buffer('delta_in', torch.ones(1, NA, 1, 1))
        # input_gain (PJ10): per-channel gain on the input fields, filled by NativeJEPA.set_encoder_input_gain
        if input_gain:
            self.register_buffer('input_gain', torch.ones(1, NA, 1, 1))
        self.net = nn.Sequential(nn.Conv2d(2*NA if delta_input else NA, width, 1), *[Block(width, 2**i) for i in range(blocks)], nn.Conv2d(width, channels, 1))

    def forward(self, x, prev=None):
        if self.delta_input:
            d = torch.zeros_like(x) if prev is None else (x-prev.to(x.dtype))*self.delta_in.to(x.dtype)
        x = x*self.input_gain.to(x.dtype) if hasattr(self, 'input_gain') else x
        y = self.net(torch.cat((x, d), 1) if self.delta_input else x)
        return channel_norm(y) if self.norm else y


class SplitEncoder(nn.Module):
    """2026-12-18 (thermo latent, user's design): the general encoder (all 77 fields, per-cell channel norm) gives the first
    channels-k latent channels; a separate encoder that sees ONLY temperature and salinity (inputs in units of their own
    anomaly std, buffer thermo_gain) gives the last k channels, which are never normalized, so the predictor's residual
    update can carry a slow change in them."""
    def __init__(self, width, channels, blocks, norm, input_gain, thermo):
        super().__init__()
        k, tw, tb = thermo['channels'], thermo.get('width', 64), thermo.get('blocks', 2)
        self.general = Encoder(width, channels-k, blocks, norm, input_gain)
        self.thermo = nn.Sequential(nn.Conv2d(38, tw, 1), *[Block(tw, 2**i) for i in range(tb)], nn.Conv2d(tw, k, 1))
        self.register_buffer('thermo_gain', torch.ones(1, 38, 1, 1))
        self.out_channels, self.k = channels, k
        self.thermo_norm = bool(thermo.get('norm', False))      # control (2026-12-18): thermo channels normalized per cell like the general ones

    def thermo_part(self, x):
        return self.thermo(x[:, 38:76]*self.thermo_gain.to(x.dtype))

    def forward(self, x):
        t = self.thermo_part(x).to(x.dtype)
        return torch.cat((self.general(x), channel_norm(t) if self.thermo_norm else t), 1)


class NativeJEPA(nn.Module):
    def __init__(self, cfg, scale, weight, geography):
        super().__init__()
        ch = cfg['embedding_channels']
        self.latent_norm = bool(cfg.get('latent_norm', False))
        # PJ10 (2026-11-19, lessons of the normalized-delta Samudra runs carried into the pure JEPA; all off by default):
        #   cfg['encoder_input_scale'] == 'anomaly_std': the encoder and teacher see every field in units of its own
        #     anomaly std. The cached anchors are anomalies / TOTAL std, so temperature and salinity anomalies (0.02-0.11)
        #     were ~10x smaller than velocity anomalies (0.5-0.8) at the encoder input.
        #   cfg['latent_metric'] = {shrink, decay, power}: the latent error is measured in the metric that whitens the
        #     teacher's one-step latent increments (covariance inc_cov, tracked by EMA), and the predictor's update is
        #     e + inc_sqrt @ head, so the head predicts unit-variance increments in every latent direction (the latent
        #     form of x + q*d with a per-channel-equal loss). Slow latent directions then count as much as fast ones.
        #   cfg['decoder_fp32'], cfg['skip_rollout_decode']: readout in float32; no decoding inside training rollouts.
        self.thermo_cfg = cfg.get('thermo_latent'); self.thermo_k = int(self.thermo_cfg['channels']) if self.thermo_cfg else 0
        if self.thermo_k:
            self.encoder = SplitEncoder(cfg['encoder_width'], ch, cfg.get('encoder_blocks', 1), self.latent_norm, cfg.get('encoder_input_scale') == 'anomaly_std', self.thermo_cfg)
            dt = self.thermo_cfg.get('decoder_width', 96)
            # auxiliary readout of T and S from the thermo channels alone (trained through the ONLINE encoder, so it makes
            # those channels carry temperature and salinity); not used for the forecast fields
            self.thermo_decoder = nn.Sequential(nn.Conv2d(self.thermo_k, dt, 1), *[Block(dt, 2**(i % 3)) for i in range(self.thermo_cfg.get('decoder_blocks', 2))], nn.Conv2d(dt, 38, 1))
        else:
            self.encoder = Encoder(cfg['encoder_width'], ch, cfg.get('encoder_blocks', 1), self.latent_norm, cfg.get('encoder_input_scale') == 'anomaly_std', bool(cfg.get('delta_input')))
        self.latent_metric = cfg.get('latent_metric')
        if self.latent_metric:
            self.register_buffer('inc_cov', torch.eye(ch, dtype=torch.float64))
            self.register_buffer('inc_sqrt', .25*torch.eye(ch))
            self.register_buffer('inc_isqrt', torch.eye(ch))
            self.register_buffer('inc_updates', torch.zeros((), dtype=torch.long))
        self.decoder_fp32 = bool(cfg.get('decoder_fp32', False))
        self.skip_rollout_decode = bool(cfg.get('skip_rollout_decode', False))
        self.teacher = copy.deepcopy(self.encoder).requires_grad_(False)
        # context: two anchor histories, two embeddings, forcing at t-2, t-1 and the target time t, geography, calendar
        cin = 2*NA+2*ch+9+4+2
        # cfg['pure_jepa'] (ablation N1PJ): the rollout lives in the latent only. The predictor sees the two latents,
        # forcing, geography and calendar (no fields); the only dynamics loss is the latent against the EMA teacher
        # (+ VICReg). Fields come from a readout decoder trained on DETACHED teacher latents of true states, so it never
        # shapes the representation; state[1] holds the decoded fields so evaluation code is unchanged. No conservation.
        self.pure = bool(cfg.get('pure_jepa', False))
        self.readout_increment = False
        self.residual_ts = None
        self.physics_through_frozen_decoder = bool(cfg.get('physics_through_frozen_decoder', False))
        if self.pure:
            cin = 2*ch+9+4+2
            dw = cfg.get('decoder_width', cfg['encoder_width'])
            # cfg['readout_increment'] (PJ4ND): the readout decodes the normalized one-step CHANGE of the fields from the
            # latent pair (e_prev, e_new); fields are the running sum x_t = x_{t-1} + delta_scale*decoder(.), started from
            # the true frame (Samudra-style normalized-delta residual head, applied to the pure JEPA's readout).
            self.readout_increment = bool(cfg.get('readout_increment', False))
            assert not (self.readout_increment and self.physics_through_frozen_decoder)
            self.decoder = nn.Sequential(nn.Conv2d(2*ch if self.readout_increment else ch, dw, 1), *[Block(dw, 2**(i % 3)) for i in range(cfg.get('decoder_blocks', 2))], nn.Conv2d(dw, NA, 1))
            # cfg['residual_ts'] (2026-12-19, RESIH): CLOSED-LOOP residual T and S trained jointly with the JEPA. T/S (38 channels) are carried
            # as fields: x_t = x_{t-1} + delta_scale * ts_head(e_prev, e_new, x_{t-1}, forcing, geography, calendar) (normalized delta,
            # but the head sees the field it adds to). The predictor also sees the carried T/S, so the latent dynamics have a persistent
            # heat/salt memory. Other fields still come from the readout of the latent. Last layer zero-init = persistence at start.
            self.residual_ts = cfg.get('residual_ts')
            if self.residual_ts:
                tw = self.residual_ts.get('width', 128)
                self.ts_head = nn.Sequential(nn.Conv2d(2*ch+38+9+4+2, tw, 1), *[Block(tw, 2**(i % 3)) for i in range(self.residual_ts.get('blocks', 4))], nn.Conv2d(tw, 38, 1))
                nn.init.zeros_(self.ts_head[-1].weight); nn.init.zeros_(self.ts_head[-1].bias)
                cin += 38
        # cfg['noise_channels'] (default 0 = deterministic N1): stochastic predictor. Half the channels are white noise
        # at 1 deg, half are 4-deg noise upsampled bilinearly; both are AR(1) in time with a `noise_tau_days` e-folding
        # (default 30) and carried in the rollout state as state[4]. The noise enters only the predictor input, so the
        # heat and salt updates stay exactly conservative in every member.
        self.noise_channels = int(cfg.get('noise_channels', 0))
        self.noise_rho = float(np.exp(-5./cfg.get('noise_tau_days', 30.)))
        cin += self.noise_channels
        # cfg['noise_gain_init'] (optional): learnable per-channel gain on the noise input, started small so the predictor
        # must earn its ensemble spread (PJ7 started over-dispersed: spread/error ~1.8)
        if cfg.get('noise_gain_init'):
            self.log_noise_gain = nn.Parameter(torch.full((self.noise_channels,), float(np.log(cfg['noise_gain_init']))))
        self.predictor = UNet(cin, cfg['widths'], cfg['blocks_per_level'], cfg['core_dilations'])
        w0 = cfg['widths'][0]
        self.anchor_head = nn.Conv2d(w0, NA, 1)
        self.embedding_head = nn.Conv2d(w0, ch, 1)
        self.flux_head = nn.Conv2d(w0, 3*19, 1)                 # heat through east, north, down faces (ZJ / data scale)
        self.salt_head = nn.Conv2d(w0, 3*19+1, 1)               # salt faces + surface salt flux
        self.surface_flux_head = nn.Conv2d(w0, 1, 1)            # learned zero-global-sum surface heat flux correction
        for h in (self.anchor_head, self.embedding_head, self.flux_head, self.salt_head, self.surface_flux_head):
            nn.init.zeros_(h.weight); nn.init.zeros_(h.bias)
        # cfg['absolute_predictor'] (2026-12-15): the predictor outputs the next latent itself, e_new = norm(head(hidden)),
        # instead of the residual e + increment(head(hidden)). Its head keeps PyTorch's default init (a zero head would
        # make every first prediction the zero latent).
        self.absolute_predictor = bool(cfg.get('absolute_predictor', False))
        if self.absolute_predictor:
            assert self.pure and cfg.get('latent_norm', False) and not cfg.get('latent_metric'), 'absolute predictor: pure JEPA with latent_norm only'
            self.embedding_head.reset_parameters()
        self.global_head = nn.Sequential(nn.Linear(2*NA+6+2, 128), nn.GELU(), nn.Linear(128, NA))
        nn.init.zeros_(self.global_head[-1].weight); nn.init.zeros_(self.global_head[-1].bias)
        self.register_buffer('delta_scale', torch.as_tensor(scale)[None, :, None, None])
        self.delta_input = bool(cfg.get('delta_input'))
        if self.delta_input:
            for m_ in (self.encoder, self.teacher):
                m_.delta_in.copy_(1/self.delta_scale.clamp_min(.01))
        self.register_buffer('weight', torch.as_tensor(weight)[None])
        self.register_buffer('geography', torch.as_tensor(geography)[None])
        hgt, wid = geography.shape[-2:]
        for name, shape in (('flux_capacity', (19, hgt, wid)), ('flux_scale', (3, 19, hgt, wid)), ('flux_open', (3, 19, hgt, wid)),
                            ('flux_area', (hgt, wid)), ('flux_hfds_clim', (73, hgt, wid)), ('flux_residual', (73,)),
                            ('flux_clim_heat', (73, 19, hgt, wid)), ('flux_hfds_std', ()), ('flux_std', (19,)),
                            ('salt_capacity', (19, hgt, wid)), ('salt_scale', (3, 19, hgt, wid)), ('salt_surface_scale', (hgt, wid)),
                            ('salt_std', (19,))):
            self.register_buffer(name, torch.zeros(shape))
        self.latent_mix_logit = nn.Parameter(torch.tensor(-2.944439))          # sigmoid -> 0.05 at start
        self.loss_log_var = nn.Parameter(torch.zeros(len(cfg['learned_loss_weights'])))
        self.target_forcing = True
        # cfg['conservation'] (default True): thetao/so change only through conservative face fluxes + surface fluxes.
        # False (ablation N1NC): they take the ordinary per-cell anchor_head update like every other field; the flux
        # tables are still built (layer heat/salt losses and the scorecard use the cell capacities).
        self.conservation = bool(cfg.get('conservation', True)) and not self.pure

    def set_encoder_input_gain(self, gain):
        for enc in (self.encoder, self.teacher):
            enc.input_gain.copy_(torch.as_tensor(gain, dtype=torch.float32).view(1, NA, 1, 1))

    @torch.no_grad()
    def update_latent_metric(self, cov):
        """EMA of the teacher's one-step latent-increment covariance, then inc_sqrt = C^(1/2) (predictor update) and
        inc_isqrt = c*C^(-power/2) (loss), with C = cov + shrink*mean_eigenvalue*I and c set so that a one-step teacher
        increment has mean square 1 per channel in the loss metric."""
        m = self.latent_metric
        cov = cov.double(); cov = .5*(cov+cov.T)
        if int(self.inc_updates) == 0:
            self.inc_cov.copy_(cov)
        else:
            self.inc_cov.lerp_(cov, 1-m.get('decay', .99))
        self.inc_updates += 1
        lam, vec = torch.linalg.eigh(self.inc_cov)
        lam = lam.clamp_min(0); floor = m.get('shrink', 1e-2)*lam.mean()
        p = m.get('power', 1.)
        wgt = (lam+floor)**(-p)
        wgt = wgt/((wgt*lam).mean().clamp_min(1e-30))
        self.inc_sqrt.copy_(((vec*(lam+floor).sqrt())@vec.T).float())
        self.inc_isqrt.copy_(((vec*wgt.sqrt())@vec.T).float())

    def increment(self, d):
        """Predictor head output -> latent increment."""
        if self.latent_metric:
            return self.metric_apply(d, self.inc_sqrt)
        return .25*d

    @staticmethod
    def metric_apply(x, matrix):
        """Channel-mixing by a (c, c) matrix in float32 even under autocast: slow directions are small differences of
        channels, which bfloat16 (8 significant bits) cannot resolve."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            return F.conv2d(x.float(), matrix[:, :, None, None])

    def decode(self, z, params=None):
        call = (lambda x: self.decoder(x)) if params is None else (lambda x: torch.func.functional_call(self.decoder, params, (x,)))
        if self.decoder_fp32:
            with torch.autocast(device_type=z.device.type, enabled=False):
                return call(z.float())
        return call(z)

    def means(self, a):
        return (a*self.weight).sum((-2, -1))/self.weight.sum((-2, -1)).clamp_min(1e-8)

    def initialize(self, previous, current):
        state = (previous, current, self.encoder(previous), self.encoder(current, previous)) if self.delta_input else (previous, current, self.encoder(previous), self.encoder(current))
        return state+(self.fresh_noise(current),) if self.noise_channels else state

    def fresh_noise(self, like):
        """Unit-variance noise (b, noise_channels, h, w): half 1-deg white, half 4-deg white upsampled bilinearly."""
        b, _, h, w = like.shape
        k1 = self.noise_channels//2; k4 = self.noise_channels-k1
        fine = torch.randn(b, k1, h, w, device=like.device)
        coarse = F.interpolate(torch.randn(b, k4, h//4, w//4, device=like.device), size=(h, w), mode='bilinear', align_corners=False)
        coarse = coarse/coarse.std((-2, -1), keepdim=True).clamp_min(1e-6)
        # diagnostic: JEPA_ZERO_NOISE=1 runs a stochastic model with its noise input switched off (deterministic mean path)
        return torch.cat((fine, coarse), 1)*(0. if os.environ.get('JEPA_ZERO_NOISE') else 1.)

    def noise_input(self, xi):
        g = getattr(self, 'log_noise_gain', None)
        return xi if g is None else xi*g.exp()[None, :, None, None]

    def predict(self, state, fprev, fnext, phase, ftarget):
        """One 5-day step to the target time; returns (anchors, embedding) with a singleton frame axis."""
        ap, a, ep, e = state[:4]
        b, _, h, w = a.shape
        calendar = torch.stack((torch.sin(2*torch.pi*phase/73), torch.cos(2*torch.pi*phase/73)), 1)
        f = torch.cat((fprev, fnext), 1)
        fields = ((a[:, 38:76],) if self.residual_ts else ()) if self.pure else (ap, a)
        context = torch.cat(fields+(ep, e, f, ftarget, self.geography.expand(b, -1, -1, -1), calendar[:, :, None, None].expand(-1, -1, h, w))
                            + ((self.noise_input(state[4]).to(a.dtype),) if self.noise_channels else ()), 1)
        hidden = self.predictor(context)
        if self.pure:
            enew = self.embedding_head(hidden) if self.absolute_predictor else e+self.increment(self.embedding_head(hidden))
            if self.latent_norm:
                enew = torch.cat((channel_norm(enew[:, :-self.thermo_k]), channel_norm(enew[:, -self.thermo_k:]) if self.thermo_cfg.get('norm') else enew[:, -self.thermo_k:]), 1) if self.thermo_k else channel_norm(enew)
            if self.residual_ts:
                frozen = {n: q.detach() for n, q in self.decoder.named_parameters()} if (self.training and self.physics_through_frozen_decoder) else None
                dec = self.decode(enew, frozen).float()
                tin = torch.cat((e, enew.to(e.dtype), a[:, 38:76].to(e.dtype), f, ftarget, self.geography.expand(b, -1, -1, -1), calendar[:, :, None, None].expand(-1, -1, h, w)), 1)
                wet = (self.weight[:, 38:76] > 0).float()
                # float32 running sum: deep increments (~1e-3) would be lost in bfloat16
                ts = a[:, 38:76].float()+self.delta_scale[:, 38:76].float()*self.ts_head(tin).float()*wet
                return torch.cat((dec[:, :38], ts, dec[:, 76:]), 1)[:, None], enew[:, None]
            if self.training and self.physics_through_frozen_decoder:
                # physics losses on the decoded rollout shape the latent dynamics only; the readout is fit by the readout loss alone
                frozen = {n: q.detach() for n, q in self.decoder.named_parameters()}
                return self.decode(enew, frozen)[:, None], enew[:, None]
            if self.training and self.skip_rollout_decode:
                return torch.zeros_like(a)[:, None], enew[:, None]       # fields are not needed by any pure-JEPA training loss
            if self.readout_increment:
                # float32 running sum: deep increments (~1e-3) would be lost in bfloat16
                return (a.float()+self.delta_scale*self.decoder(torch.cat((e, enew), 1)).float())[:, None], enew[:, None]
            return self.decode(enew)[:, None], enew[:, None]
        delta = self.anchor_head(hidden)*self.delta_scale
        fw = self.weight[:, :1]
        forcing_mean = (f*fw).sum((-2, -1))/fw.sum((-2, -1)).clamp_min(1e-8)
        gdelta = self.global_head(torch.cat((self.means(ap), self.means(a), forcing_mean, calendar), 1))*self.delta_scale.flatten()[None]
        delta = delta-self.means(delta)[:, :, None, None]+gdelta[:, :, None, None]
        anew = a+delta
        if self.conservation:
            anew = torch.cat((anew[:, :38], a[:, TH]+self.flux_delta(hidden, fnext, phase, ftarget), a[:, SO]+self.salt_delta(hidden), anew[:, 76:]), 1)
        latent = e+.25*self.embedding_head(hidden)
        g = torch.sigmoid(self.latent_mix_logit)
        enew = (1-g)*latent+g*self.encoder(anew)
        return anew[:, None], enew[:, None]

    def flux_global_imbalance(self, p_from, p_to, seconds):
        """Global-mean W/m2 of the training climatology's surface flux minus its own heat change over the step (the
        training period's mean heat uptake not carried by hfds anomalies), added back uniformly by area."""
        A = self.flux_area
        surf = ((self.flux_hfds_clim[p_from]+self.flux_residual[p_to][:, None, None])*A).sum((-2, -1))
        dclim = (self.flux_clim_heat[p_to]-self.flux_clim_heat[p_from]).sum((1, 2, 3))/(seconds*1e-21)
        return (surf-dclim)/A.sum()

    @staticmethod
    def divergence(flux):
        """Net inflow per cell from (b,3,19,h,w) east/north/down face fluxes; periodic east, closed north row/bottom."""
        fx, fy, fz = flux[:, 0], flux[:, 1], flux[:, 2]
        net = torch.roll(fx, 1, -1)-fx
        net = net+torch.cat((torch.zeros_like(fy[..., :1, :]), fy[..., :-1, :]), -2)-fy
        return net+torch.cat((torch.zeros_like(fz[:, :1]), fz[:, :-1]), 1)-fz

    def flux_delta(self, hidden, fnext, phase, ftarget):
        """thetao anomaly-anchor change (b,19,h,w): conservative face fluxes (ZJ) plus surface heat into the top level
        (mean hfds anomaly of the two pentads spanned + learned zero-sum correction + global uptake term)."""
        flux = self.flux_head(hidden).unflatten(1, (3, 19))*self.flux_scale*self.flux_open
        self.last_flux = flux.detach()
        net = self.divergence(flux)
        anom = .5*(fnext[:, 2]+ftarget[:, 2])*self.flux_hfds_std
        A = self.flux_area
        corr = self.surface_flux_head(hidden)[:, 0]*self.flux_hfds_std
        corr = (corr-(corr*A).sum((-2, -1), keepdim=True)/A.sum())*(A > 0)
        p_prev = (phase.long()-1) % 73
        seconds = torch.full_like(phase, 5*86400.)
        w_m2 = anom+corr+self.flux_global_imbalance(p_prev, phase.long() % 73, seconds)[:, None, None]
        heat = net.clone()
        heat[:, 0] = heat[:, 0]+w_m2*A*5*86400.*1e-21
        cap = self.flux_capacity
        return torch.where(cap > 0, heat/cap.clamp_min(1e-30), torch.zeros_like(heat))

    def salt_delta(self, hidden):
        """so anomaly-anchor change (b,19,h,w): face fluxes plus a surface salt flux with exactly zero global sum."""
        raw = self.salt_head(hidden)
        flux = raw[:, :57].unflatten(1, (3, 19))*self.salt_scale*self.flux_open
        change = self.divergence(flux)
        w = self.salt_surface_scale
        surf = raw[:, 57]*w
        surf = surf-w*(surf.sum((-2, -1), keepdim=True)/w.sum())
        change = change.clone(); change[:, 0] = change[:, 0]+surf
        cap = self.salt_capacity
        return torch.where(cap > 0, change/cap.clamp_min(1e-30), torch.zeros_like(change))

    def set_flux_tables(self, tables):
        for k, v in tables.items():
            if hasattr(self, k):
                getattr(self, k).copy_(torch.as_tensor(v, dtype=torch.float32))

    def feedback(self, state, anchors, embeddings):
        new = (state[1], anchors[:, 0], state[3], embeddings[:, 0])
        if not self.noise_channels:
            return new
        r = self.noise_rho
        return new+(r*state[4]+(1-r*r)**.5*self.fresh_noise(state[4]),)

    def advance(self, state, fprev, fnext, phase, ftarget=None):
        anchors, embeddings = self.predict(state, fprev, fnext, phase, ftarget)
        return self.feedback(state, anchors, embeddings)

    @torch.no_grad()
    def update_teacher(self, decay):
        for t, s in zip(self.teacher.parameters(), self.encoder.parameters()):
            t.lerp_(s, 1-decay)


def regularizer(emb):
    """VICReg-style anti-collapse: per-location temporal std >= 0.1, decorrelated channels (as the 4-deg SG)."""
    temporal_std = torch.sqrt(emb.float().var(dim=0, unbiased=False)+1e-4).mean((1, 2))
    variance = F.relu(.1-temporal_std).mean()
    features = emb.float().permute(0, 2, 3, 1).reshape(-1, emb.shape[1])[::16]
    features = features-features.mean(0)
    cov = features.T@features/max(len(features)-1, 1)
    offdiag = cov-torch.diag_embed(torch.diagonal(cov))
    return variance, offdiag.square().mean(), temporal_std.mean()


def geometry(meta, geo):
    """delta scales (77,), wet-area weights (77,h,w), geography (4,h,w) at native 1 deg."""
    weight = (geo['mask']*geo['area'][None]).astype(np.float32)
    la, lo = np.meshgrid(np.deg2rad(geo['lat']), np.deg2rad(geo['lon']), indexing='ij')
    geography = np.stack((np.sin(la), np.cos(la), np.sin(lo), np.cos(lo))).astype(np.float32)
    scale = np.array([meta['stats'][n]['delta_std'] for n in meta['variables']], dtype=np.float32)
    return scale, weight, geography
