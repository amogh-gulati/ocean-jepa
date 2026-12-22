"""Train the native 1-degree JEPA with the super-general (SG) recipe; select on the free 2013-10 .. 2014-10 year.

Port of jepa_middle_holdout_2026-10-15/scripts/train.py restricted to what SG uses: one stage from scratch, 36-step
(6-month) free-rollout windows with backprop through every step (per-step gradient checkpointing), uniform lead
weighting, learned (uncertainty) loss weights, fixed VICReg anti-collapse terms, EMA teacher, grad clip 1, cosine
LR. No sub-cell variance, so no regional-energy loss and no decoder.

Optional (configs N1S*): cfg['members'] > 1 trains a stochastic model (model noise_channels > 0): every window is run
`members` times with independent noise and every loss becomes the fair CRPS of the members against the target
(anchors, embeddings, first-step tendency, per-level global heat/salt content). cfg['replay'] adds a one-year replay
buffer: each rank keeps `buffer_size` detached model states, each window from the buffer is a free-run state
`lead` steps past its truth start, trained against truth like any window, then advanced `advance_steps` and stored
back; at `lead_cap_steps` the entry restarts from truth. Each rank's batch is truth windows plus `windows_per_rank`
replay windows.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.utils.checkpoint
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from model import NativeJEPA, geometry, regularizer, TH, SO

C = Path(__file__).resolve().parents[1]
CACHE = C/'cache'


def contiguous_starts(indices, before, after):
    """Indices t with every frame t-before .. t+after in `indices`."""
    indices = np.asarray(indices, dtype=np.int64)
    member = np.zeros(int(indices.max())+after+2, dtype=bool); member[indices] = True
    return np.asarray([t for t in indices if t-before >= 0 and member[t-before:t+after+1].all()], dtype=np.int64)


class Windows(Dataset):
    def __init__(self, indices, leads):
        self.a = np.load(CACHE/'anchors.npy', mmap_mode='r')
        self.f = np.load(CACHE/'forcing.npy', mmap_mode='r')
        self.phase = np.load(CACHE/'geometry.npz')['phase']
        self.starts = contiguous_starts(indices, 1, leads)
        self.leads = leads

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        sl = slice(self.starts[i]-1, self.starts[i]+self.leads+1)
        return self.a[sl].astype(np.float32), self.f[sl].astype(np.float32), self.phase[sl].astype(np.float32)


def increment_cov(model, z, stride=1):
    """(c, c) float64 area-weighted second moment of one-step teacher latent increments. z (b, n, c, h, w): teacher
    latents of n consecutive true frames; every `stride`-th adjacent pair is used."""
    d = (z[:, 1::stride]-z[:, :-1:stride]).float().flatten(0, 1)
    w = model.weight[:, :1]
    with torch.autocast(device_type=d.device.type, enabled=False):          # float32 sums, not bfloat16
        return (torch.einsum('nchw,ndhw->cd', d*w, d).double()/(len(d)*w.sum().double()))


def weighted_loss(model, p, t, floor=.01):
    square = ((p-t)/model.delta_scale.clamp_min(floor)).square()
    return ((square*model.weight).sum((-2, -1))/model.weight.sum((-2, -1)).clamp_min(1e-8)).mean()


def crps(x, t, members):
    """Fair CRPS per element of `members` stacked samples x (members*b, ...) against t (b, ...)."""
    x = x.unflatten(0, (members, -1))
    skill = (x-t[None]).abs().mean(0)
    spread = sum((x[i]-x[j]).abs() for i in range(members) for j in range(i+1, members))/(members*(members-1))
    return skill-spread


def weighted_crps(model, p, t, members):
    c = crps(p/model.delta_scale.clamp_min(.01), t/model.delta_scale.clamp_min(.01), members)
    return ((c*model.weight).sum((-2, -1))/model.weight.sum((-2, -1)).clamp_min(1e-8)).mean()


def content_coef(model, kind):
    """(19,h,w) global content per unit anchor: heat ZJ (flux_capacity), salt psu*1e15 m3 (volume * so std)."""
    if kind == 'heat':
        return model.flux_capacity
    return model.salt_capacity*1e-3            # salt_capacity = V*std*1e-12 -> V*std*1e-15


def layer_content_scale(model, kind):
    """Per-level (19,) temporal std over training frames of each level's global content anomaly (cfg 'data')."""
    key = f'_layer_scale_{kind}'
    if getattr(model, key, None) is None:
        meta = json.loads((CACHE/'prepared.json').read_text())
        a = np.load(CACHE/'anchors.npy', mmap_mode='r'); idx = np.asarray(meta['train_indices'])[::7]
        coef = content_coef(model, kind).double().cpu().numpy()
        sl = TH if kind == 'heat' else SO
        x = np.stack([(np.asarray(a[t, sl], dtype=np.float64)*coef).sum((-2, -1)) for t in idx])
        setattr(model, key, torch.tensor(x.std(0), dtype=torch.float32, device=model.flux_capacity.device).clamp_min(1e-6))
    return getattr(model, key)


def flux_budget(model, fnext, ftarget, phase):
    """(b,) ZJ the surface puts into the ocean anomaly over one step, exactly as N1's flux_delta counts it: mean hfds anomaly
    of the two pentads spanned plus the training-period global uptake term (face fluxes and the learned zero-sum surface
    correction add nothing globally)."""
    A, sec = model.flux_area, 5*86400.
    anom = (.5*(fnext[:, 2]+ftarget[:, 2]).float()*model.flux_hfds_std*A).sum((-2, -1))
    imbalance = model.flux_global_imbalance((phase.long()-1) % 73, phase.long() % 73, torch.full_like(phase, sec))*A.sum()
    return (anom+imbalance)*sec*1e-21


def budget_scale(model):
    """Temporal std over training steps of flux_budget (ZJ per step): the unit of the heat_budget loss."""
    if getattr(model, '_budget_scale', None) is None:
        meta = json.loads((CACHE/'prepared.json').read_text())
        f = np.load(CACHE/'forcing.npy', mmap_mode='r'); ph = np.load(CACHE/'geometry.npz')['phase']
        idx = np.asarray(meta['train_indices'])[1::7]; dev = model.flux_area.device
        T = lambda x: torch.tensor(np.asarray(x, dtype=np.float32), device=dev)
        with torch.no_grad():
            x = torch.cat([flux_budget(model, T(f[i-1]), T(f[i]), T(ph[i])) for i in np.array_split(idx, 32)])
        model._budget_scale = float(x.std().clamp_min(1e-6))
    return model._budget_scale


def scale_bands(model, x, pools):
    """Split x (b, c, h, w) into nested scale bands, finest first: x minus its `pools[0]`-degree block means, the
    difference of successive block means, and last the coarsest block means. Block means are wet-area weighted, so the
    bands are orthogonal under the area-weighted mean and their mean squares add up to that of x."""
    w = model.weight[:, :1]
    out, prev = [], x
    for n in pools:
        den = F.avg_pool2d(w, n)
        m = torch.where(den > 0, F.avg_pool2d(x*w, n)/den.clamp_min(1e-30), torch.zeros_like(den))
        m = F.interpolate(m, scale_factor=n, mode='nearest')
        out.append(prev-m); prev = m
    return out+[prev]


def objective(model, a, f, phase, cfg, training, replay_state=None, keep_step=None, replay_lead=None):
    """Windows a (b, steps+2, ...). The first b - len(replay_state) rows start from truth (frames 0, 1); the rest start
    from the given detached model states (whose frames 0, 1 are only the truth at the same dates). Returns
    (total, parts, kept) where kept = the replay rows' state after `keep_step` steps (member 0, detached)."""
    members = cfg.get('members', 1)
    nr = 0 if replay_state is None else replay_state[0].shape[0]
    nt = a.shape[0]-nr
    if nt:
        state = model.initialize(a[:nt, 0], a[:nt, 1])[:4]
        if nr:
            state = tuple(torch.cat((x, r.to(x.dtype)), 0) for x, r in zip(state, replay_state))
    else:
        state = tuple(replay_state)
    steps = a.shape[1]-2
    learned = cfg['learned_loss_weights']
    losses = {k: torch.zeros((), device=a.device) for k in ('anchor', 'embedding', 'tendency', 'layer_heat', 'layer_salt', 'variance', 'covariance', 'readout',
                                                            'heat_budget', 'heat_response', 'thermo', 'thermo_recon', 'ts_rollout', 'init_heat')}
    with torch.no_grad():
        if model.delta_input:
            targets = torch.cat([model.teacher(x, q) for x, q in zip(a[:, 2:].flatten(0, 1).split(16), a[:, 1:-1].flatten(0, 1).split(16))]).unflatten(0, a[:, 2:].shape[:2])
        else:
            targets = torch.cat([model.teacher(x) for x in a[:, 2:].flatten(0, 1).split(16)]).unflatten(0, a[:, 2:].shape[:2])
    hs, ss = layer_content_scale(model, 'heat'), layer_content_scale(model, 'salt')
    hc, sc = content_coef(model, 'heat'), content_coef(model, 'salt')
    std = torch.zeros((), device=a.device)
    b = a.shape[0]
    if members > 1:
        state = tuple(x.repeat(members, *[1]*(x.dim()-1)) for x in state)
    if model.noise_channels:
        state = state+(model.fresh_noise(state[1]),)
    f, phase = (x.repeat(members, *[1]*(x.dim()-1)) for x in (f, phase))
    spread_num = spread_den = 0.
    # PJ9 heat terms (pure JEPA, decoded through the frozen decoder). heat_budget: every step's decoded total heat change
    # equals the surface budget N1 integrates exactly. heat_response (cfg['heat_response']): the first `rows` truth rows
    # are run a second time with hfds shifted by a uniform dF (|dF| in [min, max] W/m2, random sign) on every wet cell for
    # the whole window; the perturbed-minus-control decoded heat after k+1 steps must equal (k+1)*dF*area*5 d. No truth
    # is needed for that term, and the perturbed rows take no other loss.
    heat_terms = bool(cfg['loss_weights'].get('heat_budget') or cfg['loss_weights'].get('heat_response') or cfg['loss_weights'].get('init_heat')) and model.pure and training
    hr, npert = cfg.get('heat_response'), 0
    if heat_terms and hr:
        assert members == 1 and not model.noise_channels
        npert = min(hr['rows'], nt)
        mag = torch.rand(npert, device=a.device)*(hr['max_w_m2']-hr['min_w_m2'])+hr['min_w_m2']
        dF = mag*torch.where(torch.rand(npert, device=a.device) < .5, -1., 1.)
        bump = torch.zeros_like(f[:npert]); bump[:, :, 2] = (dF/model.flux_hfds_std)[:, None, None, None]*(model.flux_area > 0)
        state = tuple(torch.cat((x, x[:npert]), 0) for x in state)
        f, phase = torch.cat((f, f[:npert]+bump)), torch.cat((phase, phase[:npert]))
        per_step = float(model.flux_area.sum())*5*86400*1e-21                  # ZJ per step per W/m2
    # init_heat (cfg['init_heat'], 2026-12-19): the first `rows` truth rows are run once more from a WARMED or COOLED start
    # (levels < `levels`, amplitude |dT| in [min_c, max_c] C, random sign, times a smooth random large-scale pattern
    # 1 + pattern*noise, noise = 4x8 white noise upsampled). Same forcing, so the perturbed-minus-control decoded TOTAL heat
    # (all depths) must stay equal to the heat added at the start, at every step. Only the total is checked: where the heat
    # goes is left to the dynamics learned from data. The perturbed rows take no other loss.
    ih, npi = cfg.get('init_heat'), 0
    if heat_terms and ih:
        assert members == 1 and not model.noise_channels
        npi = min(ih['rows'], nt)
        if getattr(model, '_t_std', None) is None:
            meta_ = json.loads((CACHE/'prepared.json').read_text())
            model._t_std = torch.tensor([meta_['stats'][v]['std'] for v in meta_['variables'][38:57]], device=a.device, dtype=torch.float32)
        L = ih['levels']; hh, ww = a.shape[-2:]
        amp = (torch.rand(npi, device=a.device)*(ih['max_c']-ih['min_c'])+ih['min_c'])*torch.where(torch.rand(npi, device=a.device) < .5, -1., 1.)
        nz = F.interpolate(torch.randn(npi, 1, 4, 8, device=a.device), size=(hh, ww), mode='bilinear', align_corners=False)
        pat = (1+ih.get('pattern', .5)*nz/nz.std((-2, -1), keepdim=True).clamp_min(1e-6)).clamp_min(0)
        dx = torch.zeros_like(a[:npi, 0], dtype=torch.float32)
        dx[:, 38:38+L] = amp[:, None, None, None]*pat/model._t_std[:L, None, None]*(model.weight[0, 38:38+L] > 0)
        added = (content_coef(model, 'heat')*dx[:, TH]).sum((1, 2, 3))            # ZJ put in at the start
        ist = model.initialize((a[:npi, 0].float()+dx).to(a.dtype), (a[:npi, 1].float()+dx).to(a.dtype))[:4]
        state = tuple(torch.cat((x, y.to(x.dtype)), 0) for x, y in zip(state, ist))
        f, phase = torch.cat((f, f[:npi])), torch.cat((phase, phase[:npi]))
        iscale = float(ih['max_c'])*float((content_coef(model, 'heat')[:L]/model._t_std[:L, None, None]).sum())   # ZJ of a max_c warming
    if heat_terms:
        bscale = budget_scale(model); heat_prev = None

    def _step(st, fp, fn, ph, ft):
        return model.predict(st, fp, fn, ph, ft)

    # cfg['latent_loss'] == 'normalized' (pure JEPA): area-weighted latent MSE in units of the teacher latent's own
    # one-step change (cf. delta_scale for fields), so a latent that barely moves gains nothing
    normalized = model.pure and cfg.get('latent_loss') == 'normalized'
    # cfg['latent_metric'] (PJ10): the latent error is whitened by the teacher's one-step increment covariance
    # (model.inc_isqrt), so no scalar normalizer; this batch's covariance is left in model._batch_inc_cov for the EMA
    metric = model.pure and bool(model.latent_metric)
    if normalized or metric:
        area = model.weight[:, :1]
        amean = lambda x: (x*area).sum((-2, -1)).mean(1)/area.sum((-2, -1)).flatten().clamp_min(1e-8)
        with torch.no_grad():
            z1 = model.teacher(a[:, 1], a[:, 0]) if model.delta_input else model.teacher(a[:, 1])
            if metric:
                den = 1.
                if training:
                    model._batch_inc_cov = increment_cov(model, torch.cat((z1[:, None], targets), 1), max(steps//9, 1))
            else:
                tk = model.thermo_k; G = slice(0, targets.shape[2]-tk); Tq = slice(targets.shape[2]-tk, targets.shape[2])
                inc = lambda s: torch.stack([amean((targets[:, k, s]-(targets[:, k-1, s] if k else z1[:, s])).float().square()) for k in range(steps)]).mean().clamp_min(1e-8)
                den = inc(G)
                if tk: den_th = inc(Tq)        # thermo channels: normalized by their OWN one-step change, so a slow heat signal counts fully
    whiten = (lambda x: model.metric_apply(x, model.inc_isqrt)) if metric else (lambda x: x)
    normalized = normalized or metric
    # cfg['scale_hierarchy'] = {pools: [4, 12], horizon_steps: [6, 24]} (HJ, scale-aware hierarchical JEPA): the latent
    # error is split into nested scale bands (here < 4 deg, 4-12 deg, >= 12 deg). Band i < last is weighted by
    # 1/(1+(lead/horizon_steps[i])^2), lead = model steps since the row's truth start (replay rows count their buffer
    # lead); the coarsest band always has weight 1. So fine-scale targets are asked for only at short leads and
    # coarse-scale targets at every lead. With all weights 1 this is exactly the normalized latent loss above.
    hier = cfg.get('scale_hierarchy') if model.pure else None
    if hier:
        assert normalized and not metric and members == 1
        lead0 = torch.zeros(b, device=a.device)
        if nr:
            lead0[nt:] = torch.as_tensor(replay_lead, dtype=torch.float32, device=a.device)
        rows = lambda x: (x*area).sum((-2, -1)).mean(1)/area.sum((-2, -1)).flatten().clamp_min(1e-8)       # (b,)
        band_error = [0.]*(len(hier['pools'])+1); band_weight = [0.]*len(hier['pools'])
    kept = None
    for k in range(steps):
        args = (state, f[:, k], f[:, k+1], phase[:, k+2], f[:, k+2])
        if cfg.get('checkpoint_steps') and training and torch.is_grad_enabled():
            p, e = torch.utils.checkpoint.checkpoint(_step, *args, use_reentrant=False)
        else:
            p, e = _step(*args)
        p_all, e_all, target = p[:, 0], e[:, 0], a[:, k+2]
        p, e = p_all[:b*members], e_all[:b*members]
        if heat_terms:
            heat = (hc*p_all[:, TH].float()).sum((1, 2, 3))                     # decoded total heat anomaly, ZJ
            if heat_prev is not None:
                miss = (heat-heat_prev-flux_budget(model, f[:, k+1], f[:, k+2], phase[:, k+2]))/bscale
                losses['heat_budget'] += F.smooth_l1_loss(miss, torch.zeros_like(miss))
            if npert:
                expected = dF*(k+1)*per_step
                miss = (heat[b:b+npert]-heat[:npert]-expected)/(hr['max_w_m2']*(k+1)*per_step)
                losses['heat_response'] += F.smooth_l1_loss(miss, torch.zeros_like(miss))
                if k == steps-1:
                    gain = float(((heat[b:b+npert]-heat[:npert])/expected).mean().detach())
            if npi:
                o = b+npert
                kept_heat = heat[o:o+npi]-heat[:npi]
                miss = (kept_heat-added)/iscale
                losses['init_heat'] += F.smooth_l1_loss(miss, torch.zeros_like(miss))
                if k == steps-1:
                    igain = float((kept_heat/added).mean().detach())
            heat_prev = heat
        herr = (hc*(p[:, TH]-target[:, TH].repeat(members, 1, 1, 1))).sum((-2, -1))/hs
        serr = (sc*(p[:, SO]-target[:, SO].repeat(members, 1, 1, 1))).sum((-2, -1))/ss
        if members == 1:
            losses['anchor'] += weighted_loss(model, p, target)
            if hier:
                lead = lead0+k+1
                for i, band in enumerate(scale_bands(model, (e[:b]-targets[:, k]).float(), hier['pools'])):
                    sq = rows(band.square())/den
                    wgt = 1/(1+(lead/hier['horizon_steps'][i]).square()) if i < len(hier['pools']) else torch.ones_like(lead)
                    losses['embedding'] += (wgt*sq).mean()
                    band_error[i] += float(sq.mean().detach())/steps
                    if i < len(hier['pools']):
                        band_weight[i] += float(wgt.mean())/steps
            else:
                if normalized and model.thermo_k and not metric:
                    d_ = (e-targets[:, k]).float(); losses['embedding'] += amean(d_[:, G].square()).mean()/den; losses['thermo'] += amean(d_[:, Tq].square()).mean()/den_th
                else:
                    losses['embedding'] += amean(whiten((e-targets[:, k]).float()).square()).mean()/den if normalized else F.smooth_l1_loss(e, targets[:, k])
            if k == 0 and nt:
                losses['tendency'] += weighted_loss(model, p[:nt]-a[:nt, 1], target[:nt]-a[:nt, 1])
            losses['layer_heat'] += F.smooth_l1_loss(herr, torch.zeros_like(herr))
            losses['layer_salt'] += F.smooth_l1_loss(serr, torch.zeros_like(serr))
            if model.residual_ts:
                # closed-loop residual T/S: normalized-delta field loss on the rollout (reaches ts_head, predictor, encoder)
                ds_ = model.delta_scale[:, 38:76].clamp_min(.01); w_ = model.weight[:, 38:76]
                sq_ = ((p[:, 38:76].float()-target[:, 38:76].float())/ds_).square()
                losses['ts_rollout'] += ((sq_*w_).sum((-2, -1))/w_.sum((-2, -1)).clamp_min(1e-8)).mean()
        else:
            losses['anchor'] += weighted_crps(model, p, target, members)
            # normalized (pure JEPA): CRPS in units of the teacher latent's one-step change (sqrt of the MSE normalizer)
            losses['embedding'] += amean(crps(e.float(), targets[:, k].float(), members)).mean()/den.sqrt() if normalized else crps(e, targets[:, k], members).mean()
            if k == 0 and nt:
                pt = p.unflatten(0, (members, b))[:, :nt].flatten(0, 1)
                losses['tendency'] += weighted_crps(model, pt, target[:nt], members)
            losses['layer_heat'] += crps(herr, torch.zeros_like(herr[:b]), members).mean()
            losses['layer_salt'] += crps(serr, torch.zeros_like(serr[:b]), members).mean()
            with torch.no_grad():
                x = (p/model.delta_scale.clamp_min(.01)).float().unflatten(0, (members, b))
                spread_num += float((x[0]-x[1]).abs().mean()); spread_den += float((x.mean(0)-target.float()/model.delta_scale.clamp_min(.01)).abs().mean())
        state = model.feedback(state, p_all[:, None], e_all[:, None])
        if keep_step is not None and k+1 == keep_step and nr:
            kept = tuple(x[nt:b].detach().float() for x in state[:4])
    for k in ('anchor', 'embedding', 'layer_heat', 'layer_salt', 'heat_response', 'thermo', 'ts_rollout', 'init_heat'):
        losses[k] /= steps
    losses['heat_budget'] /= max(steps-1, 1)
    if model.pure:
        # readout only: decoder trained on detached teacher latents of the true frames (every 6th step)
        if model.readout_increment:
            # unweighted (per channel) area-mean MSE on normalized increments, teacher latent pairs of true frames
            ks = list(range(1, steps, 6))
            z = torch.cat((targets[:, [k-1 for k in ks]], targets[:, ks]), 2).flatten(0, 1).detach()
            inc = ((a[:, [k+2 for k in ks]]-a[:, [k+1 for k in ks]]).float().flatten(0, 1))/model.delta_scale
            square = (model.decoder(z).float()-inc).square()
            losses['readout'] = ((square*model.weight).sum((-2, -1))/model.weight.sum((-2, -1)).clamp_min(1e-8)).mean()
        elif cfg.get('joint_readout') and training:
            # JEPA-1 (2026-12-08, joint JEPA): reconstruction through the ONLINE encoder of the same true frames, so the
            # pixel loss shapes the representation (with loss_weights['anchor'] > 0 the decoded rollout loss also reaches
            # predictor and encoder). Selection/evaluation decode exactly as the pure models do.
            z = model.encoder(a[:, 2::6].flatten(0, 1))
            losses['readout'] = weighted_loss(model, model.decode(z), a[:, 2::6].flatten(0, 1), cfg.get('readout_floor', .01))
        else:
            z = targets[:, ::6].flatten(0, 1).detach()
            losses['readout'] = weighted_loss(model, model.decode(z), a[:, 2::6].flatten(0, 1), cfg.get('readout_floor', .01))
    if model.pure and model.thermo_k:
        # thermo latent (2026-12-18): T and S rebuilt from the thermo channels of the ONLINE encoder alone, every 18th true frame
        # (every 6th did not fit the 1-GPU smoke test on a 44 GB L40S)
        fr = a[:, 2::18].flatten(0, 1); ds = model.delta_scale[:, 38:76].clamp_min(cfg.get('readout_floor', .01)); w = model.weight[:, 38:76]
        sq = ((model.thermo_decoder(model.encoder.thermo_part(fr)).float()-fr[:, 38:76].float())/ds).square()
        losses['thermo_recon'] = ((sq*w).sum((-2, -1))/w.sum((-2, -1)).clamp_min(1e-8)).mean()
    if training and cfg.get('encoder_vicreg'):
        fr_ = a[:, 1::6]; losses['variance'], losses['covariance'], std = encoder_vicreg(model, fr_.flatten(0, 1), cfg['encoder_vicreg'], a[:, 0::6][:, :fr_.shape[1]].flatten(0, 1) if model.delta_input else None)
    elif training:
        losses['variance'], losses['covariance'], std = regularizer(state[2][:b*members])
    total = sum(cfg['loss_weights'].get(k, 0)*v for k, v in losses.items() if k not in learned)
    s = model.loss_log_var.float()
    total = total+sum(torch.exp(-s[i])*losses[k]+s[i] for i, k in enumerate(learned))
    parts = {**{k: float(v.detach()) for k, v in losses.items()}, 'temporal_embedding_std': float(std.detach())}
    if training and model.pure and model.skip_rollout_decode and not model.physics_through_frozen_decoder:
        parts.update(anchor=float('nan'), layer_heat=float('nan'), layer_salt=float('nan'), tendency=float('nan'))   # nothing was decoded
    parts.update({f'w_{k}': float(torch.exp(-model.loss_log_var[i]).detach()) for i, k in enumerate(learned)})
    if members > 1:
        parts['spread_error'] = spread_num/max(spread_den, 1e-8)
    if hier:
        # unweighted latent error of each band (finest first) in the loss units, and the mean lead weight of each band
        parts.update({f'band{i}_error': v for i, v in enumerate(band_error)}, **{f'band{i}_weight': v for i, v in enumerate(band_weight)})
    if npi:
        parts['init_gain'] = igain         # perturbed-minus-control decoded total heat / heat added at the start, after the last step
    if npert:
        parts['heat_gain'] = gain          # perturbed-minus-control decoded heat / heat put in, after the last step
    return total, parts, kept


def encoder_vicreg(model, frames, gamma, prev=None):
    """VICReg on the ONLINE encoder's latents of true frames (n samples at different dates): per ocean pixel and channel the
    std across samples must reach `gamma`; channel covariance of the sample anomalies is pushed off-diagonal-free
    (sum of squares / channels, as VICReg). Keeps the representation informative instead of merely predictable."""
    z = (model.encoder(frames, prev) if prev is not None else model.encoder(frames)).float()
    ocean = (model.weight[0, 0] > 0)
    anom = (z-z.mean(0, keepdim=True))[:, :, ocean]                      # (n, c, pixels)
    std = torch.sqrt(anom.square().mean(0)+1e-4)                          # (c, pixels)
    variance = F.relu(gamma-std).mean()
    feat = anom.permute(0, 2, 1).reshape(-1, z.shape[1])[::7]
    cov = feat.T@feat/max(len(feat)-1, 1)
    off = cov-torch.diag_embed(torch.diagonal(cov))
    return variance, off.square().sum()/z.shape[1], std.mean()


class Replay:
    """Per-rank buffer of detached free-run states (see module docstring). Entry state = (a[t-1], a[t], e[t-1], e[t])
    of the model's own rollout at current index t = source+lead; the training window from it is frames t-1 .. t+steps."""
    def __init__(self, indices, cfg, steps, seed):
        self.cap, self.adv, self.size, self.steps = cfg['lead_cap_steps'], cfg['advance_steps'], cfg['buffer_size'], steps
        self.starts = contiguous_starts(indices, 1, self.cap+self.adv+steps)
        self.rng = np.random.default_rng(seed)
        self.a = np.load(CACHE/'anchors.npy', mmap_mode='r'); self.f = np.load(CACHE/'forcing.npy', mmap_mode='r')
        self.phase = np.load(CACHE/'geometry.npz')['phase']
        self.entries = []

    @torch.no_grad()
    def _seed(self, model, device):
        s = int(self.rng.choice(self.starts))
        T = lambda x: torch.tensor(np.asarray(x, dtype=np.float32), device=device)[None]
        st = model.initialize(T(self.a[s-1]), T(self.a[s]))[:4]
        return dict(state=tuple(x[0].float().cpu() for x in st), source=s, lead=0)

    def fill(self, model, device):
        while len(self.entries) < self.size:
            self.entries.append(self._seed(model, device))

    def sample(self, n, device):
        slots = self.rng.choice(self.size, size=n, replace=False).tolist()
        es = [self.entries[i] for i in slots]
        state = tuple(torch.stack([e['state'][i] for e in es]).to(device) for i in range(4))
        sl = [slice(e['source']+e['lead']-1, e['source']+e['lead']+self.steps+1) for e in es]
        arr = lambda x: torch.tensor(np.stack([np.asarray(x[q], dtype=np.float32) for q in sl]), device=device)
        return slots, state, arr(self.a), arr(self.f), arr(self.phase)

    def update(self, slots, kept, model, device):
        for i, slot in enumerate(slots):
            e = self.entries[slot]
            if e['lead']+2*self.adv > self.cap:
                self.entries[slot] = self._seed(model, device)
            else:
                self.entries[slot] = dict(state=tuple(x[i].cpu() for x in kept), source=e['source'], lead=e['lead']+self.adv)

    def mean_lead(self):
        return float(np.mean([e['lead'] for e in self.entries]))


@torch.no_grad()
def free_selection(model, indices, device):
    """Mean anchor loss of one free run over the selection year at leads 8, 18, 36, 72 (40/90/180/360 days)."""
    a = np.load(CACHE/'anchors.npy', mmap_mode='r'); f = np.load(CACHE/'forcing.npy', mmap_mode='r')
    phase = np.load(CACHE/'geometry.npz')['phase']
    T = lambda x: torch.tensor(np.asarray(x, dtype=np.float32), device=device)
    first = indices[0]
    # stochastic models: fair CRPS of two members (fixed noise seed, global RNG restored afterwards)
    m = 2 if model.noise_channels else 1
    values = []
    with torch.random.fork_rng(devices=[device] if device.type == 'cuda' else []):
        torch.manual_seed(20131010)
        state = model.initialize(T(a[first-2:first-1]).repeat(m, 1, 1, 1), T(a[first-1:first]).repeat(m, 1, 1, 1))
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            for k, t in enumerate(indices):
                rep = lambda x: x.repeat(m, *[1]*(x.dim()-1))
                state = model.advance(state, rep(T(f[t-2:t-1])), rep(T(f[t-1:t])), rep(T([phase[t]])), rep(T(f[t:t+1])))
                if k+1 in (8, 18, 36, 72):
                    p = state[1].float()
                    values.append(float(weighted_loss(model, p, T(a[t:t+1])) if m == 1 else weighted_crps(model, p, T(a[t:t+1]), m)))
    return float(np.mean(values))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--smoke-test', action='store_true')
    args = p.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    meta = json.loads((CACHE/'prepared.json').read_text())
    if cfg.get('train_after_selection'):
        # also train on every frame after the selection year (2014-10-10 .. 2022-12-29); normalization, climatology and
        # content scales stay fitted on 1975-2013, the 1990s holdout stays untouched, selection stays 2013-10..2014-10
        meta['train_indices'] = meta['train_indices']+list(range(max(meta['selection_indices'])+1, len(meta['times'])))
    geo = np.load(CACHE/'geometry.npz')
    # Multi-GPU (torchrun): data parallel with gradients averaged by all-reduce after each backward; every rank holds
    # identical parameters (same init seed, broadcast once). Rank 0 alone runs selection and writes checkpoints.
    world = int(os.environ.get('WORLD_SIZE', 1)); rank = int(os.environ.get('RANK', 0))
    if world > 1:
        dist.init_process_group('nccl'); torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
        device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    main0 = rank == 0
    if cfg['batch_size'] % world:
        raise ValueError('batch_size must be divisible by the number of GPUs')
    torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed'])
    result = C/'results'/(cfg['result_name']+('_smoke' if args.smoke_test else ''))
    if not args.resume and not args.smoke_test and (result/'last.pt').exists():
        raise FileExistsError(f'{result} already has a run; use --resume')
    if world > 1:
        dist.barrier()
    result.mkdir(parents=True, exist_ok=True)
    model = NativeJEPA(cfg, *geometry(meta, geo)).to(device)
    if not args.resume:
        from flux_tables import build_tables
        tables, rows = build_tables(meta, CACHE)
        model.set_flux_tables(tables)
        if main0: print('FLUX TABLES residual fit rows', rows, json.dumps({k: float(getattr(model, k).abs().sum()) for k in ('flux_capacity', 'flux_area', 'flux_open', 'salt_capacity')}), flush=True)
        if model.thermo_k:
            g = torch.tensor([1/max(meta['stats'][n]['anomaly_std'], 1e-4) for n in meta['variables'][38:76]], dtype=torch.float32).view(1, 38, 1, 1)
            for enc in (model.encoder, model.teacher): enc.thermo_gain.copy_(g)
            if main0: print('THERMO gain range', float(g.min()), float(g.max()), flush=True)
        if cfg.get('encoder_input_scale') == 'anomaly_std':
            model.set_encoder_input_gain([1/max(meta['stats'][n]['anomaly_std'], 1e-4) for n in meta['variables']])
        if model.pure and model.latent_metric:
            # starting metric from the untrained teacher: 12 adjacent training pairs spread over the record
            tr = np.asarray(meta['train_indices']); pairs = tr[:-1][np.diff(tr) == 1]
            a0 = np.load(CACHE/'anchors.npy', mmap_mode='r')
            with torch.no_grad():
                z = torch.stack([model.teacher(torch.tensor(np.asarray(a0[t:t+2], dtype=np.float32), device=device)) for t in pairs[::len(pairs)//12][:12]])
            model.update_latent_metric(increment_cov(model, z))
    # cfg['frozen_encoder'] = <stage-1 result name> (VJ, V-JEPA 2-style two-stage): the encoder and teacher are both the
    # EMA teacher of pretrain_mask.py (masked pretraining on ocean states, no forcing) and never change here; only the
    # forcing-conditioned predictor and the readout are trained. Frozen parameters are kept out of the optimizer and
    # of the gradient all-reduce, so weight decay cannot touch them.
    frozen = cfg.get('frozen_encoder')
    if frozen:
        if not args.resume:
            pre = torch.load(C/'results'/frozen/'last.pt', map_location=device, weights_only=False)
            if pre['epoch'] != pre['config']['epochs']:
                raise ValueError(f'Stage-1 run {frozen} stopped at epoch {pre["epoch"]} of {pre["config"]["epochs"]}')
            model.encoder.load_state_dict(pre['teacher']); model.teacher.load_state_dict(pre['teacher'])
        model.encoder.requires_grad_(False)
    source_hashes = {q.name: hashlib.sha256(q.read_bytes()).hexdigest() for q in (C/'scripts').glob('*.py')}
    optimizer = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad] if frozen else model.parameters(), lr=cfg['learning_rate'], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['epochs'], eta_min=cfg['min_learning_rate'])
    first, best = 0, float('inf')
    if args.resume:
        ck = torch.load(result/'last.pt', map_location=device, weights_only=False)
        if {k: v for k, v in cfg.items() if k != 'epochs'} != {k: v for k, v in ck['config'].items() if k != 'epochs'}:
            raise ValueError('Resume configuration changed')
        model.load_state_dict(ck['state_dict']); optimizer.load_state_dict(ck['optimizer']); scheduler.load_state_dict(ck['scheduler'])
        first, best = ck['epoch'], ck['best_selection']
        torch.set_rng_state(ck['torch_rng'].cpu()); np.random.set_state(ck['numpy_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all([s.cpu() for s in ck['cuda_rng']])
    if world > 1:
        for t in list(model.parameters())+list(model.buffers()):
            dist.broadcast(t.data, 0)
    params = [q for q in model.parameters() if q.requires_grad or not frozen]
    torch.manual_seed(cfg['seed']*7919+rank+1)          # independent noise per rank (parameters already identical)
    leads = cfg['rollout_steps']
    replay = None
    if cfg.get('replay'):
        replay = Replay(meta['train_indices'], cfg['replay'], leads, cfg['seed']*31+rank)
        replay.fill(model, device)       # restarts from truth on --resume (buffer is not checkpointed)
        nrep = cfg['replay']['windows_per_rank']
    windows = Windows(meta['train_indices'], leads)
    print('TRAIN', device, 'parameters', sum(q.numel() for q in model.parameters()), 'windows', len(windows), 'leads', leads, flush=True)
    for epoch in range(first, cfg['epochs']):
        begun = time.monotonic()
        # one shared permutation per epoch, dealt out to ranks; each rank's batch is batch_size / world
        order = np.random.default_rng(cfg['seed']*1000+epoch).permutation(len(windows))[rank::world]
        loader = DataLoader(Subset(windows, order.tolist()), batch_size=cfg['batch_size']//world-(nrep if replay else 0), shuffle=False, num_workers=int(os.environ.get("JEPA_WORKERS", 2)), pin_memory=device.type == 'cuda',
                            drop_last=True, persistent_workers=False, prefetch_factor=2)
        model.train(); history = []; history_bands = []
        nb = 2 if args.smoke_test else cfg['batches_per_epoch']
        for j, (a, f, ph) in enumerate(loader):
            if j >= nb:
                break
            a, f, ph = (x.to(device, non_blocking=True) for x in (a, f, ph))
            rstate = slots = None
            if replay:
                slots, rstate, ra, rf, rph = replay.sample(nrep, device)
                a, f, ph = torch.cat((a, ra)), torch.cat((f, rf)), torch.cat((ph, rph))
            if args.smoke_test:
                torch.cuda.reset_peak_memory_stats(); t0 = time.monotonic()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                loss, parts, kept = objective(model, a, f, ph, cfg, True, rstate, cfg['replay']['advance_steps'] if replay else None,
                                              [replay.entries[i]['lead'] for i in slots] if replay else None)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite objective at epoch {epoch+1} batch {j}')
            optimizer.zero_grad(); loss.backward()
            if world > 1:
                flat = torch.cat([q.grad.reshape(-1) if q.grad is not None else torch.zeros(q.numel(), device=device) for q in params])
                dist.all_reduce(flat); flat /= world; i = 0
                for q in params:
                    n = q.numel()
                    if q.grad is None: q.grad = torch.zeros_like(q)
                    q.grad.copy_(flat[i:i+n].view_as(q)); i += n
            if cfg.get('separate_decoder_clip'):
                # the readout gradient touches only the decoder (detached latents); clipped on its own it cannot use up
                # the clip budget of the encoder and predictor (PJ10: un-floored readout loss starts ~3000)
                dec = {id(q) for q in model.decoder.parameters()}
                grad = torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if id(q) not in dec], 1)
                grad = grad+0*torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), 1)
            else:
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            if not torch.isfinite(grad):
                raise FloatingPointError('Nonfinite gradient')
            optimizer.step()
            if not frozen:
                model.update_teacher(cfg['ema_decay'])
            if model.pure and model.latent_metric:
                cov = model._batch_inc_cov
                if world > 1:
                    dist.all_reduce(cov); cov /= world
                model.update_latent_metric(cov)
            if replay:
                replay.update(slots, kept, model, device); parts['replay_mean_lead'] = replay.mean_lead()
            history.append([float(loss.detach()), parts['anchor'], parts['embedding'], parts['temporal_embedding_std'], parts['layer_heat'],
                            parts['layer_salt'], parts.get('spread_error', float('nan')), parts.get('replay_mean_lead', float('nan')),
                            parts['heat_budget'], parts['heat_response'], parts.get('heat_gain', float('nan'))])
            bands_seen = sorted(k for k in parts if k.startswith('band'))
            history_bands.append([parts[k] for k in bands_seen])
            if args.smoke_test:
                torch.cuda.synchronize()
                print('SMOKE', json.dumps(dict(batch=j, loss=float(loss.detach()), grad=float(grad), seconds=time.monotonic()-t0,
                      peak_GB=torch.cuda.max_memory_allocated()/2**30, **parts)), flush=True)
            elif (j+1) % 25 == 0 and main0:
                print('BATCH', epoch+1, j+1, json.dumps({k: round(v, 5) for k, v in parts.items()}), f'{time.monotonic()-begun:.0f}s', flush=True)
        if args.smoke_test:
            model.eval(); print('SMOKE selection', free_selection(model, meta['selection_indices'], device), flush=True); return
        scheduler.step()
        model.eval()
        if not main0:
            dist.barrier(); continue
        score = free_selection(model, meta['selection_indices'], device)
        h = np.mean(history, axis=0)
        row = dict(epoch=epoch+1, train_loss=h[0], anchor=h[1], embedding=h[2], temporal_embedding_std=h[3], layer_heat=h[4],
                   layer_salt=h[5], spread_error=h[6], replay_mean_lead=h[7], heat_budget=h[8], heat_response=h[9], heat_gain=h[10],
                   selection_anchor=score, seconds=time.monotonic()-begun, lr=optimizer.param_groups[0]['lr'],
                   **{f'w_{k}': float(torch.exp(-model.loss_log_var[i])) for i, k in enumerate(cfg['learned_loss_weights'])},
                   latent_mix=float(torch.sigmoid(model.latent_mix_logit)))
        row.update(zip(bands_seen, np.mean(history_bands, axis=0).tolist()))
        print('EPOCH', json.dumps(row), flush=True)
        with (result/'history.csv').open('a', newline='') as out:
            w = csv.DictWriter(out, fieldnames=list(row))
            if epoch == 0: w.writeheader()
            w.writerow(row)
        improved = score < best; best = min(best, score)
        ck = dict(state_dict=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), epoch=epoch+1,
                  best_selection=best, config=cfg, normalization_fit_period=meta['fitted_period'], source_hashes=source_hashes,
                  torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
                  cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else None)
        torch.save(ck, result/'last.pt')
        if improved:
            torch.save(ck, result/'best.pt')
        if world > 1:
            dist.barrier()
    if not main0:
        dist.destroy_process_group(); return
    ck = torch.load(result/'best.pt', map_location='cpu', weights_only=False)
    (result/'training_complete.json').write_text(json.dumps(dict(selected_epoch=ck['epoch'], selection_anchor=ck['best_selection'],
        holdout_used_for_fitting=False, parameters=sum(q.numel() for q in model.parameters()), gpus=world), indent=2))
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
