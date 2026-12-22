"""Stage 1 of the V-JEPA 2-style two-stage pure JEPA (VJ): masked spatiotemporal pretraining on ocean states only.

No forcing enters this stage, as inputs or through gradients. A clip of `clip_frames` consecutive pentads is masked
with tube masks (the same lat-lon blocks hidden in every frame, so a hidden region cannot be copied from a neighbouring
frame). The online encoder (the pure JEPA's per-frame encoder, unchanged) sees the visible cells; a spatiotemporal
predictor (the pure JEPA's U-Net over the clip's latents stacked in channels, plus geography and calendar) predicts
the EMA teacher's latents of the full frames inside the hidden blocks. Stage 2 (train.py, cfg['frozen_encoder'])
freezes the resulting teacher encoder and trains the forcing-conditioned latent predictor and the readout on it.

Kept from the stable pure JEPAs (PJ1 onward) because their absence made N1PJ collapse: per-pixel channel layer-norm
latents, the latent error in units of the teacher's one-step change, and VICReg on the online encoder of true frames.
V-JEPA itself uses an L1 loss and relies on the EMA teacher alone against collapse.

usage: pretrain_mask.py --config configs/VJ1_s15.json [--resume] [--smoke-test]
writes results/<result_name>/{last.pt, history.csv, pretraining_complete.json}; last.pt holds 'encoder' and 'teacher'.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from model import Encoder, UNet, channel_norm, geometry
from train import contiguous_starts, C, CACHE


class Clips(Dataset):
    def __init__(self, indices, frames):
        self.a = np.load(CACHE/'anchors.npy', mmap_mode='r')
        self.phase = np.load(CACHE/'geometry.npz')['phase']
        self.starts = contiguous_starts(indices, 0, frames-1)
        self.frames = frames

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        s = self.starts[i]
        return self.a[s:s+self.frames].astype(np.float32), np.float32(self.phase[s])


def tube_masks(n, cfg, shape, generator, device):
    """(n, 1, h, w) float, 1 = hidden. Union of `blocks` rectangles drawn on the 4-degree grid (so block edges sit on
    the predictor's coarsest cells), periodic in longitude, the same for every frame of a clip."""
    h, w = shape[0]//4, shape[1]//4
    m = torch.zeros(n, h, w)
    r = lambda lo, hi: torch.randint(lo, hi+1, (n, cfg['blocks']), generator=generator)
    hh, ww = r(*cfg['height_cells']), r(*cfg['width_cells'])
    y0 = (torch.rand(n, cfg['blocks'], generator=generator)*(h-hh+1)).long()
    x0 = torch.randint(0, w, (n, cfg['blocks']), generator=generator)
    cols = torch.arange(w)
    for i in range(n):
        for k in range(cfg['blocks']):
            inside = ((cols-x0[i, k]) % w) < ww[i, k]
            m[i, y0[i, k]:y0[i, k]+hh[i, k], inside] = 1
    return m.repeat_interleave(4, 1).repeat_interleave(4, 2)[:, None].to(device)


class MaskedJEPA(nn.Module):
    def __init__(self, cfg, weight, geography):
        super().__init__()
        ch, self.frames = cfg['embedding_channels'], cfg['clip_frames']
        self.encoder = Encoder(cfg['encoder_width'], ch, cfg.get('encoder_blocks', 1), True)
        self.teacher = Encoder(cfg['encoder_width'], ch, cfg.get('encoder_blocks', 1), True).requires_grad_(False)
        self.teacher.load_state_dict(self.encoder.state_dict())
        self.mask_token = nn.Parameter(torch.zeros(1, ch, 1, 1))
        # context: the clip's latents, the mask, geography, calendar of the first frame
        self.predictor = UNet(self.frames*ch+1+4+2, cfg['widths'], cfg['blocks_per_level'], cfg['core_dilations'])
        self.head = nn.Conv2d(cfg['widths'][0], self.frames*ch, 1)
        self.register_buffer('area', torch.as_tensor(weight[:1])[None])          # surface wet area (1, 1, h, w)
        self.register_buffer('geography', torch.as_tensor(geography)[None])

    def forward(self, a, phase, mask):
        """a (b, t, 77, h, w), mask (b, 1, h, w). Returns (masked latent loss, teacher latents, online latents of the
        clip's first and last true frames for VICReg)."""
        b, t = a.shape[:2]
        with torch.no_grad():
            target = self.teacher(a.flatten(0, 1)).unflatten(0, (b, t))
        visible = 1-mask
        z = self.encoder((a*visible[:, None]).flatten(0, 1)).unflatten(0, (b, t))
        z = z*visible[:, None]+self.mask_token[:, None].to(z.dtype)*mask[:, None]      # re-mask: 3x3 convs leak one cell
        calendar = torch.stack((torch.sin(2*torch.pi*phase/73), torch.cos(2*torch.pi*phase/73)), 1)
        context = torch.cat((z.flatten(1, 2), mask, self.geography.expand(b, -1, -1, -1),
                             calendar[:, :, None, None].expand(-1, -1, *a.shape[-2:])), 1)
        pred = self.head(self.predictor(context)).unflatten(1, (t, -1))
        pred = channel_norm(pred.flatten(0, 1)).unflatten(0, (b, t))
        hidden = mask*self.area                                                      # hidden ocean cells, area-weighted
        err = ((pred-target).float().square().mean(2)*hidden).sum((-2, -1)).mean(1)/hidden.sum((-2, -1)).flatten().clamp_min(1e-8)
        # unit: the teacher latent's own one-step change over the ocean, so a latent that barely moves gains nothing
        step = (target[:, 1:]-target[:, :-1]).float().square().mean(2)
        den = ((step*self.area).sum((-2, -1))/self.area.sum()).mean().clamp_min(1e-8)
        true_latents = self.encoder(a[:, [0, t-1]].flatten(0, 1))
        return err.mean()/den, target, true_latents

    def vicreg(self, z, gamma):
        """As train.encoder_vicreg: per ocean pixel and channel the std across samples reaches gamma; channels decorrelated."""
        z = z.float(); ocean = self.area[0, 0] > 0
        anom = (z-z.mean(0, keepdim=True))[:, :, ocean]
        std = torch.sqrt(anom.square().mean(0)+1e-4)
        feat = anom.permute(0, 2, 1).reshape(-1, z.shape[1])[::7]
        cov = feat.T@feat/max(len(feat)-1, 1)
        off = cov-torch.diag_embed(torch.diagonal(cov))
        return F.relu(gamma-std).mean(), off.square().sum()/z.shape[1], std.mean()

    @torch.no_grad()
    def update_teacher(self, decay):
        for t, s in zip(self.teacher.parameters(), self.encoder.parameters()):
            t.lerp_(s, 1-decay)


@torch.no_grad()
def selection(model, clips, cfg, shape, device):
    """Masked latent loss on the selection year with fixed masks, and the teacher's temporal spread there."""
    g = torch.Generator().manual_seed(20131010)
    losses, latents = [], []
    for i in range(0, len(clips), cfg['clip_frames']):
        a, ph = clips[i]
        a, ph = torch.tensor(a, device=device)[None], torch.tensor([ph], device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            loss, target, _ = model(a, ph, tube_masks(1, cfg['mask'], shape, g, device))
        losses.append(float(loss)); latents.append(target[0].float())
    z = torch.cat(latents); ocean = model.area[0, 0] > 0
    return float(np.mean(losses)), float(z[:, :, ocean].std(0).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--smoke-test', action='store_true')
    args = p.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    meta = json.loads((CACHE/'prepared.json').read_text())
    geo = np.load(CACHE/'geometry.npz')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed'])
    result = C/'results'/(cfg['result_name']+('_smoke' if args.smoke_test else ''))
    if not args.resume and not args.smoke_test and (result/'last.pt').exists():
        raise FileExistsError(f'{result} already has a run; use --resume')
    result.mkdir(parents=True, exist_ok=True)
    _, weight, geography = geometry(meta, geo)
    shape = weight.shape[-2:]
    model = MaskedJEPA(cfg, weight, geography).to(device)                 # area = uo_0 wet area, as model.weight[:, :1]
    trainable = [q for q in model.parameters() if q.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg['learning_rate'], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['epochs'], eta_min=cfg['min_learning_rate'])
    first = 0
    if args.resume:
        ck = torch.load(result/'last.pt', map_location=device, weights_only=False)
        if cfg != ck['config']:
            raise ValueError('Resume configuration changed')
        model.load_state_dict(ck['state_dict']); optimizer.load_state_dict(ck['optimizer']); scheduler.load_state_dict(ck['scheduler'])
        first = ck['epoch']
    source_hashes = {q.name: hashlib.sha256(q.read_bytes()).hexdigest() for q in (C/'scripts').glob('*.py')}
    clips = Clips(meta['train_indices'], cfg['clip_frames'])
    held = Clips(meta['selection_indices'], cfg['clip_frames'])
    print('PRETRAIN', device, 'parameters', sum(q.numel() for q in model.parameters()), 'encoder', sum(q.numel() for q in model.encoder.parameters()),
          'clips', len(clips), 'selection clips', len(held), flush=True)
    for epoch in range(first, cfg['epochs']):
        begun = time.monotonic()
        g = torch.Generator().manual_seed(cfg['seed']*1000+epoch)
        loader = DataLoader(clips, batch_size=cfg['batch_size'], shuffle=True, generator=g, num_workers=4, pin_memory=device.type == 'cuda',
                            drop_last=True, prefetch_factor=2)
        model.train(); history = []
        nb = 3 if args.smoke_test else cfg['batches_per_epoch']
        for j, (a, ph) in enumerate(loader):
            if j >= nb:
                break
            a, ph = a.to(device, non_blocking=True), ph.to(device, non_blocking=True)
            mask = tube_masks(len(a), cfg['mask'], shape, g, device)
            if args.smoke_test:
                torch.cuda.reset_peak_memory_stats(); t0 = time.monotonic()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                latent, _, true_latents = model(a, ph, mask)
            variance, covariance, std = model.vicreg(true_latents, cfg['encoder_vicreg'])
            w = cfg['loss_weights']
            loss = w['masked']*latent+w['variance']*variance+w['covariance']*covariance
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite objective at epoch {epoch+1} batch {j}')
            optimizer.zero_grad(); loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(trainable, 1)
            optimizer.step(); model.update_teacher(cfg['ema_decay'])
            hidden = float(((mask*model.area).sum((-2, -1))/model.area.sum()).mean())
            row = [float(loss.detach()), float(latent.detach()), float(variance.detach()), float(covariance.detach()), float(std.detach()), hidden, float(grad)]
            history.append(row)
            if args.smoke_test:
                torch.cuda.synchronize()
                print('SMOKE', json.dumps(dict(batch=j, loss=row[0], masked=row[1], variance=row[2], covariance=row[3], online_std=row[4], hidden_ocean_fraction=hidden,
                      grad=row[6], seconds=time.monotonic()-t0, peak_GB=torch.cuda.max_memory_allocated()/2**30)), flush=True)
            elif (j+1) % 50 == 0:
                print('BATCH', epoch+1, j+1, json.dumps([round(v, 5) for v in row]), f'{time.monotonic()-begun:.0f}s', flush=True)
        model.eval()
        sel, spread = selection(model, held, cfg, shape, device)
        if args.smoke_test:
            print('SMOKE selection', sel, 'teacher temporal std', spread, flush=True); return
        scheduler.step()
        h = np.mean(history, axis=0)
        row = dict(epoch=epoch+1, train_loss=h[0], masked=h[1], variance=h[2], covariance=h[3], online_std=h[4], hidden_ocean_fraction=h[5], grad=h[6],
                   selection_masked=sel, teacher_temporal_std=spread, seconds=time.monotonic()-begun, lr=optimizer.param_groups[0]['lr'])
        print('EPOCH', json.dumps(row), flush=True)
        with (result/'history.csv').open('a', newline='') as out:
            wr = csv.DictWriter(out, fieldnames=list(row))
            if epoch == 0: wr.writeheader()
            wr.writerow(row)
        torch.save(dict(state_dict=model.state_dict(), encoder=model.encoder.state_dict(), teacher=model.teacher.state_dict(),
                        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), epoch=epoch+1, config=cfg,
                        normalization_fit_period=meta['fitted_period'], source_hashes=source_hashes), result/'last.pt')
    (result/'pretraining_complete.json').write_text(json.dumps(dict(epochs=cfg['epochs'], forcing_used=False, holdout_used_for_fitting=False,
        parameters=sum(q.numel() for q in model.parameters())), indent=2))


if __name__ == '__main__':
    main()
