"""TOKVJ stage 1: masked latent pretraining of the token encoder on OM4 (training years only) + CM4 piControl (2026-12-16).

v2 (2026-12-16 04:20): V-JEPA clips as in VJ1 (pretrain_mask.py): clip_frames consecutive pentads, tube masks. v1 (per frame, blocks of
24-48 x 32-80 degrees; diffs/pretrain_token_vj.py.v1_perframe_2026-12-16) first collapsed, then learned a code that held LESS ocean state than
random weights (probe R2 0.22 vs 0.35 for SST): the hidden regions were not inferable. For each clip:
  - choose a set of TARGET tokens = union of random rectangular blocks (1-2 x 2-4 tokens = 8-16 x 16-32 deg) covering ~60% of the 1035
    regional tokens, the same in every frame; the rest are CONTEXT tokens (fixed count per batch so tensors stack);
  - the student encodes ONLY the context: the input field is zeroed inside target patches (no leakage through the conv
    stem), and target tokens are dropped from the transformer sequence; the 4 global tokens are part of the context;
  - a narrow predictor transformer receives the student's context tokens + learned mask queries at the target positions
    (and at the 4 global positions) and predicts the TEACHER's encoder output there;
  - teacher = EMA of the student (momentum 0.996 -> 0.9999, cosine), full frame, no masking; targets layer-normed; L1 loss.
Data: each batch is half OM4 training frames (cache/, train_indices only: never selection or test years) and half CM4
piControl frames (cache_cm4/, all 200 years). Output: results/<name>/encoder.pt with the TokenJEPA encoder submodules
(stem, patch, pos, globals, encoder) for stage 2 (train_token.py with cfg init_encoder / freeze_encoder).
usage: pretrain_token_vj.py --config configs/TOKVJ1_s15.json [--smoke-test]
"""
import argparse, copy, json, math, sys, time
from pathlib import Path
import numpy as np, torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import CACHE, C
from token_jepa import TokenJEPA, Transformer, geometry, pad_lat, P
from fastload import GPUFrames, Prefetch

ENC = ('stem', 'patch', 'pos', 'globals', 'encoder')


class Student(nn.Module):
    """The TokenJEPA encoder path, able to drop target tokens."""
    def __init__(self, tok):
        super().__init__()
        self.stem, self.patch, self.pos, self.globals, self.encoder = tok.stem, tok.patch, tok.pos, tok.globals, tok.encoder
        self.register_buffer('weight', tok.weight); self.register_buffer('geography', tok.geography)
        self.N, self.G, self.ht, self.wt = tok.N, tok.G, tok.ht, tok.wt

    def tokens(self, x, visible_cells=None):
        b = len(x)
        wet = (self.weight[:, :1] > 0).float().expand(b, -1, -1, -1)
        xin = x*wet if visible_cells is None else x*wet*visible_cells
        s = self.stem(torch.cat((xin, self.geography.expand(b, -1, -1, -1), wet), 1))
        return self.patch(pad_lat(s)).flatten(2).transpose(1, 2)                    # (b, N, D)

    def forward(self, x, keep=None):
        """keep: (b, K) indices of context tokens, or None for the full frame. Returns (b, K+G, D) or (b, N+G, D)."""
        b = len(x)
        if keep is None:
            t = torch.cat((self.tokens(x), self.globals.expand(b, -1, -1)), 1)+self.pos
            return self.encoder(t)
        vis = torch.zeros(b, self.N, device=x.device); vis.scatter_(1, keep, 1.)
        cells = vis.view(b, 1, self.ht, 1, self.wt, 1).expand(-1, -1, -1, P, -1, P).reshape(b, 1, self.ht*P, self.wt*P)[:, :, 2:-2]
        t = self.tokens(x, cells)+self.pos[:, :self.N]
        t = torch.gather(t, 1, keep[..., None].expand(-1, -1, t.shape[-1]))
        g = self.globals.expand(b, -1, -1)+self.pos[:, self.N:]
        return self.encoder(torch.cat((t, g), 1))


class MaskPredictor(nn.Module):
    """Space-time predictor: context tokens of all clip frames + mask queries -> teacher tokens at the hidden places."""
    def __init__(self, D, N, G, frames, width=256, layers=4, heads=4):
        super().__init__()
        self.inp = nn.Linear(D, width); self.out = nn.Linear(width, D)
        self.pos = nn.Parameter(torch.randn(1, N+G, width)*.02); self.time = nn.Parameter(torch.randn(1, frames, 1, width)*.02)
        self.query = nn.Parameter(torch.zeros(1, 1, width)); self.net = Transformer(width, layers, heads)

    def place(self, idx):                                                  # (b, M) -> (b, T, M, width)
        e = self.pos[0][idx]
        return e[:, None]+self.time

    def forward(self, ctx, cidx, tidx):
        """ctx (b, T, K+G, D) at places cidx (b, K+G); targets tidx (b, M). Returns (b, T, M, D)."""
        h = (self.inp(ctx)+self.place(cidx)).flatten(1, 2); q = self.query+self.place(tidx); b, T, M, _ = q.shape
        return self.out(self.net(torch.cat((h, q.flatten(1, 2)), 1))[:, h.shape[1]:]).view(b, T, M, -1)


def block_masks(b, ht, wt, ratio, rng, hs=(1, 2), ws=(2, 4)):
    """Tube masks: per clip, union of blocks of hs x ws tokens (8-16 deg x 16-32 deg, as VJ1) until >= ratio hidden.
    Returns keep (b, K) and target (b, M), fixed K and M (a few tokens moved at random to equalize counts)."""
    N = ht*wt; K = int(round(N*(1-ratio))); keeps, tgts = [], []
    for _ in range(b):
        m = np.zeros((ht, wt), bool)
        while m.mean() < ratio:
            h, w = rng.integers(hs[0], hs[1]+1), rng.integers(ws[0], ws[1]+1); i, j = rng.integers(0, ht-h+1), rng.integers(0, wt)
            m[i:i+h][:, np.arange(j, j+w) % wt] = True
        free, hid = rng.permutation(np.flatnonzero(~m.ravel())), rng.permutation(np.flatnonzero(m.ravel()))
        order = np.concatenate((free, hid)); keeps.append(np.sort(order[:K])); tgts.append(np.sort(order[K:]))
    return np.stack(keeps), np.stack(tgts)


@torch.no_grad()
def state_probe(enc, frames, ocean, fit, test):
    """Held-out R2 (mean of SST, T~100 m, SSS, SSH) of a ridge probe from token anomalies to the 8-degree patch mean."""
    oc = ocean > .5; N = enc.N
    h = lambda ids: torch.cat([enc(frames.get(i))[:, :N][:, oc].float() for i in np.array_split(ids, max(1, len(ids)//8))])
    y = lambda ids: torch.cat([F.avg_pool2d(pad_lat(frames.get(i)[:, [38, 44, 57, 76]]), P).flatten(2).transpose(1, 2)[:, oc] for i in np.array_split(ids, max(1, len(ids)//8))])
    h1, h2, y1, y2 = h(fit), h(test), y(fit), y(test); hm, ym = h1.mean(0), y1.mean(0)
    a, b, u, v = (h1-hm).flatten(0, 1), (h2-hm).flatten(0, 1), (y1-ym).flatten(0, 1), (y2-ym).flatten(0, 1)
    w = torch.linalg.solve(a.T@a+1e-2*a.square().mean()*len(a)*torch.eye(a.shape[1], device=a.device), a.T@u)
    return float((1-(b@w-v).square().mean(0)/v.square().mean(0)).mean())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', required=True); ap.add_argument('--smoke-test', action='store_true')
    args = ap.parse_args(); cfg = json.loads(Path(args.config).read_text()); dev = torch.device('cuda')
    torch.manual_seed(cfg['seed']); rng = np.random.default_rng(cfg['seed'])
    meta = json.loads((CACHE/'prepared.json').read_text()); geo = np.load(CACHE/'geometry.npz')
    A = np.load(CACHE/'anchors.npy', mmap_mode='r'); train_idx = np.asarray(meta['train_indices'])
    A2 = np.load(C/'cache_cm4/anchors.npy', mmap_mode='r') if cfg.get('cm4_fraction', .5) > 0 else None
    tok = TokenJEPA(cfg, *geometry(meta, geo)).to(dev)
    student = Student(tok).to(dev); teacher = copy.deepcopy(student).requires_grad_(False)
    D, N, G = cfg['token_dim'], tok.N, tok.G
    pred = MaskPredictor(D, N, G, cfg['clip_frames'], cfg.get('mask_predictor_width', 256), cfg.get('mask_predictor_layers', 4)).to(dev)
    ocean = tok.token_ocean[:N].cpu().numpy()
    params = list(student.parameters())+list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=cfg['pretrain_lr'], weight_decay=.05)
    total = 8 if args.smoke_test else cfg['pretrain_steps']; warm = min(1000, total//10+1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s+1)/warm)*(.5*(1+math.cos(math.pi*min(s, total)/total))*.95+.05))
    out = C/'results'/(cfg['result_name']+'_pretrain'+('_smoke' if args.smoke_test else '')); out.mkdir(parents=True, exist_ok=True)
    B = cfg['pretrain_batch']; nc = int(round(B*cfg.get('cm4_fraction', .5))) if A2 is not None else 0
    print('PRETRAIN', json.dumps(dict(student=sum(p.numel() for p in student.parameters()), predictor=sum(p.numel() for p in pred.parameters()),
                                      om4_frames=len(train_idx), cm4_frames=0 if A2 is None else len(A2), batch=B, cm4_per_batch=nc)), flush=True)
    G1 = GPUFrames(A, int(train_idx.max())+1, dev)                          # 2026-12-16: OM4 on the GPU, CM4 prefetched (fastload.py)
    T = cfg['clip_frames']; trainset = set(int(i) for i in train_idx); starts = np.array([i for i in train_idx if int(i)+T-1 in trainset])
    P2 = Prefetch(A2, nc, np.random.default_rng([cfg['seed'], 4]), dev, frames=T) if nc else None
    oc = torch.tensor(ocean, device=dev, dtype=torch.float32); wall = torch.cat((oc, torch.ones(G, device=dev))); gid = torch.arange(N, N+G, device=dev)
    fit, test = np.linspace(0, int(len(train_idx)*.88), 96).astype(int), np.linspace(int(len(train_idx)*.92), len(train_idx)-1, 24).astype(int)
    fit, test = train_idx[fit], train_idx[test]                                 # both inside the training years
    r2_init = state_probe(teacher, G1, oc, fit, test); print('PROBE step 0 (random init) R2', round(r2_init, 4), flush=True)
    best_r2, stop = -1., min(total, cfg.get('pretrain_stop', total))
    loc = None                                                               # running per-place mean of teacher tokens
    t0, log = time.monotonic(), {}
    for step in range(1, stop+1):
        x = G1.get((rng.choice(starts, B-nc)[:, None]+np.arange(T)).ravel())
        if nc:
            x = torch.cat((x, P2.next()))                                       # (B*T, 77, h, w), clips contiguous
        keep, tgt = block_masks(B, tok.ht, tok.wt, cfg.get('mask_ratio', .6), rng)
        keep, tgt = torch.tensor(keep, device=dev), torch.tensor(tgt, device=dev)
        cidx, tidx = torch.cat((keep, gid.expand(B, -1)), 1), torch.cat((tgt, gid.expand(B, -1)), 1)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            with torch.no_grad():
                h_t = F.layer_norm(teacher(x).float(), (D,))
                # targets = departures from each place's own running mean, scaled per dimension: neither a constant code nor
                # a fixed map of positions earns anything; guessing the mean scores about 0.80 (L1 of a unit Gaussian)
                m = h_t.mean(0); loc = m if loc is None else loc.lerp(m, .02)
                sd = (((h_t-loc).square().mean((0))*wall[:, None]).sum(0)/wall.sum()).sqrt()
                y = ((h_t-loc)/sd.clamp_min(1e-3)).view(B, T, N+G, D)
                y = torch.gather(y, 2, tidx[:, None, :, None].expand(-1, T, -1, D))
            ctx = student(x, keep.repeat_interleave(T, 0)).view(B, T, -1, D)        # tube: same hidden places in every frame
            p = pred(ctx, cidx, tidx)
            w = wall.clamp_min(.02)[tidx][:, None].expand(-1, T, -1)
            mim = ((p.float()-y).abs().mean(-1)*w).sum()/w.sum()
            full = F.layer_norm(student(x[::T]).float(), (D,))[:, :N]               # unmasked first frames, for VICReg
        # VICReg on departures from the batch mean at each place: the code must vary with the ocean state
        c = (full-full.mean(0))[:, oc > .1].flatten(0, 1)*math.sqrt(B/(B-1))
        std = (c.var(0)+1e-4).sqrt(); var = F.relu(cfg.get('vic_gamma', .3)-std).mean()
        cov = c.T@c/(len(c)-1); cov = (cov.square().sum()-cov.diagonal().square().sum())/D
        loss = mim+cfg.get('vic_var', 1.)*var+cfg.get('vic_cov', .1)*cov
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.); opt.step(); sched.step()
        mom = 1-(1-cfg.get('ema_start', .996))*(math.cos(math.pi*step/total)+1)/2
        with torch.no_grad():
            for a, b_ in zip(teacher.parameters(), student.parameters()):
                a.lerp_(b_, 1-mom)
        with torch.no_grad():
            hs = h_t[:, :N].flatten(0, 1); hs = hs[torch.randperm(len(hs), device=dev)[:4096]]
            sv = torch.linalg.svdvals(hs-hs.mean(0)); erank = float(torch.exp(-(sv/sv.sum()*torch.log(sv/sv.sum()+1e-12)).sum()))
        for k, v in dict(loss=float(loss.detach()), mim=float(mim.detach()), var=float(var.detach()), cov=float(cov.detach()), student_std=float(std.detach().mean()), teacher_token_std=float(sd.mean()), grad=float(gn), erank=erank, momentum=mom).items():
            log[k] = log.get(k, 0.)+v
        n = 1 if args.smoke_test else 50
        if step % n == 0:
            print('STEP', step, json.dumps({k: round(v/n, 5) for k, v in log.items()}), f'{time.monotonic()-t0:.0f}s',
                  f'peak {torch.cuda.max_memory_allocated()/1e9:.1f}GB', flush=True); log = {}
        if step % cfg.get('probe_every', 500) == 0 or (args.smoke_test and step == total):
            r2 = state_probe(teacher, G1, oc, fit, test); print('PROBE step', step, 'R2', round(r2, 4), 'random init', round(r2_init, 4), flush=True)
            if r2 > best_r2:                                                  # keep the best-probe encoder (v2 run peaked at step 5000, then declined)
                best_r2 = r2; sd_ = lambda m: {k: v for k, v in m.state_dict().items() if k.split('.')[0] in ENC}
                torch.save(dict(student=sd_(student), teacher=sd_(teacher), step=step, probe_r2=r2, probe_r2_init=r2_init, config=cfg), out/'encoder.pt')
            if step == cfg.get('gate_step', 6000) and best_r2 < r2_init+.05:
                raise RuntimeError(f'GATE: best probe R2 {best_r2:.3f} does not beat random init {r2_init:.3f} by 0.05 at step {step}')
    (out/'pretrain_complete.json').write_text(json.dumps(dict(steps=stop, best_probe_r2=best_r2, random_init_r2=r2_init), indent=1))


if __name__ == '__main__':
    main()
