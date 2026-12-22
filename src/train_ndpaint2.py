"""Version 2 (2026-12-16 night): nd_paint2.PaintModel2 + loss on the GLOBAL heat error of each of the 4 layers, in units of that layer's typical 6-month change + --init (warm start, placement head reset).
Train the large delta-norm decoder (nd_paint.py) on a FROZEN JEPA's own free-run latents (2026-12-16).
Streams as in train_ndfield.py (truth start, own running map carried across optimizer steps, lead budget up to --lead), but
backpropagation through K steps grows 4 -> 12 -> 36 (6 months) and the own-map lead cap grows too (--plan steps:K:batch:leadcap,...; try 1 used
292 from the start and the untrained decoder's own maps ran away), and the previous map shown to the network is
blurred (p .1) or hidden (p .1) at random steps so it keeps using the latent (the sum itself always uses the true running map).
Loss = field error in units of the typical 5-day change (as train_ndfield) + with --heat 1: error of heat in 10-deg and 30-deg boxes x 4 depth layers,
in units of the typical 6-month change of those boxes (1 = no better than persistence at 6 months).
Training years only. Resumes from OUT/last.pt. Multi-GPU (torchrun): each rank has its own streams; gradients are averaged over ranks (batch in --plan is per GPU)."""
import argparse, builtins, json, math, os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train
from train_flowdec import load_jepa
from fastload import GPUFrames
from nd_paint import PaintReadout, TH
from nd_paint2 import PaintModel2, bounds
LAYERS = ((0, 5), (5, 10), (10, 14), (14, 19))                         # about 0-80, 80-650, 650-2000, 2000+ m


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--jepa', required=True); p.add_argument('--out', required=True); p.add_argument('--heat', type=int, default=1)
    p.add_argument('--plan', default='1500:4:4:36,1500:4:4:146,3000:12:2:292,5000:36:2:292'); p.add_argument('--streams', type=int, default=16);
    p.add_argument('--lr', type=float, default=1.5e-4); p.add_argument('--widths', default='224,448,896'); p.add_argument('--blocks', type=int, default=2)
    p.add_argument('--heat-weight', type=float, default=3.); p.add_argument('--layer-weight', type=float, default=3.); p.add_argument('--init', default=''); p.add_argument('--gap-weight', type=float, default=.1); p.add_argument('--seed', type=int, default=15); p.add_argument('--smoke', action='store_true')
    p.add_argument('--keep-place', action='store_true'); p.add_argument('--close-end', type=float, default=1.); p.add_argument('--close-steps', type=int, default=0)   # 2026-12-17: warm start keeping the placement head; fade the heat rule to close-end over close-steps
    args = p.parse_args(); rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1)); lr_ = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(lr_); dev = f'cuda:{lr_}'
    if world > 1: torch.distributed.init_process_group('nccl')
    print = builtins.print if rank == 0 else (lambda *a, **k: None)
    plan = [tuple(map(int, s.split(':'))) for s in args.plan.split(',')]
    if args.smoke: plan = [(6, *q[1:]) for q in plan]
    total = sum(s[0] for s in plan); out = Path(args.out+('_smoke' if args.smoke else '')); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); jepa, meta, geo, ck = load_jepa(args.jepa, dev); ch = jepa.encoder.net[-1].out_channels
    ro = PaintReadout(ch, tuple(map(int, args.widths.split(','))), args.blocks, heat=bool(args.heat)).to(dev); fm = PaintModel2(jepa, ro).to(dev)
    if args.init:
        ro.load_state_dict(torch.load(args.init, map_location=dev, weights_only=False)['state_dict']); None if args.keep_place else (torch.nn.init.zeros_(ro.place.weight), torch.nn.init.zeros_(ro.place.bias))
    opt = torch.optim.AdamW(ro.parameters(), lr=args.lr, weight_decay=1e-4); warm = min(500, total//5)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s+1)/warm)*(.03+.97*.5*(1+math.cos(math.pi*min(s, total)/total))))
    first = 0
    if (out/'last.pt').exists() and not args.smoke:
        d = torch.load(out/'last.pt', map_location=dev, weights_only=False); ro.load_state_dict(d['state_dict']); opt.load_state_dict(d['opt']); sched.load_state_dict(d['sched']); first = d['step']; print('RESUMED', first, flush=True)
    rng = np.random.default_rng([args.seed, first, rank]); torch.manual_seed(args.seed+first+1000003*rank)
    idx = np.asarray(meta['train_indices']); n = int(idx.max())+1; trainset = set(int(i) for i in idx)
    starts = np.array([i for i in idx if i-1 in trainset and i-2 in trainset])
    G = GPUFrames(np.load(train.CACHE/'anchors.npy', mmap_mode='r'), n, dev); GF = GPUFrames(np.load(train.CACHE/'forcing.npy', mmap_mode='r'), n, dev)
    X, FF, ph = G.get, GF.get, torch.tensor(geo['phase'], dtype=torch.float32, device=dev); q = jepa.delta_scale.float().clamp_min(1e-8); W = jepa.weight.float(); wsum = W.sum((-2, -1)).clamp_min(1e-8)
    fm.lo, fm.hi = bounds(G, n)
    area = jepa.flux_area.float().reshape(1, 1, 180, 360)
    def boxes(dx):
        """normalized temperature (b,19,h,w) -> heat per area in 10- and 30-deg boxes, 4 layers; and box areas"""
        h = torch.stack([(fm.hc[:, a:b]*dx[:, a:b]).sum(1) for a, b in LAYERS], 1); r = []
        for k in (10, 30):
            A = F.avg_pool2d(area, k)*k*k; r.append((F.avg_pool2d(h, k)*k*k/A.clamp_min(A.max()*1e-3), A))
        return r
    wmean = lambda e, A: (e*A).sum((-2, -1))/A.sum((-2, -1))
    glob = lambda dx: torch.stack([(fm.hc[:, a:b]*dx[:, a:b]).sum((1, 2, 3)) for a, b in LAYERS], 1)          # ZJ by layer
    with torch.no_grad():
        gl = torch.cat([glob(X(s+36)[:, TH]-X(s)[:, TH]) for s in np.array_split([i for i in idx[::9] if int(i)+36 in trainset], 40)]); gacc = gl.square().mean(0)
        ids = [i for i in idx[::9] if int(i)+36 in trainset]; acc = [0., 0.]
        for s in np.array_split(ids, max(1, len(ids)//8)):
            for j, (e, A) in enumerate(boxes(X(s+36)[:, TH]-X(s)[:, TH])): acc[j] = acc[j]+wmean(e.square(), A).sum(0)/len(ids)
    print('NDPAINT', json.dumps(dict(params=sum(x.numel() for x in ro.parameters()), total=total, layer_scale_ZJ=[round(float(v), 3) for v in gacc.sqrt()], box_scale=[[float(f'{v:.3g}') for v in a.sqrt()] for a in acc], **vars(args))), flush=True)
    blur = lambda x: F.interpolate(F.avg_pool2d(x, 6), scale_factor=6, mode='bilinear', align_corners=False)
    S = args.streams; t = np.zeros(S, int); lead = np.zeros(S, int); budget = np.zeros(S, int); st = {'s': None, 'x': None}

    @torch.no_grad()
    def restart(rows, K, L):
        t[rows] = rng.choice(starts, len(rows)); lead[rows] = 0; budget[rows] = rng.integers(K, L+1, len(rows))
        new = jepa.initialize(X(t[rows]-2), X(t[rows]-1)); xn = new[1].float()
        if st['s'] is None: st['s'], st['x'] = [z.float() for z in new], xn; return
        r = torch.as_tensor(rows, device=dev)
        for s, z in zip(st['s'], new): s[r] = z.float()
        st['x'][r] = xn

    def save(step, name='last.pt'):
        if rank: return
        torch.save(dict(kind='paint2', lo=fm.lo.cpu(), hi=fm.hi.cpu(), state_dict=ro.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, widths=tuple(map(int, args.widths.split(','))), blocks=args.blocks,
                        latent_channels=ch, heat=bool(args.heat), jepa=args.jepa, args=vars(args), close=float(fm.close)), out/name)
    step, t0, log, cnt = 0, time.monotonic(), {}, 0
    for stage, (ns, K, B, L) in enumerate(plan):
        if step+ns <= first: step += ns; continue
        torch.cuda.reset_peak_memory_stats(); restart(np.arange(S), K, L); ts = time.monotonic(); n0 = max(step, first)
        for step in range(n0+1, step+ns+1):
            dead = [i for i in range(S) if lead[i]+K > budget[i] or any(int(t[i])+k not in trainset for k in range(K))]
            tries = 0
            while dead:
                restart(np.array(dead), K, L); dead = [i for i in dead if any(int(t[i])+k not in trainset for k in range(K))]; tries += 1
            fm.close = 1-(1-args.close_end)*min(1., step/args.close_steps) if args.close_steps else args.close_end
            pick = rng.choice(S, B, replace=False); pr = torch.as_tensor(pick, device=dev); tt = t[pick].copy()
            sub = tuple(s[pr] for s in st['s']); lat = [sub[3].float()]
            with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                for k in range(K):
                    sub = jepa.advance(sub, FF(tt+k-2), FF(tt+k-1), ph[tt+k], FF(tt+k)); lat.append(sub[3].float())
            x = st['x'][pr]; lf = lh = lo = lg = ll = 0.; gaps = 0.; share = 0.
            for k in range(K):
                u = torch.rand(B, device=dev)[:, None, None, None]; xi = torch.where(u < .1, torch.zeros_like(x), torch.where(u < .2, blur(x), x))
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    x = fm.step(x, lat[k], lat[k+1], FF(tt+k-1), FF(tt+k), ph[tt+k], xi, ckpt=K > 4)
                y = X(tt+k); err = x-y
                lf = lf+((err/q).square()*W).sum((-2, -1)).div(wsum).mean()/K
                for j, (e, A) in enumerate(boxes(err[:, TH])): r2 = wmean(e.square(), A)/acc[j]; lh = lh+r2.detach().mean()/K/2; lo = lo+(2*((1+r2).sqrt()-1)).mean()/K/2      # logged error; optimized: grows linearly for large errors
                r3 = glob(err[:, TH]).square()/gacc; ll = ll+(2*((1+r3).sqrt()-1)).float().mean()/K; share = share+fm.last_share/K
                if args.heat: g = fm.last_gap_grad/fm.bscale; lg = lg+(2*((1+g.square()).sqrt()-1)).float().mean()/K; gaps += float(fm.last_gap.abs().mean())/K
            loss = lf+(args.heat_weight*lo+args.gap_weight*lg+args.layer_weight*ll if args.heat else 0.)
            opt.zero_grad(set_to_none=True); loss.backward()
            if world > 1:
                gs = [x.grad for x in ro.parameters() if x.grad is not None]; flat = torch.cat([z.flatten() for z in gs]); torch.distributed.all_reduce(flat); flat /= world; i = 0
                for z in gs: z.copy_(flat[i:i+z.numel()].view_as(z)); i += z.numel()
            gn = torch.nn.utils.clip_grad_norm_(ro.parameters(), 1.)
            if torch.isfinite(gn): opt.step()
            else: print('SKIP nonfinite gradient at', step, flush=True); opt.zero_grad(set_to_none=True); restart(np.arange(S), K, L); sched.step(); continue
            sched.step()
            with torch.no_grad():
                for s, z in zip(st['s'], sub): s[pr] = z.float()
                st['x'][pr] = x.detach(); t[pick] += K; lead[pick] += K
            for k_, v in dict(field=float(lf), heat_boxes=float(lh), layers=float(ll), up=float(share[:10].sum()), mid=float(share[10:14].sum()), deep=float(share[14:].sum()), err_deep_ZJ=float(glob(err[:, TH])[:, 3].mean()), gap_ZJ=gaps, close=fm.close, grad=float(gn), lead=float(lead[pick].mean())).items(): log[k_] = log.get(k_, 0.)+v
            cnt += 1; every = 2 if args.smoke else 50
            if step % every == 0:
                print('STEP', step, f'K{K}', json.dumps({a: round(v/cnt, 4) for a, v in log.items()}), f'{time.monotonic()-t0:.0f}s {(time.monotonic()-ts)/(step-n0):.2f}s/step peak {torch.cuda.max_memory_allocated()/1e9:.0f}GB', flush=True); log, cnt = {}, 0
            if step % 250 == 0: save(step)
    save(step, 'ndfield.pt')
    if rank == 0: (out/'training_complete.json').write_text(json.dumps(dict(steps=step, jepa=args.jepa, gpus=world), indent=1))
    if world > 1: torch.distributed.barrier(); torch.distributed.destroy_process_group()
    print('TRAIN DONE', flush=True)


if __name__ == '__main__':
    main()
