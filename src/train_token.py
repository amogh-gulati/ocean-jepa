"""Train the token-latent JEPA (token_jepa.TokenJEPA) with the LeWM objective (+ optional SADL), one GPU (2026-12-16).

Per optimizer step, `batch` windows of K+2 true pentads (training set only). Half the windows (once the buffer holds
enough) start from the REPLAY buffer instead of truth: the model's own predicted token pair from an earlier step, at
its physical time, with the true frames of that time as targets (lead cap = cfg['replay_lead_cap'] pentads).
  targets   z_i = projector(encoder(x_i)) of the TRUE frames, WITH gradient (LeWM: no EMA, no stop-gradient)
  rollout   z^_{k+1} = predictor(z^_{k-1}, z^_k, forcing) for k = 1..K (starting pair = encoded truth or replay)
  pred      mean over k, ocean-weighted tokens of ||z^_k - z_k||^2 / D
  reg       CanonicalCapacityMatching(SIGReg) on (h, z) of the true frames (sadl_weight 0 = LeWM / SIGReg only)
  readout   weighted_loss(decode(z.detach()), x) on true frames (pixels never shape the latent)
Selection: train.free_selection (one 72-step free run over 2013-10..2014-10, same score as the grid JEPAs).
usage: train_token.py --config configs/TOK*.json [--resume] [--smoke-test]
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train
from train import CACHE, C, weighted_loss, free_selection
from token_jepa import TokenJEPA, geometry
from fastload import GPUFrames
from sadl_port.sigreg import SIGReg
from sadl_port.regularizers import CanonicalCapacityMatching


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', required=True)
    ap.add_argument('--resume', action='store_true'); ap.add_argument('--smoke-test', action='store_true')
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text()); dev = torch.device('cuda')
    torch.manual_seed(cfg['seed']); rng = np.random.default_rng(cfg['seed'])
    meta = json.loads((CACHE/'prepared.json').read_text()); geo = np.load(CACHE/'geometry.npz')
    A = np.load(CACHE/'anchors.npy', mmap_mode='r'); Fo = np.load(CACHE/'forcing.npy', mmap_mode='r')
    phase = torch.tensor(geo['phase'], dtype=torch.float32)
    nfr = int(max(meta['train_indices']))+1                              # 2026-12-16: training frames live on the GPU (fastload.py)
    X, FF = GPUFrames(A, nfr, dev).get, GPUFrames(Fo, nfr, dev).get
    model = TokenJEPA(cfg, *geometry(meta, geo)).to(dev)
    if cfg.get('init_encoder'):          # 2026-12-16 TOKVJ stage 2: pretrained (teacher) encoder from pretrain_token_vj.py
        enc = torch.load(C/cfg['init_encoder'], map_location='cpu', weights_only=False)['teacher']
        missing = model.load_state_dict(enc, strict=False); assert not missing.unexpected_keys, missing.unexpected_keys
        print('INIT ENCODER', cfg['init_encoder'], len(enc), 'tensors', flush=True)
    if cfg.get('freeze_encoder'):
        for n, q in model.named_parameters():
            if n.split('.')[0] in ('stem', 'patch', 'pos', 'globals', 'encoder'): q.requires_grad_(False)
    reg = CanonicalCapacityMatching(SIGReg(17, 1024), output_weight=cfg['sigreg_weight'], bridge_weight=cfg.get('sadl_weight', 0.),
                                    ridge=1e-3, snr=9.0, mode='reference_excitation_free_energy', demand_alpha=0.5).to(dev)
    K, B, D = cfg['rollout_steps'], cfg['batch_size'], cfg['token_dim']
    idx = np.asarray(meta['train_indices']); trainset = set(int(i) for i in idx)
    starts = np.array([i for i in idx if all(i+k in trainset for k in range(-2, K))])
    w_tok = model.token_ocean.clamp_min(0)[None, :, None]                      # ocean-weighted token loss
    result = C/'results'/(cfg['result_name']+('_smoke' if args.smoke_test else '')); result.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=cfg['learning_rate'], weight_decay=cfg.get('weight_decay', .05))
    total = cfg['steps']; warm = cfg.get('warmup_steps', 1000)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s+1)/warm)*(.5*(1+np.cos(np.pi*min(s, total)/total))*(1-.05)+.05))
    step0, best = 0, float('inf'); buffer = []
    if args.resume:
        ck = torch.load(result/'last.pt', map_location=dev, weights_only=False)
        model.load_state_dict(ck['state_dict']); opt.load_state_dict(ck['optimizer']); sched.load_state_dict(ck['scheduler']); step0, best = ck['step'], ck['best_selection']
        rng = np.random.default_rng([cfg['seed'], step0]); torch.manual_seed(cfg['seed']+step0)      # new draws, not a replay of step 1..
    print('TOKEN', json.dumps(dict(params=sum(p.numel() for p in model.parameters()), tokens=model.N+model.G, starts=len(starts), **cfg)), flush=True)
    hashes = {q.name: hashlib.sha256(q.read_bytes()).hexdigest() for q in (C/'scripts').glob('*.py')}
    nsteps = 6 if args.smoke_test else total; every = 3 if args.smoke_test else cfg.get('select_every', 1000)
    t0 = time.monotonic(); log = {}
    for step in range(step0+1, nsteps+1):
        model.train()
        nrep = B//2 if len(buffer) >= 2*B else 0
        picks = [buffer.pop(int(rng.integers(len(buffer)))) for _ in range(nrep)]
        tt = np.concatenate((rng.choice(starts, B-nrep), np.array([p['t'] for p in picks], dtype=int)))     # time of first target
        leads = np.concatenate((np.zeros(B-nrep, dtype=int), np.array([p['lead'] for p in picks], dtype=int)))
        frames = np.stack([np.arange(t-2, t+K) for t in tt])                                              # (B, K+2)
        x = X(frames.flatten()).view(B, K+2, *A.shape[1:])
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            h, z = model.encode(x.flatten(0, 1)); h = h.view(B, K+2, *h.shape[1:]); z = z.view(B, K+2, *z.shape[1:])
            zp, zc = z[:, 0], z[:, 1]
            if nrep:
                zp = torch.cat((zp[:B-nrep], torch.stack([p['zp'] for p in picks]).to(zp.dtype)))
                zc = torch.cat((zc[:B-nrep], torch.stack([p['zc'] for p in picks]).to(zc.dtype)))
            pred = 0.
            for k in range(K):
                t = tt+k; f3 = torch.cat((FF(t-2), FF(t-1), FF(t)), 1)
                zn = model.predict(zp, zc, f3, phase[t].to(dev))
                pred = pred+(((zn.float()-z[:, k+2].float()).square().mean(-1, keepdim=True)*w_tok).sum((1, 2))/w_tok.sum()).mean()/K
                zp, zc = zc, zn
            # regularizer on (h, z) of true frames: S random tokens (ocean > 0.1 or global) x 4 frames
            okt = torch.nonzero(model.token_ocean > .1).flatten()
            sel = okt[torch.randperm(len(okt), device=dev)[:cfg.get('reg_tokens', 1024)//B]]
            fr = torch.randperm(K+2, device=dev)[:4]
            hs = h[:, fr][:, :, sel].permute(0, 2, 1, 3).reshape(-1, 4, D)                             # (B*S, T, D)
            zs = z[:, fr][:, :, sel].permute(1, 0, 2, 3).reshape(4, -1, D)                             # (T, B*S, D)
            r = reg(hs.float(), zs.float())
            ro = torch.arange(1, K+2, 3)
            readout = weighted_loss(model, model.decode(z[:, ro].flatten(0, 1).detach()).float(), x[:, ro].flatten(0, 1))
            loss = pred+r['loss']+cfg.get('readout_weight', 1.)*readout
        opt.zero_grad(set_to_none=True); loss.backward()
        # clip the readout separately: its (detached-latent) gradient must not shrink the encoder/predictor update
        ro_params = [q for n, q in model.named_parameters() if n.split('.')[0] in ('unpatch', 'decoder', 'gproj')]
        jepa_params = [q for n, q in model.named_parameters() if n.split('.')[0] not in ('unpatch', 'decoder', 'gproj') and q.requires_grad]
        gn = torch.nn.utils.clip_grad_norm_(jepa_params, cfg.get('clip', 1.)); torch.nn.utils.clip_grad_norm_(ro_params, cfg.get('clip', 1.))
        opt.step(); sched.step()
        # replay: push the final predicted pair if it can continue inside the training set and below the lead cap
        with torch.no_grad():
            for i in range(B):
                tn, ln = int(tt[i])+K, int(leads[i])+K
                if ln+K <= cfg['replay_lead_cap'] and all(tn+k in trainset for k in range(-2, K)):
                    buffer.append(dict(zp=zp[i].detach().to(torch.bfloat16), zc=zc[i].detach().to(torch.bfloat16), t=tn, lead=ln))
            del buffer[:max(0, len(buffer)-cfg.get('buffer_size', 64))]
        parts = dict(loss=float(loss.detach()), pred=float(pred), readout=float(readout), sigreg=float(r['sigreg_loss']), sadl=float(r['rvp_loss']),
                     capacity_gap=float(r['capacity_gap']), input_capacity=float(r['input_capacity']), output_capacity=float(r['output_capacity']),
                     z_std=float(z.float().std(1).mean()), grad=float(gn), replay=nrep, mean_lead=float(leads.mean()))
        for k, v in parts.items(): log[k] = log.get(k, 0.)+v
        if step % (1 if args.smoke_test else 50) == 0:
            n = 1 if args.smoke_test else 50
            print('STEP', step, json.dumps({k: round(v/n, 5) for k, v in log.items()}), f'{time.monotonic()-t0:.0f}s',
                  f'peak {torch.cuda.max_memory_allocated()/1e9:.1f}GB', flush=True); log = {}
        if step % every == 0 or step == nsteps:
            model.eval(); score = free_selection(model, meta['selection_indices'], dev)
            print('SELECT', json.dumps(dict(step=step, selection_anchor=score)), flush=True)
            ck = dict(state_dict=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(), step=step, epoch=step,
                      best_selection=min(best, score), config=cfg, source_hashes=hashes)
            torch.save(ck, result/'last.pt')
            if score < best:
                best = score; torch.save(ck, result/'best.pt')
            with open(result/'history.jsonl', 'a') as fh: fh.write(json.dumps(dict(step=step, selection_anchor=score, **{k: v for k, v in parts.items()})) + '\n')
    (result/'training_complete.json').write_text(json.dumps(dict(steps=nsteps, best_selection=best), indent=1))


if __name__ == '__main__':
    main()
