"""Generative (flow-matching) decoder for a trained pure JEPA, after the user's design: the latent carries the predictable
state, the decoder samples the unpredictable remainder. The JEPA is frozen. Training pairs are TRUE training frames x:
z = teacher(x), mu = deterministic decoder(z); the flow learns p(x - mu | z, mu) (FlowGenerator from the 4-deg campaign:
3-level U-Net, 16 Euler steps, AR(1) noise memory at sampling, per-channel area mean of each sample removed so it adds
no layer heat or salt). Never sees the 1990s holdout or the selection year.
With --rollout-lead L (>0) the pairs are instead the JEPA's OWN free-run states: STREAMS trajectories start from truth at
random training times and advance up to L steps (re-started at a random lead budget, or when the next frame leaves the
training set); the flow learns p(x_t - mu_t | z_t, mu_t, lead) with x_t the true frame at the same time, so it samples the
forecast spread that grows with lead (lead input clamped at 73 inside FlowGenerator).
usage: train_flowdec.py --jepa CKPT --out DIR [--steps N] [--batch B] [--rollout-lead L --streams S]"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
import train
from model import NativeJEPA, geometry
from flux_tables import build_tables
sys.path.insert(0, '/scratch/ag11542/ocean/replay_buffer/jepa_generative_decoder_2026-10-15/scripts')
from flow import FlowGenerator


def load_jepa(path, device):
    meta = json.loads((train.CACHE/'prepared.json').read_text()); geo = np.load(train.CACHE/'geometry.npz')
    ck = torch.load(path, map_location='cpu', weights_only=False); cfg = ck['config']
    m = NativeJEPA(cfg, *geometry(meta, geo)); m.set_flux_tables(build_tables(meta, train.CACHE)[0]); m.load_state_dict(ck['state_dict'])
    return m.to(device).eval().requires_grad_(False), meta, geo, ck


def calendar(phase):
    return torch.stack((torch.sin(2*torch.pi*phase/73), torch.cos(2*torch.pi*phase/73)), 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--jepa', required=True); p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, default=12000); p.add_argument('--batch', type=int, default=4)
    p.add_argument('--lr', type=float, default=3e-4); p.add_argument('--width', type=int, default=128); p.add_argument('--blocks', type=int, default=2); p.add_argument('--seed', type=int, default=15)
    p.add_argument('--rollout-lead', type=int, default=0); p.add_argument('--streams', type=int, default=16)
    args = p.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    jepa, meta, geo, ck = load_jepa(args.jepa, dev)
    A = np.load(train.CACHE/'anchors.npy', mmap_mode='r'); phase = torch.tensor(geo['phase'], dtype=torch.float32)
    Fo = np.load(train.CACHE/'forcing.npy', mmap_mode='r')
    idx = np.asarray(meta['train_indices'])
    weight = jepa.weight[0]; geography = jepa.geography
    X = lambda ids: torch.tensor(np.stack([np.asarray(A[i], dtype=np.float32) for i in ids]), device=dev)

    FF = lambda ids: torch.tensor(np.stack([np.asarray(Fo[i], dtype=np.float32) for i in ids]), device=dev)
    ww = (weight > 0).float()

    @torch.no_grad()
    def cond(x):
        z = jepa.teacher(x); return z, jepa.decoder(z)

    L = args.rollout_lead
    if L > 0:
        trainset = set(int(i) for i in idx)
        starts = np.array([i for i in idx if i-1 in trainset and i-2 in trainset])
        S = args.streams
        t = np.zeros(S, dtype=int); lead = np.zeros(S, dtype=int); budget = rng.integers(1, L+1, S)    # staggered first budgets
        state = None

        @torch.no_grad()
        def restart(rows):
            nonlocal state
            t[rows] = rng.choice(starts, len(rows)); lead[rows] = 0
            new = jepa.initialize(X(t[rows]-2), X(t[rows]-1))
            if state is None:
                state = new; return
            state = tuple(s.clone() for s in state)
            for s, n in zip(state, new): s[torch.as_tensor(rows, device=dev)] = n.to(s.dtype)

        @torch.no_grad()
        def stream_step():
            dead = [i for i in range(S) if lead[i] >= budget[i] or int(t[i]) not in trainset]
            if state is None: restart(np.arange(S))
            elif dead:
                restart(np.array(dead)); budget[dead] = L
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=dev == 'cuda'):
                adv = jepa.advance(state, FF(t-2), FF(t-1), phase[t].to(dev), FF(t))
            lead[:] += 1; tt = t.copy(); t[:] += 1
            return adv, tt

        def roll():
            nonlocal state
            state, tt = stream_step()
            return state[3].float(), state[1].float(), tt, lead.copy()

        # per-channel scale of the free-run residual x - mu over the first 2L stream steps (all leads)
        with torch.no_grad():
            ss = torch.zeros(77, device=dev); n = 0
            for _ in range(2*L):
                z, mu, tt, _ = roll(); x = X(tt)
                ss += (((x-mu)*ww).square().sum((-2, -1))/ww.sum((-2, -1)).clamp_min(1)).sum(0); n += len(tt)
            scale = (ss/n).sqrt().clamp_min(1e-4)
    else:
        # per-channel scale of the residual x - mu over training frames
        with torch.no_grad():
            ss = torch.zeros(77, device=dev)
            for ids in np.array_split(idx[::20], 27):
                x = X(ids); _, mu = cond(x); ss += (((x-mu)*ww).square().sum((-2, -1))/ww.sum((-2, -1)).clamp_min(1)).sum(0)
            scale = (ss/len(idx[::20])).sqrt().clamp_min(1e-4)
    ch = getattr(jepa.encoder, 'out_channels', None) or jepa.encoder.net[-1].out_channels
    gen = FlowGenerator(ch, width=args.width, blocks=args.blocks).to(dev); gen.scale.copy_(scale)
    opt = torch.optim.AdamW(gen.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=.05)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    print('FLOWDEC', json.dumps(dict(jepa_epoch=ck['epoch'], latent_channels=ch, params=sum(q.numel() for q in gen.parameters()), **vars(args))), flush=True)
    t0 = time.monotonic(); acc = 0.
    for step in range(1, args.steps+1):
        if L > 0:
            zs, mus, tt, ld = roll(); pick = rng.choice(len(tt), args.batch, replace=False)
            ids = tt[pick]; z, mu = zs[pick], mus[pick]; x = X(ids); leadv = torch.tensor(ld[pick], device=dev, dtype=torch.float32)
        else:
            ids = rng.choice(idx, args.batch, replace=False)
            x = X(ids); z, mu = cond(x); leadv = torch.zeros(len(ids), device=dev)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=dev == 'cuda'):
            loss = gen.loss(mu, torch.zeros_like(mu), z, geography, calendar(phase[ids].to(dev)), leadv, x, weight)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(gen.parameters(), 1); opt.step(); sched.step()
        acc += float(loss)
        if step % 250 == 0:
            print('STEP', json.dumps(dict(step=step, loss=acc/250, seconds=round(time.monotonic()-t0))), flush=True); acc = 0.
        if step % 3000 == 0 or step == args.steps:
            torch.save(dict(state_dict=gen.state_dict(), width=args.width, blocks=args.blocks, latent_channels=ch, scale=scale.cpu(), jepa=args.jepa, step=step, lead_aware=L > 0, rollout_lead=L), out/'flowdec.pt')
    (out/'training_complete.json').write_text(json.dumps(dict(steps=args.steps, jepa=args.jepa), indent=1))


if __name__ == '__main__':
    main()
