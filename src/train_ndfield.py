"""Train the field-aware normalized-delta readout (nd_field.FieldReadout) on a FROZEN pure JEPA (2026-12-16).

Streams: S free-run JEPA latent rollouts from truth at random training times (2-step truth initialization, exactly as
evaluation), each with its OWN running field x (starts at the true frame) and a lead budget drawn from 1..L (L = 146 =
2 years, the JEPA's replay cap); a stream restarts from truth when its budget is spent or its next frame leaves the
training set. Each optimizer step advances B streams by K steps: x_k = x_{k-1} + q*D(e_{k-1}, e_k, x_{k-1}) with BPTT
through D over the K steps; loss = mean_k area-weighted MSE of (x_k - truth_k)/q (Samudra-ND units: per channel equal,
q = delta_std). The new x (detached) is written back to the stream, so D is trained on its own drifted fields.
The JEPA is never updated. Latents are advanced in bfloat16 as in evaluation; the field sum is float32.
usage: train_ndfield.py --jepa CKPT --out DIR [--steps N --batch B --streams S --unroll K --lead L --width W --blocks N]
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train
from train_flowdec import load_jepa
from nd_field import FieldReadout, FieldModel


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--jepa', required=True); p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, default=20000); p.add_argument('--batch', type=int, default=4)
    p.add_argument('--streams', type=int, default=16); p.add_argument('--unroll', type=int, default=4)
    p.add_argument('--lead', type=int, default=146); p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--width', type=int, default=192); p.add_argument('--blocks', type=int, default=4); p.add_argument('--seed', type=int, default=15)
    p.add_argument('--forcing', type=int, default=0, help='0 = original readout; 6 = also feed forcing at t-1 and t (2026-12-16)')
    args = p.parse_args()
    dev = 'cuda'; torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    jepa, meta, geo, ck = load_jepa(args.jepa, dev)
    A = np.load(train.CACHE/'anchors.npy', mmap_mode='r'); Fo = np.load(train.CACHE/'forcing.npy', mmap_mode='r')
    phase = torch.tensor(geo['phase'], dtype=torch.float32)
    X = lambda ids: torch.tensor(np.stack([np.asarray(A[i], dtype=np.float32) for i in ids]), device=dev)
    FF = lambda ids: torch.tensor(np.stack([np.asarray(Fo[i], dtype=np.float32) for i in ids]), device=dev)
    idx = np.asarray(meta['train_indices']); trainset = set(int(i) for i in idx)
    starts = np.array([i for i in idx if i-1 in trainset and i-2 in trainset])
    ch = jepa.encoder.net[-1].out_channels
    ro = FieldReadout(ch, args.width, args.blocks, forcing=args.forcing).to(dev); fm = FieldModel(jepa, ro).to(dev)
    q = jepa.delta_scale.float().clamp_min(1e-8); W = jepa.weight.float(); wsum = W.sum((-2, -1)).clamp_min(1e-8)
    print('NDFIELD', json.dumps(dict(jepa_epoch=ck['epoch'], latent_channels=ch, params=sum(x.numel() for x in ro.parameters()),
                                     q_min=float(q.min()), **vars(args))), flush=True)
    S, L, K = args.streams, args.lead, args.unroll
    t = np.zeros(S, dtype=int); lead = np.zeros(S, dtype=int); budget = rng.integers(1, L+1, S)
    state = None; xs = None

    @torch.no_grad()
    def restart(rows):
        nonlocal state, xs
        t[rows] = rng.choice(starts, len(rows)); lead[rows] = 0; budget[rows] = rng.integers(1, L+1, len(rows)) if state is not None else budget[rows]
        new = jepa.initialize(X(t[rows]-2), X(t[rows]-1)); xn = new[1].float()
        if state is None:
            state, xs = new, xn; return
        r = torch.as_tensor(rows, device=dev)
        state = tuple(s.clone() for s in state); xs = xs.clone()
        for s, n in zip(state, new): s[r] = n.to(s.dtype)
        xs[r] = xn

    restart(np.arange(S))
    opt = torch.optim.AdamW(ro.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=.05)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic(); acc = 0.; accl = 0.
    for step in range(1, args.steps+1):
        # restart streams that cannot take K more steps inside the training set or whose budget is spent
        dead = [i for i in range(S) if lead[i]+K > budget[i] or any(int(t[i])+k not in trainset for k in range(K))]
        if dead: restart(np.array(dead))
        pick = rng.choice(S, args.batch, replace=False); pr = torch.as_tensor(pick, device=dev)
        # latent rollout of the picked streams for K steps (frozen JEPA, no grad)
        sub = tuple(s[pr] for s in state); lat = [sub[3]]; tt = t[pick].copy()
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            for k in range(K):
                sub = jepa.advance(sub, FF(tt+k-2), FF(tt+k-1), phase[tt+k].to(dev), FF(tt+k)); lat.append(sub[3])
        lat = [z.float() for z in lat]
        x = xs[pr]; loss = 0.
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            for k in range(K):
                f = torch.cat((FF(tt+k-1), FF(tt+k)), 1) if args.forcing else None     # forcing at t-1 and t (as in FieldModel.advance)
                x = fm.step(x, lat[k], lat[k+1], f)
                y = X(tt+k)
                loss = loss+((((x-y)/q).square()*W).sum((-2, -1))/wsum).mean()/K
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ro.parameters(), 1.); opt.step(); sched.step()
        with torch.no_grad():
            st = list(state)
            for i, s in enumerate(sub): st[i] = st[i].clone(); st[i][pr] = s.to(st[i].dtype)
            state = tuple(st); xs = xs.clone(); xs[pr] = x.detach()
            t[pick] += K; lead[pick] += K
        acc += float(loss); accl += float(lead[pick].mean())
        if step % 250 == 0:
            print('STEP', json.dumps(dict(step=step, loss=acc/250, mean_lead=accl/250, seconds=round(time.monotonic()-t0))), flush=True); acc = accl = 0.
        if step % 2000 == 0 or step == args.steps:
            torch.save(dict(state_dict=ro.state_dict(), width=args.width, blocks=args.blocks, latent_channels=ch, forcing=args.forcing, jepa=args.jepa, step=step, args=vars(args)), out/'ndfield.pt')
    (out/'training_complete.json').write_text(json.dumps(dict(steps=args.steps, jepa=args.jepa), indent=1))


if __name__ == '__main__':
    main()
