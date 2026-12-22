"""Scorecard (evaluate.long_run / short, held-out 1990s) of a pure JEPA decoded by its flow decoder: one sampled member,
AR(1) noise memory (30 d), fixed seed. usage: eval_flowdec.py NAME JEPA_CKPT FLOWDEC_DIR"""
import json, sys, torch
import evaluate
from train_flowdec import load_jepa, calendar, FlowGenerator


class Sampled(torch.nn.Module):
    """JEPA latent rollout; fields = deterministic readout + one flow sample whose noise is AR(1) in time."""
    noise_channels = 0

    def __init__(self, jepa, gen, lead_aware=False):
        super().__init__(); self.jepa, self.gen, self.xi, self.lead_aware, self.steps, self.mu = jepa, gen, None, lead_aware, 0, None

    def _sample(self, state, phase):
        z = state[3]; mu = state[1] if self.jepa.readout_increment else self.jepa.decoder(z)
        self.mu = mu
        b, _, h, w = mu.shape
        self.xi = self.gen.init_noise(b, h, w, mu.device) if self.xi is None or self.xi.shape[0] != b else self.gen.next_noise(self.xi)
        r = self.gen(mu.float(), torch.zeros_like(mu.float()), z.float(), None, self.jepa.geography, calendar(phase), torch.full((b,), float(self.steps if self.lead_aware else 0), device=mu.device), self.xi, self.jepa.weight[0])
        return state[:1]+(mu.float()+r,)+state[2:]

    def initialize(self, previous, current):
        self.xi = None; self.steps = 0; self.mu = None
        return self.jepa.initialize(previous, current)

    def advance(self, state, fprev, fnext, phase, ftarget=None):
        self.steps += 1                                    # lead = steps since the truth initialization (clamped at 73 in the generator)
        if self.jepa.readout_increment and self.mu is not None:
            state = state[:1]+(self.mu,)+state[2:]         # the running sum carries the deterministic fields, not the sample
        return self._sample(self.jepa.advance(state, fprev, fnext, phase, ftarget), phase)


def main():
    name, jck, fdir = sys.argv[1:4]
    jepa, meta, geo, ck = load_jepa(jck, evaluate.dev)
    fd = torch.load(f'{fdir}/flowdec.pt', map_location='cpu', weights_only=False)
    gen = FlowGenerator(fd['latent_channels'], width=fd['width'], blocks=fd.get('blocks', 2)); gen.load_state_dict(fd['state_dict']); gen = gen.to(evaluate.dev).eval()
    model = Sampled(jepa, gen, fd.get('lead_aware', False)); model._eval_name = name
    ctx = evaluate.Ctx()
    with torch.no_grad():
        torch.manual_seed(0); lr = evaluate.long_run(ctx, model)
        torch.manual_seed(1); sh = evaluate.short(ctx, model)
    path = evaluate.C/'results/scorecard.json'; res = json.loads(path.read_text())
    res[name] = dict(checkpoint=jck, flowdec=fdir, epoch=ck['epoch'], short=sh, **lr, stochastic_member_seed=0, flow_lead_aware=fd.get('lead_aware', False))
    path.write_text(json.dumps(res, indent=1))
    y = lr['years'][-1]
    print(name, '8yr map', round(lr['sst_mean_map_mae_1deg'], 3), 'yearly', [round(v, 3) for v in lr['yearly_sst_map_mae']], 'heat trend', round(lr['heat_trend_ZJ_yr'], 2),
          'placement', round(lr['heat_placement_error'], 2), 'salt', round(lr['salt_placement_error'], 3),
          '\n  short', {k: (round(v['sst4_c'], 3), round(v['sst1_c'], 3)) for k, v in sh.items()},
          '\n  yr7 var pooled4', {k: round(y['pooled4'][k], 2) for k in ('globe/sst', 'globe/uv_upper', 'gulf_stream/uv_upper', 'globe/zos')},
          '\n  yr7 var native1', {k: round(y['native1'][k], 2) for k in ('globe/sst', 'globe/uv_upper', 'gulf_stream/uv_upper', 'globe/zos')}, flush=True)


if __name__ == '__main__':
    main()
