"""Score trivial forecasts with the exact scorecard code (evaluate.long_run / short): climatology (zero anomaly) and
persistence (the initial state held fixed). Writes results/baselines.json."""
import json, torch
import evaluate
evaluate.dev = 'cpu'
torch.set_num_threads(32)


class Hold(torch.nn.Module):
    noise_channels = 0

    def __init__(self, clim):
        super().__init__(); self.clim = clim

    def initialize(self, previous, current):
        return (previous, torch.zeros_like(current) if self.clim else current)

    def advance(self, state, *args):
        return state


ctx = evaluate.Ctx()
out = {}
for name, clim in (('climatology', True), ('persistence', False)):
    m = Hold(clim); m._eval_name = name
    lr = evaluate.long_run(ctx, m); sh = evaluate.short(ctx, m)
    out[name] = dict(map8=lr['sst_mean_map_mae_1deg'], yearly=lr['yearly_sst_map_mae'], heat_trend=lr['heat_trend_ZJ_yr'],
                     short={k: (v['sst4_c'], v['sst1_c']) for k, v in sh.items()})
    print(name, json.dumps(out[name]), flush=True)
json.dump(out, open(evaluate.C/'results/baselines.json', 'w'), indent=1)
