"""Experiment C (expC.py) on token JEPAs: token z painted back on the 1-degree grid so expC runs unchanged. (2026-12-16)
usage: expC_tokens.py NAME=RUN ...   RUN#random = same network, untrained. Output: results/expC/<NAME>/"""
import sys, json, types, numpy as np, torch
from pathlib import Path
C = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(C/'scripts'))
import evaluate as ev, expC
from token_jepa import TokenJEPA, geometry
class Enc(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x):
        z = self.m.encode(x)[1][:, :self.m.N].transpose(1, 2).unflatten(2, (self.m.ht, self.m.wt))
        return z.repeat_interleave(8, 2).repeat_interleave(8, 3)[:, :, 2:-2]
class W(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.teacher = Enc(m)
def load(spec):
    run, _, rnd = spec.partition('#'); d = torch.load(C/'results'/run/'best.pt', map_location='cpu', weights_only=False); torch.manual_seed(0)
    m = TokenJEPA(d['config'], *geometry(json.loads((C/'cache/prepared.json').read_text()), np.load(C/'cache/geometry.npz')))
    if not rnd: m.load_state_dict(d['state_dict'])
    return W(m).eval(), d.get('epoch', d.get('step'))
ev.load = load; expC.main()
