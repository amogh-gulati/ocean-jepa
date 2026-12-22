"""Sampling (flow) decoder on top of a heat-closing decoder (2026-12-16 night): train_flowdec_ddp.py unchanged, except that the frozen base may be
JEPA_CKPT+ndfield:DIR. The mean map mu is then the heat decoder's own running map; each sample has zero area mean per channel, so heat stays closed."""
import torch, train_flowdec_ddp as T, evaluate as ev
plain = T.load_jepa


def load(path, device):
    if '+ndfield:' not in path: return plain(path, device)
    _, meta, geo, ck = plain(path.split('+ndfield:')[0], 'cpu'); ev.dev = device; m, _ = ev.load(path); m.readout_increment = True
    for q in ('weight', 'geography', 'encoder'):
        if not hasattr(m, q): setattr(m, q, getattr(m.jepa, q))
    return m.requires_grad_(False), meta, geo, ck


T.load_jepa = load
if __name__ == '__main__': T.main()
