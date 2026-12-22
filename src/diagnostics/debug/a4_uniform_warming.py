"""Question A4: does channel_norm (per-cell layer norm over the 48 latent channels) hide a uniform warming?
8 test frames x (2014-22). Perturbations p: warm all T levels by dT (0.01..1 C), each T level alone by 0.1 C, upper 700 m only,
all salinity +0.02 psu, and a same-rms control (a real frame-to-frame T difference, 1 yr apart, scaled to area rms 0.1 C).
y = encoder output before the norm, z = channel_norm(y).
  erased       share of |dy|^2 (area mean, after dividing by the cell's channel std of y) lying in the two directions the
               norm removes: the constant vector and y-mean(y) itself. A random direction in 48-d gives 2/48 = 0.042.
  dz_step      area-mean |dz|^2 / mean one-step change |z_t - z_{t-1}|^2
  recovered    area-mean decoded change D(z')-D(z) per T level, in C, / dT  (1 = warming fully seen by encoder + decoder)
  pattern      for the control: regression slope of decoded on applied T change over wet cells
Also natural: slope and correlation over the 598 test frames of global-mean T per level, decoder(teacher(x)) on truth
(results/diag_recon/*_recon/anchors.npy), raw and after removing the mean annual cycle.
out: results/debug/a4_uniform_warming.json"""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from dbg_common import *
torch.set_grad_enabled(False)
ids = np.linspace(T_TEST0, T_TEST0+590, 8).round().astype(int); x = X(ids); xp = X(ids-1); xy = X(ids-73)
mT = W77[38:57]; res = {}
tolev = lambda d: (wmean(d[:, 38:57], mT)*std[38:57]).mean(0)                      # (19,) C
for run in ('J1', 'J2', 'VJ2', 'J2R3', 'J1b', 'J2b'):
    m = load(run); enc = m.teacher; r = {}
    y = enc.net(x); z = channel_norm = torch.nn.functional.layer_norm(y.permute(0, 2, 3, 1), (48,)).permute(0, 3, 1, 2)
    assert torch.allclose(z, enc(x), atol=1e-5)
    step = float(wmean((z-enc(xp)).square().mean(1)).mean()); d0 = m.decoder(z)
    yc = y-y.mean(1, keepdim=True); sd = yc.square().mean(1, keepdim=True).sqrt(); yn = yc/sd      # |yn|^2 = 48
    def test(dx):
        y2 = enc.net(x+dx); z2 = torch.nn.functional.layer_norm(y2.permute(0, 2, 3, 1), (48,)).permute(0, 3, 1, 2)
        dy = (y2-y)/sd; tot = wmean(dy.square().sum(1)); c = dy.mean(1).square()*48; s = (dy*yn).sum(1).square()/48
        return (dict(erased=float((wmean(c+s)/tot).mean()), erased_shift=float((wmean(c)/tot).mean()), erased_scale=float((wmean(s)/tot).mean()),
                     dz_step=float(wmean((z2-z).square().mean(1)).mean()/step)), m.decoder(z2)-d0)
    for dT in (.01, .03, .1, .3, 1.):
        dx = torch.zeros_like(x); dx[:, 38:57] = dT/std[38:57, None, None]*(mT > 0)
        a, dd = test(dx); r[f'T+{dT}'] = dict(**a, recovered=(tolev(dd)/dT).tolist())
    dx = torch.zeros_like(x); dx[:, 38:48] = .1/std[38:48, None, None]*(mT[:10] > 0); a, dd = test(dx); r['T0-700+0.1'] = dict(**a, recovered=(tolev(dd)/.1).tolist())
    M = []
    for j in range(19):
        dx = torch.zeros_like(x); dx[:, 38+j] = .1/std[38+j]*(mT[j] > 0); a, dd = test(dx); M.append((tolev(dd)/.1).tolist())
    r['single_level_response'] = M
    dx = torch.zeros_like(x); dx[:, 57:76] = .02/std[57:76, None, None]*(W77[57:76] > 0); a, dd = test(dx); r['S+0.02'] = dict(**a, recovered=((wmean(dd[:, 57:76], W77[57:76])*std[57:76]).mean(0)/.02).tolist())
    dx = torch.zeros_like(x); dx[:, 38:57] = (x-xy)[:, 38:57]; rms = (wmean(dx[:, 38:57].square(), mT).sqrt()*std[38:57])      # (8,19) C
    dx[:, 38:57] *= (.1/rms.clamp_min(1e-9))[:, :, None, None]; a, dd = test(dx)
    num = wmean(dd[:, 38:57]*dx[:, 38:57], mT)/wmean(dx[:, 38:57].square(), mT); r['control_yearly_diff_rms0.1'] = dict(**a, pattern=num.mean(0).tolist())
    p = R/'diag_recon'/f'{RUNS[run]}_recon'/'anchors.npy'
    if p.exists():
        a = np.load(p, mmap_mode='r'); g = lambda q: (wmean(torch.tensor(np.asarray(q, dtype=np.float32)), mT)*std[38:57]).numpy()
        pr = np.concatenate([g(a[j:j+20, 38:57]) for j in range(0, 598, 20)]); tr = np.concatenate([g(A[T_TEST0+j:T_TEST0+min(j+20, 598), 38:57]) for j in range(0, 598, 20)])
        ph = phase[T_TEST0:T_TEST0+598]; de = lambda q: q-np.stack([q[ph == v].mean(0) for v in range(73)])[ph]
        for nm, f in (('raw', lambda q: q-q.mean(0)), ('deseason', de)):
            P, T = f(pr), f(tr); r[f'natural_{nm}'] = dict(slope=((P*T).sum(0)/(T*T).sum(0)).tolist(), corr=((P*T).sum(0)/np.sqrt((P*P).sum(0)*(T*T).sum(0))).tolist())
        r['natural_rms_err_C'] = np.sqrt(((pr-tr)**2).mean(0)).tolist(); r['natural_std_C'] = tr.std(0).tolist()
    res[run] = r
    f = lambda v: np.round(np.asarray(v)[[0, 3, 7, 10, 12, 15, 18]], 2).tolist()
    print(run, 'one-step |dz|^2', round(step, 5))
    for k, v in r.items():
        if isinstance(v, dict): print('  ', k, {q: (f(w) if isinstance(w, list) else round(w, 4)) for q, w in v.items()})
    print('   single-level diag', f(np.diag(np.array(M))), 'rms err C', f(r.get('natural_rms_err_C', np.zeros(19))), 'std C', f(r.get('natural_std_C', np.zeros(19))), flush=True)
(D/'a4_uniform_warming.json').write_text(json.dumps(res, indent=1))
