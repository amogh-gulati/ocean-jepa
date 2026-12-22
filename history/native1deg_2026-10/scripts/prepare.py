"""Native 1-degree cache: training-only normalization and climatology; anchors are 1-deg anomalies.

Split (configs/baseline.json): the standard middle-holdout split of the 4-deg SG (Samudra's fit_times: 1990-1998 and
110-day buffers removed; selection 2013-10 .. 2014-10). Every statistic uses training frames only, and statistics
that pair consecutive frames use only pairs consecutive in time inside training. Same definitions as
jepa_middle_holdout_2026-10-15/scripts/prepare.py without the 4x4 pooling (so no within-block variance channels),
except that delta_std is a wet-area-weighted RMS (the 4-deg version averaged over land zeros too).
"""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import xarray as xr
import zarr

C = Path(__file__).resolve().parents[1]
NAMES = [f'{v}_{k}' for v in ('uo', 'vo', 'thetao', 'so') for k in range(19)] + ['zos']
DZ = [5, 10, 15, 20, 30, 50, 70, 100, 150, 200, 250, 300, 400, 500, 600, 800, 1000, 1000, 1000]


def main():
    cfg = json.loads((C/'configs/baseline.json').read_text())
    dest = C/'cache'
    if (dest/'prepared.json').exists():
        print('Cache already complete', flush=True); return
    ds = xr.open_zarr(Path(cfg['data_root'])/'OM4.zarr', chunks=None)
    alltimes = ds.time.values
    times = np.array([str(t)[:10] for t in alltimes])
    indices = np.flatnonzero(times >= cfg['train_start'])
    times, tvals = times[indices], alltimes[indices]
    fit_dates = {str(t)[:10] for t in np.load(cfg['fit_times'], allow_pickle=True)['fit_times']}
    train = np.flatnonzero(np.isin(times, sorted(fit_dates)))
    assert len(train) == len(fit_dates) == 2129, (len(train), len(fit_dates))
    selection = np.flatnonzero((times > cfg['train_end']) & (times <= cfg['selection_end']))
    holdout = np.flatnonzero((times >= cfg['evaluation_start']) & (times <= cfg['evaluation_end']))
    assert not set(train) & set(selection) and not set(train) & set(holdout)
    pairs = train[:-1][np.diff(train) == 1]
    phase = np.array([(t.timetuple().tm_yday-1)//5 for t in tvals]) % 73
    lat, lon = ds.y.values, ds.x.values
    area = np.cos(np.deg2rad(lat))[:, None]*np.ones((1, len(lon)))
    masks = np.stack([ds[f'mask_{int(n.rsplit("_", 1)[1]) if "_" in n else 0}'].values for n in NAMES]).astype(np.float32)
    T, H, W = len(times), len(lat), len(lon)
    anchors = np.lib.format.open_memmap(dest/'anchors.npy', mode='w+', dtype=np.float16, shape=(T, 77, H, W))
    climate = np.lib.format.open_memmap(dest/'climatology.npy', mode='w+', dtype=np.float16, shape=(77, 73, H, W))
    forcing = np.lib.format.open_memmap(dest/'forcing.npy', mode='w+', dtype=np.float32, shape=(T, 3, H, W))
    root = zarr.open(str(Path(cfg['data_root'])/'OM4.zarr'), mode='r')
    summaries = {}

    def seasonal_of(raw):
        s = np.stack([raw[train[phase[train] == p]].mean(axis=0) for p in range(73)])
        return sum(np.roll(s, k, axis=0) for k in range(-2, 3))/5         # circular 5-pentad smoothing

    def channel(i):
        name, start = NAMES[i], time.monotonic()
        raw = np.asarray(root[name][indices[0]:], dtype=np.float32)
        m = masks[i] > 0; wet = masks[i]*area
        if not np.isfinite(raw[:, m]).all():
            raise ValueError(f'{name}: nonfinite ocean cells')
        raw = np.where(m[None], raw, 0)
        mu = float((raw[train].mean(axis=0, dtype=np.float64)*wet).sum()/wet.sum())
        second = float(((raw[train].astype(np.float64)**2).mean(axis=0)*wet).sum()/wet.sum())
        std = max(float(np.sqrt(max(second-mu*mu, 0))), 1e-5)
        seasonal = seasonal_of(raw)
        climate[i] = seasonal
        anomaly = np.where(m[None], (raw-seasonal[phase])/std, 0).astype(np.float32)
        anchors[:, i] = anomaly
        d2 = np.zeros((H, W)); n = 0
        for c in np.array_split(pairs, 16):
            d2 += ((anomaly[c+1]-anomaly[c]).astype(np.float64)**2).sum(0); n += len(c)
        dstd = float(np.sqrt((d2/n*wet).sum()/wet.sum()))
        astd = float(np.sqrt(((anomaly[train[::4]].astype(np.float64)**2).mean(0)*wet).sum()/wet.sum()))
        print(f'PREPARED {name} {time.monotonic()-start:.1f}s std={std:.4g} delta_std={dstd:.4g} anomaly_std={astd:.4g}', flush=True)
        return i, dict(mean=mu, std=std, delta_std=max(dstd, 1e-4), anomaly_std=astd)

    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        for i, s in ex.map(channel, range(77)):
            summaries[NAMES[i]] = s
    for i, name in enumerate(('tauuo', 'tauvo', 'hfds')):
        raw = np.asarray(root[name][indices[0]:], dtype=np.float32)
        seasonal = seasonal_of(raw)
        anomaly = np.where(masks[0][None] > 0, raw-seasonal[phase], 0)
        std = max(float(np.sqrt((np.mean(anomaly[train]**2, axis=0)*area*masks[0]).sum()/(area*masks[0]).sum())), 1e-5)
        forcing[:, i] = anomaly/std
        summaries[name] = dict(std=std)
        np.save(dest/f'{name}_climatology.npy', seasonal)
        print('PREPARED forcing', name, flush=True)
    anchors.flush(); climate.flush(); forcing.flush()
    np.savez(dest/'geometry.npz', mask=masks, area=area.astype(np.float32), lat=lat, lon=lon, dz=np.array(DZ), phase=phase, source_indices=indices)
    meta = dict(config=cfg, variables=NAMES, times=times.tolist(), train_indices=train.tolist(), selection_indices=selection.tolist(),
                holdout_indices=holdout.tolist(), stats=summaries, shape=[T, 77, H, W],
                source_metadata_sha256=hashlib.sha256((Path(cfg['data_root'])/'OM4.zarr/.zmetadata').read_bytes()).hexdigest(),
                fitted_period=[times[train[0]], times[train[-1]]], excluded=[times[train[np.flatnonzero(np.diff(train) > 1)[0]]+1], times[train[np.flatnonzero(np.diff(train) > 1)[0]+1]-1]],
                all_statistics_training_only=True)
    (dest/'prepared.json').write_text(json.dumps(meta, indent=2))
    print('COMPLETE', meta['shape'], 'train', len(train), 'selection', len(selection), 'holdout', len(holdout), 'excluded', meta['excluded'], flush=True)


if __name__ == '__main__':
    main()
