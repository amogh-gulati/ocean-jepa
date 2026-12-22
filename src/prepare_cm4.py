"""CM4 piControl cache for self-supervised pretraining and extra dynamics data (2026-12-16).

Source: replay_buffer/cm4_experiment_data/osn_downloads/CM4_5daily_v0.4.0.zarr (GFDL CM4 piControl, model years 151-350,
14,600 pentads, no-leap calendar). Verified before writing: identical 1-degree grid (lat/lon max diff 0) and identical
19-level wet mask to the OM4 cache (0 mismatched cells per level).
Anomalies follow scripts/prepare.py exactly EXCEPT the climatology: CM4 is a different (pre-industrial, coupled) climate,
so each cell's 73-pentad seasonal cycle (5-pentad circular smoothing) is computed from CM4 itself over all 200 years,
then divided by the OM4 TRAINING channel std (cache/prepared.json) so units match the OM4 anchors. Forcing likewise:
(raw - CM4 seasonal) / OM4 forcing std. Nothing in cache/ is modified. Output: cache_cm4/{anchors,forcing}.npy, prepared.json.
"""
import concurrent.futures, json, time
from pathlib import Path
import numpy as np, xarray as xr, zarr

C = Path(__file__).resolve().parents[1]
SRC = Path('/scratch/ag11542/ocean/replay_buffer/cm4_experiment_data/osn_downloads/CM4_5daily_v0.4.0.zarr')
NAMES = [f'{v}_{k}' for v in ('uo', 'vo', 'thetao', 'so') for k in range(19)] + ['zos']


def main():
    dest = C/'cache_cm4'; dest.mkdir(exist_ok=True)
    if (dest/'prepared.json').exists():
        print('Cache already complete', flush=True); return
    om4 = json.loads((C/'cache/prepared.json').read_text()); geo = np.load(C/'cache/geometry.npz')
    masks, area = geo['mask'], geo['area']
    ds = xr.open_zarr(SRC, consolidated=True)
    assert np.abs(ds.y.values-geo['lat']).max() == 0 and np.abs(ds.x.values-geo['lon']).max() == 0
    times = ds.time.values; T, H, W = len(times), 180, 360
    phase = np.array([(t.dayofyr-1)//5 for t in times]) % 73
    root = zarr.open(str(SRC), mode='r')
    anchors = np.lib.format.open_memmap(dest/'anchors.npy', mode='w+', dtype=np.float16, shape=(T, 77, H, W))
    forcing = np.lib.format.open_memmap(dest/'forcing.npy', mode='w+', dtype=np.float32, shape=(T, 3, H, W))

    def seasonal_of(raw):
        s = np.stack([raw[phase == p].mean(axis=0) for p in range(73)])
        return sum(np.roll(s, k, axis=0) for k in range(-2, 3))/5

    def load(name):
        if name in ('zos', 'tauuo', 'tauvo', 'hfds'):
            return np.asarray(root[name][:], dtype=np.float32)
        v, k = name.rsplit('_', 1)
        return np.asarray(root[v][:, int(k)], dtype=np.float32)

    summaries = {}

    def channel(i):
        name, start = NAMES[i], time.monotonic()
        raw = load(name); m = masks[i] > 0; wet = masks[i]*area
        bad = int((~np.isfinite(raw[:, m])).sum())
        raw = np.where(m[None] & np.isfinite(raw), raw, 0)
        std = om4['stats'][name]['std']
        mean_cm4 = float((raw.mean(0, dtype=np.float64)*wet).sum()/wet.sum())
        seasonal = seasonal_of(raw)
        anomaly = np.where(m[None], (raw-seasonal[phase])/std, 0).astype(np.float32)
        anchors[:, i] = anomaly
        astd = float(np.sqrt(((anomaly[::4].astype(np.float64)**2).mean(0)*wet).sum()/wet.sum()))
        print(f'PREPARED {name} {time.monotonic()-start:.1f}s anomaly_std={astd:.4g} (OM4 {om4["stats"][name]["anomaly_std"]:.4g}) '
              f'mean CM4-OM4 = {(mean_cm4-om4["stats"][name]["mean"])/std:+.3f} OM4 std, nonfinite wet {bad}', flush=True)
        return i, dict(anomaly_std=astd, om4_anomaly_std=om4['stats'][name]['anomaly_std'], mean=mean_cm4,
                       mean_offset_in_om4_std=(mean_cm4-om4['stats'][name]['mean'])/std, nonfinite_wet=bad)

    with concurrent.futures.ThreadPoolExecutor(6) as ex:
        for i, s in ex.map(channel, range(77)):
            summaries[NAMES[i]] = s
    for j, name in enumerate(('tauuo', 'tauvo', 'hfds')):
        raw = load(name); raw = np.where(np.isfinite(raw), raw, 0)
        forcing[:, j] = np.where(masks[0][None] > 0, raw-seasonal_of(raw)[phase], 0)/om4['stats'][name]['std']
        print('PREPARED forcing', name, flush=True)
    anchors.flush(); forcing.flush()
    meta = dict(source=str(SRC), times=[str(t)[:10] for t in times], phase=phase.tolist(), shape=[T, 77, H, W], stats=summaries,
                note='CM4 piControl anomalies vs CM4 own seasonal climatology (all 200 years), scaled by OM4 training std; '
                     'grid and wet mask identical to cache/. For pretraining / extra dynamics data only; never evaluated as OM4.')
    (dest/'prepared.json').write_text(json.dumps(meta, indent=1))
    print('COMPLETE', meta['shape'], flush=True)


if __name__ == '__main__':
    main()
