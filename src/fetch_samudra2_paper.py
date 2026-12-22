"""Download the Samudra 2 authors' own 1-degree paper rollout (public: m2lines-pubs/Samudra/models/samudra2-paper/onedeg) and convert it to the
anchor layout (598,77,180,360) float32 relative to this campaign's cache -> results/samudra_controls_paper/v2paper/anchors.npy (2026-12-16)."""
import re, sys, json, time, urllib.request, urllib.parse, numpy as np; from pathlib import Path; from concurrent.futures import ThreadPoolExecutor
C = Path(__file__).resolve().parents[1]; O = 'https://nyu1.osn.mghpcc.org/m2lines-pubs'; PRE = 'Samudra/models/samudra2-paper/onedeg/'; D = C/'data_samudra2_paper'
def get(u):
    for i in range(6):
        try: return urllib.request.urlopen(u, timeout=120).read()
        except Exception as e: err = e; time.sleep(2*i+1)
    raise err
keys, tok = [], ''
while True:
    x = get(f'{O}?list-type=2&prefix={PRE}'+(f'&continuation-token={urllib.parse.quote(tok)}' if tok else '')).decode(); keys += [(k, int(s)) for k, s in re.findall(r'<Key>([^<]*)</Key>.*?<Size>(\d+)</Size>', x, re.S)]
    m = re.search(r'<NextContinuationToken>([^<]*)', x)
    if not m: break
    tok = m.group(1)
keys = [(k, s) for k, s in keys if not k.endswith('ema_ckpt.pt') and not k.endswith('/')]; print('files', len(keys), 'GB', sum(s for _, s in keys)/1e9, flush=True)
def one(a):
    k, s = a; p = (D/k[len(PRE):]).resolve(); assert D.resolve() in p.parents
    if p.exists() and p.stat().st_size == s: return
    b = get(f'{O}/{urllib.parse.quote(k)}'); assert len(b) == s, k; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b)
t = time.time()
with ThreadPoolExecutor(32) as e: list(e.map(one, keys))
print('DOWNLOADED', round(time.time()-t), 's', flush=True)
import xarray as xr
ds = xr.open_zarr(D/'predictions.zarr', chunks=None); print(ds.sizes, list(ds.data_vars)[:4], len(ds.data_vars), str(ds.time.values[0]), str(ds.time.values[-1]), flush=True)
meta = json.loads((C/'cache/prepared.json').read_text()); geo = np.load(C/'cache/geometry.npz'); names, times = meta['variables'], meta['times']; t0 = times.index('2014-10-20')
assert [str(q)[:10] for q in ds.time.values] == times[t0:t0+598]
la, lo = np.asarray(ds.lat.values), np.asarray(ds.lon.values); print('lat', la.ravel()[:2], la.shape, 'lon', lo.ravel()[:2], flush=True)
la = la if la.ndim == 1 else la[:, 0]; lo = lo if lo.ndim == 1 else lo[0]; assert np.allclose(la, np.asarray(geo['lat']).ravel(), atol=1e-3) and np.allclose(lo, np.asarray(geo['lon']).ravel(), atol=1e-3)
cl = np.load(C/'cache/climatology.npy', mmap_mode='r'); ph = geo['phase'][t0:t0+598].astype(int); tr = np.load(C/'cache/anchors.npy', mmap_mode='r')
o = C/'results/samudra_controls_paper/v2paper'; o.mkdir(parents=True, exist_ok=True); out = np.lib.format.open_memmap(o/'anchors.tmp.npy', mode='w+', dtype=np.float32, shape=(598, 77, 180, 360))
for c, n in enumerate(names):
    x = ds[n].values.astype('f4'); w = geo['mask'][c] > 0; bad = int((~np.isfinite(x[:, w])).sum()); a = np.where(w[None], np.nan_to_num((x-np.asarray(cl[c], 'f4')[ph])/meta['stats'][n]['std']), 0); out[:, c] = a
    if c % 19 == 0 or c == 76: print(n, 'nonfinite wet', bad, 'rms error first step (std)', float(np.sqrt(((a[0]-tr[t0, c])[w]**2).mean())), flush=True)
out.flush(); del out; (o/'anchors.tmp.npy').rename(o/'anchors.npy'); print('CONVERTED', flush=True)
