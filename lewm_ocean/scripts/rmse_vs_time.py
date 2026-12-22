"""Per-field RMSE vs time over one long free run (default: 2014-10 to 2022), for any number of models.

Why: Amogh's advice (2026-12-01): compare models by plotting field RMSE as a function of time over
the 2014-2022 eval period. Decision DEC-010 in the research dashboard.

What it does, for each checkpoint:
  1. starts a free run from the two true frames just before --start (same as the PR scorecard),
  2. steps 5 days at a time with the true JRA forcing until --end, never seeing truth again,
  3. at every step compares the decoded fields with OM4 truth, in physical units.
A "climatology" reference line (always predict the seasonal average, i.e. anomaly 0) is added,
so a model is only useful where its line is below that one.

Metrics (wet cells only, weights stated):
  sst_C        thetao level 0, area-weighted                      [deg C]
  sss_psu      so level 0, area-weighted                          [psu]
  ssh_m        zos, area-weighted                                 [m]
  surf_cur_ms  sqrt(err_u^2 + err_v^2) at level 0, area-weighted  [m/s]  (vector error)
  temp_C       thetao all 19 levels, volume-weighted (area x dz)  [deg C]
  salt_psu     so all 19 levels, volume-weighted                  [psu]
  cur_ms       uo/vo all 19 levels, volume-weighted vector error  [m/s]

Units: the cache stores anomalies (field minus training-period seasonal climatology) divided by a
per-channel std; model and truth share the same climatology, so (pred - truth) * std is the error
in physical units exactly. No smoothing or pooling: 1-degree native grid.

Runs inside the Samudra environment at PR #1047 head 2e43e6a (imports samudra.jepa; changes nothing
in the repository). Usage:
  python rmse_vs_time.py --data_location .../OM4.zarr --cache_dir .../cache \
      --model PJ4=/path/PJ4_s15_best.pt --model PJ4_v2609=/path/best.pt --out_dir .../rmse_2014_2022
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

log = logging.getLogger("rmse_vs_time")

METRICS = ("sst_C", "sss_psu", "ssh_m", "surf_cur_ms", "temp_C", "salt_psu", "cur_ms")
LABELS = {
    "sst_C": "SST RMSE [°C]", "sss_psu": "Surface salinity RMSE [psu]", "ssh_m": "SSH RMSE [m]",
    "surf_cur_ms": "Surface current vector RMSE [m/s]", "temp_C": "Temperature RMSE, full depth [°C]",
    "salt_psu": "Salinity RMSE, full depth [psu]", "cur_ms": "Current vector RMSE, full depth [m/s]",
}


def build_groups(variables: list[str], mask: np.ndarray, area: np.ndarray, dz: np.ndarray):
    """Channel lists and (C, H, W) weights for each metric.

    Each metric is sqrt( sum_c sum_xy w_c,xy * e_c,xy^2 / sum_xy w_ref,xy ), where for vector metrics
    the u and v channels share one denominator (so the result is a vector-error magnitude).
    """
    def idx(name):
        return variables.index(name)

    def level(name):
        v, _, k = name.partition("_")
        return int(k) if k.isdigit() else 0

    def chans(var):
        return [i for i, n in enumerate(variables) if n.partition("_")[0] == var and n.partition("_")[2].isdigit()]

    vol = np.stack([mask[i] * area * (dz[level(n)] if n != "zos" else 1.0) for i, n in enumerate(variables)])
    surf = mask * area[None]
    g = {
        "sst_C": ([idx("thetao_0")], surf, [idx("thetao_0")]),
        "sss_psu": ([idx("so_0")], surf, [idx("so_0")]),
        "ssh_m": ([idx("zos")], surf, [idx("zos")]),
        "surf_cur_ms": ([idx("uo_0"), idx("vo_0")], surf, [idx("uo_0")]),
        "temp_C": (chans("thetao"), vol, chans("thetao")),
        "salt_psu": (chans("so"), vol, chans("so")),
        "cur_ms": (chans("uo") + chans("vo"), vol, chans("uo")),
    }
    return g


class Metrics:
    """Weighted RMSE of physical-unit errors, on a torch device."""

    def __init__(self, groups, std: np.ndarray, device: torch.device):
        self.std = torch.tensor(std, dtype=torch.float32, device=device)[:, None, None]
        self.parts = {}
        for k, (ch, w, ref) in groups.items():
            wt = torch.tensor(w[ch], dtype=torch.float64, device=device)
            den = float(np.asarray(w[ref], dtype=np.float64).sum())
            if den <= 0:
                raise ValueError(f"metric {k}: zero total weight")
            self.parts[k] = (torch.tensor(ch, device=device), wt, den)

    def __call__(self, pred: torch.Tensor, truth: torch.Tensor) -> dict[str, float]:
        """pred, truth: (C, H, W) normalized anomalies -> RMSE per metric in physical units."""
        e = ((pred.float() - truth.float()) * self.std).double()
        out = {}
        for k, (ch, w, den) in self.parts.items():
            out[k] = float(torch.sqrt((w * e[ch] ** 2).sum() / den))
        return out


def free_run(
    step: Callable, init: Callable, truth: Callable, metrics: Metrics, ids: np.ndarray
) -> list[dict[str, float]]:
    """Free run over contiguous frames ``ids``; truth is only used to initialise and to score."""
    state = init(int(ids[0]))
    rows = []
    for t in ids.tolist():
        pred, state = step(state, t)
        rows.append(metrics(pred, truth(t)))
        if not all(np.isfinite(v) for v in rows[-1].values()):
            log.warning("non-finite error at frame %d; stopping this run", t)
            break
    return rows


def plot(series: dict[str, tuple[list[str], list[dict]]], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 2, figsize=(13, 13), sharex=True)
    axes = axes.ravel()
    for ax, m in zip(axes, METRICS):
        for name, (dates, rows) in series.items():
            x = np.array(dates[: len(rows)], dtype="datetime64[D]")
            ref = name == "climatology"
            ax.plot(x, [r[m] for r in rows], label=name, lw=1.0 if not ref else 1.4,
                    ls="--" if ref else "-", color="0.45" if ref else None)
        ax.set_title(LABELS[m], fontsize=10)
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
    axes[-1].axis("off")
    h, lab = axes[0].get_legend_handles_labels()
    axes[-1].legend(h, lab, loc="center", fontsize=10, frameon=False)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summarize(dates: list[str], rows: list[dict]) -> dict:
    yrs = sorted({d[:4] for d in dates[: len(rows)]})
    by_year = {y: {m: float(np.mean([r[m] for d, r in zip(dates, rows) if d[:4] == y])) for m in METRICS} for y in yrs}
    return dict(steps=len(rows), completed=len(rows) == len(dates),
                mean={m: float(np.mean([r[m] for r in rows])) for m in METRICS}, by_year=by_year)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_location", required=True)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--model", action="append", default=[], metavar="NAME=CHECKPOINT")
    ap.add_argument("--start", default="2014-10-20", help="first scored frame (default = PR response start)")
    ap.add_argument("--end", default="2022-12-24")
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    from samudra.jepa.config import JEPADataConfig
    from samudra.jepa.data import VARIABLES, Cache
    from samudra.jepa.model import autocast, load_checkpoint

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = Cache(JEPADataConfig(data_location=a.data_location, cache_dir=Path(a.cache_dir)))
    geo = cache.geometry
    ids = np.flatnonzero((cache.times >= a.start) & (cache.times <= a.end))
    if not len(ids) or np.any(np.diff(ids) != 1) or ids[0] < 2:
        raise ValueError("start..end must be a contiguous range of cache frames with 2 frames before it")
    if ids[0] <= max(cache.meta["selection_indices"]):
        log.warning("start overlaps the selection year; scores are not test-only")
    dates = [str(d) for d in cache.times[ids]]
    groups = build_groups(list(VARIABLES), geo["mask"].astype(np.float64),
                          geo["area"].astype(np.float64), np.asarray(geo["dz"], dtype=np.float64))
    metrics = Metrics(groups, cache.std, dev)

    def truth(t):
        return torch.tensor(cache.anchors[t].astype(np.float32), device=dev)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    series = {"climatology": (dates, free_run(lambda s, t: (torch.zeros_like(truth(t)), s),
                                              lambda t: None, truth, metrics, ids))}
    meta = dict(start=dates[0], end=dates[-1], frames=len(ids), cache_dir=str(a.cache_dir),
                device=str(dev), metrics=LABELS, models={})
    for spec in a.model:
        name, _, ck = spec.partition("=")
        model, ckd = load_checkpoint(Path(ck), cache, dev)

        def forcing(ts_off):
            return torch.tensor(cache.forcing[ts_off].astype(np.float32), device=dev)[None]

        def step(state, t, model=model):
            f = (forcing(t - 2), forcing(t - 1), forcing(t))
            phase = torch.tensor([float(cache.phase[t])], device=dev)
            with torch.no_grad(), autocast(dev):
                fields, state = model.step(state, f, phase)
            return fields[0].float(), state

        def init(t0, model=model):
            with torch.no_grad():
                return model.initialize(truth(t0 - 2)[None], truth(t0 - 1)[None])

        t1 = time.time()
        rows = free_run(step, init, truth, metrics, ids)
        log.info("%s: %d steps in %.1f min", name, len(rows), (time.time() - t1) / 60)
        series[name] = (dates, rows)
        meta["models"][name] = dict(checkpoint=ck, epoch=ckd.get("epoch"))
        del model
    with open(out / "rmse_vs_time.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "date", "lead_days", *METRICS])
        for name, (ds, rows) in series.items():
            for i, r in enumerate(rows):
                w.writerow([name, ds[i], 5 * (i + 1), *[f"{r[m]:.6g}" for m in METRICS]])
    meta["summary"] = {n: summarize(ds, rows) for n, (ds, rows) in series.items()}
    (out / "rmse_vs_time.json").write_text(json.dumps(meta, indent=1))
    plot(series, out / "rmse_vs_time.png", f"Free run {dates[0]} to {dates[-1]}: field RMSE vs time (1°, wet cells)")
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
