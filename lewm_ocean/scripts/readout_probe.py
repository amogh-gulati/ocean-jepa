"""Frozen-encoder readout probe: is the ocean state still in the latents, or was it lost?

For each checkpoint the encoder is frozen and only a decoder is trained to map the latent of a TRUE
frame back to that frame (no prediction, no rollout). Three decoders are scored on held-out frames:

* ``as_trained``: the checkpoint's own decoder, unchanged
* ``continued``: that decoder trained further on frozen latents (was the readout just undertrained,
  e.g. because it chased a moving online encoder?)
* ``fresh``: a newly initialised decoder trained from scratch on frozen latents

If ``continued``/``fresh`` close most of a model's gap to another model, the information is in the
encoder and the gap came from the readout; if not, the encoder itself lost it.

Scores: RMSE in physical units (same metrics as rmse_vs_time.py) and the model's own field_error,
on the selection year and on a sample of 2014-10-20 .. 2022-12-24 (test) frames.
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from rmse_vs_time import Metrics, build_groups

log = logging.getLogger("readout_probe")


def reset(module: torch.nn.Module) -> None:
    for m in module.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_location", required=True)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--model", action="append", default=[], metavar="NAME=CHECKPOINT")
    ap.add_argument("--train_frames", type=int, default=600, help="random training frames held on the GPU")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--test_every", type=int, default=4, help="score every k-th test frame")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    from samudra.jepa.config import JEPADataConfig
    from samudra.jepa.data import VARIABLES, Cache
    from samudra.jepa.model import autocast, load_checkpoint

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # date split from the first checkpoint's run config (PR-trainer checkpoints), else the defaults
    first = torch.load(a.model[0].partition("=")[2], map_location="cpu", weights_only=False)["config"]
    split = {k: v for k, v in first.get("data", {}).items() if k not in ("data_location", "cache_dir")}
    cache = Cache(JEPADataConfig(**split, data_location=a.data_location, cache_dir=Path(a.cache_dir)))
    geo = cache.geometry
    metrics = Metrics(build_groups(list(VARIABLES), geo["mask"].astype(np.float64),
                                   geo["area"].astype(np.float64), np.asarray(geo["dz"], dtype=np.float64)),
                      cache.std, dev)

    train_ids = np.sort(rng.choice(cache.train_indices, size=min(a.train_frames, len(cache.train_indices)),
                                   replace=False))
    sel_ids = cache.selection_indices
    test_ids = np.flatnonzero((cache.times >= "2014-10-20") & (cache.times <= "2022-12-24"))[:: a.test_every]
    if not len(test_ids):
        test_ids = np.arange(max(sel_ids) + 1, len(cache.times))[:: a.test_every]
    t0 = time.time()
    frames = {k: torch.tensor(np.asarray(cache.anchors[ids]), device=dev)  # float16 on device
              for k, ids in (("train", train_ids), ("selection", sel_ids), ("test", test_ids))}
    log.info("loaded %s frames in %.1f min", {k: len(v) for k, v in frames.items()}, (time.time() - t0) / 60)

    results: dict = dict(train_frames=len(train_ids), steps=a.steps, batch=a.batch, lr=a.lr,
                         selection_frames=len(sel_ids), test_frames=len(test_ids), models={})
    for spec in a.model:
        name, _, ck = spec.partition("=")
        model, ckd = load_checkpoint(Path(ck), cache, dev)
        model.requires_grad_(False).eval()

        @torch.no_grad()
        def encode(x16: torch.Tensor) -> torch.Tensor:
            out = []
            for chunk in x16.split(8):
                with autocast(dev):
                    out.append(model.encoder(chunk.float()).float())
            return torch.cat(out)

        latents = {k: encode(v) for k, v in frames.items()}
        std = latents["train"].std(dim=(0, 2, 3))

        @torch.no_grad()
        def score(decoder: torch.nn.Module) -> dict:
            decoder.eval()
            out = {}
            for split in ("selection", "test"):
                rows, ferr = [], []
                for z, x in zip(latents[split].split(8), frames[split].split(8)):
                    with autocast(dev):
                        p = decoder(z).float()
                    x = x.float()
                    ferr.append(float(model.field_error(p, x)) * len(x))
                    rows += [metrics(pi, xi) for pi, xi in zip(p, x)]
                out[split] = dict(field_error=sum(ferr) / len(rows),
                                  **{m: float(np.mean([r[m] for r in rows])) for m in rows[0]})
            return out

        def fit(decoder: torch.nn.Module) -> tuple[torch.nn.Module, list[float]]:
            decoder.requires_grad_(True).train()
            opt = torch.optim.AdamW(decoder.parameters(), lr=a.lr, weight_decay=0.0)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr * 0.03)
            n, curve = len(train_ids), []
            for s in range(a.steps):
                idx = torch.randint(0, n, (a.batch,), device=dev)
                with autocast(dev):
                    loss = model.field_error(decoder(latents["train"][idx]).float(), frames["train"][idx].float())
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
                opt.step()
                sched.step()
                if (s + 1) % max(a.steps // 10, 1) == 0:
                    curve.append(float(loss))
                    log.info("%s step %d loss %.4f", name, s + 1, curve[-1])
            decoder.requires_grad_(False)
            return decoder, curve

        res = dict(checkpoint=ck, epoch=ckd.get("epoch"), latent_channel_std=[round(float(v), 4) for v in std])
        res["as_trained"] = score(model.decoder)
        cont, curve_c = fit(copy.deepcopy(model.decoder))
        res["continued"] = dict(score(cont), train_curve=curve_c)
        fresh = copy.deepcopy(model.decoder)
        reset(fresh)
        fresh, curve_f = fit(fresh)
        res["fresh"] = dict(score(fresh), train_curve=curve_f)
        results["models"][name] = res
        for arm in ("as_trained", "continued", "fresh"):
            s = res[arm]
            log.info("PROBE %s %-10s test SST %.3f T %.3f SSH %.4f SSS %.3f | selection field_error %.3f",
                     name, arm, s["test"]["sst_C"], s["test"]["temp_C"], s["test"]["ssh_m"],
                     s["test"]["sss_psu"], s["selection"]["field_error"])
        del model, latents
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=1))
    log.info("wrote %s", a.out)


if __name__ == "__main__":
    main()
