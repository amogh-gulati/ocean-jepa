"""Run stats_v2split on a subset of runs WITHOUT overwriting results/stats_v2split.{json,md} (2026-12-16).
usage: stats_subset.py OUTDIR NAME=ANCHORS@CACHE ...   -> OUTDIR/stats.json, OUTDIR/stats.md"""
import sys
from pathlib import Path
out = Path(sys.argv[1]).resolve(); out.mkdir(parents=True, exist_ok=True)
sys.argv = [sys.argv[0]]+sys.argv[2:]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats_v2split as s
real = s.C


class Redirect:
    """stats_v2split writes C/'results/stats_v2split.{json,md}': send those to OUTDIR, every other path is unchanged."""
    def __truediv__(self, p):
        p = str(p)
        return out/('stats'+Path(p).suffix) if p.startswith('results/stats_v2split') else real/p


s.C = Redirect()
s.main()
