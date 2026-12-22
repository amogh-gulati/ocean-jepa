#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
# 2026-12-16: large heat-closing delta-norm decoder on a frozen JEPA, then 95-yr run and 2014-22 scoring.  usage: ndpaint.sbatch NAME JEPA_RUN [train_ndpaint args]
set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08; PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin
N=$1; J=$2; shift 2
cd $C/scripts; hostname
$PY/python -m torch.distributed.run --standalone --nproc_per_node=$(nvidia-smi -L | wc -l) train_ndpaint.py --jepa $C/results/$J/best.pt --out $C/results/$N "$@"
case " $* " in *" --smoke "*) N=${N}_smoke; $PY/python - <<PYEOF
import sys, torch, numpy as np, evaluate as ev
m, _ = ev.load('$C/results/$J/best.pt+ndfield:$C/results/$N'); ctx = ev.Ctx(); s = m.initialize(ctx.A(2900)[None], ctx.A(2901)[None]); import train; h = [float(m.heat_of(s[1]))]; b = 0.
with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
    for t in range(2902, 2975):
        ph = torch.tensor([float(ctx.phase[t])], device='cuda'); s = m.advance(s, ctx.Fo(t-2)[None], ctx.Fo(t-1)[None], ph, ctx.Fo(t)[None]); b += float(train.flux_budget(m.jepa, ctx.Fo(t-1)[None].float(), ctx.Fo(t)[None].float(), ph))
print('SMOKE CLOSURE 1 yr: model heat change %.3f ZJ, flux %.3f ZJ, finite %s' % (float(m.heat_of(s[1]))-h[0], b, bool(torch.isfinite(s[1]).all())))
PYEOF
exit 0;; esac
$PY/python eval_v2split.py $N=$C/results/$J/best.pt+ndfield:$C/results/$N --parts long; echo "LONG DONE $N $(date -Is)"
$PY/python eval_v2split.py $N=$C/results/$J/best.pt+ndfield:$C/results/$N
$PY/python long_stability.py 2 $N=$C/results/$J/best.pt+ndfield:$C/results/$N
echo "NDPAINT DONE $N $(date -Is)"
