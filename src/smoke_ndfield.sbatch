#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
set -euo pipefail
export PYTHONUNBUFFERED=1
C=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08; PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin
cd $C/scripts; nvidia-smi --query-gpu=name,memory.total --format=csv
$PY/python - <<'PY'
import sys, time, torch; sys.argv=['x','--jepa','/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/VJ2_s15/best.pt','--out','/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/NDF_smoke','--steps','500','--streams','8']
import train_ndfield; t=time.time(); train_ndfield.main(); print('SMOKE TRAIN OK', round(time.time()-t), 's peak GB', torch.cuda.max_memory_allocated()/1e9)
import evaluate, numpy as np
m, ep = evaluate.load('/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/VJ2_s15/best.pt+ndfield:/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/results/NDF_smoke')
ctx = evaluate.Ctx(); s = m.initialize(ctx.A(100)[None], ctx.A(101)[None])
with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
    for t in range(102, 112): s = m.advance(s, ctx.Fo(t-2)[None], ctx.Fo(t-1)[None], torch.tensor([float(ctx.phase[t])], device='cuda'), ctx.Fo(t)[None])
print('SMOKE ROLLOUT OK', float((s[1]-ctx.A(111)[None]).abs().mean()), s[1].dtype)
PY
