#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/logs/%x-%j.out
# 2026-12-16 smoke: forcing-fed field readout (train + load + 3 rollout steps) and TOKVJ stage 2 (pretrained frozen encoder)
set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
C=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08; PY=/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python; cd $C/scripts
$PY train_ndfield.py --jepa $C/results/J2R3_s15/best.pt --out $C/results/NDFF_smoke --steps 250 --forcing 6
$PY - <<'PYEOF'
import sys; sys.argv=['x']
import numpy as np, torch, evaluate as e, train
C='/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08'
m,_=e.load(C+'/results/J2R3_s15/best.pt+ndfield:'+C+'/results/NDFF_smoke')
A=np.load(train.CACHE/'anchors.npy',mmap_mode='r'); F=np.load(train.CACHE/'forcing.npy',mmap_mode='r'); ph=np.load(train.CACHE/'geometry.npz')['phase']
T=lambda x: torch.tensor(np.asarray(x,dtype=np.float32),device='cuda')
with torch.no_grad():
    s=m.initialize(T(A[98:99]),T(A[99:100]))
    for t in range(100,103): s=m.advance(s,T(F[t-2:t-1]),T(F[t-1:t]),T([ph[t]]),T(F[t:t+1]))
print('NDFF LOAD+ROLLOUT OK forcing',m.readout.forcing,'finite',bool(torch.isfinite(s[1]).all()))
PYEOF
$PY train_token.py --config /scratch/ag11542/cache_dir/tmp/claude-4666770/s/550093393063/scratchpad/tokvj_stage2_smoke.json --smoke-test
echo SMOKES OK
