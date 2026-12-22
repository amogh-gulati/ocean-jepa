#!/usr/bin/env bash
# Creates the LeWM code checkout next to the PJ one, WITHOUT touching code/Samudra (a PJ job may be running).
# Login/Jupyter node, no GPU, ~10 s. Usage: cd /scratch/$USER/cv-ocean/scripts && bash 07_setup_lewm.sh
set -euo pipefail
source "$(dirname "$0")/config.env"
LEWM_DIR="$SCRATCH_ROOT/code/Samudra-lewm"
PATCH="$(cd "$(dirname "$0")" && pwd)/lewm-ocean.patch"
cd "$SCRATCH_ROOT/code/Samudra"
[ "$(git rev-parse HEAD)" = "$SAMUDRA_COMMIT" ] || { echo "code/Samudra is not at $SAMUDRA_COMMIT"; exit 1; }
if [ ! -d "$LEWM_DIR" ]; then
  git worktree add -b experiment/lewm-ocean "$LEWM_DIR" "$SAMUDRA_COMMIT"
  git -C "$LEWM_DIR" -c user.name="cv-ocean" -c user.email="cv-ocean@localhost" am "$PATCH"
fi
echo "LeWM checkout: $LEWM_DIR at $(git -C "$LEWM_DIR" log --oneline -1)"
source "$VENV_DIR/bin/activate"
cd "$LEWM_DIR"
PYTHONPATH="$LEWM_DIR/src" python -c "import samudra.jepa.objective as o, samudra; print('imports from', samudra.__file__); assert hasattr(o, 'sigreg')"
PYTHONPATH="$LEWM_DIR/src" python -c "from samudra.config_base import resolve_config_path; from samudra.jepa.config import PureJEPATrainConfig as C; c=C.from_yaml(resolve_config_path('pure_jepa_om4/lewm4.yaml')); print(c.name, c.target, c.loss.sigreg, c.model.projector_hidden)"
echo "OK. GPU jobs: CODE_REPO=$LEWM_DIR sbatch --export=ALL 03_profile_gpu.sbatch pure_jepa_om4/lewm4.yaml 30"
