#!/usr/bin/env bash
# One-time setup, run in an interactive CPU session (no GPU needed):
#   srun --account=csci_ga_2271-2026fa --partition=n2c48m24 --time=01:00:00 --pty bash
#   cd /scratch/$USER/cv-ocean/scripts && bash 00_setup_env.sh
# Clones Samudra at the pinned commit and builds a Python 3.12 venv with uv.
set -euo pipefail
source "$(dirname "$0")/config.env"

if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv into $TOOLS_DIR/bin (scratch, not home)"
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$TOOLS_DIR/bin" INSTALLER_NO_MODIFY_PATH=1 sh
fi

if [ ! -d "$REPO_DIR/.git" ]; then
  git clone --filter=blob:none https://github.com/m2lines/Samudra.git "$REPO_DIR"
fi
cd "$REPO_DIR"
git fetch origin "refs/pull/1047/head"
git checkout --detach "$SAMUDRA_COMMIT"
echo "Code at $(git rev-parse HEAD)"

uv venv --python 3.12 "$VENV_DIR"
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
uv pip install -e .
python - <<'PY'
import torch, samudra
print("torch", torch.__version__, "cuda build", torch.version.cuda)
print("samudra imported from", samudra.__file__)
PY
echo "Setup done. Next: sbatch 01_download_data.sbatch"
