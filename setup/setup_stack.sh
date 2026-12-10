#!/usr/bin/env bash
# Build the software of every run: Isaac Sim 4.5.0 (pip, Python 3.10), Isaac Lab v2.3.2 (commit 37ddf62),
# rsl-rl-lib 3.1.2 and PyTorch 2.7.0 with CUDA 12.8, with every Python package at the version listed in
# setup/pip_freeze.txt. The runs used one NVIDIA RTX 4090 on Ubuntu with driver 595.112.07.
#
# usage: bash setup/setup_stack.sh BASE_DIR      (needs conda; installs into the conda environment "favr")
#
# The steps are listed in the order that produced the build. Check each *_RC line (0 means success)
# and the final comparison with the package list. The package list cannot be installed in one resolver
# step (pytest asks for packaging >= 24 while the list holds packaging 23.2), so the Isaac Lab installer runs
# without constraints and every package that then differs is set to its listed version afterwards.
set -x
BASE=${1:?give a folder for the Isaac Lab tree}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
export OMNI_KIT_ACCEPT_EULA=YES PIP_NO_CACHE_DIR=1
mkdir -p "$BASE"
grep -E '^[A-Za-z0-9_.-]+==[^ ]+$' "$HERE/pip_freeze.txt" > "$BASE/constraints.txt"

conda create -y -q -n favr python=3.10; echo CONDA_RC=$?
eval "$(conda shell.bash hook)"
conda activate favr
export PIP_CONSTRAINT=$BASE/constraints.txt   # the listed versions, until the Isaac Lab installer
pip install -q --upgrade pip

# PyTorch first; PyPI is a second index because the PyTorch index does not carry every pinned dependency
pip install "torch==2.7.0+cu128" "torchvision==0.22.0+cu128" \
    --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple; echo TORCH_RC=$?
pip install "isaacsim[all,extscache]==4.5.0" \
    --extra-index-url https://pypi.nvidia.com; echo ISAACSIM_RC=$?

# Isaac Lab v2.3.2; flatdict 4.0.1 (pinned by Isaac Lab) does not build under setuptools >= 80
[ -d "$BASE/IsaacLab" ] || git clone -q --depth 1 --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git "$BASE/IsaacLab"
git -C "$BASE/IsaacLab" rev-parse HEAD     # 37ddf626871758333d6ed89cf64ad702aef127d0
pip install -q "setuptools<80" wheel && pip install -q --no-build-isolation flatdict==4.0.1; echo FLATDICT_RC=$?
unset PIP_CONSTRAINT
(cd "$BASE/IsaacLab" && ./isaaclab.sh --install rsl_rl); echo ISLAB_RC=$?
pip install -q orjson importlib-metadata zipp; echo EXTRA_RC=$?

# set every package to the listed version and remove packages the list does not have
norm() { grep -E '^[A-Za-z0-9_.-]+==' "$1" | awk -F'==' '{n=tolower($1); gsub(/[_.]/,"-",n); print n"=="$2}' | sort; }
norm "$HERE/pip_freeze.txt" > "$BASE/want.txt"
pip freeze > "$BASE/have_raw.txt" 2> /dev/null; norm "$BASE/have_raw.txt" > "$BASE/have.txt"
comm -23 "$BASE/want.txt" "$BASE/have.txt" > "$BASE/to_pin.txt"
[ -s "$BASE/to_pin.txt" ] && pip install --no-deps -r "$BASE/to_pin.txt" \
    --extra-index-url https://pypi.nvidia.com --extra-index-url https://download.pytorch.org/whl/cu128; echo PINS_RC=$?
pip freeze > "$BASE/have_raw.txt" 2> /dev/null; norm "$BASE/have_raw.txt" > "$BASE/have.txt"
comm -13 <(cut -d= -f1 "$BASE/want.txt") <(cut -d= -f1 "$BASE/have.txt") > "$BASE/extra.txt"
[ -s "$BASE/extra.txt" ] && pip uninstall -y -q -r "$BASE/extra.txt"
pip freeze > "$BASE/have_raw.txt" 2> /dev/null; norm "$BASE/have_raw.txt" > "$BASE/have.txt"
echo "--- package list: listed (<) against this build (>); empty means identical"
diff "$BASE/want.txt" "$BASE/have.txt"; echo FREEZE_DIFF_RC=$?

# the task package
rm -rf "$BASE/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/swarm_recovery"
cp -r "$REPO/swarm_recovery" "$BASE/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/swarm_recovery"
python -c "import torch; print('TORCH', torch.__version__, torch.cuda.is_available())"
echo SETUP_DONE
