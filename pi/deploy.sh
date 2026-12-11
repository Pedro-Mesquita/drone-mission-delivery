#!/usr/bin/env bash
# Runs on the PC: puts the mission on the Raspberry Pi in one go, over SSH.
#
#   pi/deploy.sh USER@HOST [DIR]     DIR on the Pi, default drone-mission-delivery
#   pi/deploy.sh --pack PYTHON       only packs, for the Pi's Python (e.g. 3.11);
#                                    no Pi needed, for a PC that will be offline
#
# 1. Asks the Pi for its Python version, and downloads the .onnx model
#    (MissionConfig.model_path) from the GitHub Release if it is not in models/.
# 2. Packs again (pi/pack.sh, needs internet) only if pi/wheels is missing or was
#    made for another Python, another pyproject.toml or another commit of the
#    team libraries (their git references, e.g. develop). With no internet it
#    keeps pi/wheels if it was made for this Python and pyproject.toml.
# 3. Copies the repository (rsync), with the .onnx model in models/; pi/wheels
#    is mirrored, so no old wheel is left on the Pi.
# 4. Runs pi/setup.sh on the Pi only if the wheels changed since its last run.
# The UAV API is not touched. Delete pi/wheels to force packing again.
set -euo pipefail

cd "$(dirname "$0")/.."
STAMP=pi/wheels/STAMP
# The model's Release is named after the file: <RELEASES>/<name>/<name>.onnx
RELEASES=https://github.com/Pedro-Mesquita/drone-mission-delivery/releases/download
USAGE="usage: pi/deploy.sh USER@HOST [DIR]  |  pi/deploy.sh --pack PYTHON"
fail() { echo "deploy: $*" >&2; exit 1; }

if [[ "${1:-}" == --pack ]]; then
  TARGET=""
  python=${2:?$USAGE}
else
  TARGET=${1:?$USAGE}
  DIR=${2:-drone-mission-delivery}
  python=$(ssh "$TARGET" "python3 -c 'import sys; print(\"%d.%d\" % sys.version_info[:2])'") \
    || fail "cannot run python3 on $TARGET over SSH"
  echo "deploy: $TARGET has Python $python"
fi

model=$(sed -n 's/^ *model_path: str = "\(.*\)"$/\1/p' src/mission_delivery/config.py)
[[ -n "$model" ]] || fail "model_path not found in src/mission_delivery/config.py"
if [[ ! -f "$model" ]]; then
  name=$(basename "$model" .onnx)
  echo "deploy: downloading $model from the Release $name"
  mkdir -p "$(dirname "$model")"
  curl -fL# --connect-timeout 10 -o "$model.part" "$RELEASES/$name/$name.onnx" \
    || { rm -f "$model.part"; fail "$model is missing and could not be downloaded (no internet?): download it where there is internet (setup.md, step 0)"; }
  mv "$model.part" "$model"
fi
echo "deploy: model $model"

# What the wheels are made from; a change in any line means packing again.
# First the local part, then the libraries' commits, which need internet.
base=$(python3 - "$python" <<'PY'
import hashlib
import sys
from pathlib import Path

print(f"python {sys.argv[1]}")
print(f"pyproject.toml {hashlib.sha256(Path('pyproject.toml').read_bytes()).hexdigest()}")
PY
)
libs=$(GIT_SSH_COMMAND="${GIT_SSH_COMMAND:-ssh -o ConnectTimeout=10}" python3 - <<'PY'
import subprocess
import sys
import tomllib
from pathlib import Path

for dep in tomllib.loads(Path("pyproject.toml").read_text())["project"]["dependencies"]:
    if " @ git+" not in dep:
        continue
    name, url = dep.split(" @ git+", 1)
    repo, ref = url.rsplit("@", 1)
    try:
        found = subprocess.run(["git", "ls-remote", repo, ref], capture_output=True,
                               text=True, check=True, timeout=60).stdout.split()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        sys.exit(1)  # no internet or no access: the caller decides
    if not found:
        sys.exit(f"deploy: {ref} not found in {repo}")
    print(f"{name} {found[0]}")
PY
) || libs=""

if [[ -z "$libs" ]]; then
  [[ -f "$STAMP" && "$(head -n 2 "$STAMP")" == "$base" ]] \
    || fail "no internet, and pi/wheels was not packed for Python $python and this pyproject.toml: run pi/deploy.sh --pack $python where there is internet"
  echo "deploy: no internet: using pi/wheels as packed, without checking the libraries' develop"
  want=$(cat "$STAMP")
else
  want="$base"$'\n'"$libs"
  if [[ -f "$STAMP" && "$(cat "$STAMP")" == "$want" ]]; then
    echo "deploy: pi/wheels is up to date"
  else
    echo "deploy: packing for Python $python"
    pi/pack.sh "$python"
    echo "$want" > "$STAMP"
  fi
fi
if [[ -z "$TARGET" ]]; then
  echo "deploy: packed; on the field run pi/deploy.sh USER@HOST"
  exit 0
fi

ssh "$TARGET" "mkdir -p '$DIR'"
# The Pi runs the .onnx model; the .pt is only for the PC.
rsync -a --exclude .venv --exclude flight_logs --exclude sim --exclude pi/wheels \
  --exclude 'models/*.pt' ./ "$TARGET:$DIR/"
rsync -a --delete pi/wheels/ "$TARGET:$DIR/pi/wheels/"
echo "deploy: copied to $TARGET:$DIR"

if [[ "$(ssh "$TARGET" "cat '$DIR/.venv/WHEELS_STAMP' 2>/dev/null" || true)" == "$want" ]]; then
  echo "deploy: the Pi already has these wheels installed; code updated only"
else
  ssh "$TARGET" "'$DIR/pi/setup.sh' && cp '$DIR/$STAMP' '$DIR/.venv/WHEELS_STAMP'"
fi
echo "deploy: done. On the Pi: cd $DIR && .venv/bin/python -m mission_delivery.mission --target NORTH EAST --track ..."
