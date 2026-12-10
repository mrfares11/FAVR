#!/usr/bin/env bash
# Evaluate trained runs on the fixed set of evaluation episodes (seed 777777), as in data/replication
# and data/main_seeds_rescored: one process per line of runs/eval_episodes.txt, all seeds of one arm.
#
# usage: ISAACLAB=/path/to/IsaacLab bash scripts/evaluate_episodes.sh CKPT_DIR OUT_DIR
# CKPT_DIR holds TAG_sSEED.pt for every arm to be evaluated; arms without checkpoints are skipped.
set -u
CKPT=$1
OUT=$2
IL=${ISAACLAB:?set ISAACLAB to the folder of the Isaac Lab tree}
HERE=$(cd "$(dirname "$0")" && pwd)
LIST="$HERE/../runs/eval_episodes.txt"
mkdir -p "$OUT/logs"
export OMNI_KIT_ACCEPT_EULA=YES
while read -r TASK TAG OVR OUTN EVALPY EXTRA; do
  [ -z "${TASK:-}" ] && continue
  case $TASK in \#*) continue ;; esac
  CK=()
  for f in "$CKPT/${TAG}"_s[0-9][0-9][0-9].pt; do
    [ -s "$f" ] && CK+=("$(basename "${f%.pt}")=$f")
  done
  [ ${#CK[@]} -eq 0 ] && { echo "no checkpoints for $TAG, skipped"; continue; }
  D="$OUT/$OUTN/$TAG"
  mkdir -p "$D"
  echo "evaluating $TAG (${#CK[@]} seeds, overrides $OVR) into $D"
  "$IL/isaaclab.sh" -p "$HERE/$EVALPY" --headless --task "$TASK" --overrides "$OVR" \
      --ckpts "${CK[@]}" --out_dir "$D" $EXTRA \
      > "$OUT/logs/$(echo "$OUTN" | tr / _)_$TAG.log" 2>&1 < /dev/null
done < "$LIST"
