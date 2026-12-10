#!/usr/bin/env bash
# Evaluate the runs of the main seeds as in data/main_seeds: one JSON file per run and spoof size.
#
# usage: ISAACLAB=/path/to/IsaacLab bash scripts/evaluate_main_seeds.sh CKPT_DIR OUT_DIR
# CKPT_DIR holds TAG_sSEED.pt (written by scripts/train_runs.sh with runs/train_main_seeds.txt).
# The evaluator is built once from the Isaac Lab tree's own play.py by scripts/make_eval_main.py.
set -u
CKPT=$1
OUT=$2
IL=${ISAACLAB:?set ISAACLAB to the folder of the Isaac Lab tree}
HERE=$(cd "$(dirname "$0")" && pwd)
LIST="$HERE/../runs/eval_main_seeds.txt"
EVAL="$IL/scripts/reinforcement_learning/rsl_rl/eval_main_seeds.py"
[ -s "$EVAL" ] || "$IL/isaaclab.sh" -p "$HERE/make_eval_main.py" "$IL"
mkdir -p "$OUT/logs"
export OMNI_KIT_ACCEPT_EULA=YES
while read -r TASK TAG SEED SIZE EXTRA; do
  [ -z "${TASK:-}" ] && continue
  case $TASK in \#*) continue ;; esac
  NAME=${TAG}_s${SEED}
  if [ "$SIZE" = "-" ]; then FILE=${NAME}_det.json; else FILE=${NAME}_mag${SIZE}_det.json; fi
  [ -s "$OUT/$FILE" ] && continue
  "$IL/isaaclab.sh" -p "$EVAL" --task "$TASK" --headless --num_envs 2048 --seed 777 \
      --checkpoint "$CKPT/$NAME.pt" --eval_out "$OUT/$FILE" $EXTRA > "$OUT/logs/${FILE%.json}.log" 2>&1 < /dev/null
  [ -s "$OUT/$FILE" ] || echo "evaluation failed: $FILE"
done < "$LIST"
