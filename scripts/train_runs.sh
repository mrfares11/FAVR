#!/usr/bin/env bash
# Train every run of a run list with the rsl_rl training script of Isaac Lab, one run at a time,
# and keep the last checkpoint of each run as CKPT_DIR/TAG_sSEED.pt (the checkpoint that is evaluated).
#
# usage: ISAACLAB=/path/to/IsaacLab bash scripts/train_runs.sh runs/train_replication.txt CKPT_DIR
# Each line of the list: TASK TAG SEED ITERATIONS [hydra overrides...]; lines starting with # are skipped.
# Training logs go to CKPT_DIR/logs; Isaac Lab writes its run folders to ./logs/rsl_rl/ of the working folder.
set -u
LIST=$1
CKPT=$2
IL=${ISAACLAB:?set ISAACLAB to the folder of the Isaac Lab tree}
mkdir -p "$CKPT/logs"
export OMNI_KIT_ACCEPT_EULA=YES
while read -r TASK TAG SEED ITERS EXTRA; do
  [ -z "${TASK:-}" ] && continue
  case $TASK in \#*) continue ;; esac
  NAME=${TAG}_s${SEED}
  [ -s "$CKPT/$NAME.pt" ] && continue
  echo "training $NAME ($TASK, $ITERS iterations${EXTRA:+, $EXTRA})"
  "$IL/isaaclab.sh" -p "$IL/scripts/reinforcement_learning/rsl_rl/train.py" --task "$TASK" --headless \
      --max_iterations "$ITERS" --num_envs 2048 --seed "$SEED" --run_name "$NAME" $EXTRA \
      > "$CKPT/logs/$NAME.log" 2>&1 < /dev/null
  RUN=$(ls -td logs/rsl_rl/*/*_"$NAME" 2>/dev/null | head -1)
  if [ -n "$RUN" ] && [ -s "$RUN/model_$((ITERS - 1)).pt" ]; then
    cp "$RUN/model_$((ITERS - 1)).pt" "$CKPT/$NAME.pt"
  else
    echo "  no final checkpoint for $NAME, see $CKPT/logs/$NAME.log"
  fi
done < "$LIST"
