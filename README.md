# FAVR: Flags And Velocity in Recovery

Code and data for the paper *FAVR: Detector Flags and Velocity Estimates in Learned Recovery from GPS Spoofing for UAVs* by Hadi Fares, Mohamad Hmede and Ammar Mohanna.

A small quadrotor simulated in Isaac Lab must reach and hold a setpoint while its own GPS receiver or the position report of its neighbour may be spoofed. A controller trained with reinforcement learning receives both position readings and one flag for each. The study measures what the flags are worth when they come from the simulator's ground truth, with or without errors, from a threshold detector on the vehicle's navigation filter, or from nowhere, and how the answer depends on the velocity the controller observes.

This repository holds the simulated tasks, the training settings, the evaluation scripts, the evaluation files of every run reported in the paper, and a script that prints every number of the paper from those files.

## Reproduce the numbers of the paper

No simulator is needed. With Python 3.9 or later and NumPy:

```
git clone https://github.com/mrfares11/FAVR.git
cd FAVR
python analysis/paper_numbers.py
```

The script reads `data/` and prints the filter constants, Tables 2 to 4, the detector statistics, the feedforward baseline, every declared test of the replication with its outcome (see [DECLARED_TESTS.md](DECLARED_TESTS.md)) and the flag overrides.

## Contents

| Folder | What it holds |
|---|---|
| `swarm_recovery/` | Isaac Lab task package: environments, PPO settings, task registration |
| `scripts/` | training and evaluation scripts |
| `runs/` | the lists of training runs and evaluations behind the data |
| `data/` | evaluation files of every reported run ([data/README.md](data/README.md)) |
| `analysis/` | paired statistics and `paper_numbers.py` |
| `setup/` | the software build and the list of every Python package used |

## Tasks

The task package registers eleven tasks. Their IDs are the ones recorded in the data files.

| Task ID | Setting | Policy | Flags |
|---|---|---|---|
| `Isaac-PR-RnnSound-v0` | static | recurrent | oracle |
| `Isaac-PR-RnnNoisy-v0` | static | recurrent | 15% errors |
| `Isaac-PR-FlagsSound-v0` | static | feedforward | oracle |
| `Isaac-PR-FlagsNoisy-v0` | static | feedforward | 15% errors |
| `Isaac-PR-FlagsDep-v0` | static | feedforward | rates of an offline detection study |
| `Isaac-PR-CL-RnnDet-v0` | filter, step spoof, true velocity | recurrent | detector |
| `Isaac-PR-CL2-Base-Rnn-v0` | filter, step spoof, true velocity (same task) | recurrent | detector |
| `Isaac-PR-CL2-VelEst-Rnn-v0` | filter, step spoof, estimated velocity | recurrent | detector |
| `Isaac-PR-CL2-Absorbed-Rnn-v0` | filter, spoof absorbed before the start, true velocity | recurrent | detector |
| `Isaac-PR-CL2-Drift-Rnn-v0` | filter, slow drift, true velocity | recurrent | detector |
| `Isaac-PR-CL2-DriftVelEst-Rnn-v0` | filter, slow drift, estimated velocity | recurrent | detector |

Two overrides select the other flag sources: `env.flag_override=zero` gives no flags, and `env.flag_source=oracle` gives oracle flags in the filter setting. In the static setting the spoof is present from the start and the flags are drawn once per episode (`flag_env.py`). In the filter setting the spoof enters the GPS of a vehicle during the episode, a navigation filter absorbs it and a detection rule raises the flag (`filter_env.py`, `filter_variants_env.py`). The filter is linear and its prediction integrates the measured acceleration, so its error does not depend on the flown trajectory and only the error is simulated.

A few names in the code differ from the paper: `slot` is the setpoint, `sound` means oracle flags, `noisy` flags with 15% errors, `dep` the rates of the offline study, `free` no flags, `det` detector flags, `velest` the estimated velocity, and `nbr` the neighbour. The code also keeps options that the paper does not use, such as other observation layouts (`input_mode`), stress settings of the neighbour's reference and a privileged critic.

## Software

Every run used Isaac Sim 4.5.0, Isaac Lab v2.3.2 (commit 37ddf62), rsl-rl-lib 3.1.2, PyTorch 2.7.0 with CUDA 12.8 and Python 3.10 on one NVIDIA RTX 4090. `setup/pip_freeze.txt` lists every Python package with its version, and `setup/setup_stack.sh` builds that environment and copies the task package into Isaac Lab:

```
bash setup/setup_stack.sh $HOME/favr_stack
export ISAACLAB=$HOME/favr_stack/IsaacLab
```

Training is deterministic for a given software stack, graphics processor and seed. Other package versions or hardware give different runs, so a rebuilt run is expected to match the reported one only on the same stack.

## Train

Each run trains for 1,000 iterations of 24 steps on 2,048 environments, and its last checkpoint is the one evaluated. Seeds 301 to 310 are the main seeds and seeds 401 to 415 the replication seeds.

```
bash scripts/train_runs.sh runs/train_main_seeds.txt ckpt
bash scripts/train_runs.sh runs/train_replication.txt ckpt
```

## Evaluate

Two evaluators were used, and no paired comparison in the paper mixes them.

The main seeds of the static setting and of the absorbed and slow drift conditions were scored with an evaluator built from Isaac Lab's own `play.py` (`scripts/make_eval_main.py`). It flies the mean action for twice the episode length and scores every episode that ends after the first episode length, about 2,058 episodes per run, writing one JSON file per run:

```
bash scripts/evaluate_main_seeds.sh ckpt out
```

The replication runs and the step conditions of the main seeds were scored on one fixed set of evaluation episodes (`scripts/evaluate.py`, and `scripts/evaluate_trace.py`, which also records the flag delivered to the policy). Every environment flies one full episode from step 0 with evaluation seed 777777, so each checkpoint and each flag override meets the same 2,048 episodes:

```
bash scripts/evaluate_episodes.sh ckpt out
```

In both evaluators a crashed episode counts with its distance to the setpoint at the moment of the crash.

## Checkpoints

The trained checkpoints are not part of this repository.

## Citation

The reference will be added on publication.
