# Declared tests of the replication

The replication runs were declared before they were run: the arms, the seeds, the training settings, the evaluation, the analysis and the rule by which each test would be read. This file lists what was declared and what came out. `python analysis/paper_numbers.py` prints every number below (sections 5 to 7). The dated declaration is held by the authors and is available on request.

## Runs

| Arm | Tag | Task and override | Seeds |
|---|---|---|---|
| A1, feedforward, oracle flags | `ff_sound` | `Isaac-PR-FlagsSound-v0` | 401 to 415 |
| A2, feedforward, flags with 15% errors | `ff_noisy` | `Isaac-PR-FlagsNoisy-v0` | 401 to 415 |
| A3, feedforward, rates of an offline detection study | `ff_dep` | `Isaac-PR-FlagsDep-v0` | 401 to 415 |
| A0, feedforward, no flags | `ff_none` | `Isaac-PR-FlagsSound-v0`, `env.flag_override=zero` | 401 to 415 |
| recurrent, oracle flags | `rnn_sound` | `Isaac-PR-RnnSound-v0` | 401 to 415 |
| recurrent, flags with 15% errors | `rnn_noisy` | `Isaac-PR-RnnNoisy-v0` | 401 to 415 |
| estimated velocity, no flags | `velest_free` | `Isaac-PR-CL2-VelEst-Rnn-v0`, `env.flag_override=zero` | 401 to 410 |
| estimated velocity, detector flags | `velest_det` | `Isaac-PR-CL2-VelEst-Rnn-v0` | 401 to 410 |
| estimated velocity, oracle flags | `velest_oracle` | `Isaac-PR-CL2-VelEst-Rnn-v0`, `env.flag_source=oracle` | 401 to 410 |
| true velocity, no flags | `base_free` | `Isaac-PR-CL2-Base-Rnn-v0`, `env.flag_override=zero` | 401 to 410 |
| true velocity, oracle flags | `base_oracle` | `Isaac-PR-CL2-Base-Rnn-v0`, `env.flag_source=oracle` | 401 to 410 |

The 15% arms have 15% false alarms and 15% misses on both channels. A3 has 1.8% misses and no false alarms on the vehicle's own channel, and 5% false alarms and no misses on the neighbour's channel. The arms of one seed see the same world states, offsets and flag errors. Every run used the training settings of `swarm_recovery/agents/rsl_rl_ppo_cfg.py` and its last checkpoint. No checkpoint was chosen by its performance.

## Outcome and analysis

The outcome of every arm is the final distance to the true setpoint, the mean over the 2,048 evaluation episodes of the deterministic evaluation of the last checkpoint in the arm's own condition (`scripts/evaluate.py`; `scripts/evaluate_trace.py` for the filter setting). Comparisons are paired by training seed with `analysis/paired_stats.py`: mean difference, one-sided paired t-test in the declared direction, bootstrap 95% interval with 10,000 resamples and random seed 12345, and the number of seeds with a positive difference. No correction is made for the number of comparisons.

A test is confirmed if the one-sided p is below 0.05 and the bootstrap interval lies above zero. If the mean has the declared sign and the interval includes zero, the result is directional and not confirmed. An interval that includes zero is never read as equivalence. Estimates are reported with their intervals, with no claim attached in advance.

## Results

All differences are in metres; a positive value means that the second arm ends closer to the setpoint.

| Code | Declared as | Comparison | Mean | 95% interval | Seeds positive | p | Outcome |
|---|---|---|---|---|---|---|---|
| P1 | primary test | static, feedforward: 15% errors minus oracle flags | +0.070 | -0.137 to +0.253 | 10 of 15 | 0.25 | directional, not confirmed |
| E1 | estimate | static, feedforward: offline rates minus oracle flags | -0.126 | -0.349 to +0.073 | 8 of 15 | 0.86 | interval includes zero |
| E2 | estimate | static, feedforward: no flags minus oracle flags | +0.228 | +0.031 to +0.430 | 11 of 15 | 0.023 | interval above zero |
| E3 | estimate | static, feedforward: no flags minus offline rates | +0.354 | +0.194 to +0.510 | 13 of 15 | 0.0004 | interval above zero |
| E4 | estimate | static, feedforward: no flags minus 15% errors | +0.158 | -0.014 to +0.338 | 9 of 15 | 0.053 | interval includes zero |
| B1 | test | static, recurrent: 15% errors minus oracle flags | +0.248 | +0.222 to +0.277 | 15 of 15 | < 0.0001 | confirmed |
| B2 | estimate | P1 minus B1, paired by seed | -0.177 | -0.384 to +0.008 | 7 of 15 | 0.95 | interval includes zero |
| B3 | descriptive | oracle flags: feedforward minus recurrent | +0.914 | +0.762 to +1.082 | 15 of 15 | < 0.0001 | |
| B4 | descriptive | 15% errors: feedforward minus recurrent | +0.736 | +0.625 to +0.840 | 15 of 15 | < 0.0001 | |
| E-1 | test | step, estimated velocity: no flags minus oracle flags | +0.541 | +0.475 to +0.596 | 10 of 10 | < 0.0001 | confirmed |
| E-2 | test | step, estimated velocity: no flags minus detector flags | +0.205 | +0.112 to +0.276 | 9 of 10 | 0.0007 | confirmed |
| E-3 | estimate | step, estimated velocity: detector minus oracle flags | +0.336 | +0.276 to +0.389 | 10 of 10 | < 0.0001 | interval above zero |
| E-4 | estimate | step, true velocity: no flags minus oracle flags | +0.035 | +0.005 to +0.062 | 8 of 10 | 0.024 | interval above zero |
| E-5 | test | E-1 minus E-4, paired by seed | +0.506 | +0.416 to +0.584 | 10 of 10 | < 0.0001 | confirmed |

The primary test concerns the feedforward baseline, which trained poorly with the settings shared by all arms: with oracle flags it ends 0.59 m from the setpoint even in the clean state (recurrent policy: 0.04 m), crashes in 4.6% of episodes on average, and its final distance varies about ten times more from seed to seed than that of the recurrent policy. The paper therefore draws no conclusion from it.

## Descriptive evaluations

Stress settings. The final checkpoints of A1, A3 and the recurrent arm with oracle flags were evaluated under three settings they were not trained in, each given as overrides on the arm's own task (`runs/eval_episodes.txt`): heavy tailed noise of the neighbour's reference with outages (Student t with 3 degrees of freedom, outages starting with probability 0.005 and ending with probability 0.02 per step), a noise level that varies by episode (log uniform between 0.05 and 0.6 m), and delayed, flickering flags (delay uniform up to 2 s, then a 5% chance per step of reading zero). Each setting is reported as stressed minus unstressed, paired by seed (section 6 of the script's output). The largest change is for the recurrent policy with delayed, flickering flags, +0.13 m (interval +0.09 to +0.19 m).

Flag overrides. The final checkpoints of the static flag arms were also evaluated with the flags set to zero, with one flag held raised and with the two flags exchanged (section 7 of the script's output).

## Change made during the runs

One procedural change was made before the filter setting was run. Three feedforward arms of the main seeds that were to be rescored on the fixed evaluation episodes could not be loaded on a machine with one graphics processor, because their tensors were stored with the index of another device. They were saved again with their tensors mapped to the first device and compared tensor by tensor with the originals; these arms are not used in the paper and are not in this repository. The block of the filter setting was then started by a separate script that first checked that every earlier evaluation was complete. The change altered no arm, seed, test or analysis.
