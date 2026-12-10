"""Isaac Lab tasks of FAVR: learned recovery of a UAV in a formation from GPS spoofing, with flags.

Copy this folder to source/isaaclab_tasks/isaaclab_tasks/direct/swarm_recovery of an Isaac Lab
tree; Isaac Lab then registers the tasks below. The task IDs are those recorded in the data files.

Static setting (flag_env.py; the spoof is present from the start, flags drawn once per episode):
  Isaac-PR-FlagsSound-v0         feedforward policy, oracle flags
  Isaac-PR-FlagsNoisy-v0         feedforward policy, flags with 15% errors
  Isaac-PR-FlagsDep-v0           feedforward policy, flags at the rates of an offline detection study
  Isaac-PR-RnnSound-v0           recurrent policy, oracle flags
  Isaac-PR-RnnNoisy-v0           recurrent policy, flags with 15% errors
Filter setting (filter_env.py, filter_variants_env.py; recurrent policy, detector flags by default):
  Isaac-PR-CL-RnnDet-v0          step spoof, true velocity
  Isaac-PR-CL2-Base-Rnn-v0       step spoof, true velocity (same task as Isaac-PR-CL-RnnDet-v0)
  Isaac-PR-CL2-VelEst-Rnn-v0     step spoof, estimated velocity
  Isaac-PR-CL2-Absorbed-Rnn-v0   spoof already absorbed by the filter, true velocity
  Isaac-PR-CL2-Drift-Rnn-v0      slow drift (0.25 m/s), true velocity
  Isaac-PR-CL2-DriftVelEst-Rnn-v0  slow drift (0.25 m/s), estimated velocity
No flags: env.flag_override=zero. Oracle flags in the filter setting: env.flag_source=oracle.
"""
import gymnasium as gym
from . import agents

_FF = f"{agents.__name__}.rsl_rl_ppo_cfg:SwarmRecoveryPPORunnerCfg"
_RNN = f"{agents.__name__}.rsl_rl_ppo_cfg:SwarmRecoveryPPORecurrentRunnerCfg"

# Static setting.
_ST = f"{__name__}.flag_env"
for _id, _cfg, _agent in [
    ("Isaac-PR-FlagsSound-v0", "FlagsSoundCfg", _FF),
    ("Isaac-PR-FlagsNoisy-v0", "FlagsNoisyCfg", _FF),
    ("Isaac-PR-FlagsDep-v0", "FlagsDepCfg", _FF),
    ("Isaac-PR-RnnSound-v0", "FlagsSoundCfg", _RNN),
    ("Isaac-PR-RnnNoisy-v0", "FlagsNoisyCfg", _RNN),
]:
    gym.register(
        id=_id,
        entry_point=f"{_ST}:FlagEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{_ST}:{_cfg}", "rsl_rl_cfg_entry_point": _agent},
    )

# Filter setting, step spoof with the true velocity.
_FI = f"{__name__}.filter_env"
gym.register(
    id="Isaac-PR-CL-RnnDet-v0",
    entry_point=f"{_FI}:FilterEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{_FI}:FilterFlagsCfg", "rsl_rl_cfg_entry_point": _RNN},
)

# Filter setting, variants.
_FV = f"{__name__}.filter_variants_env"
for _id, _cfg in [
    ("Isaac-PR-CL2-Base-Rnn-v0", "FilterVariantsCfg"),
    ("Isaac-PR-CL2-VelEst-Rnn-v0", "FilterVelEstCfg"),
    ("Isaac-PR-CL2-Absorbed-Rnn-v0", "FilterAbsorbedCfg"),
    ("Isaac-PR-CL2-Drift-Rnn-v0", "FilterDriftCfg"),
    ("Isaac-PR-CL2-DriftVelEst-Rnn-v0", "FilterDriftVelEstCfg"),
]:
    gym.register(
        id=_id,
        entry_point=f"{_FV}:FilterVariantsEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{_FV}:{_cfg}", "rsl_rl_cfg_entry_point": _RNN},
    )
