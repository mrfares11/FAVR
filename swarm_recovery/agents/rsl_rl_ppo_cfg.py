# PPO settings of every run (rsl_rl through Isaac Lab): a feedforward actor and critic with two
# hidden layers of 128 ELU units, and a recurrent variant with one LSTM layer of 128 units.
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class SwarmRecoveryPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 300
    save_interval = 50
    experiment_name = "swarm_recovery"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[128, 128],
        critic_hidden_dims=[128, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


# ---- recurrent policy ----
# Identical PPO settings; the actor and critic get a one-layer LSTM (128 units) before the
# same [128, 128] ELU heads.
try:
    from isaaclab_rl.rsl_rl import RslRlPpoActorCriticRecurrentCfg
except ImportError:  # older layouts
    from isaaclab_rl.rsl_rl.rl_cfg import RslRlPpoActorCriticRecurrentCfg


@configclass
class SwarmRecoveryPPORecurrentRunnerCfg(SwarmRecoveryPPORunnerCfg):
    experiment_name = "swarm_recovery_rnn"
    policy = RslRlPpoActorCriticRecurrentCfg(
        init_noise_std=1.0,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[128, 128],
        critic_hidden_dims=[128, 128],
        activation="elu",
        rnn_type="lstm",
        rnn_hidden_dim=128,
        rnn_num_layers=1,
    )
