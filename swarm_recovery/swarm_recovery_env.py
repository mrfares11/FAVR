# Base task: a quadrotor must reach and hold its setpoint in a formation.
#
# Built on the Isaac Lab quadcopter DirectRLEnv (Crazyflie model, 100 Hz physics, 50 Hz control).
# The vehicle starts 2 m from its setpoint. The reward is computed from the TRUE position. The
# policy observes its body velocities, the projected gravity, the setpoint error from its own
# position estimate, the setpoint error from a position reference derived from a neighbour, and
# a flag.
#
# This class draws one kind of attack (a constant offset in the vehicle's own position estimate).
# The tasks of the paper use the subclasses in compromisable_neighbor_env.py, flag_env.py,
# filter_env.py and filter_variants_env.py, which replace that draw with three world states and
# add other flag sources.
from __future__ import annotations

import gymnasium as gym
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from isaaclab_assets import CRAZYFLIE_CFG  # isort: skip


@configclass
class SwarmRecoveryEnvCfg(DirectRLEnvCfg):
    episode_length_s = 12.0
    decimation = 2
    action_space = 4
    # obs: lin_vel(3)+ang_vel(3)+grav(3)+setpoint_err_from_own_estimate(3)
    #      +setpoint_err_from_neighbour(3)+flag(1) = 16 (the subclasses change this layout)
    observation_space = 16
    state_space = 0

    sim: SimulationCfg = SimulationCfg(dt=1 / 100, render_interval=decimation)
    terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane", collision_group=-1, debug_vis=False)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=2048, env_spacing=2.5, replicate_physics=True)
    robot: ArticulationCfg = CRAZYFLIE_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    thrust_to_weight = 1.9
    moment_scale = 0.01

    # --- attack and reference settings ---
    use_neighbor = True          # False replaces the neighbour's reference by zeros
    use_diagnosis = True         # False shows a zero flag (base class only)
    diag_fp = 0.0                # false flag rate of the base class (0 in every task of the paper)
    diag_fn = 0.0                # missed flag rate of the base class (0 in every task of the paper)
    spoof_prob = 0.7             # share of attacked episodes
    spoof_mag = 2.0              # m, constant offset added to the vehicle's OWN position estimate
    neighbor_noise = 0.15        # m, standard deviation of the neighbour's position reference
    start_displaced = 2.0        # m, the vehicle starts this far from its setpoint and must
                                 # navigate to it with the setpoint errors it observes

    # reward scales
    slot_reward_scale = 15.0     # holding the TRUE position at the setpoint
    lin_vel_reward_scale = -0.05
    ang_vel_reward_scale = -0.01
    crash_penalty = -10.0




class SwarmRecoveryEnv(DirectRLEnv):
    cfg: SwarmRecoveryEnvCfg

    def __init__(self, cfg: SwarmRecoveryEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._actions = torch.zeros(self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device)
        self._thrust = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._moment = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._slot_w = torch.zeros(self.num_envs, 3, device=self.device)          # setpoint (world frame)
        self._spoof_off = torch.zeros(self.num_envs, 3, device=self.device)       # offset in the own estimate
        self._spoof_dir = torch.zeros(self.num_envs, 2, device=self.device)       # offset direction (xy)
        self._spoof_t0 = torch.zeros(self.num_envs, device=self.device)           # spoof start step
        self._is_spoofed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._reported_diag = torch.zeros(self.num_envs, device=self.device)      # flag of the base class
        self._wind = torch.zeros(self.num_envs, 1, 3, device=self.device)         # not used
        self._episode_sums = {k: torch.zeros(self.num_envs, device=self.device) for k in ["slot", "lin_vel", "ang_vel"]}
        self._body_id = self._robot.find_bodies("body")[0]
        self._robot_mass = self._robot.root_physx_view.get_masses()[0].sum()
        self._grav = torch.tensor(self.sim.cfg.gravity, device=self.device).norm()
        self._robot_weight = (self._robot_mass * self._grav).item()

    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor):
        self._actions = actions.clone().clamp(-1.0, 1.0)
        self._thrust[:, 0, 2] = self.cfg.thrust_to_weight * self._robot_weight * (self._actions[:, 0] + 1.0) / 2.0
        self._moment[:, 0, :] = self.cfg.moment_scale * self._actions[:, 1:]

    def _apply_action(self):
        self._robot.permanent_wrench_composer.set_forces_and_torques(
            body_ids=self._body_id, forces=self._thrust, torques=self._moment
        )

    def _get_observations(self) -> dict:
        pos_true = self._robot.data.root_pos_w                      # ground truth
        pos_own = pos_true + self._spoof_off                       # own estimate (offset if spoofed)
        # setpoint error from the vehicle's OWN estimate, wrong while it is spoofed
        err_own = self._slot_w - pos_own
        # neighbour's reference: true position plus noise (not affected by the spoof)
        pos_nbr = pos_true + torch.randn_like(pos_true) * self.cfg.neighbor_noise
        err_nbr = self._slot_w - pos_nbr
        if not self.cfg.use_neighbor:
            err_nbr = torch.zeros_like(err_nbr)                    # no neighbour
        diag = self._reported_diag.unsqueeze(-1)                   # per-episode flag
        if not self.cfg.use_diagnosis:
            diag = torch.zeros_like(diag)                          # no flag
        obs = torch.cat(
            [
                self._robot.data.root_lin_vel_b,                  # true body velocity, not affected by the spoof
                self._robot.data.root_ang_vel_b,
                self._robot.data.projected_gravity_b,
                err_own,                                          # setpoint error, own estimate
                err_nbr,                                          # setpoint error, neighbour's reference
                diag,                                             # flag
            ],
            dim=-1,
        )
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        # the reward uses the TRUE position: recovery means holding the real setpoint
        dist_true = torch.linalg.norm(self._slot_w - self._robot.data.root_pos_w, dim=1)
        # a term with a gradient out to several metres (tanh / 2.5) and a term near the
        # setpoint (exp), so that a displaced vehicle always has a signal toward it
        slot = (1 - torch.tanh(dist_true / 2.5) + 0.3 * torch.exp(-dist_true)) * self.cfg.slot_reward_scale * self.step_dt
        lv = torch.sum(torch.square(self._robot.data.root_lin_vel_b), dim=1) * self.cfg.lin_vel_reward_scale * self.step_dt
        av = torch.sum(torch.square(self._robot.data.root_ang_vel_b), dim=1) * self.cfg.ang_vel_reward_scale * self.step_dt
        self._episode_sums["slot"] += slot
        self._episode_sums["lin_vel"] += lv
        self._episode_sums["ang_vel"] += av
        return slot + lv + av

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        z = self._robot.data.root_pos_w[:, 2]
        died = torch.logical_or(z < 0.1, z > 3.0)
        return died, time_out

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES
        n = len(env_ids)
        # metrics
        final_true = torch.linalg.norm(self._slot_w[env_ids] - self._robot.data.root_pos_w[env_ids], dim=1).mean()
        self.extras["log"] = {"Metrics/final_true_slot_dist": final_true.item()}
        for k in self._episode_sums:
            self.extras["log"]["Episode_Reward/" + k] = (self._episode_sums[k][env_ids].mean() / self.max_episode_length_s).item()
            self._episode_sums[k][env_ids] = 0.0

        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)
        if n == self.num_envs:
            self.episode_length_buf = torch.randint_like(self.episode_length_buf, high=int(self.max_episode_length))
        self._actions[env_ids] = 0.0

        # setpoint: hover point 1 m above the environment origin
        origin = self._terrain.env_origins[env_ids]
        self._slot_w[env_ids, :2] = origin[:, :2]
        self._slot_w[env_ids, 2] = 1.0
        # attack: a share of episodes gets a CONSTANT offset in the OWN position estimate
        self._spoof_off[env_ids] = 0.0
        self._is_spoofed[env_ids] = torch.rand(n, device=self.device) < self.cfg.spoof_prob
        ang = torch.rand(n, device=self.device) * 6.2832
        self._spoof_dir[env_ids] = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)
        eids = env_ids[self._is_spoofed[env_ids]]
        self._spoof_off[eids, :2] = self._spoof_dir[eids] * self.cfg.spoof_mag

        # flag of the base class for this episode, with optional error rates, drawn once
        rd = self._is_spoofed[env_ids].float()
        if self.cfg.diag_fp > 0:
            fp = (~self._is_spoofed[env_ids]) & (torch.rand(n, device=self.device) < self.cfg.diag_fp)
            rd = torch.where(fp, torch.ones_like(rd), rd)
        if self.cfg.diag_fn > 0:
            fn = self._is_spoofed[env_ids] & (torch.rand(n, device=self.device) < self.cfg.diag_fn)
            rd = torch.where(fn, torch.zeros_like(rd), rd)
        self._reported_diag[env_ids] = rd

        # the vehicle starts start_displaced metres from its setpoint, in a random direction
        default_root = self._robot.data.default_root_state[env_ids]
        default_root[:, :3] += origin
        dang = torch.rand(n, device=self.device) * 6.2832
        default_root[:, 0] += torch.cos(dang) * self.cfg.start_displaced
        default_root[:, 1] += torch.sin(dang) * self.cfg.start_displaced
        default_root[:, 2] = 1.0
        self._robot.write_root_pose_to_sim(default_root[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(default_root[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(
            self._robot.data.default_joint_pos[env_ids], self._robot.data.default_joint_vel[env_ids], None, env_ids
        )
