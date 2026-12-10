# Task with a neighbour that can be compromised.
#
# Difference from the base task (swarm_recovery_env.py): the neighbour's reference is not always
# correct. In each episode exactly one of three world states holds (one compromised node at most,
# so both cannot be attacked at once):
#   clean                 (p = 0.30): own estimate and neighbour's reference correct
#   own receiver spoofed  (p = 0.35): own estimate carries a 2 m constant offset
#   neighbour compromised (p = 0.35): neighbour's reference carries a 2 m constant offset
# The two attacks are symmetric (same size, random direction, present from the start of the
# episode), so the policy can tell them apart reliably only through the two flags [d_own, d_nbr].
from __future__ import annotations

import torch

from isaaclab.utils import configclass

from .swarm_recovery_env import SwarmRecoveryEnv, SwarmRecoveryEnvCfg


@configclass
class CompNbrEnvCfg(SwarmRecoveryEnvCfg):
    # obs: lin_vel(3)+ang_vel(3)+grav(3)+err_own(3)+err_nbr(3)+d_own(1)+d_nbr(1) = 17
    observation_space = 17

    # --- world states ---
    attack_prob = 0.7            # share of attacked episodes
    p_nbr_given_attack = 0.5     # an attack hits the neighbour with this probability, else the own receiver
    spoof_mag = 2.0              # m, constant offset of the own estimate (own receiver spoofed)
    nbr_comp_mag = 2.0           # m, constant offset of the neighbour's reference (neighbour compromised)

    # --- flag error rates, per channel, drawn once per episode ---
    own_fp = 0.0
    own_fn = 0.0
    nbr_fp = 0.0
    nbr_fn = 0.0
    use_flags = True             # False shows zero flags

    # the neighbour's reference is observed
    use_neighbor = True


class CompNbrEnv(SwarmRecoveryEnv):
    cfg: CompNbrEnvCfg

    def __init__(self, cfg: CompNbrEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._nbr_off = torch.zeros(self.num_envs, 3, device=self.device)   # nbr constant offset
        self._is_nbr_comp = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._flag_own = torch.zeros(self.num_envs, device=self.device)     # reported d_own
        self._flag_nbr = torch.zeros(self.num_envs, device=self.device)     # reported d_nbr

    def _get_observations(self) -> dict:
        pos_true = self._robot.data.root_pos_w
        pos_own = pos_true + self._spoof_off                    # own estimate (biased if own-spoofed)
        err_own = self._slot_w - pos_own
        # neighbour reference: biased in nbr-compromised episodes; ALWAYS carries meas. noise
        pos_nbr = pos_true + self._nbr_off + torch.randn_like(pos_true) * self.cfg.neighbor_noise
        err_nbr = self._slot_w - pos_nbr
        if not self.cfg.use_neighbor:
            err_nbr = torch.zeros_like(err_nbr)
        d_own = self._flag_own.unsqueeze(-1)
        d_nbr = self._flag_nbr.unsqueeze(-1)
        if not self.cfg.use_flags:
            d_own = torch.zeros_like(d_own)
            d_nbr = torch.zeros_like(d_nbr)
        if not self.cfg.use_neighbor:
            d_nbr = torch.zeros_like(d_nbr)                     # no neighbour -> no nbr flag
        obs = torch.cat(
            [
                self._robot.data.root_lin_vel_b,
                self._robot.data.root_ang_vel_b,
                self._robot.data.projected_gravity_b,
                err_own,
                err_nbr,
                d_own,
                d_nbr,
            ],
            dim=-1,
        )
        return {"policy": obs}

    @staticmethod
    def _corrupt(truth: torch.Tensor, fp: float, fn: float) -> torch.Tensor:
        """Per-episode flag errors: false flags at rate fp, missed flags at rate fn."""
        rd = truth.float()
        n = truth.shape[0]
        if fp > 0:
            hit = (~truth) & (torch.rand(n, device=truth.device) < fp)
            rd = torch.where(hit, torch.ones_like(rd), rd)
        if fn > 0:
            hit = truth & (torch.rand(n, device=truth.device) < fn)
            rd = torch.where(hit, torch.zeros_like(rd), rd)
        return rd

    def _reset_idx(self, env_ids: torch.Tensor | None):
        # log the final distance by world state before the parent class resets the state
        # (the base class logs the mean, final_true_slot_dist)
        if env_ids is None or len(env_ids) == self.num_envs:
            ids_for_log = self._robot._ALL_INDICES
        else:
            ids_for_log = env_ids
        dist = torch.linalg.norm(self._slot_w[ids_for_log] - self._robot.data.root_pos_w[ids_for_log], dim=1)
        own_m = self._is_spoofed[ids_for_log]
        nbr_m = self._is_nbr_comp[ids_for_log]
        clean_m = ~(own_m | nbr_m)
        state_logs = {}
        for name, mask in [("clean", clean_m), ("own_spoofed", own_m), ("nbr_comp", nbr_m)]:
            if mask.any():
                state_logs[f"Metrics/final_dist_{name}"] = dist[mask].mean().item()

        super()._reset_idx(env_ids)  # base reset: setpoint, own offset draw, start pose
        self.extras["log"].update(state_logs)

        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES
        n = len(env_ids)

        # --- replace the attack draw of the base class by the three world states ---
        attacked = torch.rand(n, device=self.device) < self.cfg.attack_prob
        nbr_comp = attacked & (torch.rand(n, device=self.device) < self.cfg.p_nbr_given_attack)
        own_spoof = attacked & ~nbr_comp

        self._is_spoofed[env_ids] = own_spoof
        self._is_nbr_comp[env_ids] = nbr_comp

        # own-estimate offset: constant, random horizontal direction
        self._spoof_off[env_ids] = 0.0
        ang = torch.rand(n, device=self.device) * 6.2832
        off_own = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1) * self.cfg.spoof_mag
        oids = env_ids[own_spoof]
        self._spoof_off[oids, :2] = off_own[own_spoof]

        # neighbour offset: SAME magnitude/profile, independent random direction
        self._nbr_off[env_ids] = 0.0
        ang2 = torch.rand(n, device=self.device) * 6.2832
        off_nbr = torch.stack([torch.cos(ang2), torch.sin(ang2)], dim=-1) * self.cfg.nbr_comp_mag
        nids = env_ids[nbr_comp]
        self._nbr_off[nids, :2] = off_nbr[nbr_comp]

        # flags: the true indicators with per-channel errors drawn once per episode
        self._flag_own[env_ids] = self._corrupt(own_spoof, self.cfg.own_fp, self.cfg.own_fn)
        self._flag_nbr[env_ids] = self._corrupt(nbr_comp, self.cfg.nbr_fp, self.cfg.nbr_fn)




@configclass
class CompNbrPairedEnvCfg(CompNbrEnvCfg):
    """World states, offsets and flag errors drawn from a counter hash (CompNbrPairedEnv).
    The error rates set here are replaced by every task of the paper (flag_env.py)."""
    own_fp = 0.0
    own_fn = 0.018
    nbr_fp = 0.05
    nbr_fn = 0.0


class CompNbrPairedEnv(CompNbrEnv):
    """CompNbrEnv with world states, offset directions and flag errors drawn from a
    counter-based hash keyed by (training seed, environment, per-environment episode counter,
    draw index): the k-th episode of environment i is IDENTICAL in every task and flag
    condition trained with the same seed, whatever the reset timing. Per-step noise comes
    from other streams."""
    cfg: CompNbrPairedEnvCfg

    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._ep_count = torch.zeros(self.num_envs, dtype=torch.int64, device=self.device)
        self._pair_base = int(torch.initial_seed()) % (2**31)

    def _hash_u(self, env_ids: torch.Tensor, k: int) -> torch.Tensor:
        """Deterministic uniforms in [0,1): xorshift64* of (seed, env, episode, draw)."""
        x = (self._pair_base
             + env_ids.to(torch.int64) * 2654435761
             + self._ep_count[env_ids] * 97531
             + k * 7919) & 0x7FFFFFFFFFFFFFFF
        x = x ^ (x >> 12)
        x = (x ^ (x << 25)) & 0x7FFFFFFFFFFFFFFF
        x = x ^ (x >> 27)
        x = (x * 2685821657736338717) & 0x7FFFFFFFFFFFFFFF
        return ((x >> 10) & ((1 << 53) - 1)).to(torch.float64) / float(1 << 53)

    def _reset_idx(self, env_ids: torch.Tensor | None):
        super()._reset_idx(env_ids)  # logging + robot reset (its draws are overwritten)
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES
        eid = env_ids
        self._ep_count[eid] += 1

        attacked = self._hash_u(eid, 0) < self.cfg.attack_prob
        nbr_comp = attacked & (self._hash_u(eid, 1) < self.cfg.p_nbr_given_attack)
        own_spoof = attacked & ~nbr_comp
        self._is_spoofed[eid] = own_spoof
        self._is_nbr_comp[eid] = nbr_comp

        ang = (self._hash_u(eid, 6) * 6.2832).float()
        self._spoof_off[eid] = 0.0
        off = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1) * self.cfg.spoof_mag
        self._spoof_off[eid[own_spoof], :2] = off[own_spoof]

        ang2 = (self._hash_u(eid, 7) * 6.2832).float()
        self._nbr_off[eid] = 0.0
        off2 = torch.stack([torch.cos(ang2), torch.sin(ang2)], dim=-1) * self.cfg.nbr_comp_mag
        self._nbr_off[eid[nbr_comp], :2] = off2[nbr_comp]

        f_own = own_spoof.float()
        if self.cfg.own_fp > 0:
            f_own = torch.where((~own_spoof) & (self._hash_u(eid, 2) < self.cfg.own_fp),
                                torch.ones_like(f_own), f_own)
        if self.cfg.own_fn > 0:
            f_own = torch.where(own_spoof & (self._hash_u(eid, 3) < self.cfg.own_fn),
                                torch.zeros_like(f_own), f_own)
        f_nbr = nbr_comp.float()
        if self.cfg.nbr_fp > 0:
            f_nbr = torch.where((~nbr_comp) & (self._hash_u(eid, 4) < self.cfg.nbr_fp),
                                torch.ones_like(f_nbr), f_nbr)
        if self.cfg.nbr_fn > 0:
            f_nbr = torch.where(nbr_comp & (self._hash_u(eid, 5) < self.cfg.nbr_fn),
                                torch.zeros_like(f_nbr), f_nbr)
        self._flag_own[eid] = f_own
        self._flag_nbr[eid] = f_nbr


