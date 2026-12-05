"""Record a greedy trajectory from a train_fast checkpoint, on demand.

Runs in its own process with its own env — safe to point at ckpt_latest.pt
of a training run that is still going. The output lands in the run's
directory named traj_<global_step>_rec[_<spawn>][_stoch][_<map>].jsonl, so
the dashboard lists it beside the trainer's own recordings without ever
replacing one of them.

    python tools\record_ckpt.py runs\marathon_10B\ckpt_latest.pt
    python tools\record_ckpt.py runs\marathon_10B\ckpt_latest.pt --episodes 5
"""
from __future__ import annotations

import argparse
import json
import time
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT / "python"))

import numpy as np
import torch

from surfgym import SurfCore, default_config
from surfgym.record import record_rollout
from surfgym.view import view_mode_code, wrap180
from surfgym.route import RouteLine
from surfgym.privfeat import PRIV_DIM
from surfgym.rewards import (drop_spawn_pool, map_spawn_pool,
                             platform_spawn_pool, ramp_spawn_pool)
import train_fast
from train_fast import (ActionMasks, GreedyChunkPolicy, GreedyTorchPolicy,
                        HeadPacker, Policy, SampledChunkPolicy,
                        SampledTorchPolicy, TemperedTorchPolicy,
                        cc_keys_temp, make_cc_feed)


class _RouteProbe:
    """--route-mode: eval-side ablation of the lookahead fan (the
    --depth-mode idiom, research-plan-goallines.md E2). Wraps a RouteLine;
    the policy keeps its trained input WIDTH, only the fan CONTENT changes:
    'off' zeroes the block, 'frozen' holds the first decision's features
    for the whole recording. A policy that ignores the fan is unaffected
    by either; one that reads it collapses."""

    def __init__(self, route, mode: str):
        self.route, self.mode = route, str(mode)
        self.n_features = route.n_features
        self._held = None

    def features(self, origin, yaw_deg, speed):
        import torch
        if self.mode == "off":
            return torch.zeros((origin.shape[0], self.n_features),
                               dtype=torch.float32, device=origin.device)
        f = self.route.features(origin, yaw_deg, speed)
        if self.mode == "frozen":
            if self._held is None or len(self._held) != len(f):
                self._held = f.clone()
            return self._held
        return f


# Every misleading recording we shipped had the same shape: train_fast.py
# grew a flag, record_ckpt.py was never taught to mirror it, and the
# recorder happily produced a trajectory under the WRONG semantics. It
# happened three times in one day - --obs-reward (523-vs-522, caught only
# because a strict state_dict load throws), its reward feed (agent fed
# absolute position where it expected tanh(reward); died in seconds), and
# --yaw-adaptive (every steering action reinterpreted; 42k measured vs the
# trainer's own 98k on identical weights). Only the first was loud.
#
# Checking the three known fields would just wait for the fourth flag, so
# this checks the property instead: a checkpoint key the recorder never
# READS is a key it cannot be mirroring. TRAIN_ONLY lists the keys that
# genuinely do not change what a recording means; anything else unread is
# a new flag nobody taught this file about, and we refuse to emit a
# trajectory rather than emit a plausible wrong one.
TRAIN_ONLY = frozenset({
    # --target-kl: PPO's early stop inside the update; a recording runs no update
    "target_kl",
    # --ddp-maps shard: which training rank owned which map (and the switch itself); a
    # recording is one map in one process
    "ddp_maps", "map_shard",
    # --search-gpu: which card the run's searches ran on
    "search_gpu",
    # --adv-norm-per-map: how the PPO update standardises a --maps run's advantages (per map
    # instead of pooled); a recording runs no update
    "adv_norm_per_map",
    # --dae-policy: which advantage the PPO update uses (the DAE head's or GAE's); the network's
    # shape is --dae's (mirrored below) - a recording runs no update
    "dae_policy",
    # --dae-pi-lr: the policy parameters' learning-rate factor - an optimizer setting
    "dae_pi_lr",
    # --vmpo and its constants: the PPO update's policy loss (V-MPO); a recording runs no update
    "vmpo", "vmpo_eps_eta", "vmpo_eps_alpha", "vmpo_eps_mu", "vmpo_eps_sigma", "vmpo_topk",
    "vmpo_dual_lr",
    # --offpolicy and its constants: the update (SAC / TD3 on a replay ring); the actor is the
    # Policy as always - a recording runs no update
    "offpolicy", "op_buffer", "op_updates", "op_batch", "op_nstep", "op_tau", "op_critic_lr",
    "op_alpha_lr", "op_ent_keys", "op_ent_view", "op_td3_noise", "op_td3_smooth", "op_td3_delay",
    "op_key_ent",
    # --update-stats: the PPO update's health columns (clip share, grad norm, the bf16
    # check at zero update); logging only - a recording runs no update
    "update_stats",
    # --map-floor: how the training envs were split over the maps; a recording is one map
    "map_floor",
    # --lr-final / --anneal-start: the optimizer's learning-rate schedule (and where it and
    # --ent-final's start); a recording runs no update
    "lr_final", "anneal_start",
    # --wr-file: the records the trainer's evals were compared against; logging only
    "wr_file",
    # --resume-search-state: a resume continued the search loops' clocks; a recording runs none
    "resume_search_state",
    # --distill: the frozen teacher the weights were fitted to (its path, md5, step, weight
    # average) and the loss / rollout mix; a recording flies the student's own weights
    "distill", "distill_md5", "distill_step", "distill_ema", "distill_coef", "distill_vcoef",
    "distill_rl", "distill_drive", "distill_drive_steps", "distill_view_fit",
    # --init-weights: where a from-scratch run's network started (another run's checkpoint,
    # its md5 / step / map / spine file); provenance only - a recording runs the weights it is
    # given, under this run's own settings
    "init_weights", "init_weights_md5", "init_weights_step", "init_weights_map",
    "init_weights_demo_file",
    # --ramp-death-charge: a training reward term (the eval pays no reward)
    "ramp_death_charge",
    # --ramp-route-flat: the shape of the training reward's potential
    "ramp_route_flat",
    # --speed-pot: a training reward term (potential-based speed shaping); a recording pays nothing
    "speed_pot",
    # --energy-pot: a training reward term (the --speed-pot form on z + |v|^2 / 2g)
    "energy_pot", "energy_pot_front", "energy_pot_front_bonus",
    # --ratchet-contact: WHICH ticks move the training ratchet's PAID record; the (d - b)/d0
    # observation column keeps the all-state record, which the ratchet mirror below rebuilds
    "ratchet_contact",
    # --min-speed-kill / --min-speed-grace: a TRAINING kill rule (force_fail below a speed
    # floor); evals and recordings never kill, exactly like the stall kill
    "min_speed_kill", "min_speed_grace", "min_speed_secs",
    # --spawn-states: a share of the TRAINING spawn pool drawn from a file of own states; a
    # recording spawns at the map start like the trainer's eval
    "spawn_states", "spawn_states_frac",
    # --finish-line: a second backward curriculum on a share of the TRAINING spawn pool (an own
    # finishing line); a recording spawns at the map start like the trainer's eval
    "finish_line", "finish_line_frac", "finish_line_window", "finish_line_grow",
    "finish_line_grow_max", "finish_line_rate",
    # --auto-finish: the trainer's own search for a finishing line (a training spawn curriculum)
    "auto_finish", "finish_line_pace", "finish_line_pace_bonus",
    # --yaw-entropy: the yaw head's share of the TRAINING entropy bonus; a recording runs no update
    "yaw_entropy",
    # --demo-success-d: the TRAINING backward curriculum's success rule; a recording spawns at the start
    "demo_success_d",
    "demo_success_bonus",
    # --demo-success-bonus-energy-only: which TRAINING lines that bonus pays; a recording pays none
    "demo_success_bonus_energy_only",
    # --demo-front-temp: the TRAINING rollout's sampling temperature for curriculum-band spawns;
    # a recording spawns at the map start and samples at its own --temp
    "demo_front_temp", "demo_front_ticks", "demo_front_view",
    # --demo-front-yaw-abs: that band's yaw sigma as an absolute value - TRAINING sampling only
    "demo_front_yaw_abs",
    # --demo-keys: the held keys a training spine spawn starts with - TRAIN_ONLY likewise
    "demo_keys",
    # --demo-cooldown / --demo-grow-max: the TRAINING curriculum's pace
    "demo_cooldown", "demo_grow_max",
    # --auto-spine: the TRAINING curriculum's spine replaced by the run's own search; a
    # recording spawns at the map start like the trainer's eval
    "auto_spine", "auto_spine_quorum", "auto_spine_patience", "auto_spine_retry",
    "auto_spine_delay", "auto_spine_milestones", "demo_milestones",
    # --respawn-greedy-contact: where the TRAINING greedy-line rows are anchored
    "respawn_greedy_contact", "respawn_greedy_energy", "respawn_greedy_energy_secs",
    "respawn_greedy_memory",
    "demo_success_energy",
    "auto_spine_gain", "auto_spine_envs", "auto_spine_ge_minutes", "auto_spine_extra_secs",
    "auto_spine_timeout", "auto_spine_energy", "demo_stall_cut", "demo_success_alive",
    "demo_match_band",
    # --demo-success-strict: the TRAINING curriculum's outcome rule under --demo-success-energy
    "demo_success_strict",
    # --demo-success-pace: the TRAINING curriculum's time rule for its spine's success line
    "demo_success_pace",
    # --auto-spine-async: WHEN the training curriculum's search runs (beside it, not paused)
    "auto_spine_async",
    # --auto-spine-recheck: WHETHER the training curriculum adopts a search's spine
    "auto_spine_recheck",
    # --auto-spine-scratch / --auto-spine-explorer / --auto-spine-mcts-minutes (unr1b3): the
    # TRAINING curriculum's first spine and its search; --demo-share: that curriculum's share
    # of the TRAINING spawn pool. A recording spawns at the map start like the trainer's eval
    "auto_spine_scratch", "auto_spine_explorer", "auto_spine_mcts_minutes", "demo_share",
    "auto_spine_banked", "auto_spine_mcts_args",
    # --auto-spine-args / -current-ref / -patience-tau / -finish-stop (fx/sib): the TRAINING
    # search's Go-Explore knobs, its reference d, its patience clock and its stop on a
    # finishing greedy
    # --auto-spine-patience-max (ab/pmax): the TRAINING search's cap on holding a line
    "auto_spine_patience_max",
    "auto_spine_args", "auto_spine_current_ref", "auto_spine_patience_tau",
    "auto_spine_finish_stop",
    # --auto-spine-archive-bar (ab/mc): the TRAINING search's bar on archive lines after one
    # failed its curriculum
    "auto_spine_archive_bar",
    # --auto-spine-failed-fallback (ab/ff): the TRAINING search's stepping-stone fallback after
    # a held line failed
    "auto_spine_failed_fallback",
    # --auto-spine-archive-ban (ab/ban): the TRAINING search's radius around failed archive ends
    "auto_spine_archive_ban",
    # --auto-spine-dead-end-ban (ab/v2): the TRAINING search refuses lines that end where a failed
    # held line ended
    "auto_spine_dead_end_ban",
    # --auto-spine-keys (ab/sil): the TRAINING spine spawns' held keys
    "auto_spine_keys",
    # --demo-rehearse / -r (ab/rh): a share of the TRAINING curriculum's starts on a learned line
    "demo_rehearse", "demo_rehearse_r",
    # --respawn-greedy-temp: the TRAINING rollout's sampling temperature for greedy-row spawns
    "respawn_greedy_temp", "respawn_greedy_temp_ticks", "respawn_greedy_temp_view",
    # --ge-minutes: a share of the TRAINING spawn pool drawn from the run's own Go-Explore
    # archive; a recording spawns at the map start like the trainer's eval
    "ge_minutes", "ge_frac", "ge_cell", "ge_speed",
    # --respawn-novel: a share of the TRAINING spawn pool moved to where the agent has never
    # been; a recording spawns at the map start like the trainer's eval
    "respawn_novel", "respawn_novel_frac", "respawn_novel_shell", "respawn_novel_shell_width",
    "respawn_novel_radius", "respawn_novel_cell", "respawn_novel_tries",
    "respawn_novel_window", "respawn_novel_turn", "respawn_novel_band",
    # --respawn-greedy: a share of the TRAINING spawn pool drawn from the last greedy eval's
    # states before each death; a recording spawns at the map start like the trainer's eval
    "respawn_greedy", "respawn_greedy_window", "respawn_greedy_stuck",
    "respawn_greedy_turn", "respawn_greedy_speed",
    # --eval-patience: the TRAINER's eval-time cost rule (cut an eval episode that stopped
    # gaining); a recording runs every episode to its own --ep-ticks, the honest full line
    "eval_patience",
    # --energy-stall: energy records re-arm the TRAINING stall kill and the trainer's eval
    # patience clock - both TRAINER rules; a recording runs to its own --ep-ticks (and its
    # optional --eval-stall mirror refuses such a checkpoint below rather than half-mirror it)
    "energy_stall",
    # --eval-parallel: how the TRAINER schedules its eval episodes (side by side on a wider
    # eval core); a recording flies its own episodes, the policy and the starts are the same
    "eval_parallel",
    # --front-temp / --front-band: the TRAINING rollout's per-env sampling temperature; a
    # recording samples (or argmaxes) at its own --temp like every other tempered checkpoint
    "front_temp", "front_band", "front_contact",
    # --int-real-only: which TRAINING episodes the novelty bonus pays and counts
    "int_real_only",
    # --ramp-reward: what the TRAINING reward pays in the ramp-window task (arc progress, or +1
    # per target passed); a recording computes no training reward
    "ramp_reward",
    # --ramp-sequence-source / demo_contaminated: the PROVENANCE of a --ramp-sequence (mirrored
    # itself, below) - metadata, no behaviour
    "ramp_sequence_source",
    "demo_contaminated",
    # --ramp-exit-bonus: a TRAINING reward term (the recording draws the same windows either way)
    "ramp_exit_bonus",
    # --ramp-reach-bonus: a TRAINING reward term per target entered (the windows are the same)
    "ramp_reach_bonus",
    # --int-match: the novelty coefficient's per-iteration rescaling - TRAINING only
    "int_match",
    # --int-coef-progress: the novelty coefficient set from the greedy frontier - TRAINING only
    "int_coef_progress",
    # --int-share-max: a cap on that coefficient's share of the return - TRAINING only
    "int_share_max",
    # --yaw-entropy-progress: the yaw head's TRAINING entropy share set from the greedy frontier
    "yaw_entropy_progress",
    # --ramp-offtarget-pen: a TRAINING charge for surfing a ramp the planner did not ask for
    "ramp_offtarget_pen",
    # --ramp-pairs' provenance per map (the pairs themselves are MIRRORED) - metadata
    "ramp_pairs_sources",
    # --arc-death-charge: a TRAINING terminal charge on the goal-arc bank; a recording computes
    # no training reward
    "arc_death_charge",
    # --stall-arc: which progress coordinate the TRAINING stall kill watches (the route arc
    # instead of the field). A recording does not stall-kill unless --eval-stall is passed, and
    # that hook stays on the field - refused below for a stall_arc checkpoint
    "stall_arc",
    # dip_diag: the dip/* tolerance metric (round 37) is LOGGING ONLY - it
    # reads the reward's own running minimum after the reward is computed and
    # touches no tensor a rollout sees. Fourth flag in three rounds to land
    # here late (race_ratchet, dip_diag, and the surf/view pair); every flag
    # that does not change a rollout must be declared here or audit_cfg
    # refuses to record ANY checkpoint from the branch that added it.
    "dip_diag",
    # --gate-boxes: ramp-visit LOGGING (which training episodes entered which
    # box, and their return/finish/death) - touches nothing a rollout sees
    "gate_boxes",
    # --unstuck: the plateau-driven SAMPLING temperature / entropy / intrinsic
    # multipliers of the TRAINING rollout (docs/unstuck.md). The weights are
    # the same policy; a recording samples at T = 0 (or --stochastic at the
    # plain sigma), which is the trainer's own eval - so nothing an action
    # means or the policy sees changes. Stated here because the gate arm
    # gbCELunstuck (2026-09-12) could not be recorded without it.
    "unstuck", "unstuck_count_decay", "unstuck_ent", "unstuck_eps", "unstuck_int",
    "unstuck_max", "unstuck_patience", "unstuck_period", "unstuck_rate",
    "unstuck_reset", "unstuck_temp", "unstuck_temp_heads",
    "unstuck_reach", "unstuck_hold", "unstuck_reach_spawn_d", "unstuck_reach_start_only",
    "unstuck_finish",
    # --practice-share / --practice-temp (mm/s7d): which training envs act cooler - rollout-side
    "practice_share", "practice_temp",
    # --practice-finish-share (mm/s7f): the practice share of a map that finishes - rollout-side
    "practice_finish_share",
    # --render-graph (mm/s7h): how the training render was launched (a CUDA graph) - trainer-side
    "render_graph",
    # --eval-ema (mm/s7e): the trainer's observed weight averages - pick one with --ema I
    "eval_ema",
    # --int-mode / --int-rare / --archive-*: the novelty key, the rare-transition
    # signal and the predecessor archive are TRAINING-side (spawn pool + reward)
    "int_mode", "int_edge_bits", "int_rare", "int_rare_speed", "archive_frac", "archive_window",
    "dip_speed_coef", "dip_speed_margin", "dip_speed_cap",
    # --int-split's three constants: the intrinsic stream's discount, value
    # coefficient and advantage weight shape GAE and the loss, never a
    # rollout. The flag itself is MIRRORED below (int_head is a tensor).
    "int_gamma", "int_vf", "int_adv_coef",
    "archive_hold", "archive_cap",
    # --respawn-frontier and its whole parameter block choose WHERE a training
    # episode starts. A recording is given its own spawn (--spawn platform |
    # ramp | mixed | reservoir), so none of these can change what the policy
    # does from a given state - TRAIN_ONLY by the same argument as every other
    # respawn_* key already in this set.
    "respawn_frontier", "respawn_frontier_eps", "respawn_frontier_floor",
    "respawn_frontier_frac", "respawn_frontier_grow",
    "respawn_frontier_margin", "respawn_frontier_max",
    "respawn_frontier_patience", "respawn_frontier_period",
    "respawn_frontier_shell", "respawn_frontier_shell_width",
    "respawn_frontier_speed", "respawn_frontier_window",
    # --respawn-frontier-anchor: which harvested snapshots the RESERVOIR
    # keeps and which episodes count toward P_max - training-side only
    "respawn_frontier_anchor",
    "respawn_frontier_quantile", "respawn_frontier_uniform",
    # --respawn-backward and its block: WHERE a training episode starts,
    # TRAIN_ONLY by the same argument
    "respawn_backward", "respawn_backward_start", "respawn_backward_step",
    "respawn_backward_rate", "respawn_backward_min_ep",
    "respawn_backward_window", "respawn_backward_steps",
    "respawn_backward_frac", "respawn_backward_shell",
    "respawn_backward_shell_width", "respawn_backward_speed",
    "respawn_backward_floor", "respawn_backward_elev",
    # --respawn-backward-mix: the same rows mixed into the reservoir pool -
    # where a training episode starts, TRAIN_ONLY likewise
    "respawn_backward_mix",
    # --respawn-front-perturb: own frontier states nudged as training spawns - TRAIN_ONLY likewise
    "respawn_front_perturb", "respawn_front_perturb_band", "respawn_front_perturb_turn",
    "respawn_front_perturb_speed",
    # optimizer / schedule / plumbing - no effect on a rollout
    "trainer", "envs", "steps", "lr", "epochs", "gamma", "gae", "clip",
    "vf", "ent", "ent_final", "graphs", "compile", "bf16", "train_stride",
    "reward_per_decision", "eval_eps", "eval_greedy_only", "blend",
    # exploration: training-time only, a recording is greedy or samples pi
    "ez_eps", "ez_max", "ez_mu", "ez_front",
    # --tail-weight (TailRL, arXiv 2609.02987): a per-EPISODE multiplier on
    # the GAE advantages inside the PPO update. It reweights a gradient; it
    # changes neither what an action means, nor what the policy observes,
    # nor the start distribution, so a recording from a checkpoint trained
    # with it is read exactly like any other.
    "tail_weight", "tail_outcome", "tail_min_n", "tail_bins",
    # --sil-coef: an auxiliary loss over the rollout's own rows (docs/sil.md);
    # it changes neither what an action means nor what the policy sees
    "sil_coef", "sil_buffer", "sil_batches", "sil_batch_size", "sil_ent", "sil_tempered",
    "sil_top",
    # post-respawn random bursts / start-state selection modes (explore
    # arms): training-time start distribution and exploration only, never
    # what an action means or what the policy sees
    "spawn_burst", "spawn_burst_p", "respawn_mode", "respawn_bins",
    "respawn_killsafe", "demo_file", "demo_window", "demo_rate",
    "demo_min_ep", "demo_grow",
    # --demo-front-frac: the share of the curriculum's starts drawn from its
    # frontier band - a training start distribution, nothing a recording sees
    "demo_front_frac",
    # --respawn-random (cySPAWNR): 95% of TRAINING episodes start at a
    # uniform random reachable state at a random speed.  It is a start
    # distribution and nothing else - a recording always starts at the map
    # spawn - so it changes neither the action semantics nor the obs.
    "respawn_random", "respawn_random_speed", "respawn_random_start_frac",
    # --critic-warmup N: N updates in which only the value head is stepped.
    # An optimizer schedule; the weights it produces are read normally.
    "critic_warmup",
    # --race-ratchet was listed here as a reward TERM until round 37, and
    # that was WRONG: it also adds an OBSERVATION column, the record gap
    # (d_t - b_t)/d0 at the very tail of the scalar half (docs/race_ratchet.md
    # "Observation column"). Recording a ratcheted checkpoint as train-only
    # built the row one column narrow and the strict state_dict load below
    # refused it - which is how the mistake surfaced, the first time such an
    # arm was recorded at all. It is MIRRORED now (ratchet_fn below).
    # spawn-distribution knobs: --spawn selects the pool we record from
    "respawn_frac", "respawn_margin", "respawn_binned", "respawn_reservoir",
    "respawn_min_speed",
    "respawn_speed", "race_kill_aware", "race_wall_edges",
    # reward TERMS. These shape training but are not observed by the policy
    # -- except under --obs-reward, where the fed value is shaping-only and
    # omits the intrinsic bonus (~0.007/decision vs shaping's ~0.023). That
    # approximation is deliberate and logged; revisit if it ever matters.
    "revisit_pen", "success_bonus", "finish_k", "finish_tref", "stall_secs",
    "fail_pen", "speed_coef", "int_coef", "int_view", "rnd_coef",
    "speed_equiv", "int_speed", "int_climb", "int_heading", "int_speed_weight",
    "int_move_gate", "int_dwell", "int_speed_cum", "int_speed_weight_up",
    "wd", "dropout", "race_sr", "sr_eps_frac", "sr_select",
    # --surf-bonus / --dive-pen / --surf-hspd (round 40, pnSURF): per-tick
    # REWARD terms computed from the engine's own velocity and onground,
    # with no observation column and no RNG draw, so a recording reproduces
    # the policy exactly without them - TRAIN_ONLY like speed_coef beside
    # them. (Under --obs-reward the fed value is shaping-only already; the
    # same deliberate approximation the block above records.)
    "surf_bonus", "dive_pen", "surf_hspd",
    # --view-ou-sigma (round 40, pnOU): a ROLLOUT-ONLY behaviour offset.
    # Greedy evals never see it and a recording is greedy, so it cannot
    # change a recorded trajectory - TRAIN_ONLY by construction.
    "view_ou_sigma", "view_ou_period",
    # --death-charge is a TERMINAL charge only ("no per-step tax, no goal
    # charge"), so like fail_pen/success_bonus it has no per-call value for
    # the --obs-reward slot to mirror - the episode ends where it applies.
    # --race-ng is NOT here: it also levies a PER-CALL tax that the trainer
    # feeds into slot 12, and _feed below mirrors it.
    "death_charge",
    # --death-charge-window: a window on that same terminal charge - TRAIN_ONLY likewise
    "death_charge_window",
    # --chunk's LEARNABLE decoder is a Parameter of the policy, so it ships
    # inside ck["policy"] and a recording reads it from there. dec_ent is a
    # loss coefficient; codebook/codebook_bias only seeded the decoder at
    # iteration 0 and have had no effect on it since. chunk and n_codes are
    # NOT here - they change what one decision means, and are mirrored below.
    "dec_ent", "codebook", "codebook_bias",
    # DDP + multi-map. None of these reaches the policy: Policy.forward takes
    # `obs` alone, there is no map embedding and no rank input, so a rollout
    # is bit-identical however the training batch was sharded. "map_id" rides
    # along in the reservoir purely as a guard against restoring one map's
    # frontier into another (train_fast.py:2607), not as an input.
    "ddp", "world_size", "envs_per_rank", "envs_per_slot", "n_maps",
    "maps", "map_cells", "map_id",
    # --heldout-goal-cell's raw CLI string; the per-map dict it resolves to
    # (heldout_goal_cells) is what a recording reads, below
    "heldout_goal_cell",
    # batch shape / schedule, same category as epochs and envs above
    "n_steps", "minibatches", "seed",
    # --ret-norm rescales the VALUE HEAD's target. A recording is a rollout
    # of the ACTOR: Policy.forward's value output is never read here, so the
    # frame it is expressed in cannot change a single action. (--eval-stall
    # is NOT here - it changes when an episode ENDS, and is mirrored below.)
    "ret_norm",
    # --fp32-heads disables autocast around the two output Linears. This file
    # never ENTERS autocast (_TorchPolicyBase._decide runs the policy in
    # fp32), so the heads are already fp32 here whatever the training run
    # chose - it changes where the rounding happens in TRAINING, not what a
    # recording computes. If a recorder ever grows an autocast, mirror it.
    "fp32_heads",
    # --fp32-trunk (mm/health): the image trunk outside autocast in TRAINING; a recording runs
    # fp32 throughout already (see fp32_heads above)
    "fp32_trunk",
    # --wd-skip-norms (mm/health): which parameters --wd decays - an optimizer setting
    "wd_skip_norms",
    # --goals training-side knobs: the goal DISTRIBUTION during training
    # (horizon band, curriculum, air share). A recording draws its own
    # goals (--goal-band); what the policy SEES is mirrored via "goals",
    # "goal_radius" and "goal_holdout" below.
    "goal_kmin", "goal_kcap", "goal_air_frac", "goal_curriculum",
    "goal_route", "goal_route_frac", "goal_reward", "goal_frontier",
    "goal_route_uniform", "goal_fixed", "goal_fixed_spacing", "goal_fixed_air",
    "goal_euclid_scale", "goal_fixed_decay",
    "goal_front_start", "goal_front_band", "goal_front_step",
    "goal_front_rate", "goal_front_min_ep",
    # --goal-planner's finish SHARE of the training draw. The recording
    # plans with the same planner ("goal_planner", "goal_plan_targets",
    # "goal_plan_dmin", "goal_plan_dmax" are read below) but picks its own
    # target: the finish (the headline) or --plan-target random.
    "goal_plan_finish",
    # --goal-planner learned's TRAINING knobs (surfgym/goallearn.py): the
    # planner's PPO (lr, entropy bonus, batch, epochs) and its reward terms
    # (plan-end novelty, the optional Euclidean progress, the finish bonus).
    # They shape what the planner network LEARNS; a recording runs the
    # stored network greedily ("goal_planner" and ck["planner"] are read
    # below). --freeze-policy only skips the executor's update.
    "plan_lr", "plan_ent", "plan_batch", "plan_epochs", "plan_novelty",
    "plan_progress", "plan_finish_bonus", "plan_r_ok", "plan_r_fail",
    "plan_corridor", "plan_lturn", "plan_strict",
    # --goal-planner primlearn: the share of TRAINING episodes whose first primitive is a
    # uniform draw; a recording runs the stored planner greedily from the spawn
    "plan_uniform",
    # --plan-obey: how the planner's TRAINING credit is gated on the executor's obedience
    "plan_obey",
    # --plan-cover: the planner's TRAINING exploration reward (episodic coverage)
    "plan_cover",
    # --plan-shaping: how the planner's TRAINING progress reward is shaped
    "plan_shaping",
    # --plan-return: how TRAINING respawns are drawn from the reservoir
    "plan_return",
    # --plan-az / --plan-az-only (tools/az_worker.py): how much the planner's TRAINING update fits
    # the search's targets, and whether they replace its PPO surrogate - a training objective; a
    # recording runs the stored planner greedily
    "plan_az", "plan_az_only",
    # --exec-cut: where the EXECUTOR's advantages are cut (at every re-plan) - a training
    # objective, never what an action means or what the policy sees
    "exec_cut",
    # the planner's training objective (the adversarial review's fixes): the entropy it is
    # regularised with, its discount, what the time cap is, and which spawns open with a
    # uniform primitive - none of it is what the greedy planner chooses or sees
    "plan_ent_squash", "plan_smdp", "plan_cap", "plan_uniform_start",
    # --plan-sil: the planner's TRAINING update replays its finished episodes' decisions
    # (--plan-sil-uniform: and the uniform openers of finished episodes)
    "plan_sil", "plan_sil_uniform",
    # --plan-sil-flown: the SIL replay's relabelling (HIRO) - a training objective
    "plan_sil_flown",
    # --plan-joint: planner and executor train on ONE reward (the executor's race reward, the
    # planner's SMDP sum of it) - a training objective. The greedy planner sees the same
    # observation (its bank column is still the progress its closed primitives made) and the
    # executor the same fan, so a recording is unchanged (--plan-search / --plan-mcts, which
    # score in the planner's OWN reward units, refuse such a checkpoint below)
    "plan_joint",
    "freeze_policy",
    # --goal-planner vocab's diet mix (surfgym/goalsurf.py): the share of
    # TRAINING plans that are hindsight segments of the policy's own flights.
    # A recording plans with the vocab eval's own rule (the shape ending
    # nearest the finish); "plan_vocab" and "goal_planner" are mirrored.
    "plan_hindsight",
    # expert iteration (--bc-file, surfgym/bc.py): an auxiliary LOSS on
    # planner rows during training. It changes what the weights are fitted
    # to, never what an action means or what the policy sees.
    "bc_file", "bc_coef", "bc_coef_final", "bc_steps", "bc_batch",
    # --bc-target / --bc-value-coef: which search-derived target that
    # auxiliary loss regresses onto (the action index, the search's
    # distribution over first decisions, the planner line's return-to-go).
    # Still a training-time loss; a recording is unaffected.
    "bc_target", "bc_value_coef",
    # --bc-keys-engine: how that loss scores the held key heads (by their engine action);
    # --bc-pitch-coef: the pitch head's weight in its view term
    "bc_keys_engine", "bc_pitch_coef",
    # tools/ckpt_qr_to_scalar.py stamps the source path of a collapsed
    # quantile checkpoint; provenance only
    "qr_source",
    # --priv-critic's column list, written into run.json so a ledger entry
    # never has to infer the block from the flag. Provenance: the tensors it
    # implies are built from "priv_critic"/"priv_hidden", both MIRRORED below.
    "priv_features",
    # --tick-ms bookkeeping. "tick_ms" itself is MIRRORED below (the tick
    # is the physics the weights were trained under, like maxvel); these
    # are derived from it (the realised mean / pattern, the tick a resume
    # transferred FROM, the per-tick gamma / time_pen / stall_eps as
    # applied, the episode cap in seconds) and are recomputed here from
    # tick_ms rather than read
    "tick_ms_eff", "tick_pattern_ms", "tick_ms_ckpt", "gamma_tick",
    "time_pen_tick", "stall_eps_tick", "ep_secs",
    # --tick-ms-schedule: how the tick GOT here (FROM:TO:STEPS + the step
    # the ramp is measured from). "tick_ms" is kept live as the ramp moves,
    # so it already states the tick these weights were trained at and is
    # what this file mirrors; the ramp itself is training-side only.
    "tick_schedule",
    # tools/transplant_view.py's provenance block (source md5, fit
    # residuals, the log sigma it seeded). "view_continuous" itself is
    # MIRRORED below - it changes what an action IS.
    "view_transplant",
    # --pitch-entropy: the pitch head's share of the entropy BONUS, a
    # training-time loss coefficient (--view-absolute writes it). The cap
    # on that head's log sigma that comes with the mode is a property of
    # the Policy built under "view_absolute", which IS mirrored below.
    "pitch_entropy",
    # --curiosity-cond's training-side knobs: the mixture the trainer DRAWS
    # T from (p0, tmin) and the advantage buckets. A recording picks its
    # own T (--cc-T); "curiosity_cond" (the column exists), "cc_tmax" (how
    # t encodes it) and "cc_temp_scale"/"cc_temp_gain" (the stochastic
    # member's keys temperature) are mirrored below.
    "cc_p0", "cc_tmin", "cc_buckets",
    # --crl (surfgym/crl.py): the contrastive critic REPLACES the advantage
    # PPO trains on and lives in the checkpoint's own "crl" entry, never in
    # ck["policy"]; the actor it produces has the control's shape, sees the
    # control's observation and means the same actions, so a recording is
    # read exactly like any other. crl_goal / crl_inputs are provenance.
    "crl", "crl_critic", "crl_history", "crl_gamma", "crl_updates",
    "crl_batch", "crl_lr", "crl_repr", "crl_hidden", "crl_lse",
    "crl_v_samples", "crl_goal", "crl_inputs",
    # --aug-mirror (surfgym/mirror.py): which TRAINING episodes flew the mirror image;
    # evals and recordings fly the real map unless --mirror below asks otherwise.
    # --eval-mirror: an extra eval the trainer runs. The DrAC block (--aug-drop /
    # --aug-noise / --aug-shift / --aug-coef, surfgym/augment.py) augments frames
    # inside the UPDATE only; a rollout never sees an augmented frame
    "aug_mirror", "eval_mirror", "aug_drop", "aug_noise", "aug_shift", "aug_coef",
})


def _mentioned_keys():
    """Every string literal in this file.

    v1 of this guard tracked which keys were read at RUNTIME. That is
    branch-dependent and wrong: time_pen is only read inside
    `if cfg.get("obs_reward")`, so every run WITHOUT obs-reward looked like
    it had an unmirrored key and refused to record - the guard broke the
    dashboard for every arm except the one I happened to test it on.

    A key this file never mentions anywhere is a key it cannot be
    mirroring, whatever branch runs. That is static, order-independent,
    and still catches the real case: a flag the trainer grew that nobody
    wrote into this file.
    """
    tree = ast.parse(Path(__file__).read_text(encoding='utf-8'))
    return {n.value for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)}


def audit_cfg(cfg, strict=True):
    known = _mentioned_keys()
    missing = sorted(k for k in cfg
                     if k not in known and k not in TRAIN_ONLY
                     and cfg.get(k) is not None)
    if not missing:
        return
    nl = chr(10)
    msg = ('this checkpoint sets '
           + ', '.join('%s=%r' % (k, cfg.get(k)) for k in missing)
           + ' but record_ckpt.py never mentions '
           + ('it' if len(missing) == 1 else 'them') + '.' + nl
           + 'If the setting changes what an action MEANS or what the'
           + ' policy SEES, mirror it here.' + nl
           + 'If it is training-only, add it to TRAIN_ONLY with a'
           + ' one-line reason.' + nl
           + 'Refusing to record under semantics that may not match'
           + ' training.')
    if strict:
        raise SystemExit('CONFIG MISMATCH: ' + msg)
    print('WARNING: ' + msg)

def _phase_writer(path):
    """Report what the recorder is DOING, not just tick counts.

    A recording is dominated by startup - torch import, CUDA context, ckpt
    load, goal-field build - not by stepping. A percentage of ticks therefore
    sits at 0 for most of the wall time and tells the user nothing, which is
    indistinguishable from a hung job. Startup owns 0-30%, stepping 30-100%.
    """
    if not path:
        return lambda *a, **k: None
    pf = Path(path)
    pf.parent.mkdir(parents=True, exist_ok=True)

    def write(phase, pct, **extra):
        d = {"phase": phase, "pct": int(pct)}
        d.update(extra)
        tmp = pf.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(d), encoding="utf-8")
        except OSError:
            return                # a progress indicator never kills a job
        # atomic: a reader never sees a half file. On Windows a rename over
        # a file the dashboard is polling fails with WinError 5 (the reader
        # holds it open without FILE_SHARE_DELETE) - measured 2026-09-11,
        # it killed a recording at 66%. Retry briefly, then write in place:
        # the dashboard already tolerates a half-read progress file.
        for _ in range(20):
            try:
                tmp.replace(pf)
                return
            except PermissionError:
                time.sleep(0.025)
            except OSError:
                break
        try:
            pf.write_text(json.dumps(d), encoding="utf-8")
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
    return write


class _ValueLog:
    """--dump-value: keep (episode tick, V(s)) for env 0 at every decision.

    Wraps an eval policy whose ``_net`` has been tapped (``last_value``) and
    records one row per DECISION - detected by the tick advancing past the
    previous decision's, so the act_every repeats are not double-counted.
    An episode boundary is the core's own tick counter going backwards."""

    def __init__(self, pol, core):
        self.pol, self.core = pol, core
        self.ticks, self.values, self.eps = [], [], []
        self._last = None
        self._lastv = None
        self._ep = 0

    def __getattr__(self, k):
        return getattr(self.pol, k)

    def act(self, obs):
        a = self.pol.act(obs)
        v = getattr(self.pol, "last_value", None)
        t = int(np.asarray(self.core.states_view["tick"])[0])
        if self._last is not None and t <= self._last:
            self._ep += 1
        # _net runs ONCE per decision and rebinds last_value to a fresh
        # array; the act_every repeats in between see the same object. So
        # identity - not the tick - is what marks a new decision.
        if v is not None and v is not self._lastv:
            self.ticks.append(t)
            self.values.append(float(np.asarray(v).reshape(-1)[0]))
            self.eps.append(self._ep)
            self._lastv = v
        self._last = t
        return a


class _NudgeView:
    """--nudge-*: offset the policy's yaw COMMAND for a window of decisions.

    The WON'T-versus-CAN'T probe (round 37). It wraps an eval policy and
    changes exactly one number: while the core's episode tick is inside
    [tick, tick + hold * act_every), the yaw column of ``policy.view`` is
    moved by ``yaw`` degrees (wrapped to +-180). Everything else - the
    observation, every other head, the pitch, the RNG draw - is the wrapped
    policy's own. Outside the window ``view`` is passed through unchanged,
    and with hold = 0 this class is never constructed.

    The episode tick comes from the CORE (``states_view["tick"]`` of env 0),
    not from a counter here, so a respawn or an episode boundary re-arms the
    window at the right place."""

    def __init__(self, pol, core, tick, hold, yaw, act_every,
                 yaw_abs=None, vel_rot=None):
        self.pol, self.core = pol, core
        self.t0, self.hold = int(tick), int(hold)
        self.dy, self.act_every = float(yaw), int(act_every)
        self.yaw_abs = None if yaw_abs is None else float(yaw_abs)
        self.vel_rot = None if vel_rot is None else float(vel_rot)
        self.view = None
        self.applied = 0
        self.vel_applied = 0
        self._vel_done_at = None

    def __getattr__(self, k):            # delegate everything else
        return getattr(self.pol, k)

    def act(self, obs):
        # the body nudge happens BEFORE the policy looks, so the decision is
        # taken in the state the rotation produced, not the one before it
        t = int(np.asarray(self.core.states_view["tick"])[0])
        if self.vel_rot is not None and t == self.t0                 and self._vel_done_at != t:
            sv = self.core.states_view
            th = np.radians(self.vel_rot)
            c, s_ = np.cos(th), np.sin(th)
            # states_view is read-only: rotate a copy of each state and
            # write it back through the core (the reservoir's own path)
            for _i in range(len(sv)):
                st = sv[_i].copy()
                vx, vy = float(st["velocity"][0]), float(st["velocity"][1])
                st["velocity"][0] = c * vx - s_ * vy
                st["velocity"][1] = s_ * vx + c * vy
                st["yaw"] = wrap180(float(st["yaw"]) + self.vel_rot)
                self.core.set_state(_i, st)
            self._vel_done_at = t
            self.vel_applied += 1
        a = self.pol.act(obs)
        v = getattr(self.pol, "view", None)
        if v is None:
            self.view = None
            return a
        v = np.asarray(v, np.float32)
        if self.t0 <= t < self.t0 + self.hold * self.act_every:
            v = v.copy()
            if self.yaw_abs is not None:
                v[:, 0] = wrap180(self.yaw_abs)
            else:
                v[:, 0] = wrap180(v[:, 0] + self.dy)
            self.applied += 1
        self.view = v
        return a


def reservoir_payload(ck, map_path, strict: bool = True):
    """The checkpoint's respawn reservoir for ``map_path`` as RespawnBuffer.state_dict wrote it
    ({"states", "map_id", ...}), or None when it carries none - shared by ``--spawn reservoir``
    and tools/az_worker.py's search roots. Two layouts. Single-map: {"states": ..., "map_id":
    ...}. Multi-map: ONE reservoir PER MAP, keyed by bsp stem - {"surf_x": {"states": ...}}.
    Reading .get("states") off the multi-map dict yields None, which reported as "trained
    without --respawn-frac" on a run that plainly had 20,000 frontier states per map.
    ``strict``: a per-map checkpoint without this map is an error (else None)."""
    resv = ck.get("respawn") or {}
    if not isinstance(resv, dict) or not resv:
        return None
    if "states" in resv:
        return resv
    from surfgym.mapfleet import map_tag
    stem = Path(map_path).stem
    sub = resv.get(stem)
    if sub is None:                       # tag match, e.g. mellow
        tag = map_tag(stem)
        sub = next((v for k, v in resv.items()
                    if isinstance(v, dict) and map_tag(k) == tag), None)
    if sub is None and strict:
        raise SystemExit(
            f"ckpt has per-map reservoirs but none for {stem!r}; "
            f"have: {', '.join(sorted(resv))}")
    return sub


def build(argv, device=None):
    """Everything a recording of ``argv`` (this file's own command line) records with - the
    checkpoint, the eval core and its start pool, the executor's policy and greedy wrapper, the
    primitive planner and, with --plan-mcts / --plan-search, its search on a scratch core -
    constructed by main() itself and returned instead of recorded. tools/az_worker.py builds its
    MCTS this way, so the worker's search and a --plan-mcts recording cannot drift apart.
    ``device``: a torch device for the policy, the lidar and the planner (default: cuda if
    available)."""
    return main(list(argv), build_only=True, device=device)


def main(argv=None, build_only: bool = False, device=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--map", default=None, help="defaults to the ckpt's map")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--out", default=None,
                    help="defaults to <ckpt dir>/traj_<global_step>.jsonl")
    ap.add_argument("--seed", type=int, default=None,
                    help="spawn seed (default: derived from the ckpt step, "
                         "so successive snapshots sample different spawns)")
    ap.add_argument("--stochastic", action="store_true",
                    help="sample actions instead of argmax — what "
                         "rollout/ep_rew_mean actually measures")
    ap.add_argument("--ema", type=int, default=None,
                    help="fly the trainer's weight average I (--eval-ema, mm/s7e: "
                         "ck['policy_ema'][I]) instead of the raw weights; the header says "
                         "which (ema_half)")
    ap.add_argument("--mirror", action="store_true",
                    help="fly the LEFT-RIGHT MIRROR IMAGE of the map (surfgym/mirror.py): "
                         "the policy reads the reflected observation and its yaw / side "
                         "key are reflected on the way to the engine. For a checkpoint "
                         "trained without --aug-mirror it is a held-out map with the "
                         "real map's exact physics and route; the trajectory holds the "
                         "REAL states, so every route tool scores it unchanged. The "
                         "header says mirror: 1")
    ap.add_argument("--cc-T", type=float, default=None,
                    help="--curiosity-cond checkpoints: evaluate the family "
                         "member at this exploration weight T (fed as the "
                         "T column; default 0 = the exploit member, the "
                         "trainer's own eval). With --stochastic and a "
                         "checkpoint trained with cc_temp_scale the keys "
                         "sample at the trained temperature 1 + gain x T.")
    ap.add_argument("--spawn", choices=["platform", "ramp", "mixed",
                                        "reservoir"],
                    default=None,
                    help="spawn pool (default: the ckpt's training pool, "
                         "i.e. what rollout/ep_rew_mean averages over; "
                         "reservoir = the ckpt's respawn buffer — states "
                         "agents ACTUALLY reached, i.e. the live frontier)")
    ap.add_argument("--ramp-sequence", default=None,
                    help="ANALYSIS ONLY: replace the checkpoint's --ramp-sequence for this "
                         "recording (comma list of target surfaces) - a bench that spawns the "
                         "policy part way along its list (with --spawn-states) and must show it "
                         "the targets from THAT point; never used to make training data")
    ap.add_argument("--spawn-states", default=None,
                    help="a STATE_DTYPE .npy (a demo spine, or a window of "
                         "one cut from a --dump-states dump by "
                         "tools/gate_bench.py spine): every episode starts "
                         "from a uniform draw of these full core states. "
                         "The gate benchmark's pre-gate starts")
    ap.add_argument("--spawn-keys", default=None, metavar="NPY",
                    help="--spawn-states + --keys-hold (a bench, tools/band_bench.py): a "
                         "(states, 3) int array of the HELD keys (fwd, side, duck; engine bins) "
                         "each --spawn-states row was reached with; an episode spawned on row i "
                         "starts holding them (train_fast --demo-keys' rule) instead of NEUTRAL")
    ap.add_argument("--eval-stall", type=int, default=None,
                    choices=[0, 1],
                    help="apply TRAINING's stall rule to the recorded "
                         "episodes (kill an episode that has not improved "
                         "its best distance-to-finish by 32u within "
                         "--stall-secs, ending it as a fail). Default: "
                         "whatever the checkpoint trained with "
                         "(cfg['eval_stall']), so a recording reproduces "
                         "the conditions its in-trainer eval ran under")
    ap.add_argument("--ep-ticks", type=int, default=None,
                    help="episode length for the recording (default: the "
                         "ckpt's training length; the policy has no episode "
                         "clock, so longer rollouts are fine)")
    ap.add_argument("--yaw-jitter", type=float, default=None,
                    help="spawn yaw jitter in degrees; default = the checkpoint's "
                         "yaw_jitter (8.0 when the checkpoint predates the key), "
                         "so evals spawn like training did (GPT review 2026-09-13: "
                         "the recorder used the core's 5-degree default while "
                         "training used 8)")
    ap.add_argument("--maxvel", type=float, default=None,
                    help="OVERRIDE sv_maxvelocity for this recording (map "
                         "units/s). The default is PHYSICS PARITY: the value "
                         "the checkpoint trained under, because the server "
                         "speed cap is part of the dynamics the policy "
                         "learned and changing it makes the recording a "
                         "rollout of different physics. Overriding is a "
                         "deliberate probe (how does this policy behave under "
                         "a different cap?) and is logged loudly and written "
                         "into every episode header as maxvel/maxvel_ckpt")
    ap.add_argument("--vision-clip", type=int, default=None, choices=(0, 1),
                    help="OVERRIDE the vision grid: 1 = the depth image marches the "
                         "PLAYER's collision geometry, CLIP brushes included "
                         "(surfgym.vision.build_sdf(player=True)). Default: the "
                         "checkpoint's own vision_clip (0 for every checkpoint "
                         "that predates the flag). An override shows these weights "
                         "pixels they did not train on; logged loudly and written "
                         "into every episode header as vision_clip/vision_clip_ckpt")
    ap.add_argument("--act-every", type=int, default=None,
                    help="OVERRIDE the decision interval in physics ticks. "
                         "Default: the checkpoint's own act_every. With "
                         "--tick-ms this keeps the decision interval in "
                         "SECONDS where the weights learned it (K=3 at 10 ms "
                         "= 30 ms; K=4 at 7.67 ms = 30.7 ms). Logged loudly.")
    ap.add_argument("--tick-ms", type=float, default=None,
                    help="OVERRIDE the physics tick (ms) for this recording. "
                         "Default: PHYSICS PARITY, the checkpoint's own "
                         "tick_ms (10 for every checkpoint that predates the "
                         "flag). Like --maxvel this is a deliberate probe "
                         "(a 10 ms policy zero-shot at the WR demo's 7.63 "
                         "ms), logged loudly and written into every episode "
                         "header as tick_ms (the real tick) + tick_ms_ckpt")
    ap.add_argument("--progress-file", default=None,
                    help="write live tick progress here as JSON, so a caller "
                         "(the dashboard) can show a real percentage instead "
                         "of an opaque spinner")
    ap.add_argument("--goal-band", default=None,
                    help="--goals ckpts: lo,hi straight-line distance "
                         "(u) of the per-episode air goal from the spawn "
                         "(default 300 .. 1500*goal_kmax)")
    ap.add_argument("--goal-holdout-only", action="store_true",
                    help="--goals ckpts: sample goals ONLY inside the "
                         "ckpt's held-out geodesic band (the G3 probe)")
    ap.add_argument("--goal-seed", type=int, default=0)
    ap.add_argument("--bfs-replan-len", type=float, default=None,
                    help="--goal-planner bfs ckpts: replan on the LEARNED "
                         "planner's schedule - each call hands the executor "
                         "only the first N u of the BFS path from its current "
                         "position (800 = the learned planner's shapes); a plan "
                         "closes at 90%% arc, on its budget or at episode end. "
                         "Default: one plan per episode (the trained eval)")
    ap.add_argument("--dump-plans", default=None,
                    help="--goal-planner learned ckpts: write EVERY planner "
                         "call (episode, tick, shape, anchor, polyline) of the "
                         "recording to this JSON file (for a visualisation)")
    ap.add_argument("--plan-search", type=int, default=0,
                    help="--goal-planner primlearn ckpts: SEARCH at every planner choice - "
                         "simulate this many candidate primitives (the mixture's heaviest mean + "
                         "samples) with the checkpoint's own greedy executor on a scratch core "
                         "and commit the best (surfgym/goalsearch.py). 0 = the plain greedy "
                         "planner")
    ap.add_argument("--plan-mcts", type=int, default=0,
                    help="--goal-planner primlearn ckpts: MCTS at every planner choice - this "
                         "many tree expansions per decision; each flies --plan-mcts-k primitives "
                         "from a node's exact state with the checkpoint's own greedy executor "
                         "(surfgym/goalsearch.PrimMCTS). 0 = off")
    ap.add_argument("--plan-mcts-k", type=int, default=6,
                    help="--plan-mcts: primitives per expansion (children per node)")
    ap.add_argument("--plan-mcts-depth", type=int, default=0,
                    help="--plan-mcts: a depth limit, in primitives; 0 (default) = none, the "
                         "tree grows wherever the selection sends it")
    ap.add_argument("--plan-mcts-noreuse", action="store_true",
                    help="--plan-mcts: rebuild the tree at every decision instead of keeping the "
                         "committed primitive's subtree")
    ap.add_argument("--plan-mcts-explore", type=float, default=0.0,
                    help="--plan-mcts: a count-based novelty bonus in the tree, COEF / sqrt(1 + N) "
                         "on every edge that ends alive (N = the planner's own end-cell counts "
                         "from training) - the search expands toward rarely reached cells. "
                         "0 = off (default)")
    ap.add_argument("--plan-mcts-verbose", action="store_true",
                    help="--plan-mcts: print one line per decision (tree size, depth, the root's "
                         "visits and values)")
    ap.add_argument("--plan-mcts-c", type=float, default=1.25,
                    help="--plan-mcts: the PUCT exploration constant")
    ap.add_argument("--plan-mcts-time", action="store_true",
                    help="--plan-mcts: discount per second of flight (gamma per nominal "
                         "primitive duration) instead of per primitive, so the search prefers "
                         "the faster of two lines")
    ap.add_argument("--plan-mcts-gamma", type=float, default=0.95,
                    help="--plan-mcts: the tree's discount (per primitive, or per nominal "
                         "primitive duration with --plan-mcts-time)")
    ap.add_argument("--plan-mcts-uniform", type=float, default=0.0,
                    help="--plan-mcts: this share of each expansion's sampled children drawn "
                         "uniformly from the primitive ranges instead of from the planner")
    ap.add_argument("--exec-temp", type=float, default=None,
                    help="--stochastic: every head's temperature (the trainer's "
                         "TemperedTorchPolicy temp: categorical logits / T, view sigma x T)")
    ap.add_argument("--exec-keys-temp", type=float, default=None,
                    help="--stochastic: the categorical (keys) heads' temperature only")
    ap.add_argument("--exec-view-scale", type=str, default=None,
                    help="--stochastic: the continuous view heads' sigma multiplier only - one "
                         "value for both heads, or 'YAW,PITCH' (a yaw-only / pitch-only bench)")
    ap.add_argument("--cold-policy", type=int, default=None,
                    help="the checkpoint's ARCHITECTURE at initialisation: torch.manual_seed(SEED) "
                         "+ the same Policy construction as the trainer's step 0, and its trained "
                         "weights are NOT loaded (tools/edge_archive.py --cold-policy: discovery "
                         "with an untrained mover)")
    ap.add_argument("--plan-scratch", type=int, default=0,
                    help="--goal-planner primlearn, build() only: a scratch core of N envs, its "
                         "fan line and a factory of the SAME executor wrapper, with no search - "
                         "for tools that fly primitives from exact states themselves "
                         "(tools/edge_archive.py). Works on a --plan-choices checkpoint")
    ap.add_argument("--plan-mcts-sil-out", default=None,
                    help="--plan-mcts: write every FINISHED episode's search decisions (the planner "
                         "observation, the committed primitive, the Monte-Carlo return in the "
                         "planner's own units) to this directory as one .npz - the search-expert "
                         "episodes a trainer with --plan-sil-ext reads into its SIL replay")
    ap.add_argument("--plan-mcts-sil-minq", type=float, default=None,
                    help="--plan-mcts-sil-out: keep only the decisions whose committed root edge "
                         "valued >= this share of the finish bonus (0.5: its tree held a path to "
                         "a finish through it) - the search's own confidence. Default: every "
                         "decision of a finished episode")
    ap.add_argument("--plan-mcts-cover", type=float, default=0.0,
                    help="--plan-mcts: PATH novelty C / sqrt(1 + N) on an alive edge whose end cell "
                         "is new along the tree path (the root's cell included); a cell already on "
                         "the path earns 0, so a max backup cannot farm a loop (--plan-mcts-explore "
                         "pays every time). 0 = off")
    ap.add_argument("--plan-mcts-leaf", choices=["value", "zero", "fail", "fail_v0"],
                    default="value",
                    help="--plan-mcts: what an unexpanded leaf adds to its edge's reward - the "
                         "planner's value head (value, the default) or nothing (zero: the tree "
                         "scores every path by the reward it earned in simulation)")
    ap.add_argument("--plan-mcts-no-planner", action="store_true",
                    help="--plan-mcts: every candidate is a uniform draw over the primitive "
                         "ranges - the planner proposes nothing, so the tree finds what the "
                         "EXECUTOR can fly (use with --plan-mcts-leaf zero to leave the planner "
                         "out entirely)")
    ap.add_argument("--plan-mcts-reward", choices=["plain", "refund", "refund_i", "pbrs"],
                    default=None,
                    help="--plan-mcts: score edges with this reward instead of the checkpoint's "
                         "--plan-shaping (plain: a death keeps its progress; refund: it takes the "
                         "episode's bank back)")
    ap.add_argument("--plan-mcts-commit", choices=["visits", "value"], default="visits",
                    help="--plan-mcts: fly the most-visited root primitive (visits, default) or "
                         "the best-valued one (value)")
    ap.add_argument("--plan-mcts-dump", default=None,
                    help="--plan-mcts: write every decision's tree - each simulated primitive's "
                         "planned curve, flown path, reward, value, visits, how it ended - to "
                         "this JSON file (for tools / visualisation)")
    ap.add_argument("--plan-sample", type=int, default=0,
                    help="--goal-planner primlearn ckpts: -1 = the planner DRAWS every primitive "
                         "from its mixture as in training; N > 0 = only each episode's first N, "
                         "then its greedy mean; 0 = greedy (default). A probe of what the "
                         "training rollouts see; the executor follows --stochastic as usual")
    ap.add_argument("--plan-override", choices=["straight", "random", "frozen", "first-straight",
                                                "first-random"], default=None,
                    help="--goal-planner primlearn ckpts, an ABLATION of how much the executor "
                         "needs the planner: replace every planner choice by a straight primitive "
                         "along the motion, a uniform random one, or keep the episode's first one "
                         "(frozen, no re-plan); first-straight / first-random replace only each "
                         "episode's FIRST primitive (a counterfactual probe of one choice)")
    ap.add_argument("--plan-target", choices=["finish", "random"],
                    default="finish",
                    help="--goal-planner ckpts: 'finish' (default) is the "
                         "REAL task - the goal is the finish box and the "
                         "line the BFS planner's path to it, from each "
                         "episode's spawn; 'random' is the secondary eval - "
                         "a random planned target (the training band, "
                         "seeded by --goal-seed) with its sphere")
    ap.add_argument("--route", default=None,
                    help="override the ckpt's route file for the lookahead "
                         "fan (cross-map zero-shot probe: pair with --map "
                         "and that map's own field line). The ckpt must "
                         "have been TRAINED with --route; point count/span "
                         "stay the ckpt's, so the feature width is unchanged")
    ap.add_argument("--route-mode", choices=["live", "off", "frozen"],
                    default="live",
                    help="eval-side ablation of the --route lookahead fan "
                         "(research-plan-goallines.md E2 probe): 'off' zeroes "
                         "the fan block, 'frozen' holds the first decision's "
                         "features for the whole recording. Width unchanged; "
                         "a score that survives these means the policy is "
                         "not reading the fan")
    ap.add_argument("--depth-mode", choices=["live", "off", "frozen",
                                             "shuffle"], default="live",
                    help="eval-side depth ablation (research question 3): "
                         "'off' feeds the clear-sky encoding on every ray, "
                         "'frozen' repeats each episode's first frame, "
                         "'shuffle' permutes image rows with a fixed seeded "
                         "permutation. Scalars untouched; the recording is "
                         "otherwise the trained policy")
    ap.add_argument("--no-config-audit", action="store_true",
                    help="downgrade unmirrored-config errors to warnings")
    ap.add_argument("--dump-states", default=None,
                    help="also write the FULL per-tick STATE_DTYPE states of "
                         "every recorded episode to this .npz (keys ep_0000, "
                         "ep_0001, ...). The .jsonl is lossy - it carries no "
                         "basevelocity/duck bookkeeping - so anything that "
                         "SPAWNS from a recording (a demo spine) must read "
                         "the states, not the trajectory")
    # --- the WON'T-versus-CAN'T probe (round 37, tools/forced_branch.py) ---
    # A purely additive intervention: for --nudge-hold DECISIONS starting at
    # physics tick --nudge-tick, the policy's own yaw command is offset by
    # --nudge-yaw degrees and nothing else changes. Then the override stops
    # and the policy flies free. With --nudge-hold 0 (the default) the
    # wrapper below is not constructed at all and this file behaves exactly
    # as it did.
    ap.add_argument("--nudge-tick", type=int, default=0,
                    help="physics tick at which the yaw override begins")
    ap.add_argument("--nudge-hold", type=int, default=0,
                    help="length of the override in DECISIONS (0 = off)")
    ap.add_argument("--dump-value", default=None,
                    help="also write the CRITIC's V(s) at every decision of "
                         "every recorded episode to this .npz (keys tick, "
                         "value, episode). Read off the value head on the "
                         "way past, for exactly the row the policy acted on "
                         "- tools/credit_diag.py's _ValueTap idiom")
    ap.add_argument("--nudge-yaw", type=float, default=0.0,
                    help="degrees added to the policy's own yaw command "
                         "while the override is held. Under --view-absolute "
                         "that is a yaw TARGET, so this reads 'aim N degrees "
                         "further left for K decisions'")
    ap.add_argument("--nudge-yaw-abs", type=float, default=None,
                    help="instead of an offset, HOLD the yaw target at this "
                         "absolute world heading (deg) for the window. Under "
                         "--view-absolute velocity the policy's own target "
                         "rotates with the body, so an offset follows the "
                         "turn the policy is making; an absolute hold is what "
                         "'keep going straight for K decisions' actually is")
    ap.add_argument("--nudge-vel", type=float, default=None,
                    help="one-shot: at --nudge-tick, rotate the horizontal "
                         "VELOCITY (and the view yaw) by this many degrees, "
                         "then let the policy run. The body, not the aim")
    args = ap.parse_args(argv)

    say = _phase_writer(args.progress_file)
    say("loading checkpoint", 5)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck.get("config") or {}
    step = int(ck.get("global_step", 0))
    cfg_map = cfg.get('map', 'surf_ski_2')
    # --maps: a multi-map checkpoint carries the whole list; "map" is still
    # the first one, so an unqualified recording keeps recording that. Say
    # the others exist rather than let a reader assume the ckpt is
    # single-map - the weights are shared, so every listed map is a valid
    # thing to record and they will not score alike.
    cfg_maps = list(cfg.get("maps") or [])
    # --heldout-maps: maps the run EVALUATED on and never trained on. A
    # recording on one is the same zero-shot probe the trainer's own
    # race/heldout_*.<tag> columns report, provided the cells below agree.
    cfg_held = list(cfg.get("heldout_maps") or [])
    if cfg_maps and args.map is None:
        print(f"multi-map checkpoint ({', '.join(cfg_maps)}); recording "
              f"{cfg_map} - pass --map <name> for another")
    if args.map and Path(args.map).stem in cfg_held:
        from surfgym.mapfleet import map_tag as _held_tag   # map_tag is
        print(f"--map {Path(args.map).stem} is one of the checkpoint's "  # bound later
              f"HELD-OUT maps (evaluated, never trained on): a zero-shot "
              f"recording, comparable to the run's race/heldout_*."
              f"{_held_tag(Path(args.map).stem)} columns")
    elif args.map and cfg_maps and Path(args.map).stem not in cfg_maps:
        print(f"WARNING: --map {Path(args.map).stem} is not one of the "
              f"checkpoint's maps ({', '.join(cfg_maps)})")
    def _find_bsp(stem: str) -> str:
        """maps/ first, then maps_pool/: the pool maps (utopia, celestial, ...)
        live in maps_pool/, and a checkpoint names its map by STEM, so the
        dashboard's run-level record button on a pool-map run died with
        'BSP not found: maps/surf_src_celestial.bsp' (user, 2026-09-12)."""
        for d in (ROOT / "maps", ROOT / "maps_pool"):
            if (d / f"{stem}.bsp").is_file():
                return str(d / f"{stem}.bsp")
        return str(ROOT / "maps" / f"{stem}.bsp")      # the old path, so the error names it
    if args.map and not args.map.lower().endswith(".bsp"):
        args.map = _find_bsp(args.map)
    map_path = args.map or _find_bsp(str(cfg_map))
    # read the ckpt value FIRST, unconditionally. "args.X or cfg.get(X)"
    # short-circuits when the CLI overrides it, so the audit below never
    # sees the key as read and refuses to record - which is exactly how
    # the guard broke the dashboard's --spawn reservoir button.
    cfg_ep_ticks = cfg.get("ep_ticks", 700)
    ep_ticks = int(args.ep_ticks or cfg_ep_ticks)
    if (args.ep_ticks is None and cfg.get("reward") == "race"
            and ep_ticks < int(cfg.get("ep_ticks", 0))):
        # A race episode runs until the finish (or the cap), so a DEFAULT
        # that is shorter than training would cut good runs off. But an
        # EXPLICIT --ep-ticks is the caller saying how long a recording it
        # wants, and silently overriding it made the dashboard's "2000"
        # actually mean 12000: 2 episodes x 12000 = 24,000 single-env ticks,
        # ~100 s, which is the "why does this take 2 minutes" report. Worse,
        # it scaled with how GOOD the agent is - a policy that survives
        # longer burns more of the budget.
        ep_ticks = int(cfg["ep_ticks"])
        print(f"race ckpt: episode cap restored to {ep_ticks} ticks")

    device = (torch.device(device) if device is not None else
              torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    lw, lh = int(cfg.get("lidar_w", 128)), int(cfg.get("lidar_h", 64))
    fix_pitch = cfg.get("fix_pitch")
    # --pitch-fixed is MIRRORED, not TRAIN_ONLY: it aims the lidar, so a
    # recording that let the gaze drift would feed these weights a view they
    # were never trained on. The trainer pins the states' pitch column before
    # every render; _TorchPolicyBase does the same here (pitch_fixed=).
    pitch_fixed = cfg.get("pitch_fixed")
    pitch_rate = (0.0 if (fix_pitch is not None or pitch_fixed is not None)
                  else float(cfg.get("pitch_rate", -1.0)))
    # read the ckpt value FIRST and unconditionally, the --ep-ticks idiom
    # above: "args.X or cfg.get(X)" short-circuits when the CLI overrides it,
    # and then the config audit never sees the key as read.
    cfg_maxvel = float(cfg.get("maxvel", 2000.0))
    unseen_maxvel = False
    if cfg.get("maxvel_maps"):
        # a run with one --maxvel per map: the recorded map's own (MIRRORED like "maxvel")
        from surfgym.mapfleet import cfg_maxvel as _map_maxvel
        try:
            cfg_maxvel = _map_maxvel(cfg, map_path)
        except KeyError:
            # a map the run never trained on (a zero-shot recording) has no speed cap in the
            # checkpoint: the caller names it
            if args.maxvel is None:
                raise SystemExit(f"{Path(map_path).stem} is not one of the checkpoint's maps and "
                                 f"the run set one --maxvel per map "
                                 f"({sorted(cfg['maxvel_maps'])}): pass --maxvel")
            unseen_maxvel = True
            cfg_maxvel = float(args.maxvel)
    maxvel = cfg_maxvel if args.maxvel is None else float(args.maxvel)
    if unseen_maxvel:
        print(f"--maxvel {maxvel:g}: {Path(map_path).stem} is not one of the checkpoint's "
              f"maps (a zero-shot recording); its speed cap is the caller's")
    elif args.maxvel is not None:
        print(f"!! --maxvel OVERRIDE: recording at sv_maxvelocity {maxvel:g} "
              f"instead of the checkpoint's {cfg_maxvel:g}. The speed cap is "
              f"part of the dynamics these weights were trained under, so "
              f"this recording is NOT physics parity and its times are not "
              f"comparable to the trainer's own evals.")
    # --tick-ms: the physics tick the weights trained under (checkpoints
    # that predate the flag have no key: 10 ms). MIRRORED like maxvel and
    # yaw_adaptive - every per-tick constant train_fast.py rescales for it
    # (the view rates here, the stall window below) is rescaled the same way.
    from surfgym.tick import TickClock
    cfg_tick = float(cfg.get("tick_ms") or 10.0)
    tick_ms = cfg_tick if args.tick_ms is None else float(args.tick_ms)
    TICK = TickClock(tick_ms)
    tick_override = abs(tick_ms - cfg_tick) > 1e-9
    act_every_ckpt = None
    if args.act_every is not None and int(args.act_every) != int(cfg.get("act_every", 1)):
        act_every_ckpt = int(cfg.get("act_every", 1))
        print(f"!! --act-every OVERRIDE: deciding every {int(args.act_every)} ticks "
              f"({int(args.act_every) * tick_ms:.1f} ms) instead of the checkpoint's "
              f"{act_every_ckpt} ({act_every_ckpt * cfg_tick:.1f} ms).")
        cfg["act_every"] = int(args.act_every)
    if tick_override:
        print(f"!! --tick-ms OVERRIDE: recording at {TICK.describe()} instead "
              f"of the checkpoint's {cfg_tick:g} ms. The tick is part of the "
              f"dynamics these weights were trained under (the air-accelerate "
              f"impulse is per FRAME), so this recording is NOT physics "
              f"parity; its times are seconds at the real tick.")
    else:
        print(f"tick: {TICK.describe()}")
    if TICK.is_reference:
        pitch_rate_core, _tick_env = pitch_rate, {}
    else:
        pitch_rate_core = (0.0 if pitch_rate == 0.0
                           else TICK.per_tick(10.0 if pitch_rate < 0 else pitch_rate))
        # --yaw-adaptive redefines a yaw bin as K_BINS * atan(30/|v|) - the
        # optimal-strafe angle per FRAME, which does NOT depend on the tick.
        # yaw_rate_max_deg is then only (a) a per-tick clamp and (b) the
        # divisor of obs column 10 (env.c: last_yd / yaw_rate_max_deg), so
        # scaling it delivers no constant deg/s (measured: the delta is
        # bit-identical at 800 and 2000 u/s) and DOES multiply the
        # action-echo observation by 10/tick. Fixed bins scale; adaptive
        # bins keep the reference ceiling the weights were trained under.
        _tick_env = ({} if cfg.get("yaw_adaptive")
                     else {"yaw_rate_max_deg": TICK.per_tick(10.0)})
        # the episode cap is a DURATION: 12,000 ticks is 120 s at 10 ms and
        # 92 s at 7.667, and cannonball's own finishers take 77-81 s. An
        # explicit --ep-ticks is the caller naming a tick count and stands.
        if args.ep_ticks is None:
            _cap_s = TickClock(cfg_tick).ticks_to_secs(ep_ticks)
            ep_ticks = TICK.secs_to_ticks(_cap_s, "round")
            print(f"tick: episode cap {_cap_s:g} s -> {ep_ticks} ticks at "
                  f"{TICK.ms:.4f} ms (pass --ep-ticks to override)")
    # the view ceilings at train_fast's VIEW_TICK (surfgym.tick.view_tick): the ramp's START tick
    # when the checkpoint carries a --tick-ms-schedule - the trainer bakes them into its cores
    # there, and a recording at the ramp's end tick pitched 0.767x slower than every training
    # and eval core (pbx 2026-10-28). Without a schedule VTICK is TICK and nothing below runs.
    from surfgym.tick import view_tick
    VTICK = view_tick(cfg, TICK)
    if VTICK is not TICK:
        if VTICK.is_reference:
            pitch_rate_core, _tick_env = pitch_rate, {}
        else:
            pitch_rate_core = (0.0 if pitch_rate == 0.0
                               else VTICK.per_tick(10.0 if pitch_rate < 0 else pitch_rate))
            _tick_env = ({} if cfg.get("yaw_adaptive")
                         else {"yaw_rate_max_deg": VTICK.per_tick(10.0)})
        print(f"tick: view ceilings at the --tick-ms-schedule's START tick {VTICK.requested_ms:g} ms "
              f"(train_fast's VIEW_TICK): pitch {pitch_rate_core:.4g} deg/tick, not scaled to the "
              f"{TICK.requested_ms:g} ms the core runs at")
    # --view-absolute is MIRRORED: the view row is a TARGET the core
    # approaches (view_mode 1 / 2), and a core left in delta mode would read
    # a 90-degree target as a 90 deg/tick command clamped to the ceiling.
    _view_env = ({"view_mode": view_mode_code(cfg.get("view_absolute"))}
                 if cfg.get("view_absolute") else {})
    if cfg.get("pitch_physics"):
        # --pitch-physics is MIRRORED: the movement code gets the camera pitch mapped onto
        # the game's +-89 (ladders, water) - the physics the weights trained under
        _view_env["pitch_physics"] = 1
        print("pitch physics: the movement code reads the camera pitch mapped onto +-89 (ladders, water)")
    say("starting sim", 12)
    # spawn parity: the trainer's --yaw-jitter (8 deg by default) applies to
    # every spawn, the core's default is 5; mirror the checkpoint's value
    yaw_jitter = (float(args.yaw_jitter) if args.yaw_jitter is not None
                  else float(cfg.get("yaw_jitter") if cfg.get("yaw_jitter") is not None else 8.0))
    say(f"spawn yaw jitter {yaw_jitter:g} deg"
        + (" (--yaw-jitter override)" if args.yaw_jitter is not None
           else " (the checkpoint's)" if cfg.get("yaw_jitter") is not None
           else " (the trainer's default; the checkpoint predates the key)"), 12)
    core = SurfCore(map_path, default_config(
        num_envs=1, spawn_mode=2, max_episode_ticks=ep_ticks, water_fail=1,
        yaw_jitter_deg=yaw_jitter,
        sv_maxvelocity=maxvel,          # physics parity unless --maxvel
        # --sv-friction: MIRRORED (the server's ground friction; stock 4 when absent)
        sv_friction=float(cfg.get("sv_friction") if cfg.get("sv_friction") is not None else 4.0),
        # --bhop-cap / --stamina: MIRRORED (CS 1.6's jump penalties; stock 1 when absent)
        enable_bhop_cap=int(cfg.get("bhop_cap", 1)), enable_stamina=int(cfg.get("stamina", 1)),
        # --sv-gravity: MIRRORED (the server's gravity; stock 800 when absent)
        sv_gravity=float(cfg.get("sv_gravity") if cfg.get("sv_gravity") is not None else 800.0),
        # --yaw-adaptive REDEFINES what a yaw bin means (k * atan(30/|v|)
        # instead of a fixed deg/tick). Recording such a ckpt on a stock core
        # silently reinterprets every steering action: measured 42k track vs
        # the trainer's own 98k on the same weights.
        yaw_adaptive=1 if cfg.get("yaw_adaptive") else 0,
        yaw_blend=float(cfg.get("yaw_blend") or 1.0),
        side_hold_ticks=int(cfg.get("side_hold") or 0),
        lidar_w=0, lidar_h=0,           # eyeless core; vision is GPU-side
        pitch_rate_max_deg=pitch_rate_core, **_tick_env, **_view_env),
        tick_ms=tick_ms)
    cfg_spawn = cfg.get("spawn", "platform")
    spawn = args.spawn or cfg_spawn
    drop_rng = (float(cfg.get("drop_min", 400.0)),
                float(cfg.get("drop_max", 800.0)))
    punch = (float(cfg.get("punch_min", 100.0)),
             float(cfg.get("punch_max", 400.0)))
    from surfgym.vision import GpuLidar, pick_cell
    from surfgym.mapfleet import map_tag
    # --maps: "lidar_cell" is the ONE global cell only when --lidar-cell was
    # passed; otherwise the trainer picked one per map and recorded them in
    # "map_cells". pick_cell is the same function on the same bounds, so the
    # fallback agrees with training either way.
    _tag = map_tag(Path(map_path).stem)
    # --heldout-maps: a held-out map's cells live in their own dicts
    # (heldout_map_cells / heldout_goal_cells). The in-trainer held-out eval
    # and this recorder must agree on BOTH cells, or the probe here is a
    # different measurement from the run's own race/heldout_* columns.
    _cells = dict(cfg.get("heldout_map_cells") or {})
    _cells.update(cfg.get("map_cells") or {})
    cell = float(_cells.get(_tag, cfg.get("lidar_cell") or pick_cell(core)))
    # The SHAPING field's cell is NOT the lidar cell any more: --goal-cell
    # decoupled them, and the pool ships each map's field at its GATED cell
    # (often 48) while the lidar stays at 32. Reading map_cells here asks for
    # a cell nobody baked, so the cache misses and a recording sits for
    # minutes rebuilding a field that is already on disk. Accepts a scalar or
    # a per-map comma list aligned to cfg["maps"].
    gcell = cell
    hgcells = cfg.get("heldout_goal_cells")  # --heldout-maps: {tag: cell}
    gcells = cfg.get("goal_cells")          # multi-map: {tag: cell}
    gc = cfg.get("goal_cell")               # single: a scalar, or the CLI list
    if isinstance(hgcells, dict) and _tag in hgcells:
        gcell = float(hgcells[_tag])
    elif isinstance(gcells, dict) and gcells:
        gcell = float(gcells.get(_tag, gcell))
    elif isinstance(gc, str) and "," in gc:
        parts = [x.strip() for x in gc.split(",")]
        names = cfg.get("maps") or []
        tag = map_tag(Path(map_path).stem)
        idx = next((i for i, m in enumerate(names) if map_tag(m) == tag), None)
        if idx is not None and idx < len(parts) and parts[idx]:
            gcell = float(parts[idx])
    elif gc:
        gcell = float(gc)

    gf = None
    ogf = None          # the field the OBSERVATIONS read (gf unless --goal-field-file)
    # --obs-compass on a --goal-reward euclid/geo ckpt: the per-env
    # distance field the compass reads, re-centred on every goal by
    # _goal_meta below. Bound for real further down, next to ObsAux.
    cmp_goal_field = None
    if cfg.get("reward") == "race":
        # finish zone is armed for ANY race recording, whatever the spawns
        from surfgym.goalfield import EuclidField, build_goal_field, build_ground_field
        from surfgym.zones import load_zones
        zones = load_zones(core.bsp_path)
        say(f"goal field @ cell {gcell:g}", 18)
        # Seed from the box that is ARMED on the next line - the invariant
        # train_fast.py documents at length. Seeding anything smaller also
        # re-keys the cache (the seed box is in the signature) and rebakes a
        # field the trainer already has on disk.
        gf = (EuclidField(zones["end"]) if cfg.get("race_dist") == "euclid"
              # --race-ground: MIRRORED (the walkable floors' field the potential channel read)
              else build_ground_field(core, zones["end"]) if cfg.get("race_ground")
              else build_goal_field(core, zones["end"], cell=gcell))
        if cfg.get("race_field_blur"):
            # --race-field-blur: the obs channel read the BLURRED field in
            # training, so the recording must render the same one
            from surfgym.goalfield import blur_goal_field
            gf = blur_goal_field(gf, float(cfg["race_field_blur"]))
            print(f"--race-field-blur {float(cfg['race_field_blur']):g} mirrored "
                  "(the potential channel renders the blurred field)")
        core.set_goal_box(zones["end"]["mins"], zones["end"]["maxs"])
        from surfgym.zones import arm_use_radius
        if arm_use_radius(core, zones["end"]):
            # a ZONE_RULE 3 button: the engine's +use test, like the trainer's arm_goal_hull
            print(f"finish: the button's +use test (origin within "
                  f"{float(zones['end']['use_radius']):g} u of its box, any side)")
        elif cfg.get("goal_hull"):
            # --goal-hull mirrored: the finish is the trigger model's clip hull (the engine rule)
            from surfgym.zones import goal_trigger_model
            _gm = goal_trigger_model(str(core.bsp_path), zones["end"])
            if _gm >= 0:
                core.set_goal_model(_gm)
                print(f"--goal-hull mirrored: the finish is brush model *{_gm}'s clip hull")
        if cfg.get("goal_field_file"):
            # --goal-field-file: MIRRORED for what the policy SEES. The trainer's potential
            # channel, compass, pot-rate and ratchet gap all read the shaping field the file
            # names (slot.reward_field); the spawn yaw stays on the free-space field there too
            from surfgym.goalfield import load_goal_field
            _gff = Path(str(cfg["goal_field_file"]))
            if not _gff.is_absolute():
                _gff = ROOT / _gff
            if not _gff.exists():
                raise SystemExit(f"this ckpt shaped (and observed) on --goal-field-file "
                                 f"{cfg['goal_field_file']}, which is not here: rebuild it "
                                 f"(tools/bake_nocut_field.py for a goalc_ field) rather than "
                                 f"record under the free-space field")
            ogf = load_goal_field(_gff)
            print(f"--goal-field-file {cfg['goal_field_file']} mirrored: the observation "
                  f"channels read it")
        elif (int(cfg.get("race_no_corner_cut") or 0) or int(cfg.get("race_wall_edges") or 0)
              or int(cfg.get("race_kill_aware") or 0)):
            # --race-no-corner-cut / --race-wall-edges / --race-kill-aware: MIRRORED the same
            # way - the trainer's shaping field (goalc_ / goalw_ / goalk_ ... bakes) is what the
            # potential channel, compass, pot-rate and gap read. (Before 2026-12-02 the kill mask
            # was left out here, so a recording of a kill-aware run rendered the free-space field.)
            _flags = dict(mask_kill=bool(int(cfg.get("race_kill_aware") or 0)),
                          no_corner_cut=bool(int(cfg.get("race_no_corner_cut") or 0)),
                          wall_edges=bool(int(cfg.get("race_wall_edges") or 0)))
            ogf = build_goal_field(core, zones["end"], cell=gcell, **_flags)
            print("shaping field mirrored (" + ", ".join(k for k, v in _flags.items() if v)
                  + "): the observation channels read it")

    if ogf is None:
        ogf = gf

    def race_start_pool():
        raw = map_spawn_pool(core)
        p = map_spawn_pool(core, yaw=gf.descent_yaw(raw["origin"]))
        p["pitch"] = -10.0
        print(f"race: start geodesic "
              f"{float(np.mean(gf.sample(raw['origin']))):.0f}u")
        return p

    if args.spawn_states:
        # the gate benchmark: full core states cut from a greedy run of a
        # checkpoint a few seconds before a gate (tools/gate_bench.py)
        from surfgym.core import STATE_DTYPE as _SD
        pool = np.load(args.spawn_states)
        if pool.dtype != _SD:
            raise SystemExit(f"--spawn-states {args.spawn_states}: dtype "
                             f"{pool.dtype} is not STATE_DTYPE")
        spawn = "states"
        print(f"spawn-states pool: {len(pool)} states from {args.spawn_states}")
    elif gf is not None and args.spawn is None:
        # race default: the run is judged from the map's real start line
        spawn = "start"
        pool = race_start_pool()
    elif spawn == "reservoir":
        # the single- and the multi-map layout: reservoir_payload
        _rp = reservoir_payload(ck, map_path)
        rs = None if _rp is None else _rp.get("states")
        if rs is None or len(rs) == 0:
            raise SystemExit("this ckpt has no respawn reservoir "
                             "(run trained without --respawn-frac?)")
        pool = np.asarray(rs)
        print(f"reservoir pool: {len(pool)} frontier states from the ckpt")
    elif spawn in ("ramp", "mixed"):
        try:
            dp = drop_spawn_pool(core, h_range=drop_rng, speed_range=punch)
        except RuntimeError as exc:
            # a map with no surfable ramp faces (a walking labyrinth, a flat
            # test map) has no drop pool: the mode degrades to the start pool
            # instead of failing the record gate / the dashboard button
            # (2026-09-20, labyrinth_left*: "ramp scan: no surfable ramp
            # faces found" killed every launch)
            print(f"!! {spawn} spawns: {exc}; this map has no drop pool, "
                  "recording from the START pool instead")
            dp = None
        if dp is not None and gf is not None:
            keep = gf.reachable(dp["origin"]) & (gf.sample(dp["origin"]) > 400.0)
            dp = dp[keep]              # training parity: on-track drops only
        if dp is None or len(dp) == 0:
            pool = race_start_pool() if gf is not None                 else platform_spawn_pool(core)
        elif spawn == "mixed":
            base = race_start_pool() if gf is not None                 else platform_spawn_pool(core)
            # the env resets by UNIFORM pool draw, so entry counts are the
            # probabilities: a few start entries beside thousands of drops
            # is not a mix, it is drops. Replicate to a real 50/50.
            reps = max(1, int(round(len(dp) / max(len(base), 1))))
            pool = np.concatenate([np.concatenate([base] * reps), dp])
        else:
            pool = dp
    else:
        # a race ckpt trains from the map's start entities, not the
        # walk-off-the-edge audition pool: asking for 'platform' on one
        # used to raise 'no edge-facing-ramp spawn found'
        pool = race_start_pool() if gf is not None else platform_spawn_pool(core)
    if fix_pitch is not None:
        pool["pitch"] = float(fix_pitch)
    if pitch_fixed is not None:
        pool["pitch"] = float(pitch_fixed)
    if cfg.get("teleport_fail") or cfg.get("reward") == "race":
        core.set_teleport_fail(True)     # eval parity with training semantics
    core.set_spawn_pool(pool)
    print(f"spawn pool: {spawn} ({len(pool)} points)"
          + (f", pitch fixed {fix_pitch:g}" if fix_pitch is not None else "")
          + (f", pitch PINNED {float(pitch_fixed):g} deg every render"
             if pitch_fixed is not None else ""))

    say("initialising vision", 25)
    # --normals and --lidar-hfov/--lidar-vfov are what the policy SEES (a
    # 4-channel image; a different pixel grid), so they are mirrored, not
    # TRAIN_ONLY. Old checkpoints have no such keys: depth only, 120 x 90.
    # --obs-potential is MIRRORED the same way: the second channel is the
    # race field rendered along each ray (surfgym.vision.LidarPotential),
    # scaled under abs by the start geodesic the config recorded for this
    # map ("obs_potential_d0"), so the policy sees the image it trained on.
    from surfgym.vision import LidarPotential
    # --vision-clip: the depth image of the PLAYER's collision geometry (CLIP
    # brushes included). MIRRORED like normals; read the ckpt value first and
    # unconditionally (the maxvel idiom) so the config audit sees the key
    cfg_vclip = int(cfg.get("vision_clip") or 0)
    vclip = cfg_vclip if args.vision_clip is None else int(args.vision_clip)
    if vclip != cfg_vclip:
        print(f"!! --vision-clip OVERRIDE: rendering with vision_clip={vclip} "
              f"instead of the checkpoint's {cfg_vclip}. The depth image of "
              f"clip-brush geometry differs from what these weights trained on.")
    lidar = GpuLidar(core, lw, lh,
                     hfov_deg=float(cfg.get("lidar_hfov") or 120.0),
                     vfov_deg=float(cfg.get("lidar_vfov") or 90.0),
                     range_units=float(cfg.get("lidar_range", 2000.0)),
                     near_range=cfg.get("lidar_near"),
                     cell=cell,
                     device=device,
                     surf_mask=bool(cfg.get("surf_mask", 0)),
                     pinhole=bool(cfg.get("pinhole", 0)),
                     normals=bool(cfg.get("normals", 0)),
                     potential=LidarPotential.from_cfg(
                         cfg, ogf, core, device, Path(map_path).stem),
                     vision_clip=bool(vclip),
                     # --depth-enc: MIRRORED (what every depth pixel means; dual = 2 channels)
                     depth_enc=str(cfg.get("depth_enc") or "legacy"),
                     # --obs-texture: MIRRORED (the hit surface's R, G, B; +3 channels)
                     # --obs-ttc: MIRRORED (the looming channel; the policy wrapper passes
                     # the eval core's velocity)
                     ttc=bool(cfg.get("obs_ttc") or 0),
                     # --obs-edges: MIRRORED (the supersampled edge channel)
                     edges=bool(cfg.get("obs_edges") or 0),
                     # --obs-views: MIRRORED (the camera ring; its row and in_ch)
                     views=int(cfg.get("obs_views") or 1),
                     views_scale=int(cfg.get("obs_views_scale") or 1),
                     # --obs-reach: MIRRORED (the free-flight reach channel; the policy wrapper
                     # passes the eval core's velocity)
                     reach=bool(cfg.get("obs_reach") or 0),
                     texture=bool(cfg.get("obs_texture") or cfg.get("obs_normal")
                                  or cfg.get("obs_slope") or 0),
                     # --obs-normal / --obs-slope: MIRRORED (what the face channels carry)
                     texture_mode=("normal" if cfg.get("obs_normal") else "slope"
                                   if cfg.get("obs_slope") else "rgb"),
                     depth_log_d0=float(cfg.get("depth_log_d0") or 200.0))
    if cfg.get("obs_potential"):
        # all three keys named here as literals on purpose: audit_cfg reads
        # this file's string constants, and from_cfg reads them in vision.py
        print(f"--obs-potential {cfg.get('obs_potential')} mirrored (start "
              f"geodesic recorded: {cfg.get('obs_potential_d0')}, curtain "
              f"{cfg.get('obs_potential_curtain') or 0}, ladders "
              f"{cfg.get('obs_potential_ladders') or 0}): "
              + lidar.potential.describe())
    _ball = None
    _pline = None
    if cfg.get("goals") and str(cfg.get("goal_obs") or "fan") == "fanline":
        # --goal-obs fanline: MIRRORED - the plan drawn into the camera (its
        # line is bound to the recorder's MultiLine below)
        from surfgym.goalball import PlanLineLidar
        _pline = PlanLineLidar(lidar, core.num_envs)
        lidar = _pline
    if cfg.get("goals") and str(cfg.get("goal_obs") or "fan") in ("ball", "both"):
        # --goal-obs ball: mirror the second depth channel (the recorder
        # sets the ball's goal per episode below)
        from surfgym.goalball import GoalBallLidar
        if args.depth_mode != "live":
            raise SystemExit("--depth-mode with a goal-ball ckpt is not "
                             "supported (both channels would be ablated)")
        _ball = GoalBallLidar(lidar, core.num_envs,
                              radius=float(cfg.get("goal_radius") or 192.0),
                              views=int(cfg.get("goal_views") or 4))
        lidar = _ball
        print(_ball.describe())
    # --depth-mode: ablate the policy's depth input at eval time (research
    # question 3, 2026-08-25). The wrapper still renders (frozen needs a
    # real first frame, and the cost is irrelevant at batch 1) and then
    # replaces what the policy sees. Scalars are untouched, so a score that
    # survives these means the policy is not reading the image.
    if args.depth_mode != "live":
        _real_render = lidar.render
        _dm = {"frame": None, "prev_tick": None}
        near = cfg.get("lidar_near")
        rng_u = float(cfg.get("lidar_range", 2000.0))
        # the encoding's clear-sky value: 1.0 legacy; with the far tail it
        # is the value of a ray that runs to full range (vision.py)
        sky = 1.0 if (near is None or float(near) >= rng_u) else \
            1.0 + 0.25 * (1.0 - float(np.exp(-(rng_u - float(near)) / 2500.0)))
        _perm = torch.randperm(
            lidar.H, generator=torch.Generator().manual_seed(0))

        def _ablated_render(origin, yaw, pitch, ducked):
            out = _real_render(origin, yaw, pitch, ducked)
            if args.depth_mode == "off":
                return torch.full_like(out, sky)
            if args.depth_mode == "shuffle":
                return out[:, _perm.to(out.device), :]
            # frozen: hold each episode's first frame (tick counter restarts
            # at reset, which is how an episode boundary looks from here)
            tick = int(np.asarray(core.states_view["tick"])[0])
            if _dm["frame"] is None or (_dm["prev_tick"] is not None
                                        and tick < _dm["prev_tick"]):
                _dm["frame"] = out.clone()
            _dm["prev_tick"] = tick
            return _dm["frame"]

        lidar.render = _ablated_render
        print(f"depth-mode {args.depth_mode}: depth input ablated "
              f"(clear-sky value {sky:.4f}, scalars untouched)")
    # --frame-stack: the recording policy keeps its own ring (see
    # _TorchPolicyBase._push_frame), so a stacked ckpt records honestly
    stack = max(1, int(cfg.get("frame_stack") or 1))
    # --obs-reward re-enables scalar slot 12 (an absolute-position channel
    # the no-GPS mask normally hides) to carry the previous reward, which
    # widens the scalar tower by one. Without this the state_dict load fails
    # with a 523-vs-522 size mismatch.
    extra = (12,) if cfg.get("obs_reward") else ()
    # --chunk REDEFINES what one policy decision is: the head emits a CODE and
    # a learned decoder expands it into H per-decision action distributions.
    # Recording such a ckpt with the flat six-head sampler would read K code
    # logits as padded action logits and emit a plausible, completely wrong
    # trajectory - exactly the failure the config audit exists to stop. The
    # decoder is a Parameter, so the SHAPE in the state_dict is authoritative
    # and the config is cross-checked against it rather than trusted.
    chunk = int(cfg.get("chunk") or 0)
    n_codes = int(cfg.get("n_codes") or 0)
    dec_w = (ck.get("policy") or {}).get("decoder")
    if (dec_w is not None) != (chunk > 0):
        raise SystemExit(
            "checkpoint/config disagree about --chunk: config says chunk=%r "
            "but the state_dict %s a decoder. Refusing to guess what an "
            "action means." % (cfg.get("chunk"),
                               "has" if dec_w is not None else "has no"))
    if chunk > 0:
        if tuple(dec_w.shape)[:2] != (n_codes, chunk):
            raise SystemExit(
                "checkpoint decoder is %s but the config says n_codes=%r "
                "chunk=%r" % (tuple(dec_w.shape), n_codes, chunk))
        print(f"chunk {chunk}: {n_codes} codes, decoder from the checkpoint "
              f"({chunk} decisions x {int(cfg.get('act_every', 1))} ticks)")
    # --route: the lookahead fan is part of the OBSERVATION, so a recording
    # that skipped it would feed these weights a row of the wrong width (and,
    # if it happened to fit, of the wrong content). The route file travels
    # with the checkpoint config; a missing file is fatal, not a warning.
    route = None
    if args.route and not cfg.get("route_file"):
        raise SystemExit("--route override given but this ckpt was not "
                         "trained with a lookahead fan (no route_file in "
                         "its config): the policy has no input columns for "
                         "it")
    if cfg.get("route_file"):
        rp = Path(args.route) if args.route else Path(cfg["route_file"])
        if args.route:
            print(f"--route OVERRIDE: fan features from {rp.name}, not the "
                  f"ckpt's {Path(cfg['route_file']).name} (cross-map probe)")
        if not rp.exists():
            rp = ROOT / "maps" / rp.name
        if not rp.exists():
            raise SystemExit(
                f"this ckpt was trained with --route {cfg['route_file']} and "
                "that file is not here: a recording without the lookahead fan "
                "is not the trained policy")
        npts = int(cfg.get("route_points") or 8)
        span = float(cfg.get("route_span") or 6.0)
        offs = tuple(float(span * (24.0 ** (-(npts - 1 - i) / max(1, npts - 1))))
                     for i in range(npts))
        route = RouteLine.load(rp, offsets=offs, device=device)
        print(route.describe())
        if args.route_mode != "live":
            # eval-side ablation of the fan, the --depth-mode idiom: the
            # policy keeps its trained input WIDTH, only the CONTENT is
            # perturbed. A policy that ignores the fan is unaffected by
            # either mode; one that reads it collapses. This is the
            # research-plan-goallines.md E2 probe.
            route = _RouteProbe(route, args.route_mode)
            print(f"--route-mode {args.route_mode}: the lookahead fan is "
                  f"{'ZEROED' if args.route_mode == 'off' else 'FROZEN at the first decision'}"
                  " for this recording")
    goal_hooks = None
    # --ramp-obs-pass: the policy wrappers' pass_fn, set by the ramps branch below
    pass_fn = None
    # --ramp-obs-vec: the policy wrappers' vec_fn (the arrow to the next ramp), same branch
    vec_fn = None
    if cfg.get("goals"):
        # --goals: the fan rides a per-env line (train_fast --goals); the
        # recording gives env 0 a random reachable-air goal per episode
        # (chord line), kills it on sphere entry, and writes the goal +
        # line into the episode header for the viewer.
        from surfgym.goals import AirSampler, MultiLine, chord_line
        from surfgym.goalplan import parse_fan_offsets
        if route is not None:
            raise SystemExit("--goals ckpt with a route file: not a thing")
        if gf is None:
            raise SystemExit("--goals ckpt needs the map's goal field")
        _gobs = str(cfg.get("goal_obs") or "fan")
        # --goal-fan-offsets is MIRRORED: the fan's columns sample these
        # horizons, so a recording at the default ones would feed the same
        # weights a different world through the same 27 numbers
        _fan = parse_fan_offsets(cfg.get("goal_fan_offsets"))
        _ml = None
        if _gobs in ("fan", "both", "fanline"):
            _ml = MultiLine(core.num_envs, device=device,
                            **({"offsets": _fan} if _fan else {}))
            if _pline is not None:
                _pline.line = _ml
                print(_pline.describe())
            route = _ml if args.route_mode == "live" else _RouteProbe(_ml, args.route_mode)
            print(_ml.describe() + (f"  [route-mode {args.route_mode}]"
                                    if args.route_mode != "live" else ""))
        if _ball is not None and args.route_mode == "off":
            _ball.mode = "off"          # the goal probe zeroes the ball too
            print("goal ball: OFF (zeroed channel) for this recording")
        _mins, _maxs = core.map_bounds()
        _rad = float(cfg.get("goal_radius") or 192.0)
        _kmax = float(cfg.get("goal_kmax") or 5.0)
        if args.goal_band:
            _lo, _hi = (float(v) for v in args.goal_band.split(","))
        else:
            _lo, _hi = 300.0, max(1500.0, 1500.0 * _kmax)
        _reach = gf.reachable
        if args.goal_holdout_only:
            if not cfg.get("goal_holdout"):
                raise SystemExit("--goal-holdout-only: ckpt has no holdout")
            _flo, _fhi = (float(v) for v in str(cfg["goal_holdout"]).split(","))
            _d0 = float(np.mean(gf.sample(core.get_states()["origin"])))
            _d0 = float(cfg.get("goal_d0") or _d0)

            def _reach(p, _g=gf, _a=_flo * _d0, _b=_fhi * _d0):
                d = np.asarray(_g.sample(np.asarray(p, np.float64)), np.float64)
                return _g.reachable(p) & (d >= _a) & (d <= _b)
            print(f"goals: HELD-OUT band only, d in [{_flo * _d0:,.0f}, "
                  f"{_fhi * _d0:,.0f}]u")
        _air = AirSampler(_mins, _maxs, _reach)
        _rng = np.random.default_rng(args.goal_seed)
        _ev = {"n": 0, "succ": 0, "pending": False, "center": None,
               "t0": 0, "ticks": [], "dists": []}

        def _goal_meta(ep):
            o = core.states_view["origin"][0].astype(np.float64)
            try:
                g = _air.sample_near(64, o, _lo, _hi, _rng)[0]
            except RuntimeError:
                g = _air.sample(512, _rng)[0]
            g = np.asarray(g, np.float64)
            line = chord_line(o, g)
            if _ml is not None:
                _ml.set_lines(np.array([0]), [line])
            if _ball is not None:
                _ball.set_goals([0], [g])
            if cmp_goal_field is not None:
                # --obs-compass points at THIS episode's goal; a stale
                # centre would feed the policy a compass training never wrote
                cmp_goal_field.set([0], [g])
            _ev["center"] = g
            _ev["pending"] = False
            _ev["n"] += 1
            _ev["dists"].append(float(np.linalg.norm(g - o)))
            thin = line[:: max(1, len(line) // 64)]
            return {"goal": {"center": [float(v) for v in g], "radius": _rad},
                    "line": [[float(v) for v in p] for p in thin]}

        def _goal_tick(t, states, rewards, done, trunc):
            if bool(done[0]) or bool(trunc[0]):
                if _ev["pending"]:
                    _ev["succ"] += 1
                    _ev["ticks"].append(t - _ev["t0"])
                _ev["pending"] = False
                _ev["t0"] = t + 1
                return
            if _ev["pending"] or _ev["center"] is None:
                return
            o = core.states_view["origin"][0].astype(np.float64)
            if np.linalg.norm(o - _ev["center"]) <= _rad:
                m = np.zeros(core.num_envs, np.uint8)
                m[0] = 1
                core.force_fail(m)
                _ev["pending"] = True

        if cfg.get("goal_planner"):
            # --goal-planner: MIRRORED - the recording plans with the same
            # deterministic BFS planner on the map it records (the ckpt's
            # goal cell, the same target count and seed), so a recording on
            # another map is the zero-shot probe with that map's own plan.
            # The default is the REAL task (the finish box, the planner's
            # path to it); --plan-target random is the secondary eval. The
            # hooks are the trainer's own (surfgym.goalplan.make_plan_hooks).
            _gp = str(cfg.get("goal_planner"))
            if _gp not in ("bfs", "learned", "vocab", "jump", "prim", "primlearn", "ramps"):
                raise SystemExit(f"unknown goal_planner "
                                 f"{cfg.get('goal_planner')!r}")
            # --plan-vocab is MIRRORED: the vocabulary the executor was
            # trained on (vocab) / the planner network's action index
            # (learned, whose stored spec must agree). Absent = walking.
            _pv = str(cfg.get("plan_vocab") or "walk")
            if _pv not in ("walk", "surf", "proposals"):
                raise SystemExit(f"unknown plan_vocab {_pv!r}")
            if _pv == "proposals" and _gp != "learned":
                raise SystemExit("plan_vocab proposals on a non-learned "
                                 f"planner ({_gp})")
            from surfgym.goalplan import (BFSPlanner, PLAN_SEED_OFFSET,
                                          make_plan_hooks)
            say("planner", 24)
            # --goal-planner prim: no map graph at all (surfgym/goalprim.py)
            _plan = None if _gp in ("prim", "primlearn", "ramps") else BFSPlanner.for_core(
                core, gcell, zones["end"],
                # --goal-planner learned / vocab need only the graph + the
                # finish (and its occupancy, for the surf slabs)
                n_targets=(0 if _gp in ("learned", "vocab", "jump")
                           else int(cfg.get("goal_plan_targets") or 256)),
                seed=int(cfg.get("seed") or 0) + PLAN_SEED_OFFSET,
                # --plan-graph: MIRRORED (the graph the checkpoint planned on)
                **({"graph_kind": cfg["plan_graph"]}
                   if cfg.get("plan_graph") in ("ride", "tight") else {}))
            if _plan is not None:
                print(_plan.describe())
            _emn = np.asarray(zones["end"]["mins"], np.float64)
            _emx = np.asarray(zones["end"]["maxs"], np.float64)
            if _gp == "prim":
                # --goal-planner prim: MIRRORED - the same kind of random primitive from each
                # spawn (the trainer's own hooks, surfgym.goalprim.make_prim_hooks)
                from surfgym.goalprim import PRIM_DEFAULTS, PrimitivePlanner, make_prim_hooks
                _pk = {k: cfg.get(k, d) for k, d in PRIM_DEFAULTS.items()}
                _pp = PrimitivePlanner(secs=float(_pk["prim_secs"]), knots=int(_pk["prim_knots"]),
                                       side=float(_pk["prim_side"]), down=float(_pk["prim_down"]),
                                       up=float(_pk["prim_up"]), floor=float(_pk["prim_floor"]),
                                       n_envs=1, radius=_rad,
                                       # --prim-flat: MIRRORED (horizontal curves only)
                                       flat=bool(cfg.get("prim_flat") or 0),
                                       # --prim-frame: MIRRORED (the frame a curve is laid in)
                                       frame=str(cfg.get("prim_frame") or "velocity"),
                                       # --prim-pitch-max: MIRRORED (the steepest climb / dive)
                                       pitch_max=float(cfg.get("prim_pitch_max") or 85.0),
                                       # --prim-turn: MIRRORED (rates or curvatures)
                                       turn=str(cfg.get("prim_turn") or "rate"))
                print(_pp.describe())
                _goal_meta, _goal_tick = make_prim_hooks(_pp, core, _ev, line=_ml, ball=_ball,
                                                         radius=_rad, rng=_rng)
                if int(args.plan_scratch) > 0:
                    # --plan-scratch on step 1's checkpoint: the scratch core, its fan line and
                    # the executor wrapper factory (built below); the tool that asked draws its
                    # own lines (tools/edge_archive.py --rays 3: the planner-free operator)
                    _psearch = {}
            elif _gp == "ramps":
                # --goal-planner ramps: MIRRORED - the checkpoint's vocabulary (refused unless it
                # was extracted from THIS .bsp: a recording on another map needs that map's own),
                # the eval windows (the closest candidate every time), and the target channel
                # appended to the lidar exactly as trained (target_channel 0 = held at zero). The
                # hooks are the trainer's own (surfgym.goalramps.make_ramp_hooks)
                from surfgym.goalramps import (RampPlanner, TargetLidar, find_goal_field,
                                               load_ramp_pairs, make_ramp_hooks,
                                               ramp_file_for_map)
                from surfgym.goalfield import load_goal_field as _lgf
                from surfgym.rampvocab import RampVocab
                from surfgym.targetmask import TargetMask
                # a joint (--maps) run names one vocabulary per map: THIS map's
                _vocp = ramp_file_for_map(cfg.get("ramp_vocab"), Path(map_path).stem, ROOT)
                if _vocp is None:
                    raise SystemExit(f"--goal-planner ramps: the checkpoint's ramp_vocab has no "
                                     f"vocabulary for {Path(map_path).stem}")
                _voc = RampVocab(str(_vocp), map_path)
                # --ramp-pairs: MIRRORED - this map's pairs are the recording's spawns (the
                # trainer's eval core spawns from them) and each spawn is shown its own pair
                _pairs = None
                if cfg.get("ramp_pairs"):
                    _pp_ = ramp_file_for_map(cfg.get("ramp_pairs"), Path(map_path).stem, ROOT)
                    if _pp_ is None:
                        raise SystemExit(f"--ramp-pairs: the checkpoint's pairs name no file for "
                                         f"{Path(map_path).stem}")
                    _pairs = load_ramp_pairs(str(_pp_))
                    if _pairs["map"] != Path(map_path).stem:
                        raise SystemExit(f"--ramp-pairs {_pp_}: cut on {_pairs['map']}, "
                                         f"not {Path(map_path).stem}")
                    if spawn == "start":
                        core.set_spawn_pool(_pairs["states"])
                        print(f"spawn pool: --ramp-pairs - the {len(_pairs['t1'])} pair states of "
                              f"{_pp_} (source {_pairs['source']}), like the trainer's eval")
                # the geodesic field orders the targets, as in training
                # (this map's goal cell - the per-map pick above - like the trainer's slot)
                _gfp = find_goal_field(map_path, gcell)
                if _gfp is None:
                    raise SystemExit(f"--goal-planner ramps: no geodesic goal field beside "
                                     f"{map_path} to order the targets")
                _rpl = RampPlanner(_voc, 1, zones["end"], TICK.ms,
                                   topk=int(cfg.get("ramp_topk") or 4),
                                   horizon=float(cfg.get("ramp_horizon") or 3.0),
                                   fade=float(cfg.get("ramp_fade") or 0.3),
                                   gravity=float(getattr(core.config.phys, "sv_gravity", 800.0)),
                                   line_cap=min(768, int(_ml.pts.shape[1])
                                                if _ml is not None else 768),
                                   goal_field=_lgf(_gfp),
                                   # --ramp-sequence: MIRRORED - the same predefined target list
                                   sequence=([int(x) for x in
                                              str(args.ramp_sequence
                                                  or cfg.get("ramp_sequence")).split(",") if x]
                                             if (args.ramp_sequence
                                                 or cfg.get("ramp_sequence")) else None),
                                   pairs=_pairs,
                                   # --ramp-touch: MIRRORED - reached = touched (the eval's
                                   # success and the arrow)
                                   touch=bool(int(cfg.get("ramp_touch") or 0)))
                print(_rpl.describe())
                lidar = TargetLidar(lidar, TargetMask(str(_vocp), zones["end"], device),
                                    _rpl.eval_windows,
                                    mode="live" if int(cfg.get("target_channel") or 0) else "off",
                                    # --target-views: MIRRORED (the channel's directions)
                                    views=int(cfg.get("target_views") or 1))
                print(lidar.describe())
                _goal_meta, _goal_tick = make_ramp_hooks(_rpl.eval_windows, _voc, core, _ev,
                                                         line=_ml)
                if int(cfg.get("ramp_obs_pass") or 0):
                    from surfgym.goalramps import make_pass_feed
                    pass_fn = make_pass_feed(_rpl.eval_windows)
                if int(cfg.get("ramp_obs_vec") or 0):
                    # --ramp-obs-vec: MIRRORED - the arrow off the same eval windows
                    from surfgym.goalramps import make_vec_feed
                    vec_fn = make_vec_feed(_rpl.eval_windows)
            elif _gp == "primlearn":
                # --goal-planner primlearn: MIRRORED - the checkpoint's own primitive planner
                # (ck["planner"]) GREEDY from the spawn, re-choosing like training at the next
                # executor decision after a primitive closes; the end goal is THIS map's finish
                # box (a recording on another map is the zero-shot probe). The hooks are the
                # trainer's own (surfgym.goalprimplan.make_primlearn_hooks). A --stochastic
                # recording samples the EXECUTOR; the planner stays greedy.
                if args.plan_target != "finish":
                    raise SystemExit("--plan-target random is a bfs-planner probe; the primitive "
                                     "planner's goal is the finish")
                from surfgym.goalprim import PRIM_DEFAULTS, PrimitivePlanner
                from surfgym.goalprimplan import PrimLearnedPlanner, make_primlearn_hooks
                _pk = {k: cfg.get(k, d) for k, d in PRIM_DEFAULTS.items()}
                _pp = PrimitivePlanner(secs=float(_pk["prim_secs"]), knots=int(_pk["prim_knots"]),
                                       side=float(_pk["prim_side"]), down=float(_pk["prim_down"]),
                                       up=float(_pk["prim_up"]), floor=float(_pk["prim_floor"]),
                                       n_envs=1, radius=_rad,
                                       # --prim-flat: MIRRORED (horizontal curves only)
                                       flat=bool(cfg.get("prim_flat") or 0),
                                       # --prim-frame: MIRRORED (the frame a curve is laid in)
                                       frame=str(cfg.get("prim_frame") or "velocity"),
                                       # --prim-pitch-max: MIRRORED (the steepest climb / dive)
                                       pitch_max=float(cfg.get("prim_pitch_max") or 85.0))
                _psd = ck.get("planner")
                if not (isinstance(_psd, dict) and _psd.get("primlearn")):
                    raise SystemExit("a --goal-planner primlearn checkpoint without its planner "
                                     "state")
                # --plan-mu-bound: MIRRORED - the planner's means are bounded, so the greedy
                # primitive (tanh of the heaviest mean) is not the unbounded network's
                _plp = PrimLearnedPlanner(_pp, core, 1, device, finish=0.5 * (_emn + _emx),
                                          bounds=core.map_bounds(), tick_ms=TICK.ms,
                                          act_every=int(cfg.get("act_every", 1)), corridor=_rad,
                                          cfg={"plan_mu_bound":
                                               float(cfg.get("plan_mu_bound") or 0.0),
                                               # --plan-units: MIRRORED - the bank the planner
                                               # observes is in its unit (the checkpoint's
                                               # planner state carries it)
                                               "plan_units": str(cfg.get("plan_units")
                                                                 or "abs"),
                                               # --plan-fixed: MIRRORED - the no-planner
                                               # control's primitives are its fixed rule's
                                               "plan_fixed": str(cfg.get("plan_fixed")
                                                                 or ""),
                                               # --plan-prev: MIRRORED - the previous
                                               # primitive is part of what the planner sees
                                               # (the network's input width)
                                               "plan_prev": int(cfg.get("plan_prev") or 0),
                                               # --plan-shaping: MIRRORED for the search - the
                                               # tree's edge reward is the planner's own
                                               # (plain: a death keeps its progress; the
                                               # refund rules take the bank back)
                                               "plan_shaping": str(cfg.get("plan_shaping")
                                                                   or "refund"),
                                               # --plan-replan: MIRRORED - when a primitive
                                               # closes and the next is chosen
                                               "plan_replan": float(cfg.get("plan_replan")
                                                                    or 1.0),
                                               # --plan-straight: MIRRORED - the 'keep
                                               # going' component is part of the network and
                                               # of the greedy choice
                                               "plan_straight": float(cfg.get("plan_straight")
                                                                      or 0.0),
                                               # --plan-choices / --plan-turn: MIRRORED - the
                                               # planner's head and the fixed primitives it
                                               # chooses among
                                               "plan_choices": int(cfg.get("plan_choices")
                                                                   or 0),
                                               "plan_turn": float(cfg.get("plan_turn")
                                                                  or 45.0),
                                               # --plan-close-corridor / --plan-fail-secs:
                                               # MIRRORED - when a primitive closes and the
                                               # next is chosen
                                               "plan_close_corridor": float(
                                                   cfg.get("plan_close_corridor") or 0.0),
                                               "plan_fail_secs": float(cfg.get("plan_fail_secs")
                                                                       or 0.0),
                                               # --plan-shape / --plan-ray-deg / --plan-close /
                                               # --plan-judge-secs / --plan-choice-floor:
                                               # MIRRORED - the line a choice draws, when it
                                               # closes, and the choice's distribution
                                               "plan_shape": str(cfg.get("plan_shape") or "arc"),
                                               "plan_ray_deg": float(cfg.get("plan_ray_deg")
                                                                     or 45.0),
                                               "plan_close": str(cfg.get("plan_close") or "arc"),
                                               "plan_judge_secs": float(cfg.get("plan_judge_secs")
                                                                        or 0.5),
                                               "plan_choice_floor": float(
                                                   cfg.get("plan_choice_floor") or 0.0),
                                               # --plan-return: TRAIN_ONLY for a recording;
                                               # tools/az_worker.py weights its reservoir roots
                                               # with this planner's return_weights
                                               "plan_return": int(cfg.get("plan_return") or 0)})
                _plp.load_state_dict_all(_psd)
                print(f"planner: LEARNED PRIMITIVES, greedy ({_plp.updates} updates)"
                      + ("" if _pp.frame == "velocity" else
                         f"; {_pp.frame.upper()} frame (--prim-frame {_pp.frame}, mirrored)"))
                # --plan-search M: each choice is the best of M simulated candidates; the
                # PrimSearch needs the executor wrapper, so it is filled in below
                _psearch = ({} if (int(args.plan_search) > 1 or int(args.plan_mcts) > 0
                                   or int(args.plan_scratch) > 0)
                            else None)
                if (_psearch is not None and int(cfg.get("plan_choices") or 0)
                        and (int(args.plan_search) > 1 or int(args.plan_mcts) > 0)):
                    raise SystemExit("--plan-search / --plan-mcts on a --plan-choices checkpoint: "
                                     "the search samples the mixture's numbers - not supported "
                                     "yet")
                if _psearch is not None and int(cfg.get("plan_prev") or 0):
                    raise SystemExit("--plan-search / --plan-mcts on a --plan-prev checkpoint: "
                                     "the search does not carry the previous primitive yet")
                if _psearch is not None and int(cfg.get("plan_joint") or 0):
                    # the search backs candidates up as the planner's OWN reward (progress per
                    # unit + its finish bonus) + gamma x its value head - and a --plan-joint
                    # planner's value head is in the EXECUTOR's reward units
                    raise SystemExit("--plan-search / --plan-mcts on a --plan-joint checkpoint: "
                                     "its value head predicts the executor's return, the search "
                                     "scores the planner's own reward - the two do not add up")
                _goal_meta, _goal_tick = make_primlearn_hooks(_plp, core, _ev, line=_ml,
                                                              finish_radius=max(
                                                                  _rad, 0.5 * float(np.max(
                                                                      _emx - _emn))),
                                                              search=_psearch,
                                                              override=args.plan_override,
                                                              sample=int(args.plan_sample))
            elif _gp == "jump":
                # --goal-planner jump: MIRRORED - the same options, search
                # and U (surfgym.goaljump.make_jump_hooks, the trainer's
                # own), GREEDY; novelty reads the checkpoint's visit counts.
                # jump_t is the TRAINING draw's temperature (the eval takes
                # the argmax), read here so the audit sees it mirrored.
                from surfgym.goaljump import JumpGraph, make_jump_hooks
                from surfgym.goaljump import _Novelty
                _jg = JumpGraph(_plan, float(cfg.get("jump_len") or 750.0))
                _jnov = None
                _jsd = (ck.get("planner") or {}) if isinstance(
                    ck.get("planner"), dict) else {}
                if _jsd.get("counts") is not None:
                    _jnov = _Novelty(_plan)
                    if tuple(np.shape(_jsd["counts"])) == _jnov.shape:
                        _jnov.count[...] = _jsd["counts"]
                    else:
                        _jnov = None
                _jt = cfg.get("jump_t")
                print(f"planner: JUMP eval, depth {int(cfg.get('jump_depth') or 3)}, "
                      f"U {cfg.get('jump_u') or 'euclid'}, greedy (training "
                      f"T {_jt})" + ("" if _jnov is None else
                                     f", {_jnov.covered()} cells of counts"))
                _goal_meta, _goal_tick = make_jump_hooks(
                    _jg, core, _ev, depth=int(cfg.get("jump_depth") or 3),
                    u=str(cfg.get("jump_u") or "euclid"), nov=_jnov, line=_ml,
                    act_every=int(cfg.get("act_every", 1)),
                    tick_ms=TICK.ms,
                    finish_radius=max(_rad, 0.5 * float(np.max(_emx - _emn))))
            elif _gp == "vocab":
                # --goal-planner vocab: MIRRORED - the executor-only eval of
                # the plan diet (surfgym.goalsurf.make_vocab_hooks, the
                # trainer's own): from the spawn, each plan the vocabulary
                # shape ending nearest the finish, re-planned on the
                # training clock. The hindsight share (plan_hindsight) is a
                # TRAINING diet and does not enter a recording.
                if args.plan_target != "finish":
                    raise SystemExit("--plan-target random is a bfs-planner "
                                     "probe; the vocab eval's goal is the "
                                     "finish")
                if _pv != "surf":
                    raise SystemExit("a --goal-planner vocab checkpoint "
                                     "without plan_vocab surf")
                from surfgym.goalsurf import (make_vocab, make_vocab_hooks,
                                              surf_spec)
                _vspec = surf_spec()
                _vvoc = make_vocab(_vspec)
                print(f"planner: VOCAB eval ({_vvoc.describe()}), the shape "
                      f"ending nearest the finish")
                _goal_meta, _goal_tick = make_vocab_hooks(
                    _vvoc, _plan, core, _ev, line=_ml,
                    act_every=int(cfg.get("act_every", 1)),
                    tick_ms=TICK.ms, corridor=_rad, spec=_vspec,
                    finish_radius=max(_rad, 0.5 * float(np.max(_emx - _emn))))
            elif _gp == "learned":
                # --goal-planner learned: MIRRORED - the checkpoint's own
                # planner network (ck["planner"], rebuilt from its stored
                # spec), GREEDY, re-planning exactly like training on THIS
                # map's walkable graph (a recording on another map is the
                # zero-shot probe). The end goal is the finish box; the
                # hooks are the trainer's own
                # (surfgym.goallearn.make_learned_hooks). A --stochastic
                # recording samples the EXECUTOR; the planner stays greedy.
                if args.plan_target != "finish":
                    raise SystemExit("--plan-target random is a bfs-planner "
                                     "probe; a learned planner's goal is "
                                     "the finish")
                if _pv == "proposals":
                    # --plan-vocab proposals: MIRRORED - the checkpoint's
                    # pointer planner (rebuilt from its stored spec), GREEDY
                    # over the candidate sets the trainer builds
                    # (surfgym.goalprop.make_proposal_hooks, the trainer's
                    # own): hindsight segments from the checkpoint's OWN
                    # reservoir (the policy's flights; none on another map),
                    # their perturbations, the base vocabulary's shapes
                    # ("plan_base") - "plan_k" of them after deduplication
                    from surfgym.goalprop import (HindsightBank,
                                                  make_proposal_hooks,
                                                  proposal_planner_from_state)
                    try:
                        _pnet, _pmk, _pspec = proposal_planner_from_state(
                            ck.get("planner"), device)
                    except ValueError as _e:
                        raise SystemExit(f"--plan-vocab proposals "
                                         f"checkpoint: {_e}")
                    _pb = str(cfg.get("plan_base") or "walk")
                    _pk = int(cfg.get("plan_k") or 32)
                    if (_pspec.get("base"), int(_pspec.get("k"))) != (_pb,
                                                                      _pk):
                        raise SystemExit(
                            f"--plan-vocab proposals checkpoint: config "
                            f"plan_base {_pb} / plan_k {_pk} but the stored "
                            f"planner's spec is {_pspec.get('base')} / "
                            f"{_pspec.get('k')}")
                    _pbank = HindsightBank.from_state(
                        ck.get("respawn"), map_id=Path(map_path).stem,
                        tau_s=float(_pspec["hs_tau_s"]))
                    print(f"planner: LEARNED over PROPOSALS ("
                          f"{_pmk.describe()}), greedy; hindsight bank "
                          + (f"{_pbank.n:,} rows of the checkpoint's "
                             "reservoir" if _pbank is not None else
                             "EMPTY (no reservoir segments for this map): "
                             "shapes only"))
                    _goal_meta, _goal_tick = make_proposal_hooks(
                        _pnet, _pmk, _pbank, _plan, core, _ev, line=_ml,
                        act_every=int(cfg.get("act_every", 1)),
                        tick_ms=TICK.ms, corridor=_rad, device=device,
                        spec=_pspec,
                        finish_radius=max(_rad,
                                          0.5 * float(np.max(_emx - _emn))),
                        seed=int(cfg.get("seed") or 0))
                else:
                    from surfgym.goallearn import (make_learned_hooks,
                                                   planner_from_state)
                    try:
                        _pnet, _pvoc, _pspec = planner_from_state(
                            ck.get("planner"), device)
                    except ValueError as _e:
                        raise SystemExit(f"--goal-planner learned "
                                         f"checkpoint: {_e}")
                    if (_pspec.get("vocab") == "surf") != (_pv == "surf"):
                        raise SystemExit(f"--goal-planner learned "
                                         f"checkpoint: plan_vocab {_pv} but "
                                         f"the stored planner's spec is "
                                         f"{_pspec.get('vocab') or 'walk'}")
                    print(f"planner: LEARNED, {_pvoc.K} shapes "
                          f"({_pvoc.describe()}), greedy")
                    _goal_meta, _goal_tick = make_learned_hooks(
                        _pnet, _pvoc, _plan, core, _ev, line=_ml,
                        act_every=int(cfg.get("act_every", 1)),
                        tick_ms=TICK.ms, corridor=_rad, device=device,
                        spec=_pspec,
                        finish_radius=max(_rad,
                                          0.5 * float(np.max(_emx - _emn))))
            else:
                _pdmin, _pdmax = (cfg.get("goal_plan_dmin"),
                                  cfg.get("goal_plan_dmax"))
                _goal_meta, _goal_tick = make_plan_hooks(
                    _plan, core, _ev, line=_ml, ball=_ball,
                    radius=_rad,
                    finish_radius=max(_rad, 0.5 * float(np.max(_emx - _emn))),
                    dmin=(256.0 if _pdmin is None else float(_pdmin)),
                    dmax=(4096.0 if _pdmax is None else float(_pdmax)),
                    rng=_rng, random_targets=(args.plan_target == "random"),
                    replan_len=args.bfs_replan_len,
                    act_every=int(cfg.get("act_every", 1)), tick_ms=TICK.ms)
            print(f"goals: PLANNED ({_gp}, {args.plan_target}): "
                  + ("the finish box from each spawn, on the planner's path"
                     if args.plan_target == "finish" else
                     "a random planned target per episode (--goal-seed "
                     f"{args.goal_seed})"))
        elif args.plan_target != "finish":
            raise SystemExit("--plan-target needs a --goal-planner checkpoint")
        goal_hooks = (_goal_meta, _goal_tick, _ev)
    route_dim = route.n_features if route is not None else 0
    # --race-latch: the flag is a 1-wide OBSERVATION block concatenated
    # LAST, exactly where the route fan's columns go (train_fast.py
    # N_LATCH). A recording that skipped it would build a row one column
    # narrow and the state_dict load would fail; one that fed a constant
    # would not be the trained policy in the only states that matter.
    d_latch = float(cfg.get("race_latch") or 0.0)
    # --race-latch-frac is the SAME column with a per-map threshold: the
    # latch is frac * this map's own start geodesic, so recording a
    # multi-map ckpt on the short map must not reuse the long map's
    # distance.
    latch_frac = float(cfg.get("race_latch_frac") or 0.0)
    if latch_frac > 0.0 and gf is not None:
        d_latch = latch_frac * float(np.mean(gf.sample(
            map_spawn_pool(core)["origin"])))
    latch_dim = 1 if (d_latch > 0.0 or latch_frac > 0.0) else 0
    if latch_dim and gf is None:
        raise SystemExit("this ckpt uses --race-latch but has no goal "
                         "field to recompute the flag from")
    route_dim += latch_dim
    # --act-hist / --obs-compass: the TRAILING block of the scalar half,
    # after the fan and the latch (surfgym/obsaux.py carries the layout).
    # Same rule as the two above - a recording that skipped them would build
    # a row 6*K+5 columns narrow and the state_dict load would fail; one
    # that fed constants would not be the trained policy in the only states
    # that matter. The class is the SAME one the trainer drives, so there is
    # no second implementation to drift out of sync.
    obs_aux = None
    hist_k = int(cfg.get("act_hist") or 0)
    want_compass = int(cfg.get("obs_compass") or 0)
    if hist_k or want_compass:
        from surfgym.obsaux import ObsAux
        aux_field = None
        if want_compass:
            if gf is None:
                raise SystemExit("this ckpt uses --obs-compass but has no "
                                 "goal field to read the gradient from")
            # the compass follows whichever field RaceReward shaped on: the
            # per-env GoalDistField under --goal-reward euclid/geo (so it
            # points at the GOAL, re-centred by _goal_meta on every episode),
            # otherwise the map's own geodesic field
            if cfg.get("goals") and cfg.get("goal_reward") in ("euclid",
                                                               "geo"):
                from surfgym.goals import GoalDistField
                aux_field = GoalDistField(
                    core.num_envs,
                    geo=(gf if cfg.get("goal_reward") == "geo" else None))
                cmp_goal_field = aux_field
            else:
                aux_field = ogf
        obs_aux = ObsAux(core.num_envs, k=hist_k, field=aux_field,
                         yaw_adaptive=bool(cfg.get("yaw_adaptive")))
        route_dim += obs_aux.n_features
        print(obs_aux.describe())
    # --curiosity-cond: the family's T column, LAST on the scalar side
    # (train_fast N_CC, after the fan, the latch and the aux block). The
    # recording picks WHICH member it evaluates through --cc-T; the column
    # is t = log1p(T)/log1p(cc_tmax), the trainer's own encoding.
    cc_fn = None
    cc_T = 0.0 if args.cc_T is None else float(args.cc_T)
    if cfg.get("curiosity_cond"):
        cc_tmax = float(cfg.get("cc_tmax") or 2.0)
        cc_fn = make_cc_feed(cc_T, cc_tmax)
        route_dim += 1
        print(f"--curiosity-cond: this is a T-conditioned family "
              f"(T_max {cc_tmax:g}); recording the member at T = {cc_T:g} "
              f"(t = {float(cc_fn.t):.4f}, obs column "
              f"{core.obs_dim + route_dim - 1})")
    elif args.cc_T is not None:
        raise SystemExit("--cc-T picks a member of a --curiosity-cond "
                         "family; this checkpoint was not trained with it")
    # --keys-hold: MIRRORED, not TRAIN_ONLY, and it is the strongest case in
    # this file - it changes what an ACTION MEANS (bin 0 of the fwd, side
    # and duck heads is "keep what you are holding", and every old bin's
    # index shifted up by one) AND what the policy SEES (7 held-key columns
    # at the tail of the scalar block, surfgym/keyshold.py). Recording it
    # unmirrored would either fail the strict state_dict load (the action
    # head is 3 columns wider) or, worse, decode every "keep" as a key
    # press. set_keys_hold moves train_fast.NVEC, which HeadPacker, Policy
    # and the eval wrappers all read at construction time.
    keys_hold = bool(cfg.get("keys_hold"))
    train_fast.set_keys_hold(keys_hold)
    if keys_hold:
        route_dim += train_fast.keyshold.N_FEATURES
        print(f"--keys-hold: heads {train_fast.NVEC} (engine "
              f"{train_fast.NVEC_CORE}); {train_fast.keyshold.N_FEATURES} "
              f"held-key obs columns at "
              f"{core.obs_dim + route_dim - train_fast.keyshold.N_FEATURES}"
              f"..{core.obs_dim + route_dim - 1}")
    if cfg.get("race_ratchet"):
        route_dim += 1
    # --ramp-obs-pass: the pass flag, LAST of the scalar half (after the ratchet gap) - fed off
    # the eval windows below (goalramps.make_pass_feed), exactly as the trainer's eval does
    if int(cfg.get("ramp_obs_pass") or 0):
        route_dim += 1
        print(f"--race-ratchet: the record gap (d - b)/d0 is obs column "
              f"{core.obs_dim + route_dim - 1}")
    # --ramp-obs-vec: the arrow to the next ramp, four columns LAST (after the pass flag) - fed
    # off the eval windows (goalramps.make_vec_feed), exactly as the trainer's eval does
    if int(cfg.get("ramp_obs_vec") or 0):
        route_dim += 4
    # --obs-surf: the surfing flag, ONE column LAST of all (after the arrow), fed per decision by
    # surfgym.surfflag - the same tracker class the trainer's rollout drives (built below, once
    # act_every is known)
    want_surf = int(cfg.get("obs_surf") or 0)
    if want_surf:
        route_dim += 1
        print(f"--obs-surf: the surfing flag is obs column {core.obs_dim + route_dim - 1}")
    # --obs-pot-rate: the rate of the shaping potential along the velocity, ONE column after the
    # surfing flag, off the map's own goal field by surfgym.obsaux.PotRate - the class the
    # trainer's rollout drives (the trainer refuses it under --goals, so gf is the field)
    want_prate = int(cfg.get("obs_pot_rate") or 0)
    if want_prate:
        if gf is None:
            raise SystemExit("this ckpt uses --obs-pot-rate but has no goal field to "
                             "read the gradient from")
        route_dim += 1
        print(f"--obs-pot-rate: the potential's rate along the velocity is obs column "
              f"{core.obs_dim + route_dim - 1}")
    if args.cold_policy is not None:
        # --cold-policy: the trainer's own step-0 draw (train_fast seeds torch, then builds)
        torch.manual_seed(int(args.cold_policy))
    policy = Policy(core.obs_dim + route_dim
                    + int(getattr(lidar, "frame_size", lw * lh * lidar.channels)) * stack,
                    lw, lh,
                    emb=int(cfg.get("emb", 256)),
                    hidden=int(cfg.get("hidden", 256)),
                    gps=bool(cfg.get("gps", True)),
                    # --trunk is MIRRORED, not TRAIN_ONLY: it selects the
                    # image encoder, so it changes what the policy computes
                    # from the very same pixels. Old checkpoints have no such
                    # key and are the plain trunk by construction.
                    trunk=str(cfg.get("trunk") or "plain"),
                    # --rnn is MIRRORED too: the GRU is a module of the
                    # state_dict and its state is carried across decisions
                    # by _TorchPolicyBase._net, zeroed at every episode
                    # start off the core's tick counter - exactly the
                    # trainer's rule. Old checkpoints have no key = none.
                    rnn=str(cfg.get("rnn") or "none"),
                    rnn_size=int(cfg.get("rnn_size") or 256),
                    # --tower-depth / --conv-mult decide which tensors the
                    # policy has and how wide they are, so they are MIRRORED
                    # like --trunk. Old checkpoints have neither key and are
                    # the two-layer tower over the 16/32/64 stack.
                    tower_depth=int(cfg.get("tower_depth") or 2),
                    conv_mult=int(cfg.get("conv_mult") or 1),
                    extra_feat=extra,
                    # --obs-fourier: a fixed sin/cos expansion of
                    # the depth channel in front of conv[0]
                    # (train_fast.Policy.features). conv[0] is
                    # (16, in_ch + 2L, 5, 5), so it is MIRRORED -
                    # an unmirrored L would not even load.
                    obs_fourier=int(cfg.get("obs_fourier") or 0),
                    # --plan-film: MIRRORED - the fan-driven gate is a module
                    # of the state_dict, reading the fan (the first columns of
                    # the route block, route.n_features wide)
                    plan_film=int(cfg.get("plan_film") or 0),
                    film_dim=(int(route.n_features) if cfg.get("plan_film")
                              and route is not None else 0),
                    in_ch=int(getattr(lidar, "conv_channels", lidar.channels)) * stack,
                    views=int(cfg.get("obs_views") or 1),
                    views_scale=int(cfg.get("obs_views_scale") or 1),
                    # --obs-no-depth: MIRRORED (the conv never reads channel 0)
                    drop_depth=bool(cfg.get("obs_no_depth") or 0),
                    # --simba / --split-trunk: MIRRORED (the network's modules)
                    simba=bool(cfg.get("simba") or 0),
                    split_trunk=bool(cfg.get("split_trunk") or 0),
                    # --conv-norm: MIRRORED (a GroupNorm after each conv: the trunk's modules)
                    conv_norm=bool(cfg.get("conv_norm") or 0),
                    # --final-ln-affine / --mlp-act: MIRRORED (the towers' final LayerNorm and
                    # their residual blocks' activation; absent = today's network)
                    final_ln_affine=bool(cfg.get("final_ln_affine", 1)),
                    mlp_act=str(cfg.get("mlp_act") or "relu"),
                    n_codes=n_codes, chunk=chunk,
                    route_dim=route_dim,
                    route_critic_only=bool(cfg.get("route_critic_only")),
                    # --priv-critic is MIRRORED, not TRAIN_ONLY, because it
                    # changes the policy's SHAPE: value_head is priv_hidden
                    # columns wider and there is a priv_mlp. Building the
                    # same shape from the config keeps the load below STRICT
                    # - a strict load is the only thing that has ever caught
                    # one of these (the --obs-reward 523-vs-522 incident), and
                    # a strict=False escape here would hide exactly that.
                    # Nothing about it reaches an ACTION: the block feeds the
                    # value head alone, and this file never reads the value.
                    priv_dim=(PRIV_DIM if cfg.get("priv_critic") else 0),
                    priv_hidden=int(cfg.get("priv_hidden") or 128),
                    # --int-split is MIRRORED, not TRAIN_ONLY, because it adds
                    # int_head (the intrinsic value head) to the state_dict
                    # and the load below is STRICT. Nothing about it reaches
                    # an ACTION: the second value column feeds GAE alone and
                    # this file never reads the value. Old checkpoints have
                    # no key and one head.
                    int_split=bool(cfg.get("int_split")),
                    # --critic-pay-d0 is MIRRORED for the same reason: it adds
                    # prog_head (the progress value head) and the load below is
                    # STRICT; no action reads either value column.
                    pay_split=bool(cfg.get("critic_pay_d0")),
                    # --dae is MIRRORED for the same reason: it adds adv_head (the
                    # advantage head) and the load below is STRICT; no action reads it.
                    dae=bool(cfg.get("dae")),
                    # --yaw-cond is MIRRORED for BOTH reasons at once: it
                    # adds a yaw_side.table tensor (shape, so the strict
                    # load below needs it) AND it changes what an action
                    # MEANS - the side key is drawn from p(side | yaw), so
                    # a recording that rebuilt an unconditioned policy
                    # would emit the wrong strafe key at every decision
                    # while loading cleanly. Greedy|SampledTorchPolicy pick
                    # the table up off the policy itself (PLACE 3/4 of 4),
                    # so nothing else here has to know. Old checkpoints
                    # have no key and are unconditioned.
                    yaw_cond=bool(cfg.get("yaw_cond")),
                    # --view-continuous is MIRRORED for both reasons too: it
                    # adds view_head / view_std tensors (the strict load
                    # needs them) AND it changes what an action IS - the
                    # view is a float command the wrapper publishes as
                    # `policy.view` and record_rollout hands to
                    # core.step(acts, view=...). Old checkpoints have no
                    # key and are the 15 x 7 bins.
                    view_continuous=bool(cfg.get("view_continuous")),
                    # --view-absolute: the mode rides in the policy (the
                    # wrappers read policy.view_absolute) and world mode
                    # has a third Gaussian head, so the strict load needs it
                    view_absolute=(cfg.get("view_absolute") or None),
                    # --pitch-sigma-min: MIRRORED - the pitch head's sigma floor is
                    # what a stochastic recording samples the camera with (the
                    # greedy mean does not depend on it)
                    pitch_sigma_min=float(cfg.get("pitch_sigma_min") or 0.0),
                    # --yaw-sigma-max: MIRRORED - the yaw head's sigma ceiling is what a
                    # stochastic recording samples the view with (the greedy mean does not
                    # depend on it)
                    yaw_sigma_max=float(cfg.get("yaw_sigma_max") or 0.0)
                    ).to(device)
    say("loading policy", 29)
    if args.cold_policy is not None:
        print(f"!! --cold-policy {int(args.cold_policy)}: the policy is the checkpoint's "
              f"architecture at INITIALISATION - its trained weights are NOT loaded")
    elif args.ema is not None:
        _emas = ck.get("policy_ema") or []
        if not 0 <= int(args.ema) < len(_emas):
            raise SystemExit(f"--ema {args.ema}: this checkpoint carries {len(_emas)} weight "
                             "average(s) (--eval-ema)")
        policy.load_state_dict(_emas[int(args.ema)]["policy"])
        print(f"--ema {args.ema}: flying the weight average with half-life "
              f"{float(_emas[int(args.ema)]['half']):,.0f} steps, not the raw weights")
    else:
        policy.load_state_dict(ck["policy"])
    policy.eval()
    if cfg.get("view_continuous"):
        _ls = policy.log_std().exp().tolist()
        print(f"--view-continuous: yaw/pitch are squashed Gaussians (z = mu "
              f"greedily; sigma {'/'.join(f'{_v:.3f}' for _v in _ls)} when "
              f"sampling), K = warp(tanh z), pitch = tanh z * "
              f"{float(core.config.pitch_rate_max_deg):g} deg/tick "
              "(from the checkpoint config)")
        if cfg.get("view_absolute"):
            print(f"--view-absolute {cfg['view_absolute']}: the view row is "
                  f"an absolute (yaw, pitch) target, core view_mode "
                  f"{int(core.config.view_mode)} (from the checkpoint config)")

    # "_rec" marks a HAND recording. Without it a greedy recording of a
    # finished run landed on the trainer's own last eval file
    # (traj_<step>[_<tag>].jsonl, 9 episodes) and replaced it with 2
    # episodes - jt3ANCHU lost its final celestial eval that way (2026-09-12).
    suffix = "_rec"
    suffix += f"_{args.spawn}" if args.spawn else ""
    suffix += "_states" if args.spawn_states else ""
    suffix += "_stoch" if args.stochastic else ""
    # a --maps checkpoint records ONE map per call, so the file is named
    # like the trainer's own evals (traj_<step>_<tag>.jsonl): without the
    # tag the three per-map "frontier" buttons of a joint run all wrote
    # traj_<step>_reservoir_stoch.jsonl and the last map won (2026-09-12).
    if len(cfg.get("maps") or []) > 1:
        suffix += f"_{map_tag(Path(map_path).stem)}"
    out = Path(args.out) if args.out else \
        Path(args.ckpt).parent / f"traj_{step:010d}{suffix}.jsonl"
    seed = args.seed if args.seed is not None else step & 0x7FFFFFFF
    if chunk > 0:
        # greedy = argmax code, then argmax per decision out of that code's
        # decoder row; stochastic = sample both, which is what the trainer's
        # rollout does. The shim holds each decoded 6-tuple for act_every
        # ticks, mirroring _TorchPolicyBase.act one level up.
        cls = SampledChunkPolicy if args.stochastic else GreedyChunkPolicy
    else:
        cls = SampledTorchPolicy if args.stochastic else GreedyTorchPolicy
        if args.stochastic and (args.exec_temp is not None or args.exec_keys_temp is not None
                                or args.exec_view_scale is not None):
            # --exec-temp / --exec-keys-temp / --exec-view-scale: the executor at another
            # temperature, through the trainer's own TemperedTorchPolicy
            import functools
            _vs = None
            if args.exec_view_scale is not None:
                if not (cfg.get("view_continuous") or cfg.get("view_absolute")):
                    raise SystemExit("--exec-view-scale needs a --view-continuous checkpoint")
                _vv = [float(x) for x in str(args.exec_view_scale).split(",")]
                _vs = (_vv[0], _vv[-1])         # 'S' -> both heads, 'Y,P' -> per head
            cls = functools.partial(TemperedTorchPolicy,
                                    temp=(1.0 if args.exec_temp is None
                                          else float(args.exec_temp)),
                                    keys_temp=args.exec_keys_temp, view_scale=_vs)
            print(f"executor temperature: all heads {args.exec_temp}, keys "
                  f"{args.exec_keys_temp}, view sigma x {args.exec_view_scale}")
    if (cc_fn is not None and args.stochastic and cc_T > 0.0
            and int(cfg.get("cc_temp_scale") or 0)):
        # the family's behaviour policy at T samples its KEYS heads at
        # 1 + gain x T (train_fast --cc-temp-scale): a stochastic recording
        # of that member is at that temperature, through the same
        # TemperedTorchPolicy / sample_padded path the trainer draws with
        import functools
        _kt = float(cc_keys_temp(cc_T, float(cfg.get("cc_temp_gain") or 0.0)))
        cls = functools.partial(TemperedTorchPolicy, keys_temp=_kt)
        print(f"--curiosity-cond: stochastic member at T = {cc_T:g} samples "
              f"the keys at temperature {_kt:.3f} (cc_temp_gain "
              f"{float(cfg.get('cc_temp_gain') or 0.0):g})")
    # PLACE 4 of 4 for the action masks. mask_forward_air / jump_cooldown /
    # duck_air_mask change what actions the policy CAN emit, so a recording
    # that ignored them would be a different policy than the one trained -
    # the same class of mismatch as a skipped route fan or a missing
    # --obs-reward feed, and it lands on every downstream honesty tool.
    # ActionMasks() with no keys (every pre-flag checkpoint) is a no-op.
    # spelled out rather than passing `cfg` straight through: audit_cfg's
    # _mentioned_keys() reads the STRING LITERALS of this file, so a key
    # only ever named inside train_fast would read as unmirrored and refuse
    # every recording of a masked checkpoint.
    _mask_keys = ("mask_forward_air", "jump_cooldown", "duck_air_mask")
    masks = ActionMasks.from_config({k: cfg.get(k) for k in _mask_keys})
    if masks.on:
        if chunk > 0:
            raise SystemExit(
                "this checkpoint carries an action mask AND --chunk, which "
                "the trainer refuses to produce - the plan's per-decision "
                "ground flag does not exist at chunk-sampling time. "
                "Refusing to record semantics training cannot have used.")
        print(masks.describe() + " (from the checkpoint config)")
    if cfg.get("view_continuous") and chunk > 0:
        raise SystemExit("this checkpoint sets view_continuous AND --chunk, "
                         "which the trainer refuses to produce")
    if cfg.get("yaw_cond"):
        if chunk > 0:
            raise SystemExit(
                "this checkpoint sets yaw_cond AND --chunk, which the "
                "trainer refuses to produce - a chunk's H decisions come "
                "out of one code and there is no per-decision yaw to "
                "condition on. Refusing to record semantics training "
                "cannot have used.")
        print("--yaw-cond: the side key is drawn from p(side | yaw bin) "
              "(from the checkpoint config)")
    act_every = int(cfg.get("act_every", 1))
    # --obs-surf: the flag's feed on this core's physics, at the trainer's mean tick and K;
    # make_surf_feed makes a fresh tracker per call (one per wrapper)
    surf_fn = None
    if want_surf:
        from surfgym.surfflag import make_surf_feed

        def _new_surf_feed():
            _ph = core.config.phys
            return make_surf_feed(_ph.sv_gravity, TICK.ms, act_every,
                                  vmax=float(_ph.sv_maxvelocity))
        surf_fn = _new_surf_feed()
    prate_fn = None
    if want_prate:
        from surfgym.obsaux import make_pot_rate_feed
        prate_fn = make_pot_rate_feed(ogf)
    # --obs-reward ckpts read a side-channel value from scalar slot 12 that
    # the core does not produce. Without feeding it here the recording hands
    # the policy absolute position (magnitude ~10) where it expects
    # tanh(reward) in [-1,1], and the agent dies within seconds - the same
    # train/eval mismatch that made sOBSR's in-trainer evals meaningless.
    # the flag: set on any tick with d <= race_latch, cleared at an
    # episode start, which reset_env marks by zeroing the tick counter
    latch_fn = None
    if latch_dim:
        _ls = {"f": None, "tick": None}

        def latch_fn(c, _f=gf, _L=d_latch):
            sv = c.states_view
            d = _f.sample(sv["origin"]).astype(np.float64)
            tick = np.asarray(sv["tick"], np.int64).copy()
            f, pt = _ls["f"], _ls["tick"]
            if f is None or len(f) != len(d) or pt is None:
                f = np.zeros(len(d), bool)
            else:
                f = f & ~(tick <= pt)
            f |= d <= _L
            _ls["f"], _ls["tick"] = f, tick
            return f.astype(np.float32)

        latch_fn.state = _ls
        print(f"--race-latch {d_latch:,.0f}u: shaping switches OFF for the "
              f"rest of an episode once it reaches that distance; the flag "
              f"is obs column {core.obs_dim + route_dim - 1}")
    # --race-ratchet: MIRRORED. The record gap (d_t - b_t)/d0 is the LAST
    # column of the scalar half, after the keys-hold block
    # (docs/race_ratchet.md). This is train_fast's own
    # _make_eval_ratchet_feed closure, transcribed: b restarts at the
    # episode's own start distance, which reset_env marks by zeroing the
    # per-env tick counter, and is the running minimum thereafter.
    ratchet_fn = None
    if cfg.get("race_ratchet"):
        if gf is None:
            raise SystemExit("this ckpt uses --race-ratchet but has no goal "
                             "field to recompute the record gap from")
        _rd0 = float(np.mean(ogf.sample(map_spawn_pool(core)["origin"])))
        if float(cfg.get("race_pay_d0") or 0.0) > 0.0:
            # --race-pay-d0: MIRRORED - the trainer normalises the gap by the fixed pay
            # distance (the same on every map) instead of this map's start geodesic
            _rd0 = float(cfg["race_pay_d0"])
        print(f"--race-ratchet: record gap normalised by "
              + ("the fixed --race-pay-d0 " if cfg.get("race_pay_d0") else "the start geodesic ")
              + f"{_rd0:,.0f}u")
        _rs = {"rec": None, "tick": None}

        def ratchet_fn(c, _f=ogf, _d0=_rd0):
            sv = c.states_view
            d = _f.sample(sv["origin"]).astype(np.float64)
            tick = np.asarray(sv["tick"], np.int64).copy()
            rec, pt = _rs["rec"], _rs["tick"]
            if rec is None or len(rec) != len(d) or pt is None:
                rec = d.copy()
            else:
                rec = np.where(tick <= pt, d, rec)
            rec = np.minimum(rec, d)
            _rs["rec"], _rs["tick"] = rec, tick
            return ((d - rec) / _d0).astype(np.float32)

        ratchet_fn.state = _rs
    extra_slot, extra_fn = -1, None
    if cfg.get("obs_reward"):
        # --tick-ms: the trainer feeds its own eval mirror RaceReward's
        # time_pen, which train_fast rescales by tick/10 so the penalty per
        # SECOND is unchanged (TIME_PEN_T). Handing the 10 ms-REFERENCED
        # value to a recording at another tick puts a constant offset into
        # the one column the policy reads its own reward from - at
        # time_pen 0.01, --tick-ms 7.63 --act-every 4, slot 12's floor is
        # tanh(-0.4) instead of the tanh(-0.307) the trainer would produce
        # and the tanh(-0.3) these weights were trained on. Identity at
        # 10 ms (TickClock.per_tick returns the value itself).
        tp = TICK.per_tick(float(cfg.get("time_pen") or 0.005))
        # --max-step is RaceReward's per-TICK teleport clip on the shaping
        # delta, and slot 12 carries the policy's OWN shaping - a mirror that
        # clipped at a different width would feed these weights a feature
        # they were never trained on, exactly like --race-dfloor below. Old
        # checkpoints have no key and clipped at 100.
        ms = float(cfg.get("max_step") or 100.0)
        if cfg.get("race_arc"):
            # --race-arc replaces the geodesic potential with arc length
            # along a reference line, and under --obs-reward the policy READS
            # its own shaping in slot 12. Feeding the geodesic term to an
            # arc-trained policy is the same train/record mismatch that made
            # sOBSR's recordings meaningless - mirror the arc term instead.
            from surfgym.route import ArcProgress
            _ap = Path(str(cfg["race_arc"]))
            if not _ap.exists():
                _ap = ROOT / Path(str(cfg["race_arc"])).name
                if not _ap.exists():
                    _ap = ROOT / "maps" / Path(str(cfg["race_arc"])).name
            _arc = ArcProgress.load(
                _ap,
                corridor=float(cfg.get("race_arc_corridor") or 1500.0),
                window=int(cfg.get("race_arc_window") or 16))
            scale = 100.0 / _arc.length * float(cfg.get("race_shaping") or 1.0)
            _sp = {"p": None}

            def _feed(c, _a=_arc, _s=scale, _tp=tp, _k=act_every, _ms=ms):
                p = c.states_view["origin"].astype(np.float64)
                prev, _sp["p"] = _sp["p"], p.copy()
                if prev is None or len(prev) != len(p):
                    _a.reset(p)
                    return np.zeros(len(p), np.float32)
                jump = np.linalg.norm(p - prev, axis=1) > _ms * _k
                if jump.any():
                    _a.reset(p, mask=jump)
                delta, _in = _a.advance(p)
                delta = np.where(jump, 0.0, delta)
                delta = np.clip(delta, -_ms * _k, _ms * _k)
                return np.tanh((delta * _s - _tp * _k) / 0.1).astype(np.float32)
        else:
            if gf is None:
                raise SystemExit("this ckpt uses --obs-reward but has no "
                                 "goal field to recompute it from")
            d0 = float(np.mean(gf.sample(core.get_states()["origin"])))
            # --race-shaping scales the trainer's potential; the feed
            # mirrors it (and --race-pay-d0 replaces the d0 it is spread over)
            scale = 100.0 / max(float(cfg.get("race_pay_d0") or 0.0) or d0, 1.0) \
                * float(cfg.get("race_shaping") or 1.0)
            _st = {"d": None}
            # --race-dfloor clamps the potential and --race-latch switches it
            # off; slot 12 carries the policy's OWN shaping, so a mirror that
            # reported the raw term would feed these weights a feature they
            # were never trained on.
            d_floor = float(cfg.get("race_dfloor") or 0.0)

            # --race-ng levies a PER-CALL conformant tax (1-gamma^k)*Phi that
            # the trainer writes into this very slot (train_fast
            # _make_eval_reward_feed): "mirror the conformant tax or an
            # ng-trained policy reads a slot the training never produced".
            # Only the terminal charge has no mirror - the episode ends
            # there. gamma is per PHYSICS TICK and the trainer raises it to
            # act_every, so the eval feed must too.
            ng = int(cfg.get("race_ng") or 0)
            # gamma is stored at the 10 ms REFERENCE (train_fast writes the
            # flag value and applies gamma**(tick/10) itself), so the tax
            # mirror has to raise the per-tick gamma, not the flag, or the
            # tax is 1/0.767x too large at 7.63 ms. Identity at 10 ms.
            ng_g = TICK.gamma(float(cfg.get("gamma", 0.9995))) ** act_every

            def _feed(c, _f=gf, _s=scale, _tp=tp, _k=act_every,
                      _fl=d_floor, _ng=ng, _ngg=ng_g, _ngd0=d0, _ms=ms):
                d = _f.sample(c.states_view["origin"]).astype(np.float64)
                if _fl > 0.0:
                    d = np.maximum(d, _fl)
                prev, _st["d"] = _st["d"], d
                if prev is None or len(prev) != len(d):
                    return np.zeros(len(d), np.float32)
                delta = np.clip(prev - d, -_ms * _k, _ms * _k)
                if latch_fn is not None:
                    # the flag as of the PREVIOUS decision - the one that
                    # governed the reward this slot reports
                    was = latch_fn.state["f"]
                    if was is not None and len(was) == len(delta):
                        delta = np.where(was, 0.0, delta)
                r = delta * _s - _tp * _k
                if _ng:
                    r = r - (1.0 - _ngg) * (_ngd0 - d) * _s
                return np.tanh(r / 0.1).astype(np.float32)

        extra_slot, extra_fn = 12, _feed
    audit_cfg(cfg, strict=not args.no_config_audit)
    total_budget = args.episodes * ep_ticks
    # --eval-stall: TRAINING's stall rule on the recording. Every constant is
    # read off the checkpoint's own config so this is a MIRROR, not a second
    # policy: the same --stall-secs window in physics ticks, the same 32u
    # improvement threshold against a running minimum, the same RAW geodesic
    # (the --race-dfloor clamp is deliberately not applied - "stall/stagnant
    # keep the raw d"), and the same PER-CALL cadence, which is act_every *
    # chunk under --reward-per-decision and 1 otherwise. The cadence is the
    # part that is easy to get wrong: the threshold is per call, so testing
    # it every tick at act_every 4 would quarter the effective step and kill
    # legitimate flight.
    ev_stall = int(cfg.get("eval_stall") or 0) if args.eval_stall is None \
        else int(args.eval_stall)
    stall_hook = None
    header_extra = {"eval_stall": 0}
    if ev_stall:
        if gf is None:
            raise SystemExit("--eval-stall needs a goal field to stall "
                             "against; this ckpt has none")
        if cfg.get("stall_arc"):
            raise SystemExit("--eval-stall on a --stall-arc checkpoint: the recording's stall "
                             "hook watches the field, the run's training kill watched the route "
                             "arc - not mirrored")
        if cfg.get("energy_stall"):
            raise SystemExit("--eval-stall on an --energy-stall checkpoint: the recording's "
                             "stall hook watches the field alone, the run's training kill also "
                             "re-armed on energy records - not mirrored")
        _stall_ticks = TICK.secs_to_ticks(float(cfg.get("stall_secs") or 15.0))
        # train_fast: `every = KH if --reward-per-decision else 1`, and
        # KH = act_every * max(1, chunk)
        _stall_every = (act_every * max(1, int(chunk or 0))
                        if cfg.get("reward_per_decision") else 1)
        # --stall-eps: the per-CALL improvement threshold. It is a MIRROR
        # of the training rule, so it has to be the run's own value - the
        # flag scales with --act-every, and a hardcoded 32 would apply a
        # different kill rule to the recording than to training. Old
        # checkpoints have no key and trained at RaceReward's default.
        _stall_eps = float(cfg.get("stall_eps") or 32.0)
        # per-CALL threshold, rescaled with the tick exactly as the trainer
        # does (a shorter tick makes the same K a shorter decision)
        _stall_eps = TICK.per_tick(_stall_eps)
        header_extra = {"eval_stall": 1, "stall_ticks": _stall_ticks,
                        "stall_eps": _stall_eps, "stall_every": _stall_every}
        _ss = {"best": None, "since": 0, "phase": 0, "n": 0}

        def stall_hook(t, states, rewards, done, trunc, _c=core, _f=gf,
                       _tk=_stall_ticks, _eps=_stall_eps, _ev=_stall_every):
            if bool(done[0]) or bool(trunc[0]):
                _ss["best"] = None
                _ss["since"] = 0
                _ss["phase"] = 0
                return
            if _tk <= 0:
                return
            _ss["phase"] += 1
            if _ss["phase"] < _ev:
                return
            _ss["phase"] = 0
            d = float(_f.sample(
                _c.states_view["origin"][0:1].astype(np.float64))[0])
            best = _ss["best"]
            if best is None:
                _ss["best"] = d
                return
            if d < best - _eps:
                _ss["best"] = d
                _ss["since"] = 0
                return
            _ss["best"] = min(best, d)
            _ss["since"] += _ev
            if _ss["since"] >= _tk:
                _ss["since"] = 0     # re-arm, exactly like pop_stall_mask
                _ss["n"] += 1
                m = np.zeros(_c.num_envs, np.uint8)
                m[0] = 1
                _c.force_fail(m)

        stall_hook.state = _ss
        print(f"--eval-stall: killing an episode after "
              f"{TICK.ticks_to_secs(_stall_ticks):g}s "
              f"without a {_stall_eps:g}u improvement (checked every "
              f"{_stall_every} tick(s)) - training's rule, on the recording")
    if args.ema is not None and args.cold_policy is None:
        # --ema: the recording flew a weight average, not the raw weights - its file says so
        header_extra["eval_ema"] = float(ck["policy_ema"][int(args.ema)]["half"])
    if args.maxvel is not None:
        # a recording made under a different speed cap must SAY SO in its own
        # file: every downstream honesty tool reads the traj, not this log
        header_extra["maxvel"] = maxvel
        header_extra["maxvel_ckpt"] = cfg_maxvel
    if vclip != cfg_vclip:
        # a recording that SAW different pixels says so in its own file
        header_extra["vision_clip"] = vclip
        header_extra["vision_clip_ckpt"] = cfg_vclip
    if tick_override:
        # record_rollout writes the REAL tick (tick_ms / tick_pattern_ms /
        # tick_phase) from the core; this names the tick the weights trained
        # at so the honesty tools can see the probe for what it is
        header_extra["tick_ms_ckpt"] = cfg_tick
    if act_every_ckpt is not None:
        # same rule as maxvel/tick_ms: an override that changes what the
        # recording MEANS goes into the trajectory, not just the log. Two
        # runs that differ only in --act-every are otherwise byte-alike in
        # every header a downstream honesty tool can read.
        header_extra["act_every"] = int(cfg.get("act_every", 1))
        header_extra["act_every_ckpt"] = act_every_ckpt
    on_tick = None
    if args.progress_file:
        pf = Path(args.progress_file)
        pf.parent.mkdir(parents=True, exist_ok=True)
        # Percent-of-tick-budget is a LIE here: a race episode usually ends
        # early (death), so the counter crawls to 2% and then the job is
        # done. Progress is really "episodes finished, plus how far into the
        # current one" - that is monotonic AND actually reaches 100.
        st = {"last": -1, "eps": 0, "ep0": 0}

        def on_tick(t, _states, _rew, done, trunc,
                    _eps=args.episodes, _cap=ep_ticks):
            if bool(done[0]) or bool(trunc[0]):
                st["eps"] += 1
                st["ep0"] = t + 1
            if t - st["last"] < 20:
                return
            st["last"] = t
            frac = min(1.0, (t - st["ep0"]) / float(max(_cap, 1)))
            done_frac = min(1.0, (st["eps"] + frac) / float(max(_eps, 1)))
            say("recording", 30 + 70 * done_frac,
                episode=min(st["eps"] + 1, int(_eps)), episodes=int(_eps),
                ticks=int(t))

    # --dump-states: record.py hands on_tick the PRE-step snapshot of every
    # env, which is exactly the row the .jsonl line for that tick describes,
    # so episode i of the dump aligns 1:1 with episode i of the trajectory.
    dump = None
    if args.dump_states:
        dump = {"eps": [], "cur": []}
        _prev_hook = on_tick

        def on_tick(t, states, rew, done, trunc, _p=_prev_hook, _d=dump):
            _d["cur"].append(states[0].copy())
            if bool(done[0]) or bool(trunc[0]):
                _d["eps"].append(np.array(_d["cur"], dtype=states.dtype))
                _d["cur"] = []
            if _p is not None:
                _p(t, states, rew, done, trunc)

    if stall_hook is not None:
        _prev_tick = on_tick

        def on_tick(t, states, rewards, done, trunc, _a=stall_hook,
                    _b=_prev_tick):
            if _b is not None:
                _b(t, states, rewards, done, trunc)
            _a(t, states, rewards, done, trunc)

    episode_meta = None
    if goal_hooks is not None:
        _gm, _gt, _gev = goal_hooks
        episode_meta = _gm
        _prev_tick = on_tick

        def on_tick(t, states, rewards, done, trunc, _a=_gt, _b=_prev_tick):
            _a(t, states, rewards, done, trunc)
            if _b is not None:
                _b(t, states, rewards, done, trunc)
    if cc_fn is not None:
        # the member this trajectory is of: eval_honesty and the ledger
        # must not read a T = 1.5 member's line as the exploit policy's
        header_extra["cc_T"] = cc_T
    if args.dump_value:
        # tap the value head on the way past: the trainer's wrappers call
        # self._net(x) inside _decide, and that is the one place V(s_t) can
        # be read for exactly the row the policy acted on
        _base = cls

        class _ValueTapCls(_base):
            last_value = None

            def _net(self, x):
                out = super()._net(x)
                self.last_value = (out[1].detach().float().to("cpu")
                                   .numpy().copy())
                return out

        cls = _ValueTapCls
    _mirror = None
    if args.mirror:
        # the mirror image (surfgym/mirror.py): the row's frame must be ONE camera frame,
        # and the arrow (--ramp-obs-vec) is the last four columns of the scalar half
        if stack > 1:
            raise SystemExit("--mirror: not with a --frame-stack checkpoint")
        from surfgym.mirror import layout_for
        _mirror = layout_for(lidar, gps=bool(cfg.get("gps", True)),
                             rvec0=(policy.scal_dim - 4 - (1 if want_surf else 0)
                                    - (1 if want_prate else 0)
                                    if vec_fn is not None else -1))
        print("--mirror: the policy flies the MIRROR IMAGE of the map - "
              + _mirror.describe())
        header_extra["mirror"] = 1
    _pol = cls(policy, HeadPacker(device), device, lidar, core,
               act_every, stack, extra_slot=extra_slot,
               extra_fn=extra_fn, route=route,
               latch_fn=latch_fn, pitch_fixed=pitch_fixed,
               aux=obs_aux, masks=masks, cc_fn=cc_fn,
               keys_hold=keys_hold, ratchet_fn=ratchet_fn, pass_fn=pass_fn,
               vec_fn=vec_fn, mirror=_mirror, surf_fn=surf_fn, prate_fn=prate_fn)
    if keys_hold and cfg.get("keys_hold_spawn_duck"):
        # --keys-hold-spawn-duck: a crouched spawn (a --spawn-states row) holds duck, as in training
        _pol.spawn_duck = True
    if args.spawn_keys:
        # --spawn-keys: a --spawn-states row's episode starts holding the keys its line held
        if not (keys_hold and args.spawn_states):
            raise SystemExit("--spawn-keys needs --spawn-states and a --keys-hold checkpoint")
        _sk_pool = np.load(args.spawn_states)
        _sk = np.asarray(np.load(args.spawn_keys), np.int32)
        if _sk.shape != (len(_sk_pool), 3):
            raise SystemExit(f"--spawn-keys {args.spawn_keys}: shape {_sk.shape}, the "
                             f"--spawn-states pool has {len(_sk_pool)} rows (want (n, 3))")
        _pol.spawn_keys = (np.asarray(_sk_pool["origin"], np.float64), _sk)
        print(f"--spawn-keys {args.spawn_keys}: a spawn holds its row's keys "
              f"({int((_sk != np.asarray(train_fast.keyshold.NEUTRAL)).any(axis=1).sum())} of "
              f"{len(_sk)} rows hold something other than neutral)")
    if locals().get("_psearch") is not None:
        # --plan-search M (--goal-planner primlearn): a scratch core of M envs built like this one,
        # its own fan line, and a fresh greedy wrapper of the SAME executor per simulation
        from surfgym.goalsearch import PrimMCTS, PrimSearch
        _sc = SurfCore(map_path, default_config(
            num_envs=(int(args.plan_scratch) if int(args.plan_scratch) > 0
                      else int(args.plan_mcts_k) if int(args.plan_mcts) > 0
                      else int(args.plan_search)),
            spawn_mode=2, max_episode_ticks=ep_ticks,
            water_fail=1, yaw_jitter_deg=yaw_jitter, sv_maxvelocity=maxvel,
            sv_friction=float(cfg.get("sv_friction") if cfg.get("sv_friction") is not None
                              else 4.0),
            enable_bhop_cap=int(cfg.get("bhop_cap", 1)), enable_stamina=int(cfg.get("stamina", 1)),
            sv_gravity=float(cfg.get("sv_gravity") if cfg.get("sv_gravity") is not None
                             else 800.0),
            yaw_adaptive=1 if cfg.get("yaw_adaptive") else 0,
            yaw_blend=float(cfg.get("yaw_blend") or 1.0),
            side_hold_ticks=int(cfg.get("side_hold") or 0),
            lidar_w=0, lidar_h=0, pitch_rate_max_deg=pitch_rate_core, **_tick_env, **_view_env),
            tick_ms=tick_ms)
        _sc.set_teleport_fail(True)             # eval parity, like the recorded core
        _sc.set_goal_box(zones["end"]["mins"], zones["end"]["maxs"])
        from surfgym.zones import arm_use_radius
        if arm_use_radius(_sc, zones["end"]):
            pass                                # a ZONE_RULE 3 button: the engine's +use test
        elif cfg.get("goal_hull"):
            from surfgym.zones import goal_trigger_model
            _gm = goal_trigger_model(str(_sc.bsp_path), zones["end"])
            if _gm >= 0:
                _sc.set_goal_model(_gm)
        _sl = MultiLine(_sc.num_envs, device=device, **({"offsets": _fan} if _fan else {}))

        # the SAME factory that built the recorded policy - not type(_pol): under --exec-temp /
        # --exec-keys-temp / --exec-view-scale (and a cc family's keys temperature) `cls` is a
        # functools.partial carrying the temperature, and type() dropped it, so every scratch
        # flight sampled at the NATIVE temperature whatever was asked (found 2026-09-27)
        _pcls = cls

        def _mk_pol(_c, _l):
            return _pcls(policy, HeadPacker(device), device, lidar, _c, act_every, stack,
                         extra_slot=extra_slot, extra_fn=extra_fn, route=_l,
                         latch_fn=latch_fn, pitch_fixed=pitch_fixed, aux=obs_aux,
                         masks=masks, cc_fn=cc_fn, keys_hold=keys_hold,
                         ratchet_fn=ratchet_fn, pass_fn=pass_fn, vec_fn=vec_fn,
                         surf_fn=(_new_surf_feed() if want_surf else None),
                         prate_fn=(make_pot_rate_feed(ogf) if want_prate else None))
        if int(args.plan_scratch) > 0:
            # --plan-scratch: the pieces only - the tool that asked flies them itself
            from types import SimpleNamespace as _NS
            _psearch["scratch"] = _NS(core=_sc, line=_sl, make_policy=_mk_pol)
            print(f"scratch core: {_sc.num_envs} envs + fan line + the executor wrapper factory "
                  f"(--plan-scratch)")
        elif int(args.plan_mcts) > 0:
            _psearch["s"] = PrimMCTS(_sc, _sl, _mk_pol, _plp, m=int(args.plan_mcts_k),
                                     sims=int(args.plan_mcts), depth=int(args.plan_mcts_depth),
                                     c_puct=float(args.plan_mcts_c),
                                     time_disc=bool(args.plan_mcts_time),
                                     gamma=float(args.plan_mcts_gamma),
                                     uniform=float(args.plan_mcts_uniform),
                                     reuse=not args.plan_mcts_noreuse,
                                     nov_coef=float(args.plan_mcts_explore), real_policy=_pol,
                                     leaf=str(args.plan_mcts_leaf),
                                     cover=float(args.plan_mcts_cover),
                                     dump=bool(args.plan_mcts_dump),
                                     no_planner=bool(args.plan_mcts_no_planner),
                                     reward=str(args.plan_mcts_reward or ""),
                                     commit=str(args.plan_mcts_commit))
            _psearch["s"].verbose = bool(args.plan_mcts_verbose)
        else:
            _psearch["s"] = PrimSearch(_sc, _sl, _mk_pol, _plp, m=int(args.plan_search),
                                       real_policy=_pol)
        if "s" in _psearch:
            print(_psearch["s"].describe())
    if build_only:
        # build(): this construction, returned instead of recorded (tools/az_worker.py)
        from types import SimpleNamespace
        _L = locals()
        return SimpleNamespace(args=args, ck=ck, cfg=cfg, step=step, map_path=map_path,
                               device=device, tick=TICK, core=core, pool=pool,
                               policy=policy, pol=_pol, planner=_L.get("_plp"),
                               search=(_L.get("_psearch") or {}).get("s"),
                               scratch=(_L.get("_psearch") or {}).get("scratch"),
                               # the map's finish box (a goal-planner checkpoint's zones "end")
                               finish_box=(_L.get("_emn"), _L.get("_emx")),
                               # the recording's own hooks (a ramp checkpoint's windows drive the
                               # target channel through them) and header, for a tool that runs
                               # record_rollout itself (tools/pair_bench.py)
                               on_tick=on_tick, episode_meta=episode_meta,
                               header_extra=header_extra, ep_ticks=ep_ticks,
                               vocab=_L.get("_voc"),
                               # a ramp checkpoint's planner (its eval_windows drive the hooks)
                               ramp_planner=_L.get("_rpl"))
    if int(args.nudge_hold) > 0 or args.nudge_vel is not None:
        if not (cfg.get("view_continuous") or cfg.get("view_absolute")):
            raise SystemExit("--nudge-hold needs a --view-continuous / "
                             "--view-absolute checkpoint (the yaw command "
                             "is a float there; a bin index is not "
                             "offsettable in degrees)")
        _pol = _NudgeView(_pol, core, int(args.nudge_tick),
                          int(args.nudge_hold), float(args.nudge_yaw),
                          act_every, yaw_abs=args.nudge_yaw_abs,
                          vel_rot=args.nudge_vel)
        header_extra["nudge"] = dict(
            tick=int(args.nudge_tick), hold=int(args.nudge_hold),
            yaw=float(args.nudge_yaw),
            yaw_abs=(None if args.nudge_yaw_abs is None
                     else float(args.nudge_yaw_abs)),
            vel=(None if args.nudge_vel is None else float(args.nudge_vel)))
        _what = (f"yaw target HELD at {args.nudge_yaw_abs:+g} deg"
                 if args.nudge_yaw_abs is not None
                 else f"yaw command offset by {args.nudge_yaw:+g} deg")
        if args.nudge_vel is not None:
            _what += f" and the VELOCITY rotated {args.nudge_vel:+g} deg once"
        print(f"WON'T-vs-CAN'T probe: {_what} for {args.nudge_hold} "
              f"decisions from tick {args.nudge_tick} of every episode")
    _vlog = None
    if args.dump_value:
        _vlog = _ValueLog(_pol, core)
        _pol = _vlog
    record_rollout(core, _pol,
                   out, episodes=args.episodes, max_ticks=total_budget,
                   seed=seed, on_tick=on_tick, episode_meta=episode_meta,
                   header_extra=header_extra)
    if _vlog is not None:
        _vp = Path(args.dump_value)
        _vp.parent.mkdir(parents=True, exist_ok=True)
        np.savez(_vp, tick=np.asarray(_vlog.ticks, np.int64),
                 value=np.asarray(_vlog.values, np.float32),
                 episode=np.asarray(_vlog.eps, np.int64))
        print(f"wrote {len(_vlog.ticks)} critic readings -> {_vp}")
    if stall_hook is not None and stall_hook.state["n"]:
        print(f"--eval-stall: {stall_hook.state['n']} episode(s) killed for "
              f"stalling")
    if goal_hooks is not None:
        _gev = goal_hooks[2]
        _md = float(np.mean(_gev["dists"])) if _gev["dists"] else float("nan")
        _mt = (TICK.ticks_to_secs(float(np.mean(_gev["ticks"])))
               if _gev["ticks"] else float("nan"))
        print(f"goals: {_gev['succ']}/{_gev['n']} reached  mean dist "
              f"{_md:,.0f}u  mean time {_mt:.1f}s  [route-mode {args.route_mode}]")
        if args.dump_plans and _gev.get("plan_log") is not None:
            import json as _json
            Path(args.dump_plans).write_text(_json.dumps(
                {"plans": _gev["plan_log"], "tick_ms": float(TICK.ms)}),
                encoding="utf-8")
            print(f"--dump-plans: {len(_gev['plan_log'])} planner call(s) "
                  f"-> {args.dump_plans}")
        if _gev.get("track"):
            # --goal-planner primlearn: how well the executor flew each primitive (1 = on it)
            _tr = _gev["track"]
            print(f"tracking: {len(_tr)} primitives, strict {np.mean([a for a, _ in _tr]):.3f} "
                  f"(time-aligned, sigma 64 u), lenient {np.mean([b for _, b in _tr]):.3f} "
                  f"(nearest point of the path, sigma 256 u)"
                  + (f"  [--plan-override {args.plan_override}]" if args.plan_override else ""))
        if _gev.get("search") and getattr(args, "plan_mcts_dump", None):
            # --plan-mcts-dump: every decision's tree, with the episode and tick it was made at
            with open(args.plan_mcts_dump, "w", encoding="utf-8") as _df:
                json.dump({"ckpt": str(args.ckpt), "map": str(cfg.get("map") or ""),
                           "decisions": [{k: v for k, v in q.items() if k != "scores"}
                                         | {"scores": q.get("scores")}
                                         for q in _gev["search"]]}, _df)
            print(f"mcts dump: {len(_gev['search'])} decisions -> {args.plan_mcts_dump}")
        if _gev.get("search") and getattr(args, "plan_mcts_sil_out", None):
            # --plan-mcts-sil-out: every FINISHED episode's search decisions as one .npz of
            # (planner observation, committed primitive, Monte-Carlo return) in the planner's
            # own units - progress per unit between decisions, the finish bonus at the end,
            # discounted PLAN_GAMMA per primitive (per nominal duration under --plan-smdp) -
            # for a trainer's --plan-sil-ext
            from surfgym.goallearn import PLAN_GAMMA as _PG
            _od = Path(args.plan_mcts_sil_out)
            _od.mkdir(parents=True, exist_ok=True)
            _pp = float(_plp.cfg.get("plan_progress", 1.0))
            _fb = float(_plp.cfg.get("plan_finish_bonus", 10.0))
            _un = float(getattr(_plp, "eval_unit", 1000.0))
            _smdp = int(cfg.get("plan_smdp") or 0)
            _nom = float(_plp.prim.secs) * 1000.0 / float(_plp.tick_ms)
            _stamp = time.strftime("%Y%m%dT%H%M%S")
            _nw = 0
            for _ep in sorted(set(_gev.get("fin_eps") or [])):
                _q = sorted((q for q in _gev["search"] if q["ep"] == _ep and q.get("x") is not None),
                            key=lambda q: q["t"])
                _keep = None
                if getattr(args, "plan_mcts_sil_minq", None) is not None:
                    # the returns are computed over the WHOLE episode; only the confident
                    # decisions are written
                    _keep = [float(q.get("q_best", 0.0)) >= float(args.plan_mcts_sil_minq) * _fb
                             for q in _q]
                if not _q:
                    continue
                _K = len(_q)
                _d = [float(q["d0"]) for q in _q] + [0.0]
                _R = np.zeros(_K, np.float64)
                for _k in range(_K - 1, -1, -1):
                    _r = _pp * (_d[_k] - _d[_k + 1]) / _un + (_fb if _k == _K - 1 else 0.0)
                    if _k == _K - 1:
                        _R[_k] = _r
                    else:
                        _g = (_PG ** ((_q[_k + 1]["t"] - _q[_k]["t"]) / _nom) if _smdp else _PG)
                        _R[_k] = _r + _g * _R[_k + 1]
                import os as _os
                _fn = _od / f"{_stamp}_{_os.getpid()}_{_ep:03d}.npz"
                _tmp = _fn.with_suffix(".tmp.npz")
                _sel = (np.arange(_K) if _keep is None
                        else np.flatnonzero(np.asarray(_keep, bool)))
                if not len(_sel):
                    continue
                np.savez(_tmp, x=np.asarray([_q[i]["x"] for i in _sel], np.float32),
                         u=np.asarray([_q[i]["u"] for i in _sel], np.float32),
                         R=_R[_sel].astype(np.float32))
                _os.replace(_tmp, _fn)
                _nw += 1
            print(f"mcts sil-out: {_nw} finished episode(s) -> {_od}")
        if _gev.get("search"):
            # --plan-search: how often the simulated best differed from the planner's greedy
            # choice (candidate 0), and how many candidates died / finished in simulation
            _sr = _gev["search"]
            print(f"search: {len(_sr)} decisions, the greedy candidate kept "
                  f"{sum(1 for q in _sr if q['best'] == 0)}, "
                  f"{sum(q['died'] for q in _sr)} of {len(_sr) * len(_sr[0]['scores'])} "
                  f"candidates died in simulation, {sum(q['finished'] for q in _sr)} finished")
            _S = (_psearch or {}).get("s") if locals().get("_psearch") is not None else None
            if _S is not None and hasattr(_S, "depth_hist"):
                # --plan-mcts: the trees, and how true the simulation stayed
                _pe = _gev.get("pred_err") or []
                _pk = _gev.get("pred_kind") or []
                print(f"mcts: {_S.expansions} expansions ({_S.sims} simulated primitives) over "
                      f"{len(_sr)} decisions ({_S.reused} on a reused subtree, "
                      f"{_S.widened} widenings); tree depth "
                      f"per decision (primitives): "
                      + ", ".join(f"{d}: {int(c)}" for d, c in sorted(_S.depth_hist.items()))
                      + f"; {_S.tree_fin} finishes seen below the root")
                if _pk:
                    _agree = sum(1 for a, b in _pk if a == b)
                    print(f"mcts fidelity: the committed primitive's simulated ending (alive / "
                          f"died / finish) matched the real one {_agree}/{len(_pk)}"
                          + (f"; alive closes: real end vs simulated end median "
                             f"{np.median(_pe):.0f} u, p90 {np.percentile(_pe, 90):.0f} u "
                             f"(n {len(_pe)})" if _pe else ""))
                    _mm = {}
                    for a, b in _pk:
                        if a != b:
                            _mm[f"{a}->{b}"] = _mm.get(f"{a}->{b}", 0) + 1
                    if _mm:
                        print("mcts fidelity mismatches (simulated->real): "
                              + ", ".join(f"{k} {v}" for k, v in sorted(_mm.items())))
        if "plans" in _gev:
            # --goal-planner learned / vocab: what the planner did
            # (--goal-planner primlearn's primitives have no shape index and no wall count)
            print(f"{str(cfg.get('goal_planner'))} planner: "
                  f"{_gev['plans']} plans"
                  + (f" ({len(set(_gev['shapes']))} distinct shapes)"
                     if "shapes" in _gev else "")
                  + f", {_gev['complete']}/{_gev['closed']} closed plans "
                  f"completed"
                  + (f", {_gev['wall']} chosen through a wall" if "wall" in _gev else "")
                  + (f" (solid), {_gev['void']} ending below the kill "
                     f"ceiling" if "void" in _gev else "")
                  + (f"; chosen hindsight/perturbed/uninformed "
                     f"{'/'.join(str(x) for x in _gev['src'])}, "
                     f"{float(np.mean(_gev['ncand'])):.1f} candidates per "
                     f"choice" if _gev.get("ncand") else ""))
    if dump is not None:
        if dump["cur"]:            # budget ran out mid-episode: keep the tail
            dump["eps"].append(np.array(dump["cur"],
                                        dtype=dump["eps"][0].dtype
                                        if dump["eps"] else None))
        np.savez(args.dump_states,
                 **{f"ep_{i:04d}": e for i, e in enumerate(dump["eps"])})
        print(f"dumped {len(dump['eps'])} episode state arrays "
              f"({sum(len(e) for e in dump['eps']):,} ticks) -> "
              f"{args.dump_states}")
    kind = "stochastic" if args.stochastic else "greedy"
    print(f"recorded {args.episodes} {kind} episode(s) at step {step:,} -> {out}")


if __name__ == "__main__":
    main()
