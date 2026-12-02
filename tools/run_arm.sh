#!/bin/bash
# run_arm.sh - THE launcher for every rented research arm. Runs ON THE BOX.
#
#   bash tools/run_arm.sh <run-name> [extra trainer flags ...]
#
#   bash tools/run_arm.sh xCTL                       # the baseline, verbatim
#   bash tools/run_arm.sh xROUTE --route maps/surf_src_cannonball.route.npz
#
# CLAUDE.md rule 4: all runs start from this script, an arm is a SMALL EDIT
# (here: extra flags appended). Nothing is hand-typed, because a hand-typed
# line that "worked" all session is missing half its flags the first time
# there is no checkpoint behind it - which is how Round 17 lost two runs.
#
# What it guarantees before anything trains:
#   * the base checkpoint is THE stuck checkpoint, by md5, not by filename;
#   * the config inside that checkpoint still matches the pinned baseline,
#     so an arm can never silently be measured against a different control;
#   * the run is alive with output afterwards, or this exits 1.
#
# Then it starts the trainer detached and prints the pid, so ssh dropping
# does not take the run with it.
#
# VIEW=abs|delta|bins - the ACTION SPACE of every run that starts from
# nothing here (the SCRATCH and MULTIMAP branches). Default abs, user-set
# 2026-09-06 (CLAUDE.md section 2):
#   abs    --view-continuous --view-absolute velocity: absolute continuous
#          view targets in the velocity frame (docs/contyaw.md). From
#          scratch it reaches the 97k kill-floor gate in 0.75-1.5B steps on
#          three seeds and three card types, against ~3B for the bins and
#          >7.7B for per-tick deltas, and the 88.8% wall in 1.75-5.5B steps,
#          which the other two never reached. Needs the ABI-9 core (build.sh
#          on this branch).
#   delta  --view-continuous: continuous per-tick deltas (a control arm)
#   bins   nothing: the 15x7 categorical heads (the pre-2026-09-06 space)
# The RESUME branch passes NO view flag: the trainer restores the mode a
# checkpoint carries (view_continuous / view_absolute) and refuses a
# mismatch, so a resumed checkpoint keeps whatever mode it was trained with.
#
# KEYS=hold|off and POT=norm|abs|rel|logabs|off - the SCRATCH branch's other
# two defaults, user-set 2026-09-09 ("this combination seems to work good,
# let's make it default", CLAUDE.md). SCRATCH ONLY, and that is not style:
# both change TENSOR SHAPES, so neither can ever reach a warm resume.
#   KEYS=hold  --keys-hold: fwd/side/duck are HELD STATE with a "keep" bin,
#              NVEC 15,7,3,3,2,2 -> 15,7,4,4,2,3 (the ACTION HEAD's width)
#   KEYS=off   the engine-frame keys, re-decided every decision (opt-out)
#   POT=norm   --obs-potential norm --obs-potential-curtain: the race
#              potential as a SECOND image channel, per-frame standardised,
#              with the finish curtain sampled analytically. in_ch 1 -> 2
#              (the conv trunk's first layer). The curtain rides with the
#              channel - it is part of what was measured and costs nothing
#              measurable - so POT=off removes BOTH flags, which it must:
#              --obs-potential-curtain alone is a hard error in the trainer
#   POT=off    depth only, in_ch 1 (opt-out)
# Turn one off when an arm's own flag is incompatible: --keys-hold is
# refused with --chunk / --mask-forward-air / --jump-cooldown / --yaw-cond /
# --bc-file, and --obs-potential is refused with --goals, --surf-mask,
# --pinhole, --normals, --frame-stack and --race-dist euclid.
# The MULTIMAP branch deliberately does NOT take them: those maps are not
# the map this was measured on, and a per-episode goal field is not one
# map-wide potential.
# Trailing flags still reach the trainer verbatim after the view flags, e.g.
#   SCRATCH=1 bash tools/run_arm.sh cyCC --curiosity-cond
# for the T-conditioned family of docs/curiosity_cond.md (its control is the
# same line without the flag).
set -euo pipefail

RUN="${1:?usage: run_arm.sh <run-name> [extra trainer flags ...]}"
shift || true

# PYTHON=<interpreter>: on this Windows box Git Bash resolves `python3` to the
# Microsoft Store stub (prints "Python" and exits), so a local launch passes
# PYTHON=python; the boxes keep the python3 default.
PY="${PYTHON:-python3}"

CKPT="${CKPT:-runs_ckpt.pt}"
# md5 of runs/sOBSR2/ckpt_latest.pt @ step 3,782,737,920 - the stuck agent:
# gets most of the way down the map, then fails for want of exploration.
EXPECT_MD5="${EXPECT_MD5:-1ba1fd2936af3ae1ad3608e3cd6b1e9e}"
# ~1 hour on a single 3090 (measured: 0.75-0.9e9 steps/h on this config,
# minus eval overhead). CLAUDE.md rule 2: one hour per ablation.
BUDGET="${BUDGET:-800000000}"
# 96 iterations at 2048x128x3 = 75,497,472 steps, ~5.7 min on a 3090. The
# baseline grid is 150,208,512; every second eval here lands within one
# iteration (0.5%) of a baseline point, and the finer cadence is what makes
# the "stationary for 10 minutes = failed" rule observable at all.
RECORD_EVERY="${RECORD_EVERY:-75e6}"
EVAL_EPS="${EVAL_EPS:-9}"

VIEW="${VIEW:-abs}"
# CLAUDE.md section 0 (user, 2026-09-13): HUMAN DEMOS NEVER TRAIN THE AGENT.
# A demo window / spine / BC set / route line is supervised learning. The
# flags below are refused unless SELF_STATES=1 declares the file was built
# from the POLICY'S OWN recordings (its greedy line, its reservoir, a self
# line); a record-derived file is never declared, and the ledger entry names
# the recording the states came from.
for _a in "$@"; do
  case "$_a" in
    --demo-file|--demo-file=*|--bc-file|--bc-file=*|--route-file|--route-file=*|--route|--route=*|--race-arc|--race-arc=*|--goal-route|--goal-route=*|--spawn-states|--spawn-states=*)
      if [ "${SELF_STATES:-0}" != "1" ]; then
        echo "!! $_a refused: human demos never enter RL training (CLAUDE.md section 0)." >&2
        echo "!! If this file was built from the POLICY'S OWN recordings, launch with SELF_STATES=1" >&2
        echo "!! and name the source recording in the ledger. A record-derived file is never allowed." >&2
        exit 3
      fi;;
  esac
done
# CLAUDE.md section 0b (user, 2026-09-14): UNITFARMER IS A BENCHMARK, NOT THE
# GOAL - NO MAP-SPECIFIC METHODS. The dip-speed bonus pays speed inside THIS
# map's pit; it is an analysis instrument, never a recipe component. Refused
# unless MAP_TUNED=1 declares an ANALYSIS arm (ledger-labelled, never a
# result, never resumed, never a base for a window).
for _a in "$@"; do
  case "$_a" in
    --dip-speed-coef|--dip-speed-coef=*|--dip-speed-cap|--dip-speed-cap=*|--dip-speed-margin|--dip-speed-margin=*)
      if [ "${MAP_TUNED:-0}" != "1" ]; then
        echo "!! $_a refused: a map-specific reward term is an ad-hoc method (CLAUDE.md section 0b)." >&2
        echo "!! UNITFARMER IS A BENCHMARK, NOT THE GOAL. The recipe must be generic: same flags," >&2
        echo "!! same constants on every map. MAP_TUNED=1 declares an ANALYSIS arm only." >&2
        exit 3
      fi;;
  esac
done
case "$VIEW" in
  abs)   VIEW_ARGS=(--view-continuous --view-absolute velocity)
         VIEW_DESC="absolute continuous view targets, velocity frame (the default)" ;;
  delta) VIEW_ARGS=(--view-continuous)
         VIEW_DESC="continuous per-tick view deltas (opt-out)" ;;
  bins)  VIEW_ARGS=()
         VIEW_DESC="the 15x7 discrete view bins (opt-out)" ;;
  *)     echo "!! VIEW must be abs, delta or bins (got '$VIEW')"; exit 1 ;;
esac

# KEYS / POT - the SCRATCH branch's shape-changing defaults (see the header).
# Used by the SCRATCH branch ONLY: the RESUME branch must keep restoring the
# checkpoint's own config, or every existing checkpoint stops resuming.
KEYS="${KEYS:-hold}"
case "$KEYS" in
  hold) KEYS_ARGS=(--keys-hold)
        KEYS_DESC="the movement keys as HELD STATE, +1 keep bin (the default)" ;;
  off)  KEYS_ARGS=()
        KEYS_DESC="engine-frame keys, re-decided every decision (opt-out)" ;;
  *)    echo "!! KEYS must be hold or off (got '$KEYS')"; exit 1 ;;
esac

POT="${POT:-norm}"
case "$POT" in
  off)  POT_ARGS=()
        POT_DESC="depth only, in_ch 1 (opt-out)" ;;
  norm|abs|rel|logabs)
        POT_ARGS=(--obs-potential "$POT" --obs-potential-curtain)
        POT_DESC="the race potential as a 2nd channel ($POT) + finish curtain, in_ch 2" ;;
  *)    echo "!! POT must be norm, abs, rel, logabs or off (got '$POT')"; exit 1 ;;
esac

cd "$(dirname "$0")/.."

# AZ_WORKERS (the PRIMLEARN branch's search workers) means nothing to any other branch
if [ "${AZ_WORKERS:-0}" != "0" ] && [ "${PRIMLEARN:-0}" != "1" ]; then
  echo "!! AZ_WORKERS searches for the learned primitive planner: it needs PRIMLEARN=1"; exit 1
fi

# MULTIMAP=<n_gpus>: the multi-map DDP arm. FROM SCRATCH, because none of
# these maps has ever been trained and the stuck checkpoint is a cannonball
# artifact - so, exactly like the SCRATCH branch below, the COMPLETE argument
# set has to live here. A resumed run restores --respawn-frac and --int-coef
# from its checkpoint; a scratch run restores nothing, which is how Round 17
# lost two runs to a hand-typed line that looked fine all session.
#
#   MAPS=maps/a.bsp,maps/b.bsp GOAL_CELLS=48,48 MULTIMAP=2 \
#       bash tools/run_arm.sh mmSMOKE
#
# MAPS and GOAL_CELLS come verbatim out of tools/stage_maps.py's manifest -
# it prints both. GOAL_CELLS is per map on purpose: 21 of the 110 usable maps
# TUNNEL at cell 48 and must keep 32, and a single global value either wastes
# 3.3x of bake and RAM on the 89 that are fine or ships a nonsense field for
# the 21 that are not.
#
# --envs is the GLOBAL fleet and is split TWICE - world_size, then maps - so
# it must be a multiple of n_gpus * n_maps. The trainer refuses otherwise
# rather than truncating a slot behind its own logs.
#
# MULTIMAP=1 is a SINGLE-GPU multi-map run: no torchrun, no warm-caches
# pre-pass (one process bakes any missing cache inline, exactly like the
# single-map trainer). Same argument set as the DDP branch.
#
# HELDOUT_MAPS=maps/x.bsp,maps/y.bsp HELDOUT_CELLS=48,48 adds EVAL-ONLY maps
# (--heldout-maps): evaluated at every eval, never trained on, their own
# race/heldout_*.<tag> columns and traj_<step>_<tag>.jsonl. That is the
# generalisation probe - a policy that learned surfing makes progress on a
# map it has never seen; a map-memoriser does not. HELDOUT_CELLS is the
# goal cell each held-out field was BAKED at (pool_args.py rule), one per map.
if [ -n "${MULTIMAP:-}" ]; then
  NGPU="$MULTIMAP"
  MAPS="${MAPS:?MULTIMAP needs MAPS=maps/a.bsp,maps/b.bsp (pool_args.py prints it)}"
  GOAL_CELLS="${GOAL_CELLS:?MULTIMAP needs GOAL_CELLS=48,48,... one per map}"
  NMAPS=$(awk -F, '{print NF}' <<<"$MAPS")
  ENVS="${ENVS:-16000}"
  if [ $(( ENVS % (NGPU * NMAPS) )) -ne 0 ]; then
    echo "!! --envs $ENVS is not a multiple of ${NGPU} ranks x ${NMAPS} maps"
    exit 1
  fi
  echo "== MULTIMAP: $NMAPS maps x $NGPU ranks, $ENVS global envs"
  echo "   view: $VIEW - $VIEW_DESC"
  echo "   $(( ENVS / NGPU )) envs/rank, $(( ENVS / NGPU / NMAPS )) envs/slot"
  HELD=()
  if [ -n "${HELDOUT_MAPS:-}" ]; then
    HELD=(--heldout-maps "$HELDOUT_MAPS")
    if [ -n "${HELDOUT_CELLS:-}" ]; then
      HELD+=(--heldout-goal-cell "$HELDOUT_CELLS")
    fi
    echo "   held-out (EVAL-ONLY, never trained): $HELDOUT_MAPS"
  fi
  mkdir -p runs
  LOG="runs/${RUN}_launch.txt"
  # Deviations from the pinned scratch baseline, all forced and all stated:
  #   --maps/--goal-cell         the point of the arm
  #   --act-every 4              the from-scratch baseline since 2026-08-24
  #                              (1.22x throughput for 0.92x sample
  #                              efficiency = ~1.16x per wall-clock hour).
  #                              gamma is NOT adjusted: it is per physics
  #                              tick and the trainer raises it to act_every
  #                              itself, so the 20 s horizon is unmoved.
  #   --n-steps 32               round 21's optimum, and large --envs forces
  #                              small T for VRAM anyway - the two agree.
  #                              CAVEAT: --n-steps counts DECISIONS, so at
  #                              act_every 4 that optimum is 128 physics
  #                              ticks of GAE window rather than the 96 it
  #                              was measured at. It does not transfer
  #                              unchanged and has not been re-measured here
  #   --ep-ticks 6000            these routes are 12.9k-39.6k u, a third of
  #                              cannonball's 198k; 12000 ticks would leave
  #                              most of an episode as a dead agent waiting
  #                              out the stall-kill. ep_ticks is still ONE
  #                              number for the whole fleet (mapfleet.py).
  #   no --obs-reward            same as the scratch baseline, and it drops
  #                              the known truncation-bootstrap bug with it
  ARGS=(--maps "$MAPS" --goal-cell "$GOAL_CELLS"
        --reward race --envs "$ENVS" --spawn platform
        --lidar-w 64 --lidar-h 32 --lidar-cell 32
        --lidar-range 11500 --lidar-near 2000
        --emb 512 --hidden 448
        --act-every 4 --pitch-rate 1.33 --teleport-fail
        --lr 3e-4 --gamma 0.9995 --gae 0.95 --clip 0.2 --vf 0.5 --ent 0.005
        --n-steps 32 --epochs 4 --minibatches 16
        --ep-ticks 6000 --time-pen 0.005
        --success-bonus 50 --finish-k 0 --stall-secs 15
        --race-dist geodesic --maxvel 4000 --train-stride 1 --yaw-adaptive
        --respawn-frac 0.9 --respawn-margin 10 --respawn-reservoir 100000
        --int-coef 0.25 --int-view 8 --int-speed 3
        --steps "${BUDGET_MM:-3e9}" --ckpt-every 1e9
        --record-every "${RECORD_EVERY_MM:-150e6}"
        --eval-eps "${EVAL_EPS_MM:-3}" --eval-greedy-only
        ${VIEW_ARGS[@]+"${VIEW_ARGS[@]}"}
        ${HELD[@]+"${HELD[@]}"} "$@")
  if [ "$NGPU" = "1" ]; then
    echo "== launch (single process: one GPU, no torchrun)"
    echo "   $PY -u python/train_fast.py --run $RUN ${ARGS[*]}"
    nohup $PY -u python/train_fast.py --run "$RUN" "${ARGS[@]}" \
        > "$LOG" 2>&1 < /dev/null &
  else
    echo "== launch (ddp_launch.sh warms the caches once, then torchrun x$NGPU)"
    echo "   bash tools/ddp_launch.sh $NGPU $RUN ${ARGS[*]}"
    nohup bash tools/ddp_launch.sh "$NGPU" "$RUN" "${ARGS[@]}" \
        > "$LOG" 2>&1 < /dev/null &
  fi
  PID=$!
  disown "$PID" 2>/dev/null || true
  echo "$PID" > "runs/${RUN}.pid"
  echo "   pid $PID   log $LOG"
  if [ "$NGPU" = "1" ]; then
    echo "== liveness (300s: the iteration-1 eval of every map runs before the first step line)"
  else
    echo "== liveness (300s: the warm-caches pass runs before torchrun)"
  fi
  for _ in $(seq 60); do
    sleep 5
    if ! kill -0 "$PID" 2>/dev/null; then
      echo "!! launcher exited during startup. Log tail:"; tail -30 "$LOG"; exit 1
    fi
    if grep -qE "^step " "$LOG" 2>/dev/null; then break; fi
  done
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "!! not running. Log tail:"; tail -30 "$LOG"; exit 1
  fi
  echo "== ALIVE pid $PID"
  echo "== record gate: this run is not launched until its first ckpt_latest.pt RECORDS (user rule: every button works on every run)"
  if ! $PY tools/record_gate.py "$RUN" --pid "$PID" --wait-secs 900; then
    echo "!! record gate FAILED: the run is stopped and does not count as launched"
    exit 1
  fi
  grep -E "^step |^race\[|^  slot |^heldout\[|AGGREGATE|HELD-OUT|warm-caches" "$LOG" | head -24 || true
  exit 0
fi

# PRIMLEARN=1: the learned primitive planner (--goal-planner primlearn), its
# RECIPE pinned here - every recipe run before 2026-09-25 was hand-typed
# (adversarial review 1.7), the exact failure this launcher exists for. It
# resumes STEP 1's executor (CKPT, default runs/prim1_b025/ckpt_0501219328.pt:
# the executor trained on uniform primitives, no planner in it) on MAP with a
# fresh planner, as a continuation (the md5 / pinned-baseline gates do not
# apply; the record gate does). RECIPE picks the flag set, the SAME on every map:
#   v1 = what passed edgeflow blue025 / blue050 from step 1 (refund shaping,
#        episodic coverage 0.3, Go-Explore returns, 30 s episodes, no tick-level
#        novelty);
#   v2 = v1 + the review's objective fixes (the squashed action's entropy, an
#        SMDP discount by primitive duration, the time cap as a bootstrapped
#        truncation, progress in route units, the map-start decision always the
#        planner's) and a 120 s cap in place of 30 s (stall kill equally inert).
#   PYTHON=python PRIMLEARN=1 RECIPE=v2 MAP=maps_pool/surf_edgeflow_blue050.bsp \
#     BUDGET=1500000000 bash tools/run_arm.sh rec2_b050
# AZ_WORKERS=N (with a trailing --plan-az COEF): N tools/az_worker.py search workers beside the
# trainer - MCTS from the run's own checkpoint, one target per search into runs/<run>/az, which
# the planner's update fits (AlphaZero-style expert iteration). CPU; AZ_ARGS passes worker flags
# (e.g. AZ_ARGS="--sims 16 --k 6"). Started once the record gate has passed; pids in
# runs/<run>.az_pids, logs runs/<run>_az<i>.txt; each exits when the trainer does.
if [ "${PRIMLEARN:-0}" = "1" ]; then
  RECIPE="${RECIPE:-v1}"
  MAP="${MAP:?PRIMLEARN needs MAP=path/to/the/map.bsp}"
  PL_V1=(--goal-planner primlearn --plan-shaping refund --plan-cover 0.3
         --plan-return 1 --int-coef 0 --ckpt-every 250e6)
  case "$RECIPE" in
    v1) PL_ARGS=(--map "$MAP" "${PL_V1[@]}" --ep-secs 30) ;;
    # v2 names its cap: without --ep-secs the step-1 checkpoint's own 4 s episodes
    # (ep_ticks 400, one primitive each) would be restored; --stall-secs = the cap
    # keeps the stall kill inert, as it is under v1 (30 / 30)
    v2) PL_ARGS=(--map "$MAP" "${PL_V1[@]}" --plan-ent-squash 1 --plan-smdp 1
                 --plan-cap bootstrap --plan-units route --plan-uniform-start 0
                 --ep-secs 120 --stall-secs 120) ;;
    *)  echo "!! RECIPE must be v1 or v2 (got '$RECIPE')"; exit 1 ;;
  esac
  echo "== PRIMLEARN recipe $RECIPE on $MAP: ${PL_ARGS[*]}"
  set -- "${PL_ARGS[@]}" "$@"
  # the global CKPT default (runs_ckpt.pt, the stuck cannonball agent) was set above;
  # unless the caller named one, this branch resumes step 1's executor
  if [ "$CKPT" = "runs_ckpt.pt" ]; then CKPT=runs/prim1_b025/ckpt_0501219328.pt; fi
  ARM_RESUME=1
  # the recipe runs' eval cadence (100M), so a v1 / v2 pair is step-matched with them
  RECORD_EVERY="${PL_RECORD_EVERY:-100e6}"
  AZ_N="${AZ_WORKERS:-0}"
  case "$AZ_N" in ''|*[!0-9]*) echo "!! AZ_WORKERS must be a count (got '$AZ_N')"; exit 1;; esac
  if [ "$AZ_N" != "0" ]; then
    case " $* " in
      *" --plan-az "*|*" --plan-az="*) ;;
      *) echo "!! WARNING: AZ_WORKERS=$AZ_N without --plan-az COEF - unless the checkpoint carries it, the trainer never reads the targets" ;;
    esac
  fi
fi

# SCRATCH=1: train FROM SCRATCH instead of resuming the stuck checkpoint
# (user-set baseline, 2026-08-23: cannonball, 64x32 depth, NO --obs-reward,
# from scratch, one hour per ablation).
#
# A scratch run restores NOTHING from a checkpoint, so the complete argument
# set has to be here. That is not defensive style, it is the exact failure
# that lost two runs in Round 17: a hand-typed line silently missing
# --respawn-frac and --int-coef looks fine on every resumed run and only
# breaks the first time there is no checkpoint behind it.
#
# The values are the pinned baseline above, MINUS --obs-reward. Deliberate
# deviations from that dict, both user-set: obs_reward is off, and the run
# starts from nothing. respawn_margin stays at the pinned 10.0 rather than
# the 2.0 that Round 18 found better, because these are hyperparameter
# ablations and the only thing that matters is that it is IDENTICAL across
# arms - changing it here would confound every comparison with a second
# treatment.
#
# SCRATCH=1 MAPS=maps/a.bsp,maps/b.bsp,... (mm/s0, 2026-11-16): the SAME scratch
# base with --maps in place of --map - ONE shared policy over several maps, the
# recipe's tokens trailing as always (box.py launch --multimap writes the
# recipe's --envs and per-map --maxvel from config "multimap"). This is not
# the MULTIMAP branch above, whose base is an older pool recipe (--n-steps 32,
# --ep-ticks 6000, no held-key bins, no potential channel). Without MAPS this branch
# passes exactly the tokens it always did. The liveness window is the MULTIMAP
# branch's 300 s: every map's iteration-1 eval runs before the first step line.
# DRY_RUN=1 prints the trainer's command line and exits (the launcher's test).
#
# SCRATCH=1 MAPS=... RANKS=N (mm/ddp, 2026-11-17): the same line on N GPUs, MAP-SHARDED
# (--ddp-maps shard): rank r trains maps r, r+N, r+2N, ... of the MAPS order, --envs stays the
# GLOBAL fleet (envs/maps per map, as on one GPU), and tools/ddp_launch.sh warms every map's
# caches once single-process, then runs torchrun x N with the per-rank thread sizing (it
# passes --run-name itself). runs/<run>.pid is ddp_launch.sh's pid, which execs torchrun: its
# death is the run's, and its SIGTERM stops every rank and the ranks' searches. RANKS unset or
# 1 = exactly the single-process launch above.
if [ "${SCRATCH:-0}" = "1" ]; then
  echo "== SCRATCH: training from nothing (no checkpoint, no md5 gate)"
  echo "   view: $VIEW - $VIEW_DESC"
  echo "   keys: $KEYS - $KEYS_DESC"
  echo "   pot:  $POT - $POT_DESC"
  RANKS="${RANKS:-1}"
  case "$RANKS" in
    ''|*[!0-9]*|0) echo "!! RANKS must be a rank count >= 1 (got '$RANKS')"; exit 1 ;;
  esac
  if [ -n "${MAPS:-}" ]; then
    MAP_ARGS=(--maps "$MAPS")
    LIVE_N=60
    echo "   maps: $MAPS (one shared policy; MAP is ignored)"
  else
    if [ "$RANKS" != "1" ]; then
      echo "!! RANKS=$RANKS shards the MAPS list over the ranks (--ddp-maps shard): give MAPS"
      exit 1
    fi
    MAP="${MAP:-maps/surf_src_cannonball.bsp}"
    MAP_ARGS=(--map "$MAP")
    LIVE_N=18
  fi
  RUN_ARGS=(--run "$RUN")
  if [ "$RANKS" != "1" ]; then
    # ddp_launch.sh passes --run-name itself (torchrun prefix-matches --run); the warm-caches
    # pass runs before torchrun, so the liveness window doubles
    RUN_ARGS=(--ddp-maps shard)
    LIVE_N=$((LIVE_N * 2))
    _NM=$(awk -F, '{print NF}' <<<"$MAPS")
    if [ "$_NM" -lt "$RANKS" ]; then
      echo "!! RANKS=$RANKS ranks for $_NM maps: every rank needs a map"; exit 1
    fi
    echo "   ranks: $RANKS (map-sharded DDP: rank r trains maps r, r+$RANKS, ... of MAPS)"
  fi
  mkdir -p runs
  LOG="runs/${RUN}_launch.txt"
  ARGS=("${MAP_ARGS[@]}" "${RUN_ARGS[@]}" --reward race --envs 2048 --spawn platform
        --lidar-w 64 --lidar-h 32 --lidar-cell 32
        --lidar-range 11500 --lidar-near 2000
        --emb 512 --hidden 448
        --act-every 4 --pitch-rate 1.33 --teleport-fail
        --lr 3e-4 --gamma 0.9995 --gae 0.95 --clip 0.2 --vf 0.5 --ent 0.005
        --n-steps 128 --epochs 4 --minibatches 16
        --ep-ticks 12000 --time-pen 0.005
        --success-bonus 50 --finish-k 0 --stall-secs 15
        --race-dist geodesic --maxvel 4000 --train-stride 1 --yaw-adaptive
        --respawn-frac 0.9 --respawn-margin 10 --respawn-reservoir 100000
        --int-coef 0.25 --int-view 8 --int-speed 3
        --steps "$BUDGET" --ckpt-every 1e9
        --record-every "$RECORD_EVERY" --eval-eps "$EVAL_EPS"
        --eval-greedy-only ${VIEW_ARGS[@]+"${VIEW_ARGS[@]}"}
        ${KEYS_ARGS[@]+"${KEYS_ARGS[@]}"} ${POT_ARGS[@]+"${POT_ARGS[@]}"} "$@")
  echo "== launch"
  if [ "$RANKS" = "1" ]; then
    echo "   $PY -u python/train_fast.py ${ARGS[*]}"
  else
    echo "   bash tools/ddp_launch.sh $RANKS $RUN ${ARGS[*]}"
  fi
  echo "   budget $BUDGET steps from zero   log $LOG"
  if [ "${DRY_RUN:-0}" = "1" ]; then
    if [ "$RANKS" != "1" ]; then echo "DRY_RUN_RANKS $RANKS"; fi
    printf 'DRY_RUN_ARG %s\n' "${ARGS[@]}"
    exit 0
  fi
  if [ "$RANKS" = "1" ]; then
    nohup $PY -u python/train_fast.py "${ARGS[@]}" > "$LOG" 2>&1 < /dev/null &
  else
    PYTHON="$PY" nohup bash tools/ddp_launch.sh "$RANKS" "$RUN" "${ARGS[@]}" \
        > "$LOG" 2>&1 < /dev/null &
  fi
  PID=$!
  disown "$PID" 2>/dev/null || true
  echo "$PID" > "runs/${RUN}.pid"
  echo "   pid $PID"
  echo "== liveness ($((LIVE_N * 5))s)"
  for _ in $(seq "$LIVE_N"); do
    sleep 5
    if ! kill -0 "$PID" 2>/dev/null; then
      echo "!! trainer exited during startup. Log tail:"; tail -25 "$LOG"; exit 1
    fi
    if grep -qE "^step " "$LOG" 2>/dev/null; then break; fi
  done
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "!! trainer is not running. Log tail:"; tail -25 "$LOG"; exit 1
  fi
  echo "== ALIVE pid $PID"
  echo "== record gate: this run is not launched until its first ckpt_latest.pt RECORDS (user rule: every button works on every run)"
  # RANKS > 1: the gate's recordings go to the card with the most free memory (RECORD_GPU,
  # surfgym/gpupick.py) - the ranks' cards hold different maps; set RECORD_GPU to override
  # 2400 s: a big map's goal field under new options (--race-kill-aware / --race-wall-edges) is
  # baked inside the trainer before its first checkpoint (2026-12-02)
  GATE_WAIT=${GATE_WAIT:-2400}
  if [ "$RANKS" != "1" ]; then
    export RECORD_GPU="${RECORD_GPU:-free}"
    GATE_WAIT=1800     # the warm-caches pass and every rank's compile come first
  fi
  if ! $PY tools/record_gate.py "$RUN" --pid "$PID" --wait-secs "$GATE_WAIT"; then
    echo "!! record gate FAILED: the run is stopped and does not count as launched"
    exit 1
  fi
  grep -E "^step |reservoir d:|^race:" "$LOG" | head -6 || true
  exit 0
fi

# ARM_RESUME=1: continuing an arm's OWN checkpoint rather than starting from
# the stuck one. Both gates below exist to stop an arm being silently measured
# against the wrong control; neither applies to a continuation, whose ckpt has
# the arm's own md5 and the arm's own (deliberately changed) config. Loud, and
# it must be stated in the ledger entry.
if [ "${ARM_RESUME:-0}" = "1" ]; then
  echo "== ARM_RESUME: skipping the md5 and pinned-baseline gates"
  echo "   this is a CONTINUATION of $CKPT, not a fresh arm off the stuck ckpt"
  EXPECT_MD5=""
  SKIP_CFG_GUARD=1
fi

echo "== base checkpoint"
test -f "$CKPT" || { echo "!! no checkpoint at $CKPT"; exit 1; }
GOT=$(md5sum "$CKPT" | cut -d' ' -f1)
if [ -n "$EXPECT_MD5" ] && [ "$GOT" != "$EXPECT_MD5" ]; then
  echo "!! $CKPT md5 $GOT != the stuck checkpoint $EXPECT_MD5"
  echo "!! every arm is compared against a baseline measured from THAT one."
  echo "!! (set EXPECT_MD5= to override, and say so in the ledger)"
  exit 1
fi
echo "   $CKPT $GOT  (stuck checkpoint, verified)"
echo "== record gate (pre-launch): the source checkpoint must record before compile time is spent"
if [ "${DRY_RUN:-0}" = "1" ]; then
  # DRY_RUN=1 (the launcher's test): nothing is recorded and nothing is started
  echo "   DRY_RUN: skipped"
elif ! $PY tools/record_gate.py "$RUN" --ckpt "$CKPT" --modes greedy --timeout "${GATE_TIMEOUT:-1800}"; then
  # --timeout: the pre-launch recording is the FIRST thing on a fresh box to need the map's goal
  # field, and a cache baked under an older rule (seed rule 2, 2026-12-01) is rebuilt right here:
  # surf_src_yellow / surf_src_forsaken spent their whole 420 s default in the slab occupancy and
  # the wavefront (2026-12-02). The trainer then reuses the cache this recording wrote.
  echo "!! record gate FAILED on $CKPT: not launching"
  exit 1
fi

# the step handoff file, as a path BOTH this shell and the python it calls
# resolve: under Git Bash /tmp is NOT C:\tmp, so a Windows python writing
# '/tmp/ck_step' lands on a different file than `cat /tmp/ck_step` reads
# (found by tools/expert_loop.py, the first local user of this branch)
CKF="${CKF:-/tmp/ck_step}"   # (CKF=<path>: the launcher's test keeps off the shared /tmp file)
if command -v cygpath >/dev/null 2>&1; then CKF_PY=$(cygpath -w "$CKF"); else CKF_PY="$CKF"; fi
if [ "${SKIP_CFG_GUARD:-0}" = "1" ]; then
  echo "== baseline config guard SKIPPED (ARM_RESUME)"
  $PY -c "import sys,torch;ck=torch.load(sys.argv[1],map_location='cpu',weights_only=False);open(sys.argv[2],'w').write(str(int(ck['global_step'])));print('   ckpt step',int(ck['global_step']))" "$CKPT" "$CKF_PY"
else
echo "== baseline config guard"
$PY - "$CKPT" "$CKF_PY" <<'PY'
import sys, torch
# Pinned from runs/research/*/run.json - the config every arm inherits. A
# mismatch means the control curve in CLAUDE.md does not apply to this run.
WANT = {"reward": "race", "map": "surf_src_cannonball", "envs": 2048,
        "spawn": "platform", "lr": 3e-4, "lidar_w": 64, "lidar_h": 32,
        "emb": 512, "hidden": 448, "gps": False, "act_every": 3,
        "lidar_cell": 32.0, "time_pen": 0.005, "success_bonus": 50.0,
        "finish_k": 0.0, "train_stride": 1, "obs_reward": True,
        "stall_secs": 15.0, "race_dist": "geodesic", "int_coef": 0.25,
        "int_view": 8, "int_speed": 3, "maxvel": 4000.0,
        "yaw_adaptive": True, "respawn_frac": 0.9, "respawn_margin": 10.0,
        "ep_ticks": 12000, "gamma": 0.9995, "gae": 0.95, "clip": 0.2,
        "ent": 0.005, "vf": 0.5, "epochs": 4}
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
cfg = ck.get("config") or {}
bad = []
for k, v in WANT.items():
    got = cfg.get(k)
    if isinstance(v, float):
        ok = got is not None and abs(float(got) - v) < 1e-9
    else:
        ok = got == v
    if not ok:
        bad.append(f"{k}: ckpt={got!r} baseline={v!r}")
if bad:
    print("!! checkpoint config has drifted from the pinned baseline:")
    for b in bad:
        print("   " + b)
    raise SystemExit(1)
print(f"   config matches the pinned baseline; ckpt step {int(ck['global_step']):,}")
open(sys.argv[2], "w").write(str(int(ck["global_step"])))
PY

fi

CKSTEP=$(cat "$CKF")
# --steps is the ABSOLUTE resumed counter, not a budget
STOP=$((CKSTEP + BUDGET))

mkdir -p runs
LOG="runs/${RUN}_launch.txt"
# RANKS=N (mm/ddp): the resume of a --maps checkpoint on N GPUs, map-sharded (--ddp-maps shard,
# tools/ddp_launch.sh as in the SCRATCH branch); every rank restores its own maps' state by
# tag, so a one-GPU checkpoint moves to N GPUs and a sharded one back to one. RANKS unset or 1
# = the single-process resume, token for token
RANKS="${RANKS:-1}"
case "$RANKS" in
  ''|*[!0-9]*|0) echo "!! RANKS must be a rank count >= 1 (got '$RANKS')"; exit 1 ;;
esac
RUN_ARGS=(--run "$RUN")
LIVE_R=12
if [ "$RANKS" != "1" ]; then
  RUN_ARGS=(--ddp-maps shard)
  LIVE_R=72
  echo "   ranks: $RANKS (map-sharded DDP over the checkpoint's --maps list)"
fi
ARGS=(--ckpt "$CKPT" "${RUN_ARGS[@]}" --steps "$STOP"
      --record-every "$RECORD_EVERY" --eval-eps "$EVAL_EPS"
      --eval-greedy-only --ckpt-every 1e9 "$@")

echo "== launch"
if [ "$RANKS" = "1" ]; then
  echo "   $PY -u python/train_fast.py ${ARGS[*]}"
else
  echo "   bash tools/ddp_launch.sh $RANKS $RUN ${ARGS[*]}"
fi
echo "   budget $BUDGET steps -> stop at $STOP   log $LOG"
echo "   view: whatever $CKPT carries (view_continuous / view_absolute are restored from it; VIEW=$VIEW is ignored on a resume)"
echo "   keys/pot: whatever $CKPT carries (keys_hold / obs_potential / obs_potential_curtain are restored from it; KEYS and POT are ignored on a resume - both change tensor shapes and a checkpoint's head and conv1 cannot be re-read)"
if [ "${DRY_RUN:-0}" = "1" ]; then
  if [ "$RANKS" != "1" ]; then echo "DRY_RUN_RANKS $RANKS"; fi
  printf 'DRY_RUN_ARG %s\n' "${ARGS[@]}"
  exit 0
fi
# nohup + background, NOT setsid: with setsid $! is the setsid wrapper, which
# may or may not still exist a second later, and the liveness check below
# would be testing the wrong pid. nohup alone already survives the ssh
# session ending, which is the property that matters.
if [ "$RANKS" = "1" ]; then
  nohup $PY -u python/train_fast.py "${ARGS[@]}" > "$LOG" 2>&1 < /dev/null &
else
  PYTHON="$PY" nohup bash tools/ddp_launch.sh "$RANKS" "$RUN" "${ARGS[@]}" \
      > "$LOG" 2>&1 < /dev/null &
fi
PID=$!
disown "$PID" 2>/dev/null || true
echo "$PID" > "runs/${RUN}.pid"
echo "   pid $PID"

echo "== liveness ($((LIVE_R * 5))s)"
for _ in $(seq "$LIVE_R"); do
  sleep 5
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "!! trainer exited during startup. Log tail:"
    tail -25 "$LOG"
    exit 1
  fi
  if grep -q "resumed .* at step" "$LOG" 2>/dev/null; then
    break
  fi
done
if ! kill -0 "$PID" 2>/dev/null; then
  echo "!! trainer is not running. Log tail:"; tail -25 "$LOG"; exit 1
fi
echo "== ALIVE pid $PID"
echo "== record gate: this run is not launched until its first ckpt_latest.pt RECORDS (user rule: every button works on every run)"
# 2400 s: a big map's goal field under new options is baked inside the trainer first (2026-12-02)
GATE_WAIT=${GATE_WAIT:-2400}
if [ "$RANKS" != "1" ]; then
  export RECORD_GPU="${RECORD_GPU:-free}"
  GATE_WAIT=1800       # the warm-caches pass and every rank's compile come first
fi
if ! $PY tools/record_gate.py "$RUN" --pid "$PID" --wait-secs "$GATE_WAIT"; then
  echo "!! record gate FAILED: the run is stopped and does not count as launched"
  exit 1
fi
if [ "${AZ_N:-0}" != "0" ]; then
  # PRIMLEARN AZ_WORKERS: the search workers, now that the trainer and its checkpoint are proven
  echo "== AZ_WORKERS=$AZ_N: tools/az_worker.py -> runs/$RUN/az (pids runs/${RUN}.az_pids)"
  : > "runs/${RUN}.az_pids"
  for _i in $(seq "$AZ_N"); do
    nohup $PY -u tools/az_worker.py "runs/$RUN" --worker-id "w$_i" --trainer-pid "$PID" \
        ${AZ_ARGS:-} > "runs/${RUN}_az${_i}.txt" 2>&1 < /dev/null &
    echo "$!" >> "runs/${RUN}.az_pids"
    disown "$!" 2>/dev/null || true
  done
  echo "   pids $(tr '\n' ' ' < "runs/${RUN}.az_pids")"
fi
# --act-hist/--obs-compass print the same kind of warm-start notice --route
# and --priv-critic do (train_fast.widen_for_obs): the arm's first eval is
# the checkpoint's own line only if that notice actually appeared, so it
# belongs in the launcher's first twelve lines like the rest.
grep -E "restored from checkpoint|^route |^obs aux:|--route:|--act-hist |--obs-compass |--priv-critic:|^race:|resumed |reservoir d:" "$LOG" | head -14 || true
echo "== dashboard: python3 tools/dashboard.py --port 8600"
