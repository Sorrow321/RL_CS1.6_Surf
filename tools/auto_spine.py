#!/usr/bin/env python3
"""auto_spine.py - the next curriculum spine from the policy's OWN search (pbr3b4, 2026-10-24).

One step of the search -> curriculum loop that carried surf_princessburglar_b26 from 3.2% to
20.4% in round 2 (autoresearch/NOTES.md, "The method so far"), written down as a rule a trainer
can run by itself (train_fast --auto-spine) instead of an agent choosing cut points by eye:

1. BEAM: tools/beam_tas.py from the TRUE start on the newest weights - N stochastic copies of
   the policy, a greedy floor, the leaders by goal-field d cloned every 25 decisions,
   --save-frontier replays the frontier lineage open-loop into per-tick states.
2. CUT: the line ends at its best d (--cut best, the default; the --gain margin over the
   greedy frontier is what keeps a fatal fall from counting), or (--cut contact) at its best d
   at or before the LAST TICK THE MAP PUSHED BACK (tools/pick_selfline.py's contact_cut). The
   contact trim was the first default and failed on the gate it was built for: the lines that
   pass princessburglar's 20.4% catch make their last contact at the ramp landing (20.40%, level
   with the catch fall) and fly the rest (a U-turn climb to 21.4%) ballistically.
3. GO-EXPLORE when the beam does not beat the greedy frontier by --gain: tools/explore_phase1.py
   --exact-chains rooted at the line's own last --roots-secs seconds before its cut,
   tools/ge_replay.py replays the deepest chain exactly, the chain is spliced onto the line at
   its root and its views are put along the velocity (tools/spine_canon_view.py: the uniform
   explorer's views are arbitrary); then the same CUT.
4. The spine is written only if its end beats --greedy-d (the greedy eval's frontier) by
   --gain; the last stdout line is ``AUTO_SPINE {json}`` either way.

Two later rules (ab/mc, 2026-11-14), both off by default: --mc-envs N runs a no-cull Monte
Carlo stage (mc()) between the tree and the archives, and --archive-bar D holds every archive
line to the end of an archive line whose curriculum failed (archive_ref()).
A third (ab/ff, 2026-11-14), off by default: --failed-fallback ENDS, in a patience search after
the held line failed, lets an archive line that beats the greedy frontier but not the held line's
end be handed back when no other line is, if it ends at least --gain away from every failed
archive end (stepping_stone()).
A fourth (ab/ban, 2026-11-14), off by default: --archive-ban POINTS refuses an archive line
whose chain passes within --archive-ban-r of the END POSITION of an archive line whose curriculum
failed (chain_near()), as a pass AND as a --failed-fallback.
A fifth (ab/v2, 2026-11-14), off by default: --dead-end-ban POINTS refuses a line of ANY stage
(tree, branched beams, Monte Carlo, archives) that ENDS within --archive-ban-r of where a failed
held line of any source ended (end_near()) - the same dead end again -, as a pass and as a
fallback; a finishing line never is one.
A sixth (ab/probe, 2026-11-14), off by default: --end-probe-iters N asks of every candidate line,
of any stage, whether there is a way on from its END (end_probe()): the archive explorer, rooted
at the line's last --end-probe-secs, runs a fixed count of chunks, and the line is handed back
only when the explorer reaches a state the map holds --end-probe-gain deeper than the line's end,
or the finish. A judgment of the end itself, not of the curriculum that failed on it.

No constant here comes from a map: every threshold is a field distance margin, a time, or a
search budget, and the same flags run on any map. No demo or record data enters (CLAUDE.md
sections 0 and 0b): the beam's proposals are the policy's own, the explorer's actions are
uniform.

    python tools/auto_spine.py --ckpt runs/X/ckpt_latest.pt --map maps/M.bsp \\
        --field maps/M.goalc_32.npz --out runs/X/auto/k3 --greedy-d 45500 --beam-ticks 3200

    python tools/auto_spine.py --selftest          # the cut rules on synthetic lines
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))

TICKS_PER_S = 100          # 10 ms; ckpt_tick() replaces it with the checkpoint's own tick


def ckpt_tick(ckpt) -> float:
    """The physics tick (ms) a checkpoint's weights were trained at: its config's realised
    mean tick (``tick_ms_eff``, under --tick-ms-schedule the ramp's current pattern), else
    ``tick_ms``, else 10. beam_tas runs that tick by itself (physics parity); the explorer is
    told it with --tick-ms, rounded to whole ms (explore_phase1's exact-chain rule)."""
    import torch
    try:
        c = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    except Exception:                                    # noqa: BLE001
        return 10.0
    cf = c.get("config") or {}
    for k in ("tick_ms_eff", "tick_ms"):
        if cf.get(k) is not None:
            return float(cf[k])
    return 10.0


def load_field(path):
    from surfgym.goalfield import GoalField
    z = np.load(path, allow_pickle=False)
    return GoalField(z["grid"].astype(np.float32) * float(z["quant"]), z["mins"],
                     float(z["cell"]), float(z["reach_max"]))


def field_d(field, states) -> np.ndarray:
    """d of each state's origin on the field; off-field (the unreachable sentinel) -> inf."""
    o = np.asarray(states["origin"], np.float64).reshape(-1, 3)
    d = np.asarray(field.sample(o), np.float64)
    return np.where(d < field.reach_max - 0.5 * field.cell, d, np.inf)


def contact_cut_states(states, tol: float = 1.0) -> int:
    """The index of the last state the map pushed back on (pick_selfline.contact_cut on the
    states' vertical velocity: between contacts vz falls by one gravity step per tick)."""
    from pick_selfline import contact_cut
    v = np.asarray(states["velocity"], np.float64).reshape(-1, 3)
    rows = np.zeros((len(v), 8))
    rows[:, 4:7] = v
    return int(contact_cut(rows, tol)[0])


def cut_line(states, d, tol: float = 1.0, mode: str = "contact") -> tuple[int, float]:
    """-> (index of the line's end, its d). ``contact``: the best d at or before the last
    contact (a line that ends in a fatal fall ends where the track ended). ``best``: the best d
    anywhere - the --gain margin over the greedy frontier is then what keeps a fall from
    counting; on princessburglar's 20.4% gate the passing lines' last contact IS the ramp
    landing (20.40%, level with the catch fall's 20.41%) and everything that makes them
    passes (the U-turn climb to 21.4%) is ballistic after it (pbr3b4, 2026-10-24)."""
    if len(states) == 0:
        return -1, float("inf")
    if mode == "best":
        e = int(np.argmin(d))
        return e, float(d[e])
    c = contact_cut_states(states, tol)
    e = int(np.argmin(d[:c + 1]))
    return e, float(d[e])


def clean(states):
    out = np.array(states, copy=True)
    out["tick"] = 0
    out["stuck_ticks"] = 0
    return out


def run(cmd, log, timeout):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        try:
            r = subprocess.run([str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT,
                               cwd=str(ROOT), timeout=timeout)
            rc = r.returncode
        except subprocess.TimeoutExpired:
            rc = -9
    print(f"  exit {rc} after {time.time() - t0:.0f}s (log {log})", flush=True)
    return rc


def beam(a, out: Path, branch_tick: int = 0, tag: str = None):
    """beam_tas from the true start; ``branch_tick`` > 0 forks half the population there
    with held VIEW offsets (--branch-at, --branch-view-only: the policy's own keys) for
    --branch-burst-secs, protected --branch-protect generations - a different manoeuvre at the
    place the greedy line commits to its death, which the policy's own narrow proposals
    (a collapsed yaw sigma) never try."""
    tag = tag or ("beam" if branch_tick <= 0 else "beam_br")
    bd = out / tag
    bd.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", ROOT / "tools" / "beam_tas.py", a.ckpt, "--map", a.map,
           "--envs", a.envs, "--resample-every", 25, "--score", "d",
           "--greedy-envs", a.greedy_envs, "--allow-nonfinisher", "--save-frontier",
           "--skip-gate", "--route-file", "none", "--max-ticks", a.beam_ticks,
           "--torch-seed", a.seed, "--log-every", 5, "--out-dir", bd]
    if a.maxvel:
        # the searched map's own cap (a held-out map is not in the checkpoint's maxvel_maps; on a
        # training map it is that entry's value, so the physics is the same)
        cmd += ["--maxvel", a.maxvel]
    if getattr(a, "explorer", "beam") == "mcts":
        # --explorer mcts: the same beam_tas call (checkpoint-faithful core, --save-frontier's
        # exact replay) with the population beam replaced by the MCTS
        cmd += ["--mcts", "--mcts-minutes", f"{float(a.mcts_minutes):g}"]
        extra = str(getattr(a, "mcts_extra", "") or "").split()
        bad = [x for x in extra if x.startswith("--") and not x.startswith("--mcts-")]
        if bad:
            raise SystemExit(f"--mcts-extra takes beam_tas --mcts-* flags only, got {bad}")
        cmd += extra
    if branch_tick > 0:
        cmd += ["--branch-at", f"t{int(branch_tick)}:{int(a.envs) // 2}",
                "--branch-burst", int(round(a.branch_burst_secs * TICKS_PER_S)),
                "--branch-hold", int(round(a.branch_hold_secs * TICKS_PER_S)),
                "--branch-jitter", int(round(a.branch_jitter)),
                "--branch-protect", int(a.branch_protect),
                "--branch-view-only"]
    rc = run(cmd, out / f"{tag}.log", a.timeout)
    f = bd / "beam_frontier.npz"
    if not f.exists():
        return None, {f"{tag}_rc": rc}
    z = np.load(f, allow_pickle=False)
    if "acts" in z.files and "act_every" in z.files:
        KEYS[tag] = keys_from_acts(z["acts"], int(z["act_every"]), len(z["states"]))
    return z["states"], {f"{tag}_rc": rc, f"{tag}_replay_ok": int(z["replay_ok"]),
                         f"{tag}_frontier_d": float(z["frontier_d"]),
                         f"{tag}_frontier_tick": int(z["frontier_tick"]),
                         f"{tag}_finished": int(z["finished"]) if "finished" in z.files else 0}


def mc(a, out: Path, tag: str = "mc"):
    """--mc-envs N: the no-cull Monte Carlo stage (ab/mc, 2026-11-14; the search that found
    unitfarmer2's first pit exit in October, uf2r1b1: beam_tas --elite-frac 1.0 --keys-temp 1.5,
    4,096 rollouts from the true start). N stochastic copies of the policy, the four key heads
    drawn at logits / --mc-keys-temp and the view at its own sigma, with NOTHING culled (the
    elite is the whole population, so every rollout keeps its own lineage); the deepest d any
    of them reached is the frontier and --save-frontier replays that rollout. The tree and the
    beam prune by the field every few decisions, so a line that spends tens of seconds against
    the field before it pays (unitfarmer2: 19-42 s of pit laps, then the climb out) never
    survives them; here it is ranked once, at the end. The line is the policy's own behaviour
    with hotter keys, not an archive chain of uniform actions."""
    bd = out / tag
    bd.mkdir(parents=True, exist_ok=True)
    ticks = int(a.mc_ticks) if int(a.mc_ticks) > 0 else int(a.beam_ticks)
    cmd = [sys.executable, "-u", ROOT / "tools" / "beam_tas.py", a.ckpt, "--map", a.map,
           "--envs", int(a.mc_envs), "--resample-every", 25, "--score", "d",
           "--greedy-envs", a.greedy_envs, "--allow-nonfinisher", "--save-frontier",
           "--skip-gate", "--route-file", "none", "--max-ticks", ticks,
           "--torch-seed", a.seed, "--log-every", 5, "--out-dir", bd,
           "--elite-frac", "1.0", "--keys-temp", f"{float(a.mc_keys_temp):g}"]
    if a.maxvel:
        cmd += ["--maxvel", a.maxvel]
    rc = run(cmd, out / f"{tag}.log", a.timeout)
    f = bd / "beam_frontier.npz"
    if not f.exists():
        return None, {f"{tag}_rc": rc}
    z = np.load(f, allow_pickle=False)
    if "acts" in z.files and "act_every" in z.files:
        KEYS[tag] = keys_from_acts(z["acts"], int(z["act_every"]), len(z["states"]))
    return z["states"], {f"{tag}_rc": rc, f"{tag}_replay_ok": int(z["replay_ok"]),
                         f"{tag}_frontier_d": float(z["frontier_d"]),
                         f"{tag}_frontier_tick": int(z["frontier_tick"]),
                         f"{tag}_finished": int(z["finished"]) if "finished" in z.files else 0}


_PROBE = {}


def flight_fate(map_path, state, tick_ms, maxvel, secs: float):
    """--end-survive-secs: fly ``state`` forward with NEUTRAL keys (no strafe, no jump) under
    the race rule (teleport_fail: any teleport touch fails, as every recipe run trains with)
    until the map pushes back or ``secs`` pass -> "lands" (a contact), "dies" (the episode ends
    as a fail first) or "flying" (still airborne). Physics only, no policy: over the fraction
    of a second a flight lasts, air control moves where it lands, not whether a kill volume
    is in its way."""
    from surfgym.core import SurfCore, default_config
    key = (str(map_path), float(tick_ms), maxvel)
    core = _PROBE.get(key)
    if core is None:
        kw = {} if maxvel is None else {"sv_maxvelocity": float(maxvel)}
        core = SurfCore(str(map_path), default_config(num_envs=1, **kw), tick_ms=float(tick_ms))
        core.set_teleport_fail(True)
        core.reset(0)
        _PROBE[key] = core
    st = clean(np.asarray(state).reshape(-1)[:1])[0]
    # a full reset first: set_state does not clear the episode's push-once triggers and stuck
    # bookkeeping, so on a reused core a flight after one that died read "dies" too
    core.reset(0)
    core.set_state(0, st)
    act = np.zeros((1, 6), np.int32)
    act[0, 2] = act[0, 3] = 1                         # forward / side bins: neutral
    g = float(core.config.phys.sv_gravity)
    vz0 = None
    for _t in range(max(1, int(round(float(secs) * 1000.0 / float(tick_ms))))):
        s = core.get_states()[0]
        vz = float(s["velocity"][2])
        if int(s["onground"]) >= 0:
            return "lands"
        if vz0 is not None and abs((vz - vz0) + g * float(tick_ms) / 1000.0) > 1.5:
            return "lands"                             # the map pushed back (a surf ramp)
        vz0 = vz
        out = core.step(act, None)
        if bool(out[2][0]) or bool(out[3][0]):
            return "dies"
    return "flying"


def fatal_end_cut(a, line, e: int, tag: str, res: dict):
    """--end-survive-secs S: a line whose END is in the air (its last map contact more than a
    decision before it) and whose flight from there ends as a fail within S seconds - the
    deepest d of a rollout that is about to die, e.g. unitfarmer2's Monte Carlo 'exits', which
    touch the teleport over the pit 0.1-0.4 s after their tip - is cut back to its LAST CONTACT,
    the last state the map held. -> the new end index, or None (unchanged)."""
    if float(getattr(a, "end_survive_secs", 0.0) or 0.0) <= 0.0 or e < 2:
        return None
    c = contact_cut_states(line[:e + 1], a.contact_tol)
    if c >= e - int(a.act_every):
        return None                                    # the end is (near) a held state
    fate = flight_fate(a.map, line[e], a.tick, a.maxvel, float(a.end_survive_secs))
    res[f"{tag}_end_flight"] = fate
    if fate != "dies":
        return None
    res.update({f"{tag}_fatal_end": 1, f"{tag}_fatal_cut": int(c)})
    print(f"{tag} line: its end is a flight that dies within {float(a.end_survive_secs):g} s "
          f"(row {e}, last contact {c}): cut back to the last contact", flush=True)
    return int(c)


def probe_verdict(z, field, end_d: float, gain: float, goal: bool = False) -> dict:
    """--end-probe-iters: what an archive ``z`` (explore_phase1 --cell-held: 'state', 'held')
    says about the way on from a line that ends at ``end_d``: its deepest cell, its deepest
    cell the map holds (probe_held_i: that cell's index), and whether that one, or a finish, is
    ``gain`` deeper (probe_way_on)."""
    d = np.asarray(field.sample(np.asarray(z["state"]["origin"], np.float64)), np.float64)
    d[d >= field.reach_max - 0.5 * field.cell] = np.inf
    held = np.asarray(z["held"], bool) if "held" in z.files else np.zeros(len(d), bool)
    dh = np.where(held, d, np.inf)
    hi = int(np.argmin(dh)) if np.isfinite(dh).any() else -1
    best = float(d.min()) if len(d) else float("inf")
    best_h = float(dh[hi]) if hi >= 0 else float("inf")
    return {"probe_cells": int(len(d)), "probe_held_cells": int(held.sum()),
            "probe_best_d": round(best, 1), "probe_held_d": round(best_h, 1),
            "probe_held_i": hi, "probe_end_d": round(float(end_d), 1),
            "probe_goal": int(bool(goal)),
            "probe_way_on": int(bool(goal) or best_h <= float(end_d) - float(gain))}


def end_probe(a, out: Path, line, e: int, tag: str, field) -> dict:
    """--end-probe-iters N: is there a way on from the END of a candidate line? The archive
    explorer of the GE stage (explore_phase1, uniform actions, no policy: the question is the
    map's, not the current policy's) is rooted at --end-probe-roots of the line's states in its
    last --end-probe-secs up to ``e`` and runs exactly N chunks of --end-probe-envs envs (a
    COUNT, so a slow box is not a weaker probe); the line has a way on when the archive holds a
    state the map holds --end-probe-gain (default --gain) deeper than the line's end, or the
    explorer reaches the finish. -> the probe_* fields of probe_verdict and the wall seconds; a
    probe that leaves no archive says so and refuses nothing (probe_way_on 1)."""
    lo = max(0, int(e) - int(round(float(a.end_probe_secs) * TICKS_PER_S)))
    idx = np.unique(np.linspace(lo, int(e), max(2, int(a.end_probe_roots))).round().astype(int))
    gd = out / f"{tag}_probe"
    gd.mkdir(parents=True, exist_ok=True)
    np.save(gd / "roots.npy", clean(line[idx]))
    cmd = [sys.executable, "-u", ROOT / "tools" / "explore_phase1.py", "--map", a.map,
           "--out", gd, "--envs", int(a.end_probe_envs), "--cell", a.ge_cell,
           "--cell-energy", a.ge_energy, "--decisions", 100, "--act-every", a.act_every,
           "--roots-spine", gd / "roots.npy", "--roots-keep-all", "--cell-held",
           "--exact-chains", "--max-iters", int(a.end_probe_iters), "--snapshot-every", 0,
           "--goals", 1,
           "--seed", a.seed]
    if a.maxvel:
        cmd += ["--maxvel", a.maxvel]
    if getattr(a, "pitch_physics", False):
        cmd += ["--pitch-physics"]                       # the policy's physics
    if a.threads:
        cmd += ["--threads", a.threads]
    if int(round(a.tick)) != 10:
        cmd += ["--tick-ms", int(round(a.tick))]          # as the GE stage: whole ms
    if int(a.ge_cell_heading) > 0:
        cmd += ["--cell-heading", int(a.ge_cell_heading)]
    if a.ge_view_follow and str(a.ge_view_follow).lower() != "none":
        cmd += [f"--view-follow={a.ge_view_follow}"]
    gain = float(a.gain if a.end_probe_gain is None else a.end_probe_gain)
    end_d = float(field_d(field, line[int(e):int(e) + 1])[0])
    t0 = time.time()
    rc = run(cmd, out / f"{tag}_probe.log", 3600)
    info = {"probe_rc": rc, "probe_roots": [int(idx.min()), int(idx.max())],
            "probe_gain": gain, "probe_iters": int(a.end_probe_iters),
            "probe_envs": int(a.end_probe_envs)}
    arch = gd / "archive.npz"
    if not arch.exists():
        info.update(probe_err="no archive", probe_way_on=1, probe_end_d=round(end_d, 1))
    else:
        with np.load(arch, allow_pickle=False) as z:
            info.update(probe_verdict(z, field, end_d, gain, (gd / "win_1.spine.npy").exists()))
            if info["probe_held_i"] >= 0:
                np.save(gd / "deepest_held.npy", z["state"][[info["probe_held_i"]]])
        arch.unlink()               # millions of cells: the verdict and its deepest state stay
    info["probe_secs"] = round(time.time() - t0, 1)
    return info


def archive_ref(ref: float, bar=None) -> float:
    """The d an ARCHIVE (Go-Explore) line is measured against: the search's reference, and under
    --archive-bar the deeper of it and the bar - the deepest end of an archive line whose
    curriculum failed. A later archive line must go --gain past where the failed one ended;
    the policy's own lines (tree, beam, Monte Carlo) are not held to it."""
    return float(ref) if bar is None else min(float(ref), float(bar))


def failed_ends(spec) -> list:
    """--failed-fallback 'D1,D2,...' -> [D1, D2, ...]: the end d of every archive line whose
    curriculum failed so far; '-' (or empty) = none (the failed held line was the policy's own)."""
    s = "" if spec is None else str(spec).strip()
    return [] if s in ("", "-") else [float(x) for x in s.split(",") if x.strip()]


def stepping_stone(de: float, greedy_d: float, gain: float, ends) -> bool:
    """--failed-fallback: an archive line that did not pass the reference may still be handed back
    after the held line failed when it beats the GREEDY frontier by --gain and ends at least --gain
    away from every failed archive end - short of a line the curriculum could not learn (the
    all-in's princessburglar searches 2-3: room-to-pit lines at 55,345-55,361 behind a failed
    crossing at 55,107), not the same dead end again (abuf2_all's trough: 28,429-28,714 beside the
    failed 28,599 / 28,937)."""
    return (bool(de < float(greedy_d) - float(gain))
            and all(abs(float(de) - float(f)) >= float(gain) for f in ends))


def ban_points(spec) -> np.ndarray:
    """--archive-ban 'X,Y,Z;X,Y,Z;...' -> (n, 3) float64: the end positions of the archive lines
    whose curriculum failed; '-' (or empty) -> (0, 3)."""
    s = "" if spec is None else str(spec).strip()
    if s in ("", "-"):
        return np.zeros((0, 3), np.float64)
    return np.array([[float(v) for v in p.split(",")] for p in s.split(";") if p.strip()],
                    np.float64).reshape(-1, 3)


def chain_near(origins, pts) -> tuple:
    """--archive-ban: (the smallest distance from any of ``origins`` (n, 3) to any of ``pts``
    (m, 3), the row of ``origins`` it is at); (inf, -1) when either is empty."""
    o = np.asarray(origins, np.float64).reshape(-1, 3)
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    if not len(o) or not len(p):
        return float("inf"), -1
    dd = np.min(np.linalg.norm(o[:, None, :] - p[None, :, :], axis=2), axis=1)
    i = int(np.argmin(dd))
    return float(dd[i]), i


def end_near(end, pts) -> float:
    """--dead-end-ban: the distance from a line's END position ``end`` (3,) to the nearest of
    ``pts`` (m, 3); inf when there is none."""
    return chain_near(np.asarray(end, np.float64).reshape(1, 3), pts)[0]


def beats_greedy(de: float, greedy_d: float, gain: float, finished: bool = False) -> bool:
    """A line beats the greedy frontier when its end is --gain deeper, or when it FINISHES and
    the greedy's median episode does not (greedy_d > 0): within --gain of the goal not even a
    finisher passes ``de < greedy_d - gain`` (uf2r1b1, 2026-10-31: the greedy 177 u from the
    finish, gain 500)."""
    return bool(de < float(greedy_d) - float(gain)) or (bool(finished) and float(greedy_d) > 0.0)


def ref_d(greedy_d, current_d=None) -> float:
    """The d a new line is measured against: the greedy frontier, and under --current-d the
    deeper of it and the end of the line the trainer holds now (None = the frontier alone, as
    before)."""
    return float(greedy_d) if current_d is None else min(float(greedy_d), float(current_d))


# the held keys (fwd, side, duck; engine bins) each line's states were reached with, by line
# tag (beam / beam_br* / ge*): written next to the spine for train_fast --demo-keys, because a
# spine spawn that resets the held keys starts another state than the line's own (round 4)
KEYS: dict = {}
NEUTRAL_KEYS = (1, 1, 0)


def keys_from_acts(acts, k: int, n: int) -> np.ndarray:
    """(n, 3) held keys of a line's n states from its per-DECISION engine action table (k ticks a
    decision): state t was reached under decision (t-1)//k's keys; state 0 holds neutral."""
    acts = np.asarray(acts, np.int64)
    out = np.empty((n, 3), np.int32)
    out[:] = NEUTRAL_KEYS
    for t in range(1, n):
        a = acts[min((t - 1) // int(k), len(acts) - 1)]
        out[t] = (a[2], a[3], a[5])
    return out


def chain_keys(archive, field, n_states: int, cell=None):
    """(n_states - 1, 3) held keys of ge_replay's deepest chain (or of the chain to ``cell``) past
    its root: the per-tick link actions of every cell on the chain (explore_phase1
    --exact-chains), as ge_replay walks it."""
    from ge_replay import chain_to
    z = np.load(archive, allow_pickle=False)
    if cell is None:
        d = np.asarray(field.sample(z["state"]["origin"].astype(np.float64)), np.float64)
        d[d >= field.reach_max - 0.5 * field.cell] = np.inf
        cell = int(np.argmin(d))
    ch = chain_to(z["parent"], int(cell))
    seq = np.concatenate([z["link_acts"][z["link_off"][c]:z["link_off"][c + 1]]
                          for c in ch[1:]]) if len(ch) > 1 else np.zeros((0, 6), np.int64)
    if len(seq) != n_states - 1:
        return None
    return np.asarray(seq[:, [2, 3, 5]], np.int32)


def stall_tick(d, margin: float) -> int:
    """The first tick at which the line came within ``margin`` u of its best d: where it
    stopped making progress (a line that crawls on after a crash keeps its best d for many
    seconds, and roots on that crawl explore a dead end - pbr3b4's first beam hopped on a ledge
    for 15 s after losing 1,000 u/s there)."""
    ok = np.flatnonzero(np.asarray(d) <= float(np.min(d)) + float(margin))
    return int(ok[0]) if len(ok) else int(np.argmin(d))


def boost_stages(spec: str) -> list:
    """--ge-boost '1.0,1.04;1.08,1.12' -> [[1.0, 1.04], [1.08, 1.12]]: the escalation ladder."""
    return [b for _m, b in stage_specs(spec)]


def stage_specs(spec: str) -> list:
    """--ge-boost '1.0,1.04;E1.0,1.04;1.08' -> [('tail', [1.0, 1.04]), ('energy', [1.0, 1.04]),
    ('tail', [1.08])]: a stage prefixed E roots the explorer before the line's largest
    energy losses (energy_roots) instead of in its last --roots-secs before the stall."""
    out = []
    for st in str(spec).split(";"):
        st = st.strip()
        if not st:
            continue
        mode = "tail"
        if st[0] in "Ee":
            mode, st = "energy", st[1:]
        out.append((mode, [float(b) for b in st.split(",") if b.strip()]))
    return out


G_ENERGY = 800.0           # sv_gravity: energy height h = z + |v|^2 / (2 g) (explore_phase1's)


def energy_height(states) -> np.ndarray:
    o = np.asarray(states["origin"], np.float64).reshape(-1, 3)
    v = np.asarray(states["velocity"], np.float64).reshape(-1, 3)
    return o[:, 2] + (v * v).sum(axis=1) / (2.0 * G_ENERGY)


def energy_roots(line, end: int, tps: float, secs: float = 12.0, drops: int = 3,
                 lead: float = 1.0, n: int = 48, win: float = 0.1,
                 gap: float = 0.5) -> tuple[np.ndarray, list]:
    """Root indices just BEFORE the line's largest energy losses (pbr5b2, 2026-10-25).

    A line that crashes keeps going for a while and stalls seconds later where its energy has
    run out (princessburglar's k05: -1,650 u of energy height in crashes over 50-54%, a stall
    at 56.2% under a climb it can no longer make). Roots in its last --roots-secs before the
    stall are all post-crash: no boost the ladder tries gives a slow state back hundreds of u of
    height. Here the roots sit in the ``lead`` seconds before each of the ``drops`` largest
    losses of h over ``win`` seconds in the line's last ``secs`` seconds up to ``end`` (losses
    at least ``gap`` seconds apart), so the explorer searches for a way through each loss with
    the energy the line still had. -> (indices, [(tick, loss), ...])."""
    h = energy_height(line)
    end = int(min(max(end, 1), len(h) - 1))
    w = max(1, int(round(win * tps)))
    lo = max(0, end - int(round(secs * tps)))
    if end - lo <= w:
        return np.unique(np.linspace(lo, end, max(2, n)).round().astype(int)), []
    t = np.arange(lo, end - w + 1)
    dh = h[t + w] - h[t]
    order = t[np.argsort(dh)]
    picked: list = []
    for tt in order:
        if len(picked) >= max(1, drops):
            break
        if h[tt + w] - h[tt] >= 0.0:
            break
        if all(abs(int(tt) - p) >= gap * tps for p in picked):
            picked.append(int(tt))
    if not picked:
        return np.unique(np.linspace(lo, end, max(2, n)).round().astype(int)), []
    # the drop's own tick: the largest single-tick loss inside its window
    marks = []
    for tt in picked:
        seg = np.diff(h[tt:tt + w + 1])
        marks.append(int(tt + int(np.argmin(seg))))
    per = max(2, int(n) // len(marks))
    idx = []
    for m in marks:
        a0 = max(0, m - int(round(lead * tps)))
        idx.append(np.linspace(a0, max(a0, m - 1), per).round().astype(int))
    loss = [(int(m), float(h[m + 1] - h[m]) if m + 1 < len(h) else 0.0) for m in marks]
    return np.unique(np.concatenate(idx)), loss


def tail_roots(end: int, stall: int, tps: float, secs: float, n: int):
    """GE roots for a 'tail' stage -> line indices, or None for the old rule (the --roots-secs
    before the stall). A line that CRAWLS on past its stall (its best d comes long after the first
    tick within --stall-margin of it) dies at its end, not at its stall: then half the roots go in
    the --roots-secs before the stall and half in the --roots-secs before the end (pbr5b2 search 3:
    every stage rooted at 58-61.5% while the line fell at 62.3%, 1.7 s past its 'stall'). A line
    crawls when its last --stall-margin u take more than a quarter of the root window (the first
    threshold, half the window, was 2.0 s at 7.67 ms and missed search 3's 1.7 s)."""
    w = int(round(secs * tps))
    if int(end) - int(stall) <= w // 4:
        return None
    a = np.linspace(max(0, int(stall) - w), int(stall), max(2, int(n) // 2))
    b = np.linspace(max(0, int(end) - w), int(end), max(2, int(n) - int(n) // 2))
    return np.unique(np.concatenate([a, b]).round().astype(int))


def energy_cell(st, parent, depth, line, field, d0: float, lo: float, hi: float,
                gain_min: float, **kw):
    """The energy stage's pick -> (candidate dict or None, number of candidates): of the archive
    cells tools/energy_pick.pick accepts in [lo, hi] % (on the route, not plunging, not slower
    than the line), the DEEPEST with >= ``gain_min`` u more energy height than the line at the
    same progress - energy kept as far as the search kept it (the largest gain alone is often a
    state a few ticks before the place where the line loses its own; pbr5b2's corridor)."""
    from energy_pick import pick
    _best, cands = pick(st, parent, depth, line, field, d0, lo, hi, **kw)
    ok = [c for c in cands if c["gain"] >= float(gain_min)]
    if not ok:
        return None, len(cands)
    return max(ok, key=lambda c: (c["progress"], c["gain"])), len(cands)


def ge_kinds(a) -> list:
    """The archive kinds the Go-Explore stages run, in order: 'held' (--ge-held: the plain
    archive, the line ends at its deepest HELD cell), 'contact' (--ge-cell-contact: only held
    states are archived); [None] = the archive as before. With both switched on every stage
    runs once per kind: a flight longer than one burst needs flight cells as stepping stones
    (princessburglar's pit: the contact archive stopped growing at 5.2k cells, the plain one
    crossed), a long walk beside a void needs an archive the void's air cannot fill (blue200:
    the contact archive reached the goal in 0.85M runs, the plain one not in 4.2M)."""
    return [k for k, f in (("held", "ge_held"), ("contact", "ge_cell_contact"))
            if int(getattr(a, f, 0) or 0)] or [None]


def go_explore(a, out: Path, line, end: int, boosts=None, tag: str = "ge", line_keys=None,
               roots=None, pick=None, kind=None):
    """GE --exact-chains rooted at the line's last --roots-secs before ``end`` (or at the line
    indices ``roots``); the deepest chain (or the chain to the cell ``pick(archive path)``
    returns; None = no chain) replayed and spliced onto the line at its root ->
    (spliced states, info). ``kind``: this stage's archive kind (ge_kinds; None = the first)."""
    kind = ge_kinds(a)[0] if kind is None else kind
    from spine_canon_view import canon_view
    from surfgym.core import STATE_DTYPE
    if roots is not None:
        idx = np.unique(np.asarray(roots, np.int64))
    else:
        lo = max(0, end - int(round(a.roots_secs * TICKS_PER_S)))
        idx = np.unique(np.linspace(lo, end, max(2, int(a.roots_n))).round().astype(int))
    roots = clean(line[idx])
    if boosts is None:
        boosts = boost_stages(a.ge_boost)[0]
    if boosts != [1.0]:
        # --ge-boost: each root also with its velocity scaled (the --respawn-front-perturb
        # rule: the line's own states with more or less energy); the chain's root is matched
        # back to the line by position, so a boosted root splices like any other
        rs = []
        for b in boosts:
            r = np.array(roots, copy=True)
            r["velocity"] = (r["velocity"].astype(np.float64) * b).astype(r["velocity"].dtype)
            rs.append(r)
        roots = np.concatenate(rs)
    gd = out / tag
    gd.mkdir(parents=True, exist_ok=True)
    np.save(gd / "roots.npy", roots)
    cmd = [sys.executable, "-u", ROOT / "tools" / "explore_phase1.py", "--map", a.map,
           "--out", gd, "--envs", a.envs, "--cell", a.ge_cell, "--cell-energy", a.ge_energy,
           "--decisions", 100, "--act-every", a.act_every, "--exact-chains",
           "--roots-spine", gd / "roots.npy", "--max-minutes", a.ge_minutes,
           "--goals", 1, "--seed", a.seed]
    if a.maxvel:
        cmd += ["--maxvel", a.maxvel]
    if getattr(a, "pitch_physics", False):
        # --pitch-physics: the explorer steps the game's view pitch (and explores it); its
        # archive meta carries it, so ge_replay replays the chain under the same physics
        cmd += ["--pitch-physics"]
    if a.threads:
        cmd += ["--threads", a.threads]
    if int(round(a.tick)) != 10:
        # the policy flies another tick (--tick-ms-schedule): so does the explorer, rounded to
        # whole ms (10 = the explorer's default, byte-identical)
        cmd += ["--tick-ms", int(round(a.tick))]
    if len(boosts) > 1 and getattr(a, "ge_keep_all", 1):
        # a boosted copy usually shares its original's 64 u x energy cell and the explorer kept
        # the first root of a key only, so a mixed stage ran unboosted (pbr5b2's GE-H: 144 roots
        # -> 48 cells); explore_phase1 --roots-keep-all gives every root its own cell
        cmd += ["--roots-keep-all"]
    if int(a.ge_cell_heading) > 0:
        # --ge-cell-heading H: the cell key also holds H heading sectors x rising / not (pbr5b2:
        # at princessburglar's 56.6% shaft a state rising up it and one crossing it sideways shared
        # a 64 u x energy cell, the first found kept it, and no stage found the rise until the key
        # split them: H = 1 is that split alone, x2 keys)
        cmd += ["--cell-heading", int(a.ge_cell_heading)]
    if float(getattr(a, "ge_select_energy", 0.0) or 0.0) > 0.0:
        # explore_phase1 --select-energy K: each place's most energetic cell drawn (1 + K) times
        # as often (pbr5b2's gate 19 needs ~300 u more energy height than the line keeps; the
        # explorer's rare fast cells were expanded no more than its slow ones)
        cmd += ["--select-energy", float(a.ge_select_energy)]
    if a.ge_view_follow and str(a.ge_view_follow).lower() != "none":
        # explore_phase1 --view-follow: the explorer's view holds offsets from the velocity
        # heading (the policy's frame), so a chain's held keys mean what they would mean to the
        # policy (round 4: gates 12 and 14 fell to such chains, unboosted)
        cmd += [f"--view-follow={a.ge_view_follow}"]
    if kind == "contact":
        # explore_phase1 --cell-contact: only states the map holds are archived, so the deepest
        # cell handed back is a held state - the trainer's banked frontier and the tree's own
        # hand-back are read the same way, and the air of a fall can never be a line's end
        cmd += ["--cell-contact"]
    if kind == "held":
        # explore_phase1 --cell-held: the archive is the plain one (flight cells stay stepping
        # stones, the search is unchanged) and also says which cells' states the map holds
        cmd += ["--cell-held"]
        if pick is None:
            def pick(arch):
                # the deepest HELD cell: the line handed back never ends in a flight, which is
                # how the trainer's banked frontier and the tree's hand-back are read
                from ge_replay import deepest_cell
                return deepest_cell(np.load(arch, allow_pickle=False), load_field(a.field),
                                    held=True)[0]
    rc = run(cmd, out / f"{tag}.log", a.ge_minutes * 60 + 600)
    info = {"ge_rc": rc, "ge_roots": [int(i) for i in idx], "ge_boost": boosts}
    if kind is not None:
        info["ge_kind"] = kind
    if (gd / "win_1.spine.npy").exists():
        info["ge_goal"] = 1                    # the explorer stopped on a goal hit (--goals 1)
    if not (gd / "archive.npz").exists():
        return None, info
    cell = None
    if pick is not None:
        cell = pick(gd / "archive.npz")
        info["ge_pick"] = cell
        if cell is None:
            return None, info
    rc2 = run([sys.executable, "-u", ROOT / "tools" / "ge_replay.py", "--map", a.map,
               "--archive", gd / "archive.npz", "--field", a.field, "--out", gd / "line.npy"]
              + (["--cell", int(cell)] if cell is not None else []),
              out / f"{tag}_replay.log", 1200)
    info["ge_replay_rc"] = rc2
    if not (gd / "line.npy").exists():
        return None, info
    gl = np.load(gd / "line.npy")
    if gl.dtype != STATE_DTYPE or len(gl) < 2:
        return None, info
    # the chain starts at one of the roots: find it on the line (roots are exact copies)
    ro = np.asarray(gl[0]["origin"], np.float64)
    dist = np.linalg.norm(np.asarray(line["origin"], np.float64) - ro, axis=1)
    j = int(np.argmin(dist))
    vr = float(np.linalg.norm(np.asarray(gl[0]["velocity"], np.float64))
               / max(1e-6, float(np.linalg.norm(np.asarray(line[j]["velocity"], np.float64)))))
    info.update(ge_root_index=j, ge_root_err=float(dist[j]), ge_chain_len=int(len(gl)),
                ge_root_boost=round(vr, 3))
    if dist[j] > 1.0:
        return None, info
    chain, _m = canon_view(gl[1:])
    if line_keys is not None:
        ck = chain_keys(gd / "archive.npz", load_field(a.field), len(gl), cell=cell)
        if ck is not None:
            # the explorer's keys meant what they did relative to ITS view; the chain's views
            # are now along the velocity, so the keys move with them (spine_canon_keys)
            from spine_canon_keys import translate
            v = np.asarray(gl["velocity"][1:], np.float64)
            hd = np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 360.0
            fast = np.hypot(v[:, 0], v[:, 1]) >= 100.0
            ck = ck.copy()
            ck[fast] = translate(ck[fast], np.asarray(gl["yaw"][1:], np.float64)[fast],
                                 hd[fast])
            KEYS[tag] = np.concatenate([np.asarray(line_keys[:j + 1], np.int32),
                                        ck.astype(np.int32)])
    return np.concatenate([np.asarray(line[:j + 1], STATE_DTYPE),
                           np.asarray(chain, STATE_DTYPE)]), info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt")
    ap.add_argument("--map")
    ap.add_argument("--field", help="the goal field the d of every rule is read on (the "
                                     "trainer's shaping field: <map>.goalc_32.npz)")
    ap.add_argument("--out", help="output directory (spine.npy, spine.json, logs)")
    ap.add_argument("--greedy-d", type=float, default=float("inf"),
                    help="the greedy eval's frontier d; a spine must end below it - --gain")
    ap.add_argument("--gain", type=float, default=200.0,
                    help="u of field distance a new spine must beat --greedy-d by")
    ap.add_argument("--beam-ticks", type=int, default=4000, help="beam_tas --max-ticks")
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--greedy-envs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ge-minutes", type=float, default=10.0, help="0 = no GE fallback")
    ap.add_argument("--ge-cell", type=float, default=64.0)
    ap.add_argument("--ge-energy", type=float, default=32.0)
    ap.add_argument("--ge-boost", default="1.0,1.04;1.08;1.12",
                    help="the GE's escalation ladder: ';'-separated stages of comma-separated "
                         "speed factors; every root is tried with its velocity scaled by each "
                         "factor of a stage, and the next stage (--ge-minutes each) runs only "
                         "when one finds no line past the greedy frontier. One factor per stage "
                         "above 1.04: the deepest chain of a mixed stage is the most boosted "
                         "one, and a x1.12 root put a spine out of the greedy line's reach "
                         "(round 3, auto-spine search 3). A stage prefixed E roots the "
                         "explorer just before the line's largest energy losses instead "
                         "(energy_roots; --energy-roots-secs / --energy-drops / --energy-lead). "
                         "Not in the default: its first use (pbr5b2 search 1, princessburglar "
                         "56.6%) was a null - the uniform explorer from pre-crash roots adds its "
                         "own crashes (max energy height at the climb 2,340 vs stage 1's 2,395)")
    ap.add_argument("--energy-roots-secs", type=float, default=12.0,
                    help="E stages: the window before the stall searched for energy losses")
    ap.add_argument("--energy-drops", type=int, default=3,
                    help="E stages: how many of the largest losses get roots")
    ap.add_argument("--energy-lead", type=float, default=1.0,
                    help="E stages: roots over this many seconds before each loss")
    ap.add_argument("--ge-keep-all", type=int, default=1, choices=(0, 1),
                    help="1 = a stage with more than one --ge-boost factor runs explore_phase1 "
                         "--roots-keep-all (every boosted copy its own root cell); 0 = as before")
    ap.add_argument("--energy-gain", type=float, default=0.0,
                    help="G > 0: when no stage finds a deeper line, an ENERGY stage (GE before "
                         "the line's largest energy losses) hands back the line to the deepest "
                         "cell with >= G u more energy height than the line at the same "
                         "progress, marked energy (train_fast --auto-spine-energy); 0 = off")
    ap.add_argument("--energy-boost", default="1.0,1.04",
                    help="the energy stage's speed factors (one stage of --ge-boost's syntax)")
    ap.add_argument("--ge-select-energy", type=float, default=0.0,
                    help="explore_phase1 --select-energy for the Go-Explore stages: each place's "
                         "most energetic cell drawn (1 + K) times as often (0 = off, as before)")
    ap.add_argument("--ge-cell-heading", type=int, default=1,
                    help="explore_phase1 --cell-heading for the Go-Explore stages: H heading "
                         "sectors x rising / not in the cell key (1 = the rising / not split alone; "
                         "0 = the key without it, as before pbr5b2)")
    ap.add_argument("--ge-view-follow", default="-90,-60,-30,-15,0,15,30,60,90",
                    help="explore_phase1 --view-follow offsets (deg from the velocity heading) for "
                         "the Go-Explore stages; 'none' = the uniform yaw-rate explorer")
    ap.add_argument("--ge-cell-contact", type=int, default=0, choices=(0, 1),
                    help="1 = the Go-Explore stages run explore_phase1 --cell-contact (only "
                         "states the map holds are archived) and a stage's line ENDS at its "
                         "chain's deepest cell, a held state, instead of at the best raw d of "
                         "its ticks; 0 = as before. With --ge-held 1 as well every stage runs "
                         "once per archive kind, the held one first (ge_kinds)")
    ap.add_argument("--ge-held", type=int, default=0, choices=(0, 1),
                    help="1 = the Go-Explore stages run explore_phase1 --cell-held (the plain "
                         "archive, plus which cells' states the map holds) and a stage's line "
                         "is the chain to the deepest HELD cell, ending there: flight cells are "
                         "stepping stones, never a line's end; 0 = as before")
    ap.add_argument("--current-d", type=float, default=None,
                    help="the end d of the line the trainer holds now: a new line must end "
                         "below min(--greedy-d, this) - --gain. A beam / tree line that only "
                         "beats --greedy-d is kept as the fallback and the Go-Explore stages get "
                         "their turn first. Absent = --greedy-d alone, as before")
    ap.add_argument("--mc-envs", type=int, default=0,
                    help="> 0: when the tree / beam line does not pass the reference, a no-cull "
                         "Monte Carlo stage (mc(): this many rollouts of the policy from the "
                         "true start, beam_tas --elite-frac 1.0 --keys-temp --mc-keys-temp) runs "
                         "BEFORE the Go-Explore stages; its line passes like the tree's, or "
                         "becomes the fallback when it is the deeper of the two. 0 = no stage, "
                         "as before")
    ap.add_argument("--mc-keys-temp", type=float, default=1.5,
                    help="--mc-envs: the key heads' sampling temperature (logits / T)")
    ap.add_argument("--mc-ticks", type=int, default=0,
                    help="--mc-envs: the rollouts' length in ticks (0 = --beam-ticks)")
    ap.add_argument("--end-survive-secs", type=float, default=0.0,
                    help="> 0: a tree / beam / Monte Carlo line whose END is in the air and whose "
                         "flight from there (neutral keys, the race rule's teleport fail) ends "
                         "as a fail within this many seconds is cut back to its last map contact "
                         "(fatal_end_cut): the search never hands back the tip of a rollout that "
                         "is about to die. 0 = off, as before")
    ap.add_argument("--end-probe-iters", type=int, default=0,
                    help="> 0: before a candidate line of ANY stage is handed back (as a pass, a "
                         "fallback or a stepping stone), the archive explorer rooted at its last "
                         "--end-probe-secs runs exactly this many chunks of --end-probe-envs envs "
                         "(end_probe); the line is refused unless the explorer reaches a state "
                         "the map holds --end-probe-gain deeper than the line's end, or the "
                         "finish - a line into a floor with no way on. A finishing line is never "
                         "probed. 0 = off, as before")
    ap.add_argument("--end-probe-envs", type=int, default=2048,
                    help="--end-probe-iters: envs per chunk (its own, so --envs does not change "
                         "the probe's count)")
    ap.add_argument("--end-probe-secs", type=float, default=2.0,
                    help="--end-probe-iters: the probe's roots span the line's last this many "
                         "seconds up to its end")
    ap.add_argument("--end-probe-roots", type=int, default=16,
                    help="--end-probe-iters: that many of the line's states, evenly spaced")
    ap.add_argument("--end-probe-gain", type=float, default=None,
                    help="--end-probe-iters: how much deeper than the line's end (field u) the "
                         "explorer must reach (default --gain)")
    ap.add_argument("--archive-bar", type=float, default=None,
                    help="the deepest end d of an ARCHIVE line whose curriculum failed (the "
                         "trainer's --auto-spine-archive-bar): a Go-Explore line must end below "
                         "min(the reference, this) - --gain; the policy's own lines are not held "
                         "to it. Absent = as before")
    ap.add_argument("--archive-ban", default=None, metavar="POINTS",
                    help="the END POSITIONS of the archive lines whose curriculum failed, "
                         "'X,Y,Z;X,Y,Z' (the trainer's --auto-spine-archive-ban): an archive line "
                         "whose chain (from its root on) passes within --archive-ban-r of one of "
                         "them is refused, as a pass and as a --failed-fallback; the policy's own "
                         "lines are not. Absent = as before")
    ap.add_argument("--archive-ban-r", type=float, default=128.0,
                    help="--archive-ban / --dead-end-ban: the radius (u), one constant on every "
                         "map (2 archive cells of 64 u)")
    ap.add_argument("--dead-end-ban", default=None, metavar="POINTS",
                    help="where held lines of ANY source ended whose curriculum failed and the "
                         "greedy has not reached, 'X,Y,Z;X,Y,Z' (the trainer's "
                         "--auto-spine-dead-end-ban): a line of any stage whose END lies within "
                         "--archive-ban-r of one is refused, as a pass and as a fallback (a "
                         "finishing line never is). Absent = as before")
    ap.add_argument("--failed-fallback", default=None, metavar="ENDS",
                    help="a PATIENCE search after the held line failed (the trainer's "
                         "--auto-spine-failed-fallback): ENDS = the end d of every failed archive "
                         "line, comma-separated ('-' = none). When no line passes and neither the "
                         "tree nor the Monte Carlo line is a fallback, the deepest ARCHIVE line "
                         "that beats --greedy-d by --gain and ends at least --gain away from every "
                         "failed end is handed back (stepping_stone()). Absent = as before")
    ap.add_argument("--roots-secs", type=float, default=4.0,
                    help="Go-Explore roots: the line's last seconds before it stalls")
    ap.add_argument("--stall-margin", type=float, default=500.0,
                    help="the line stalls where it first comes within this many u of its "
                         "best d")
    ap.add_argument("--roots-n", type=int, default=48)
    ap.add_argument("--act-every", type=int, default=4)
    ap.add_argument("--maxvel", type=float, default=None)
    ap.add_argument("--pitch-physics", action="store_true",
                    help="the checkpoint trains with the game's view pitch (train_fast "
                         "--pitch-physics): the explorer stages step it too (beam_tas reads it "
                         "from the checkpoint itself)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=1800.0, help="beam_tas wall cap (s)")
    ap.add_argument("--contact-tol", type=float, default=1.0)
    ap.add_argument("--cut", choices=["best", "contact"], default="best",
                    help="where a line ends: its best d (the --gain margin guards against a "
                         "fall), or the best d at or before its last map contact")
    ap.add_argument("--branch-tick", type=int, default=0,
                    help="> 0: when the plain beam falls short, a second beam forks half its "
                         "population at this tick (the greedy line's commitment point)")
    ap.add_argument("--branch-extra-secs", default="1,2",
                    help="comma list: further branched beams forking this many seconds before "
                         "--branch-tick (each ~20 s on a 5080), the deepest line kept")
    ap.add_argument("--branch-energy", type=int, default=2,
                    help="when the beams above fall short: further branched beams forking "
                         "--branch-energy-lead s before each of the N largest energy losses of "
                         "the plain beam line in its last --energy-roots-secs before its stall "
                         "(0 = none; each ~20-40 s)")
    ap.add_argument("--branch-energy-lead", type=float, default=0.5)
    ap.add_argument("--branch-burst-secs", type=float, default=2.0)
    ap.add_argument("--branch-hold-secs", type=float, default=0.5)
    ap.add_argument("--branch-jitter", type=int, default=45,
                    help="deg: the held view offset is U(-J, J) around the policy's own aim")
    ap.add_argument("--branch-protect", type=int, default=3)
    ap.add_argument("--explorer", choices=["beam", "mcts"], default="beam",
                    help="the search's explore step: beam (beam_tas's population beam, then "
                         "the branched beams; the default, as before) or mcts (beam_tas --mcts: "
                         "policy-prior PUCT over macro-actions rooted on the policy's greedy "
                         "line, tools/mcts_search.py; no branched beams)")
    ap.add_argument("--mcts-minutes", type=float, default=8.0,
                    help="--explorer mcts: the search's wall-clock budget")
    ap.add_argument("--mcts-extra", default="",
                    help="--explorer mcts: further beam_tas --mcts-* flags as one string")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    for k in ("ckpt", "map", "field", "out"):
        if getattr(a, k) is None:
            ap.error(f"--{k} is required")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    global TICKS_PER_S
    a.tick = ckpt_tick(a.ckpt)
    TICKS_PER_S = 1000.0 / a.tick
    if int(round(a.tick)) != 10:
        print(f"checkpoint tick {a.tick:.4f} ms: the beam runs it (physics parity), the explorer "
              f"{int(round(a.tick))} ms; seconds convert at {TICKS_PER_S:.2f} ticks/s", flush=True)
    field = load_field(a.field)
    res = {"greedy_d": a.greedy_d, "gain": a.gain, "spine": None}
    ref = ref_d(a.greedy_d, a.current_d)
    if a.current_d is not None:
        res.update(current_d=float(a.current_d), ref_d=ref)
    line, info = beam(a, out)
    line_tag = "beam"
    res.update(info)
    best_src = fallback = None
    arch_cands = []        # --failed-fallback: archive lines that did not pass, (src, line, d)
    ban = ban_points(a.archive_ban)
    if len(ban):
        res.update(archive_ban=[[round(float(v), 1) for v in p] for p in ban],
                   archive_ban_r=float(a.archive_ban_r))
    dead = ban_points(a.dead_end_ban)
    if len(dead):
        res.update(dead_end_ban=[[round(float(v), 1) for v in p] for p in dead],
                   archive_ban_r=float(a.archive_ban_r))

    def _dead_end(tag, end_state, fin):
        """--dead-end-ban: a line that ENDS within --archive-ban-r of where a failed held line
        ended is the same dead end again - refused (a finishing line never is)."""
        if not len(dead) or fin:
            return False
        dist = end_near(end_state["origin"], dead)
        res[f"{tag}_dead_end_dist"] = round(dist, 1)
        if dist < float(a.archive_ban_r):
            res[f"{tag}_dead_end"] = 1
            print(f"{tag} line: it ends {dist:,.0f} u from where a failed line ended (radius "
                  f"{float(a.archive_ban_r):g}): the same dead end - refused", flush=True)
            return True
        return False
    probed = {}

    def _way_on(tag, ln, e_, fin):
        """--end-probe-iters: is there a way on from this candidate's end (end_probe)? Always
        yes with the probe off and for a finishing line; each stage's line is probed once, and
        only when it would be handed back."""
        if int(a.end_probe_iters) <= 0 or fin:
            return True
        if tag not in probed:
            pi = end_probe(a, out, ln, e_, tag, field)
            res.update({f"{tag}_{k}": v for k, v in pi.items()})
            probed[tag] = bool(pi["probe_way_on"])
            print(f"{tag} line: the probe from its last {float(a.end_probe_secs):g} s "
                  f"({pi['probe_iters']} chunks x {pi['probe_envs']} envs, "
                  f"{pi['probe_secs']:.0f} s) reached " + (
                      "the FINISH" if pi.get("probe_goal") else
                      f"a held d {pi.get('probe_held_d', float('inf')):,.0f}") +
                  f" from its end {pi['probe_end_d']:,.0f}: " + (
                      "a way on" if probed[tag] else
                      f"no way on ({pi['probe_gain']:g} u deeper needed) - refused"),
                  flush=True)
        return probed[tag]
    if line is not None and len(line):
        d = field_d(field, line)
        fin = bool(info.get("beam_finished"))
        # a FINISHING line is kept whole, to its pre-finish state: the cut rules are for lines
        # that end in a fall
        e, de = (len(line) - 1, float(d[-1])) if fin else cut_line(line, d, a.contact_tol, a.cut)
        _fc = None if fin else fatal_end_cut(a, line, e, "beam", res)
        if _fc is not None:
            e, de = _fc, float(d[_fc])
        res.update(beam_len=int(len(line)), beam_end=e, beam_end_d=de,
                   beam_best_d=float(d.min()))
        print(f"beam line: {len(line)} states, best d {d.min():,.0f}, "
              + ("FINISHES - kept whole, " if fin else
                 f"cut at {e} (last contact {contact_cut_states(line, a.contact_tol)}) ")
              + f"d {de:,.0f}; greedy frontier {a.greedy_d:,.0f}"
              + ("" if a.current_d is None else f"; current line's end {a.current_d:,.0f}"),
              flush=True)
        if _dead_end("beam", line[e], fin):
            pass
        elif beats_greedy(de, ref, a.gain, fin):
            if _way_on("beam", line, e, fin):
                best_src = ("beam", line[:e + 1], de)
        elif a.current_d is not None and beats_greedy(de, a.greedy_d, a.gain, fin):
            # --current-d: past the greedy frontier but not past the line the trainer holds.
            # The stages below get their turn first; this line is handed back if they find none
            if _way_on("beam", line, e, fin):
                fallback = ("beam", line[:e + 1], de)
                print(f"the line beats the greedy frontier but not the current line's end "
                      f"({de:,.0f} against {ref:,.0f} - {a.gain:g}): kept as the fallback",
                      flush=True)
        # branched beams: the fork at --branch-tick and --branch-extra-secs earlier (a fork AT
        # the commitment point only perturbs what is already decided; each beam costs ~20 s)
        forks = [] if (a.branch_tick <= 0 or a.explorer == "mcts") else [a.branch_tick] + [
            int(a.branch_tick - float(x) * TICKS_PER_S) for x in
            str(a.branch_extra_secs).split(",") if x.strip()]
        forks = [f for f in forks if f > 0]
        if best_src is None and int(a.branch_energy) > 0 and a.explorer != "mcts":
            # energy-anchored forks (pbr5b2): the population also branches --branch-energy-lead
            # s before each of the plain line's --branch-energy largest energy losses before its
            # stall - the policy's own proposals through each crash; a variant that keeps its
            # speed is ahead when the protection ends, and the depth ranking keeps it
            nb = len(forks)
            _ri, losses = energy_roots(line, min(e, stall_tick(d, a.stall_margin)), TICKS_PER_S,
                                       a.energy_roots_secs, int(a.branch_energy),
                                       a.energy_lead, 2)
            for t, _dh in sorted(losses, key=lambda x: x[1]):          # the largest loss first
                ft = int(t - a.branch_energy_lead * TICKS_PER_S)
                if ft > 0 and all(abs(ft - f) >= 0.5 * TICKS_PER_S for f in forks):
                    forks.append(ft)
            res.update(energy_forks=[int(f) for f in forks[nb:]],
                       energy_fork_losses=[[int(t), round(dh, 1)] for t, dh in losses])
            if len(forks) > nb:
                print("energy forks: " + ", ".join(
                    f"tick {f}" for f in forks[nb:]) + " (before the losses " + ", ".join(
                    f"{dh:,.0f} u at {t}" for t, dh in losses) + ")", flush=True)
        for k, ft in enumerate(forks):
            if best_src is not None:
                break
            tag = "beam_br" if k == 0 else f"beam_br{k + 1}"
            bl, bi = beam(a, out, ft, tag=tag)
            res.update(bi)
            if bl is None or not len(bl):
                continue
            bd_ = field_d(field, bl)
            bfin = bool(bi.get(f"{tag}_finished"))
            be, bde = ((len(bl) - 1, float(bd_[-1])) if bfin
                       else cut_line(bl, bd_, a.contact_tol, a.cut))
            _fc = None if bfin else fatal_end_cut(a, bl, be, tag, res)
            if _fc is not None:
                be, bde = _fc, float(bd_[_fc])
            pre = "br" if k == 0 else f"br{k + 1}"
            res.update({f"{pre}_len": int(len(bl)), f"{pre}_end": be, f"{pre}_end_d": bde,
                        f"{pre}_best_d": float(bd_.min()), f"{pre}_fork": int(ft)})
            print(f"branched beam line (fork at tick {ft}): {len(bl)} states, "
                  f"best d {bd_.min():,.0f}, " + ("FINISHES, " if bfin else f"cut at {be} ")
                  + f"d {bde:,.0f}", flush=True)
            if _dead_end(pre, bl[be], bfin):
                continue
            if beats_greedy(bde, ref, a.gain, bfin):
                if not _way_on(pre, bl, be, bfin):
                    continue                          # nor the archives' root line, as above
                best_src = (tag, bl[:be + 1], bde)
            elif bde < de:
                line, d, e, de = bl, bd_, be, bde     # GE roots on the deepest line
                line_tag = tag
        if best_src is None and int(a.mc_envs) > 0:
            # --mc-envs: the no-cull Monte Carlo stage, after the tree and before the archives.
            # Its line passes like the tree's; one that only beats the greedy frontier replaces
            # the fallback when it is the deeper of the two (the archives still go first). The
            # Go-Explore roots stay on the tree's line
            ml, mi = mc(a, out)
            res.update(mi)
            if ml is not None and len(ml):
                md_ = field_d(field, ml)
                mfin = bool(mi.get("mc_finished"))
                me, mde = ((len(ml) - 1, float(md_[-1])) if mfin
                           else cut_line(ml, md_, a.contact_tol, a.cut))
                _fc = None if mfin else fatal_end_cut(a, ml, me, "mc", res)
                if _fc is not None:
                    me, mde = _fc, float(md_[_fc])
                res.update(mc_len=int(len(ml)), mc_end=me, mc_end_d=mde,
                           mc_best_d=float(md_.min()))
                print(f"Monte Carlo line: {len(ml)} states, best d {md_.min():,.0f}, "
                      + ("FINISHES - kept whole, " if mfin else f"cut at {me} ")
                      + f"d {mde:,.0f}", flush=True)
                if _dead_end("mc", ml[me], mfin):
                    pass
                elif beats_greedy(mde, ref, a.gain, mfin):
                    if _way_on("mc", ml, me, mfin):
                        best_src = ("mc", ml[:me + 1], mde)
                elif a.current_d is not None and beats_greedy(mde, a.greedy_d, a.gain, mfin):
                    if fallback is None or mde < fallback[2]:
                        if _way_on("mc", ml, me, mfin):
                            fallback = ("mc", ml[:me + 1], mde)
                            print(f"the Monte Carlo line beats the greedy frontier but not the "
                                  f"current line's end ({mde:,.0f} against {ref:,.0f} - "
                                  f"{a.gain:g}): kept as the fallback", flush=True)
                    else:
                        print(f"the Monte Carlo line beats the greedy frontier, the fallback "
                              f"({fallback[0]}) is deeper: kept", flush=True)
        gref = archive_ref(ref, a.archive_bar)
        if a.archive_bar is not None:
            res.update(archive_bar=float(a.archive_bar), archive_ref=gref)
        if best_src is None and a.ge_minutes > 0 and a.current_d is not None \
                and gref - a.gain <= 0:
            print(f"no Go-Explore stage: nothing can end below {gref:,.0f} - {a.gain:g}",
                  flush=True)
        elif best_src is None and a.ge_minutes > 0:
            st = min(e, stall_tick(d, a.stall_margin))
            res.update(beam_stall=st)
            # the escalation ladder: a stage's speed factors only if the previous stage found
            # no line past the greedy frontier. The boost buys the uniform explorer the energy
            # its random actions waste; the trained policy has flown the route it found with
            # its own (round 3: gate 8's chain needed x1.04, the greedy passed unboosted)
            for k, ((mode, boosts), kind) in enumerate(
                    (sp, kd) for sp in stage_specs(a.ge_boost) for kd in ge_kinds(a)):
                tag = "ge" if k == 0 else f"ge{k + 1}"
                kw = {} if kind is None else {"kind": kind}
                if mode == "tail":
                    tr = tail_roots(e, st, TICKS_PER_S, a.roots_secs, a.roots_n)
                    if tr is not None:
                        kw["roots"] = tr
                        res.update({f"{tag}_tail_roots": [int(tr.min()), int(tr.max())]})
                        print(f"GE stage {k + 1}: the line crawls {(e - st) / TICKS_PER_S:.1f} s past its "
                              f"stall (tick {st}) to its end ({e}): roots before both", flush=True)
                if mode == "energy":
                    # roots before the line's largest energy losses (the line's own states
                    # with the energy it still had), not in its last seconds before the stall
                    ridx, losses = energy_roots(line, st, TICKS_PER_S, a.energy_roots_secs,
                                                a.energy_drops, a.energy_lead, a.roots_n)
                    kw["roots"] = ridx
                    res.update({f"{tag}_energy_losses": [[t, round(dh, 1)] for t, dh in losses]})
                    print(f"GE stage {k + 1}: energy roots before the losses "
                          + ", ".join(f"{dh:,.0f} u at tick {t}" for t, dh in losses)
                          + f" ({len(ridx)} roots)", flush=True)
                gl, gi = go_explore(a, out, line, st, boosts=boosts, tag=tag,
                                    line_keys=KEYS.get(line_tag), **kw)
                res.update({(kk if k == 0 else f"{tag}_{kk[3:]}" if kk.startswith("ge_")
                             else f"{tag}_{kk}"): vv for kk, vv in gi.items()})
                if gl is None:
                    continue
                gd_ = field_d(field, gl)
                if kind is not None:
                    # the chain ends at the archive's deepest (held) cell, a state the map
                    # holds; the ticks between two cells are flight and never the line's end
                    ge_e, ge_de = len(gl) - 1, float(gd_[-1])
                else:
                    ge_e, ge_de = cut_line(gl, gd_, a.contact_tol, a.cut)
                res.update({f"{tag}_len": int(len(gl)), f"{tag}_end": ge_e,
                            f"{tag}_end_d": ge_de, f"{tag}_best_d": float(gd_.min())})
                print(f"GE stage {k + 1} ({'energy roots, ' if mode == 'energy' else ''}"
                      f"{kind + ' archive, ' if kind else ''}"
                      f"speed x {boosts}): {len(gl)} states, best d "
                      f"{gd_.min():,.0f}, cut at {ge_e} d {ge_de:,.0f}", flush=True)
                if len(ban):
                    # --archive-ban: a chain that runs through where a failed archive line ended
                    # is refused, as a pass and as a fallback (the policy's own lines are not)
                    _r0 = int(gi.get("ge_root_index") or 0)
                    _near, _row = chain_near(gl[_r0:ge_e + 1]["origin"], ban)
                    res[f"{tag}_ban_dist"] = round(_near, 1)
                    if _near < float(a.archive_ban_r):
                        res[f"{tag}_banned"] = 1
                        print(f"GE stage {k + 1}: its chain passes {_near:,.0f} u from a failed "
                              f"archive line's end (row {_r0 + _row}; radius "
                              f"{float(a.archive_ban_r):g}): refused", flush=True)
                        continue
                if _dead_end(tag, gl[ge_e], False):
                    continue
                if ge_de < gref - a.gain:
                    if not _way_on(tag, gl, ge_e, False):
                        continue                      # nor a stepping stone
                    best_src = (f"beam+{tag}", gl[:ge_e + 1], ge_de)
                    break
                if a.failed_fallback is not None:
                    arch_cands.append((f"beam+{tag}", gl[:ge_e + 1], ge_de))
                if ge_de < ref - a.gain:
                    # --archive-bar: past the reference, not past where a failed archive line
                    # ended - the curriculum could not learn that region from this policy
                    res[f"{tag}_barred"] = 1
                    print(f"GE stage {k + 1}: d {ge_de:,.0f} passes the reference but not the "
                          f"failed archive line's end ({gref:,.0f} - {a.gain:g}): refused",
                          flush=True)
        if best_src is None and a.ge_minutes > 0 and float(a.energy_gain) > 0:
            # --energy-gain G: no line is deeper, so the gate may be ENERGY lost upstream (pbr5b2:
            # gate 17's shaft climb, gate 19's corridor): search before the line's largest
            # energy losses and hand back the line to the deepest cell that keeps >= G u more
            # energy height than the line at the same progress - a spine for the trainer's
            # energy success rule (train_fast --auto-spine-energy), not for its depth rule
            st = min(e, stall_tick(d, a.stall_margin))
            ridx, losses = energy_roots(line, st, TICKS_PER_S, a.energy_roots_secs,
                                        a.energy_drops, a.energy_lead, a.roots_n)
            fin = np.isfinite(d)
            d0 = float(d[0]) if fin[0] else float(d[fin].max())
            prog = np.maximum.accumulate(np.where(fin, 100.0 * (d0 - d) / d0, -1e9))
            lo_p, hi_p = float(prog[int(ridx.min())]), float(prog[int(e)])
            got = {}

            def _pick(arch):
                z = np.load(arch, allow_pickle=False)
                c, n = energy_cell(z["state"], z["parent"], z["depth"], line, field, d0,
                                   lo_p, hi_p, a.energy_gain)
                got.update(energy_candidates=int(n), energy_pick=c)
                return None if c is None else int(c["cell"])
            print(f"energy stage: roots before the losses " + ", ".join(
                f"{dh:,.0f} u at tick {t}" for t, dh in losses) + f" ({len(ridx)} roots), "
                f"a cell >= {a.energy_gain:g} u above the line's energy over "
                f"{lo_p:.2f}-{hi_p:.2f}%", flush=True)
            gl, gi = go_explore(a, out, line, st, boosts=boost_stages(a.energy_boost)[0],
                                tag="ge_energy", line_keys=KEYS.get(line_tag), roots=ridx,
                                pick=_pick)
            res.update({f"ge_energy_{kk[3:] if kk.startswith('ge_') else kk}": vv
                        for kk, vv in gi.items()})
            res.update(energy_losses=[[int(t), round(dh, 1)] for t, dh in losses],
                       energy_window=[round(lo_p, 3), round(hi_p, 3)],
                       energy_candidates=got.get("energy_candidates", 0))
            c = got.get("energy_pick")
            if gl is not None and c is not None and (
                    _dead_end("ge_energy", gl[-1], False)
                    or not _way_on("ge_energy", gl, len(gl) - 1, False)):
                c = None
            if gl is not None and c is not None:
                eh = float(energy_height(gl[-1:])[0])
                res.update(energy=True, energy_gain=round(float(c["gain"]), 1),
                           energy_h=round(eh, 1), energy_progress=round(float(c["progress"]), 3))
                best_src = ("beam+ge_energy", gl, float(field_d(field, gl[-1:])[0]))
                print(f"energy stage: a line to cell {c['cell']} at {c['progress']:.2f}% with h "
                      f"{eh:,.0f} ({c['gain']:+,.0f} u over the line), {len(gl)} states",
                      flush=True)
            else:
                print(f"energy stage: no cell keeps {a.energy_gain:g} u more than the line "
                      f"({got.get('energy_candidates', 0)} candidates)", flush=True)
    if best_src is None and fallback is None and a.failed_fallback is not None:
        # --failed-fallback: the held line failed and nothing else is handed back - the deepest
        # archive line that beats the greedy frontier and is no failed line's dead end again
        _ends = failed_ends(a.failed_fallback)
        res.update(failed_ends=_ends)
        _ok = [c for c in arch_cands if stepping_stone(c[2], a.greedy_d, a.gain, _ends)]
        # --end-probe-iters: the deepest stepping stone with a way on from its end (probed in
        # depth order, up to the first that has one)
        _first = next((c for c in sorted(_ok, key=lambda c: c[2])
                       if _way_on(c[0].split("+")[-1], c[1], len(c[1]) - 1, False)), None)
        _ok = [] if _first is None else [_first]
        if _ok:
            fallback = min(_ok, key=lambda c: c[2])
            res.update(failed_fallback=1)
            print(f"the held line failed: the archive line {fallback[0]} (d {fallback[2]:,.0f}, "
                  f"{a.greedy_d - fallback[2]:,.0f} u past the greedy frontier, "
                  + ("no failed archive end" if not _ends else
                     "at least " + f"{a.gain:g} u from every failed archive end")
                  + ") is the fallback", flush=True)
        elif arch_cands:
            print(f"the held line failed: no archive line is a stepping stone (each is within "
                  f"{a.gain:g} u of a failed archive end or short of the greedy frontier)",
                  flush=True)
    if best_src is None and fallback is not None:
        best_src = fallback
        res.update(fallback=1)
        print("no stage found a line past the current line's end: the fallback is handed back",
              flush=True)
    if best_src is not None:
        src, sp, de = best_src
        sp = clean(sp)
        p = out / "spine.npy"
        np.save(p, sp)
        import hashlib
        res.update(spine=str(p), source=src, n=int(len(sp)), end_d=de,
                   md5=hashlib.md5(p.read_bytes()).hexdigest())
        kt = src.split("+")[-1]
        if KEYS.get(kt) is not None and len(KEYS[kt]) >= len(sp):
            # the spine's held keys, row for row (train_fast --demo-keys loads them on a swap)
            kp = out / "spine.keys.npy"
            np.save(kp, np.asarray(KEYS[kt][:len(sp)], np.int32))
            res.update(keys=str(kp))
        (out / "spine.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("AUTO_SPINE " + json.dumps(res), flush=True)
    return 0 if best_src is not None else 2


def selftest() -> int:
    """The cut on synthetic lines: a ride that ends in a free fall is cut at its last contact,
    and the end is the best d inside the ride, not in the fall."""
    from surfgym.core import STATE_DTYPE

    class F:                                   # d = x, reachable everywhere
        reach_max, cell = 1e9, 32.0

        def sample(self, o):
            return np.asarray(o, np.float64)[:, 0]
    n = 300
    s = np.zeros(n, STATE_DTYPE)
    s["origin"][:, 0] = 1000.0 - np.arange(n) * 2.0          # d falls all the way
    vz = np.zeros(n)
    vz[:120] = np.sin(np.arange(120) / 7.0) * 50.0           # a ride: the map pushes back
    vz[120:] = vz[119] - 8.0 * np.arange(1, n - 119)          # then ballistic (8 u/s/tick)
    s["velocity"][:, 2] = vz
    d = field_d(F(), s)
    c = contact_cut_states(s)
    e, de = cut_line(s, d)
    ok = True
    for name, cond in (("contact cut at the ride's end", 115 <= c <= 120),
                       ("the end is the best d before the fall", e == c and de == d[c]),
                       ("the fall is not part of the line", e < 120)):
        print(("ok   " if cond else "FAIL ") + name)
        ok &= bool(cond)
    # a line that never leaves the ground keeps its best d
    s2 = np.zeros(50, STATE_DTYPE)
    s2["origin"][:, 0] = 500.0 - np.abs(np.arange(50) - 30.0)
    s2["velocity"][:, 2] = np.sin(np.arange(50))
    e2, de2 = cut_line(s2, field_d(F(), s2))
    cond = e2 == 0 or de2 == float(field_d(F(), s2).min())
    print(("ok   " if cond else "FAIL ") + "a grounded line ends at its best d")
    ok &= bool(cond)
    # --current-d: the reference is the deeper of the greedy frontier and the current line's
    # end; a line that only beats the frontier is the fallback, not a pass
    for name, cond in (
            ("no --current-d: the reference is the greedy frontier", ref_d(1000.0) == 1000.0),
            ("a deeper current line is the reference", ref_d(1000.0, 800.0) == 800.0),
            ("a deeper greedy frontier is the reference", ref_d(700.0, 800.0) == 700.0),
            ("a line past the frontier only: not past the reference",
             beats_greedy(750.0, ref_d(1000.0), 200.0)
             and not beats_greedy(750.0, ref_d(1000.0, 800.0), 200.0)),
            ("a line past the current line's end passes",
             beats_greedy(590.0, ref_d(1000.0, 800.0), 200.0)),
            ("a finishing line passes while the reference is not at the goal",
             beats_greedy(0.0, ref_d(1000.0, 150.0), 200.0, True)
             and not beats_greedy(0.0, ref_d(1000.0, 0.0), 200.0, True)),
            # --archive-bar: an archive line is held to a failed archive line's end too
            ("no --archive-bar: an archive line meets the reference", archive_ref(800.0) == 800.0),
            ("a deeper bar holds the archive lines", archive_ref(800.0, 600.0) == 600.0),
            ("a shallower bar changes nothing", archive_ref(800.0, 900.0) == 800.0),
            # --failed-fallback: a stepping stone short of a failed archive line
            ("no failed ends parse", failed_ends("-") == [] and failed_ends(None) == []),
            ("failed ends parse", failed_ends("55106.6,28599.4") == [55106.6, 28599.4]),
            ("a line short of the failed end is a stepping stone",
             stepping_stone(55345.0, 57004.3, 200.0, [55106.6])),
            ("a line beside a failed end is not", not stepping_stone(28713.5, 30300.6, 200.0,
                                                                     [28599.4, 28936.6])),
            ("a line that does not beat the greedy frontier is not",
             not stepping_stone(56911.0, 57004.3, 200.0, [])),
            # --archive-ban: the nearest pass of a chain to a failed archive end
            ("no ban points parse", ban_points("-").shape == (0, 3)),
            ("ban points parse", ban_points("1,2,3;4,5,6").tolist() == [[1, 2, 3], [4, 5, 6]]),
            ("the nearest pass", chain_near([[0, 0, 0], [10, 0, 0], [20, 0, 0]],
                                            [[12, 3, 4]])[1] == 1),
            ("no points, no pass", chain_near([[0, 0, 0]], np.zeros((0, 3)))[0] == float("inf")),
            # --dead-end-ban: where a line ends, against where failed lines ended
            ("an end beside a dead end", abs(end_near([3, 4, 0], [[0, 0, 0], [100, 0, 0]]) - 5.0)
             < 1e-9),
            ("no dead ends, no refusal", end_near([0, 0, 0], ban_points("-")) == float("inf"))):
        print(("ok   " if cond else "FAIL ") + name)
        ok &= bool(cond)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
