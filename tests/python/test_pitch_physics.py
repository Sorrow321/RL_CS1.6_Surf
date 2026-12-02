"""The game's movement pitch (core cfg.pitch_physics, ABI 11; train_fast --pitch-physics).

Why (the user, 2026-12-02: "just do exactly like the real player does"): in CS 1.6 the view pitch
steers PM_LadderMove and PM_WaterMove (they read the full view direction), and the view spans
+-89 deg. The training step fed the movement code pitch 0 and clamped the view to [-70, 30], so a
ladder climbed only when faced, at 200-283 u/s, where the record looks up 76 deg and climbs at
396-399 u/s. Replayed through the usercmd path (which always passed the pitch), the record's
surf_seasons ladder climb matches our core to 1.65 u median over 200 ticks; with pitch 0 it is
off by 89 u and never climbs.

ABI 11: the CAMERA keeps its [-70, 30] (ABI 10 opened it to +-89 and resumed policies stared at the
sky); the movement code reads the camera pitch mapped linearly onto the game's [-89, 89].
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from surfgym import SurfCore, default_config  # noqa: E402
from surfgym.core import SurfState  # noqa: E402

SKI = ROOT / "maps" / "surf_ski_2.bsp"
SEASONS = Path("/home/steam/ar_m2/maps100/pack/surf_seasons.bsp")
# yaw bin 7 = 0 deg/tick (fixed bins), pitch bin 3 = 0, forward held, no side / jump / duck
W_HELD = np.array([7, 3, 2, 1, 0, 0], np.int32)


def _core(bsp, n=1, **kw):
    cfg = default_config(num_envs=n, spawn_mode=0, max_episode_ticks=100000, water_fail=0,
                         yaw_adaptive=0, lidar_w=0, lidar_h=0, yaw_jitter_deg=0.0, **kw)
    core = SurfCore(str(bsp), cfg)
    core.reset(1)
    return core


def _pitch_after(core, cmd, ticks, view=True):
    a = np.ascontiguousarray(np.tile(np.array([7, 3, 1, 1, 0, 0], np.int32), (core.num_envs, 1)))
    v = np.ascontiguousarray(np.tile(np.array([0.0, cmd], np.float32), (core.num_envs, 1)))
    for _ in range(ticks):
        core.step(a, view=v)
    return float(core.states_view["pitch"][0])


@pytest.mark.skipif(not SKI.exists(), reason="maps/surf_ski_2.bsp missing")
def test_the_default_keeps_the_lidar_range():
    core = _core(SKI)
    assert int(core.config.pitch_physics) == 0
    assert _pitch_after(core, 10.0, 40) == 30.0
    assert _pitch_after(core, -10.0, 40) == -70.0


@pytest.mark.skipif(not SKI.exists(), reason="maps/surf_ski_2.bsp missing")
def test_the_switch_keeps_the_cameras_range():
    core = _core(SKI, pitch_physics=1)
    assert _pitch_after(core, 10.0, 40) == 30.0
    assert _pitch_after(core, -10.0, 40) == -70.0


@pytest.mark.skipif(not SKI.exists(), reason="maps/surf_ski_2.bsp missing")
@pytest.mark.parametrize("cmd", [30.0, -70.0, -20.0, 5.0, 60.0, -200.0])
def test_the_absolute_pitch_command_is_the_cameras_target_with_or_without_the_switch(cmd):
    for kw in ({"pitch_physics": 1}, {}):
        core = _core(SKI, view_mode=1, **kw)
        assert _pitch_after(core, cmd, 120) == pytest.approx(min(30.0, max(-70.0, cmd)), abs=1e-4)


def _on_the_ladder(core, yaw, pitch):
    """surf_seasons' ladder *50 (x 592-600, y 1772-1836, z 40-488; its face looks +x): the player
    airborne at x 609.1 touching it, mid-height, at rest."""
    st = core.get_states()[0:1].copy()
    st["origin"][0] = (609.1, 1804.0, 250.0)
    st["velocity"][0] = 0.0
    st["basevelocity"][0] = 0.0
    st["yaw"][0], st["pitch"][0] = float(yaw), float(pitch)
    st["onground"][0], st["ducked"][0] = -1, 0
    core.set_state(0, st)
    return st


def _climb(core, ticks=20):
    a = np.ascontiguousarray(W_HELD[None])
    z0 = float(core.states_view["origin"][0, 2])
    for _ in range(ticks):
        _o, _r, done, trunc, _t = core.step(a)
        assert not done.any() and not trunc.any()
    s = core.states_view
    return float(s["origin"][0, 2]) - z0, float(s["velocity"][0, 2]), float(s["velocity"][0, 0])


def _camera(theta):
    """The camera pitch whose movement pitch is theta: theta = (camera + 20) * 89 / 50."""
    return theta * 50.0 / 89.0 - 20.0


@pytest.mark.skipif(not SEASONS.exists(), reason="the 100-map pack is not here")
@pytest.mark.parametrize("yaw,theta", [(180.0, 80.0), (0.0, 80.0), (180.0, -40.0), (90.0, 89.0)])
def test_a_ladder_climbs_where_the_mapped_pitch_points(yaw, theta):
    """PM_LadderMove with W held: velocity = the view direction's in-plane part plus its
    into-the-face part turned upward, so a movement pitch th deg up climbs at 200 (sin th + cos th)
    facing the ladder and 200 (sin th - cos th) facing AWAY (the engine's own 'face up and move down
    or face down and move up ... by design'); looking down while facing it climbs only while
    cos th > sin(-th). The camera pitch that gives th is (th * 50 / 89) - 20, inside [-70, 30]."""
    pitch = _camera(theta)
    assert -70.0 <= pitch <= 30.0
    th = math.radians(theta)
    face = math.cos(math.radians(yaw - 180.0))            # +1 facing the ladder, -1 facing away
    want = 200.0 * (math.sin(th) + face * math.cos(th))
    core = _core(SEASONS, pitch_physics=1)
    _on_the_ladder(core, yaw, pitch)
    dz, vz, _vx = _climb(core)
    assert vz == pytest.approx(want, abs=0.5)
    assert dz == pytest.approx(want * 0.2, abs=1.0)        # 20 ticks of 10 ms


@pytest.mark.skipif(not SEASONS.exists(), reason="the 100-map pack is not here")
def test_without_the_switch_the_view_pitch_does_not_reach_the_ladder():
    """Today's training physics: facing away with W held leaves the ladder downward whatever the
    view pitch, and facing it climbs at 200 u/s flat."""
    core = _core(SEASONS)
    _on_the_ladder(core, 0.0, 30.0)
    assert _climb(core)[1] == pytest.approx(-200.0, abs=0.5)
    _on_the_ladder(core, 180.0, 30.0)
    assert _climb(core)[1] == pytest.approx(200.0, abs=0.5)


@pytest.mark.skipif(not SEASONS.exists(), reason="the 100-map pack is not here")
def test_the_training_step_is_the_usercmd_path_with_the_games_pitch():
    """The training step under the switch steps exactly what surf_pm_step_usercmd (the parity
    harness the record replays through) steps with the GoldSrc pitch -(camera + 20) * 89 / 50."""
    core = _core(SEASONS, pitch_physics=1)
    ref = _core(SEASONS, pitch_physics=1)
    cam = 22.7                                            # movement pitch (22.7 + 20) * 1.78 = 76.0 up
    gs = -((cam + 20.0) * (89.0 / 50.0))
    st = _on_the_ladder(core, 125.0, cam)
    s = SurfState()
    for k in range(3):
        s.origin[k] = float(st["origin"][0, k])
    s.yaw, s.pitch, s.onground = 125.0, cam, -1
    a = np.ascontiguousarray(W_HELD[None])
    for _ in range(60):
        core.step(a)
        ref.pm_step_usercmd(s, 125.0, float(np.float32(gs)), 400.0, 0.0, 0, 10)
    got = core.states_view
    assert [float(v) for v in got["origin"][0]] == [float(v) for v in s.origin]
    assert [float(v) for v in got["velocity"][0]] == [float(v) for v in s.velocity]
