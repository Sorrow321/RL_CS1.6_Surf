"""A button finish is the engine's +use test (surfgym.zones ZONE_RULE 3, SurfCore.set_goal_radius).

Why (the user, 2026-12-02, "the engine's rule"): CBasePlayer::PlayerUse finds a button with
FindEntityInSphere - the player origin within 64 u of the button's absmin/absmax - and no trace.
surf_skyscrapers_final's record (157 completions, 3.21 s) presses its stop button through a 10 u
wall from 41.7 u away; ZONE_RULE 2's line-of-sight region left that side out, and our agent got
there for 7 hours without one counted finish.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from surfgym import zones  # noqa: E402
from surfgym.goalfield import _seed_mask  # noqa: E402
from surfgym.goalhull import UseRadius, for_zone  # noqa: E402

PACK = Path("/home/steam/ar_m2/maps100/pack")
SKY = PACK / "surf_skyscrapers_final.bsp"
# the stop button *108: [99, 155, -174] .. [100, 187, -142]; the record's closest raw frame
PRESS = (125.0, 140.0, -204.0)


def _zone():
    ub = {"mins": [98.0, 154.0, -175.0], "maxs": [101.0, 188.0, -141.0]}
    return {"use_box": ub, "use_radius": 64.0,
            "mins": [v - 64.0 for v in ub["mins"]], "maxs": [v + 64.0 for v in ub["maxs"]]}


def test_use_distance_is_the_distance_to_the_box():
    z = _zone()
    d = zones.use_distance([[99.5, 170.0, -158.0], [101.0 + 30.0, 170.0, -158.0],
                            [101.0 + 30.0, 188.0 + 40.0, -158.0]], z)
    assert d[0] == 0.0 and d[1] == pytest.approx(30.0) and d[2] == pytest.approx(50.0)


def test_the_grader_counts_a_finish_inside_the_radius_only():
    z = _zone()
    g = for_zone(None, z)
    assert isinstance(g, UseRadius)
    row = lambda p: [0.0, p[0], p[1], p[2], 0.0, 0.0, 0.0]
    assert g.finished(np.array([row(PRESS)]), 0.0077)
    assert not g.finished(np.array([row((200.0, 171.0, -158.0))]), 0.0077)


def test_the_seeds_are_the_origins_within_the_radius_on_both_sides():
    z = _zone()
    mins, cell, shape = np.array([-64.0, 64.0, -256.0]), 32.0, (8, 6, 8)
    seed = _seed_mask([z], cell, mins, shape)
    iz, iy, ix = np.nonzero(seed)
    ctr = mins + (np.stack([ix, iy, iz], axis=1) + 0.5) * cell
    assert len(ctr) and (zones.use_distance(ctr, z) <= 64.0).all()
    # voxel centres on both sides of the wall the button hangs on (x 100 .. 109)
    assert (ctr[:, 0] < 99.0).any() and (ctr[:, 0] > 110.0).any()


@pytest.mark.skipif(not SKY.exists(), reason="the 100-map pack is not here")
def test_skyscrapers_press_region_reaches_the_records_side():
    z = zones.detect_zones(str(SKY))["end"]
    assert z["use_radius"] == zones.BUTTON_USE_RADIUS and not z["degenerate"]
    assert z["use_box"] == {"mins": [98.0, 154.0, -175.0], "maxs": [101.0, 188.0, -141.0]}
    # 41.7 u to the model box, 40.2 u to the absmin/absmax the engine grows by 1 u
    assert zones.use_distance([PRESS], z)[0] == pytest.approx(40.2, abs=0.2)


@pytest.mark.skipif(not SKY.exists(), reason="the 100-map pack is not here")
def test_the_core_finishes_within_the_radius_through_the_wall():
    from surfgym.core import SurfCore, default_config
    z = _zone()

    def hit(pos, radius):
        c = SurfCore(str(SKY), default_config(num_envs=1))
        c.set_goal_box(z["use_box"]["mins"], z["use_box"]["maxs"])
        c.set_goal_radius(radius)
        st = c.get_states()[0:1].copy()
        st["origin"][0] = pos
        st["velocity"][0] = (0.0, 0.0, 0.0)
        st["onground"][0] = -1
        c.set_state(0, st[0])
        c.step(np.ascontiguousarray(np.array([[7, 3, 1, 1, 0, 0]], np.int32)))
        return int(c.goal_hits[0])

    assert hit(PRESS, 64.0) == 1                  # the record's side, through the wall
    assert hit((69.0, 171.0, -158.0), 64.0) == 1  # the button's own side
    assert hit((200.0, 171.0, -158.0), 64.0) == 0  # 100 u away
    assert hit(PRESS, 0.0) == 0                   # radius off: the box rule, byte-identical
