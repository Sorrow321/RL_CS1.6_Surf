"""A padded button finish never reaches the player standing on a spawn (surfgym.zones).

Why (100-map farm, 2026-11-30): the pad was clamped so the inflated box kept the spawn POINT
outside, not the standing hull around it. surf_shortbox's box stopped 1 u from a spawn, the
players standing on two of its eleven spawns started inside the finish, and every eval "finished"
in 0.01 s from the first iteration on.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from surfgym.zones import (BUTTON_PAD, BUTTON_PAD_MIN, STAND_HALF_EXTENTS,  # noqa: E402
                           _pad_clear_of_spawns)

BOX = {"mins": [0.0, 0.0, 0.0], "maxs": [32.0, 32.0, 64.0]}


def _touches(pad, s):
    lo = [BOX["mins"][i] - pad for i in range(3)]
    hi = [BOX["maxs"][i] + pad for i in range(3)]
    return all(lo[i] - STAND_HALF_EXTENTS[i] < s[i] < hi[i] + STAND_HALF_EXTENTS[i] for i in range(3))


def test_far_spawns_keep_the_full_pad():
    assert _pad_clear_of_spawns(BOX, [[1000.0, 16.0, 32.0]], BUTTON_PAD, BUTTON_PAD_MIN) == BUTTON_PAD


def test_the_hull_stays_outside_not_just_the_point():
    s = [32.0 + 160.0, 16.0, 32.0]              # 160 u beside the button, level with it
    pad = _pad_clear_of_spawns(BOX, [s], BUTTON_PAD, BUTTON_PAD_MIN)
    assert pad == 160.0 - STAND_HALF_EXTENTS[0] - 1.0
    assert not _touches(pad, s) and _touches(pad + 2.0, s)


def test_a_spawn_above_clears_by_the_hull_height():
    s = [16.0, 16.0, 64.0 + 100.0]              # 100 u over the button's top
    pad = _pad_clear_of_spawns(BOX, [s], BUTTON_PAD, BUTTON_PAD_MIN)
    assert pad == 100.0 - STAND_HALF_EXTENTS[2] - 1.0 and not _touches(pad, s)


def test_a_spawn_against_the_button_is_degenerate():
    pad = _pad_clear_of_spawns(BOX, [[32.0 + 20.0, 16.0, 32.0]], BUTTON_PAD, BUTTON_PAD_MIN)
    assert pad < BUTTON_PAD_MIN
