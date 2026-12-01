"""A finish seeds the goal field only where its test fires (surfgym.goalfield seed rule 2).

Why (100-map farm, 2026-12-01): seed rule 1 grew the finish box by max(0.75 cell, 20 u) and
snapped it outward to whole voxels, up to 56 u past the standing hull's reach. On
surf_volcanic_lite that put seeds outside the finish doorway, on the wrong side of the finish
wall: the field read the policy's dead end as 15-40 u from the finish and the policy sat at
99.96% for billions of steps (surf_nightway's crawlspace was the same leak on a button map).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from surfgym.goalfield import _SEED_RULE_VERSION, _seed_mask  # noqa: E402
from surfgym.zones import STAND_HALF  # noqa: E402

CELL = 32.0
SHAPE = (6, 6, 20)                     # (nz, ny, nx): voxel centres at 16, 48, 80, ... along each axis
MINS = (0.0, 0.0, 0.0)


def _centres(axis_lo, axis_hi):
    return [16.0 + 32.0 * i for i in range(20) if axis_lo <= 16.0 + 32.0 * i <= axis_hi]


def test_a_thin_curtain_seeds_only_centres_within_the_hull_of_it():
    curtain = {"mins": [320.0, 0.0, 0.0], "maxs": [321.0, 192.0, 192.0]}    # a 1 u curtain at x 320
    seed = _seed_mask([curtain], CELL, MINS, SHAPE)
    xs = sorted({16.0 + 32.0 * i for i in np.nonzero(seed.any(axis=(0, 1)))[0]})
    assert xs == _centres(320.0 - STAND_HALF[0], 321.0 + STAND_HALF[0]) == [304.0, 336.0]
    # rule 1 (grow 24 u, snap outward) also seeded x 272 and 368: past a 16 u wall on either side
    assert not seed[:, :, 8].any() and not seed[:, :, 11].any()


def test_a_box_thinner_than_a_cell_still_seeds_its_nearest_layer():
    # a coarse field (centres every 64 u: x 32, 96, ...) and a sliver at x 60: its seed box
    # x 44..76 holds no centre, and the nearest layer above it (x 96) is seeded instead
    sliver = {"mins": [60.0, 0.0, 0.0], "maxs": [60.0, 128.0, 128.0]}
    seed = _seed_mask([sliver], 64.0, MINS, (3, 3, 10))
    assert np.nonzero(seed.any(axis=(0, 1)))[0].tolist() == [1]


def test_the_seed_rule_is_part_of_the_field_signature():
    assert _SEED_RULE_VERSION == 2
