"""The geodesic bake converges on the largest speedrun.eu grids (surfgym.goalfield._bfs_geodesic).

Why (100-map farm, 2026-11-30): surf_src_utopia (762M voxels at cell 32, longest path 284,131 u =
~8,900 cells) hit the 8,000-sweep cap and shipped an overestimated field. Each sweep moves the
wavefront about one cell, so the cap has to exceed the longest path in cells; the loop stops at
convergence, so a larger cap changes nothing for a map that converges sooner (every one of the
farm's 76 other bakes stopped by 4,160 sweeps).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from surfgym.goalfield import _bfs_geodesic  # noqa: E402


def test_a_corridor_longer_than_the_old_cap_converges():
    n = 9000                                  # > the old 8,000-sweep cap
    occ = np.zeros((1, 1, n), np.uint8)
    seed = np.zeros_like(occ, bool)
    seed[0, 0, 0] = True
    d, reach_max, sweeps = _bfs_geodesic(occ, seed, 1.0, device="cpu", verbose=False)
    far = float(d[0, 0, n - 1])
    assert np.isfinite(far) and abs(far - (n - 1)) < 1e-3, (far, sweeps)
    assert sweeps < 40000
