"""The goal graph takes no step through a wall thinner than its lattice (--race-wall-edges).

Why (the field audit, 2026-12-02): the slab grid marks VOXELS solid, so a wall thinner than its
8 u lattice between two free voxel centres let the wavefront through - surf_lastdrop's field read
its finish 423 u away through a wall the record flies 23,488 u around.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from surfgym.goalfield import _EDGE_DIRS, _bfs_geodesic, wall_edge_bits  # noqa: E402

CELL = 32.0
MINS = np.zeros(3)
SHAPE = (1, 1, 4)              # four voxels along x, centres at x 16, 48, 80, 112


OCC = np.zeros(SHAPE, np.uint8)            # the wall misses every voxel centre


class _ThinWall:
    """A stand-in core: one wall at x LO..HI between the centres at 48 and 80 - a 2 u wall the
    occupancy samples see, or a 0.5 u sliver only the exact trace sees."""

    def __init__(self, lo=62.0, hi=64.0):
        self.lo, self.hi = lo, hi

    def occupancy_grid(self, mins, cell, nx, ny, nz, player=False):
        x = np.asarray(mins, np.float64)[0] + (np.arange(nx) + 0.5) * cell
        return np.broadcast_to(((x >= self.lo) & (x <= self.hi)).astype(np.uint8),
                               (nz, ny, nx)).copy()

    def trace_steps(self, mins, cell, free, step):
        nz, ny, nx = free.shape
        out = np.zeros(free.shape, np.uint8)
        dx, dy, dz = step
        for iz in range(nz):
            for iy in range(ny):
                for ix in range(nx):
                    jx, jy, jz = ix + dx, iy + dy, iz + dz
                    if not (0 <= jx < nx and 0 <= jy < ny and 0 <= jz < nz):
                        continue
                    if not (free[iz, iy, ix] and free[jz, jy, jx]):
                        continue
                    a = mins[0] + (ix + 0.5) * cell
                    b = a + dx * cell
                    out[iz, iy, ix] = int(min(a, b) <= self.hi and max(a, b) >= self.lo)
        return out


def _field(edge_bits):
    seed = np.zeros(SHAPE, bool)
    seed[0, 0, 3] = True
    d, _, _ = _bfs_geodesic(OCC, seed, CELL, device="cpu", verbose=False, edge_bits=edge_bits)
    return d.cpu().numpy()[0, 0]


def test_the_wall_blocks_exactly_the_step_across_it():
    jx = _EDGE_DIRS.index((0, 0, 1))
    for wall in (_ThinWall(), _ThinWall(63.0, 63.5)):          # sampled, and the sliver
        bits = wall_edge_bits(wall, MINS, CELL, OCC, verbose=False)
        assert [(int(b) >> jx) & 1 for b in bits[0, 0]] == [0, 1, 0, 0]


def test_without_the_cut_the_wavefront_passes_the_wall():
    assert _field(None).tolist() == [96.0, 64.0, 32.0, 0.0]


def test_with_the_cut_the_far_side_is_unreachable():
    d = _field(wall_edge_bits(_ThinWall(63.0, 63.5), MINS, CELL, OCC, verbose=False))
    assert d[2] == 32.0 and d[3] == 0.0 and np.isinf(d[0]) and np.isinf(d[1])
