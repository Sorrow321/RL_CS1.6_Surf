"""A button finish keeps only the space connected to the button (surfgym.zones ZONE_RULE 2).

Why (100-map farm finish-zone audit, 2026-12-01; the user: "one rule for all"): the 192 u pad
reached through walls, floors and roofs, and 8 solved maps finished only from the far side
(bgc_final, chess, kns, ph_18, skyscrapers_final, ut0pia, fl_wierd2, vrx: no finish could see
the button); surf_shortbox's box reached into its spawn room. The goal field must seed the same
region the core arms, never past it (surf_nightway's seeds sat in a crawlspace behind the wall).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from surfgym import zones  # noqa: E402
from surfgym.goalfield import _zone_seed_box  # noqa: E402
from surfgym.zones import (STAND_HALF, STAND_HALF_EXTENTS, ZONE_RULE,  # noqa: E402
                           _trim_to_connected, load_zones)

STAGE = Path("/home/steam/ar_m2/maps100/stage")


def test_trim_peels_the_unconnected_corner():
    fill = np.zeros((6, 6, 3), bool)
    harm = np.zeros_like(fill)
    fill[0:4, 0:6, :] = True            # the room the button is in
    fill[4:6, 0:2, :] = True            # a corner of it reaching on past a slanted wall
    harm[4:6, 3:6, :] = True            # free space behind that wall, not reached
    a, b = _trim_to_connected(fill, harm)
    assert not harm[a[0]:b[0] + 1, a[1]:b[1] + 1, a[2]:b[2] + 1].any()
    # the cheap cut drops the two-cell corner, not the room
    assert (a.tolist(), b.tolist()) == ([0, 0, 0], [3, 5, 2])


def test_trim_without_harm_keeps_the_fill_box():
    fill = np.zeros((5, 5, 5), bool)
    fill[1:4, 2, 1:3] = True
    a, b = _trim_to_connected(fill, np.zeros_like(fill))
    assert (a.tolist(), b.tolist()) == ([1, 2, 1], [3, 2, 2])


def test_seed_box_of_a_connected_finish_is_the_armed_origins():
    z = {"mins": [0.0, 0.0, 0.0], "maxs": [64.0, 32.0, 100.0], "connected": True}
    lo, hi = _zone_seed_box(z, 32.0)
    assert lo.tolist() == [-STAND_HALF[0], -STAND_HALF[1], -STAND_HALF[2]]
    assert hi.tolist() == [64.0 + STAND_HALF[0], 32.0 + STAND_HALF[1], 100.0 + STAND_HALF[2]]
    # seed rule 2: a trigger finish seeds the same way (its origins, never a margin past them)
    lo, hi = _zone_seed_box({"mins": [0.0, 0.0, 0.0], "maxs": [1.0, 1.0, 1.0]}, 32.0)
    assert lo.tolist() == [-STAND_HALF[0], -STAND_HALF[1], -STAND_HALF[2]]
    assert hi.tolist() == [1.0 + STAND_HALF[0], 1.0 + STAND_HALF[1], 1.0 + STAND_HALF[2]]


def test_an_old_rule_button_file_is_redetected_and_a_trigger_file_stands(tmp_path, monkeypatch):
    calls = []

    def fake_detect(p):
        calls.append(Path(p).name)
        return {"start": None, "end": {"mins": [0, 0, 0], "maxs": [1, 1, 1], "from": "func_button",
                                       "connected": True}}

    monkeypatch.setattr(zones, "detect_zones", fake_detect)
    for name, end in (("btn", {"mins": [0, 0, 0], "maxs": [9, 9, 9], "from": "func_button"}),
                      ("trg", {"mins": [0, 0, 0], "maxs": [9, 9, 9]})):
        bsp = tmp_path / f"{name}.bsp"
        bsp.write_bytes(b"x")
        st = bsp.stat()
        (tmp_path / f"{name}.zones.json").write_text(json.dumps(
            {"map": name, "source": "auto", "bsp_sig": f"{st.st_size}_{st.st_mtime_ns}",
             "start": None, "end": end}))
    assert load_zones(tmp_path / "btn.bsp")["rule"] == ZONE_RULE and calls == ["btn.bsp"]
    assert load_zones(tmp_path / "trg.bsp")["end"]["maxs"] == [9, 9, 9] and calls == ["btn.bsp"]
    # written back under the new rule: read again without a second detection
    assert load_zones(tmp_path / "btn.bsp")["end"]["connected"] and calls == ["btn.bsp"]


@pytest.mark.skipif(not (STAGE / "surf_shortbox.bsp").exists(), reason="the 100-map stage is not here")
def test_shortbox_finish_leaves_the_spawn_room():
    bsp = STAGE / "surf_shortbox.bsp"
    z = zones.detect_zones(str(bsp))["end"]
    assert z["connected"] and z["seeds"] > 0
    # the audit's connected box; its spawn-room wall is the world brush at y -256..-192
    assert z["mins"] == [-1488.0, -495.0, -284.0] and z["maxs"] == [-1249.0, -288.0, -49.0]
    ents, _ = zones.parse_bsp(str(bsp))
    for e in ents:
        if e.get("classname") in ("info_player_start", "info_player_deathmatch"):
            s = [float(v) for v in e["origin"].split()[:3]]
            assert not all(z["mins"][i] - STAND_HALF_EXTENTS[i] <= s[i] <= z["maxs"][i]
                           + STAND_HALF_EXTENTS[i] for i in range(3))
