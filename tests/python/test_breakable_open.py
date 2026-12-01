"""A func_breakable the player can break counts as already broken (src/bsp.c, vision.breaks_open).

Why (100-map farm, 2026-12-01, the user's choice): the simulator has no damage, and surf_texture's
finish room is sealed by a func_breakable a player knifes open - every run stopped 250 u short of
the finish at that wall. Only SF_BREAK_TRIGGER_ONLY (spawnflags 1) and unbreakable glass
(material 7) stay solid; the caches of a map that holds an open breakable carry the "_b1" tag.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from surfgym.vision import breaks_open  # noqa: E402

PACK = Path("/home/steam/ar_m2/maps100/pack")


def test_the_breakables_a_player_breaks_are_open():
    assert breaks_open({"classname": "func_breakable"})                          # by damage
    assert breaks_open({"classname": "func_breakable", "spawnflags": "2"})       # on touch
    assert breaks_open({"classname": "func_breakable", "spawnflags": "256"})     # instant crowbar


def test_trigger_only_breakables_unbreakable_glass_and_other_classes_stay_solid():
    assert not breaks_open({"classname": "func_breakable", "spawnflags": "1"})
    assert not breaks_open({"classname": "func_breakable", "spawnflags": "3"})
    assert not breaks_open({"classname": "func_breakable", "material": "7"})
    assert not breaks_open({"classname": "func_wall"})


@pytest.mark.skipif(not (PACK / "surf_texture.bsp").exists(), reason="the 100-map pack is not here")
def test_the_core_lets_a_player_through_textures_breakable_only():
    from surfgym.core import SurfCore, default_config
    from surfgym.vision import entity_tag
    core = SurfCore(str(PACK / "surf_texture.bsp"), default_config())
    # the breakable (*3, x 1968-2088, y 1952-1984, z -2560..-2432) seals the finish room
    assert core.trace([2028, 1905, -2500], [2028, 2100, -2500], 0).fraction == 1.0
    # the world wall beside it still stops the standing hull
    assert core.trace([1930, 1905, -2500], [1930, 2100, -2500], 0).fraction < 1.0
    assert entity_tag(core).endswith("_b1")
    dedicated = PACK / "surf_dedicated.bsp"         # its breakable is trigger-only: still solid
    if dedicated.exists():
        assert not entity_tag(SurfCore(str(dedicated), default_config())).endswith("_b1")
