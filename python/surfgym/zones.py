"""zones.py — race start/finish zones for linear surf maps.

Timed surf maps carry their own labeling: a thin ``trigger_multiple`` brush
at the start line fires the timer's start button, another at the finish fires
the stop button (surf_src_cannonball wires ``counter_start_button`` /
``counter_stop_button`` exactly this way). This module extracts those brush
AABBs straight from the .bsp — no manual labeling needed when the pattern is
present — and persists them to an *editable* ``maps/<map>.zones.json``:

    {"map": "...", "source": "auto",
     "start": {"mins": [x,y,z], "maxs": [x,y,z]},
     "end":   {"mins": [x,y,z], "maxs": [x,y,z]}}

Hand-labeling a map without a timer = writing that file yourself (set
``"source": "manual"``; auto-extraction never overwrites a manual file).
Zone brushes are often 1u thin — fine: the env's goal test sweeps the
per-tick segment, so thin curtains register at any speed.

Pure stdlib on purpose — usable from tools without loading the DLL.
"""
from __future__ import annotations

import json
import re
import struct
from pathlib import Path

_LUMP_ENTITIES = 0
_LUMP_MODELS = 14


def parse_bsp(bsp_path):
    """Return (entities, model_bboxes) from a v30 BSP.

    entities: list of key->value dicts; model_bboxes: list of (mins, maxs)
    tuples, index == the ``*N`` brush-model reference in entity values."""
    data = Path(bsp_path).read_bytes()
    version, = struct.unpack_from("<i", data, 0)
    if version != 30:
        raise ValueError(f"{bsp_path}: BSP version {version}, expected 30")
    e_off, e_len = struct.unpack_from("<ii", data, 4 + 8 * _LUMP_ENTITIES)
    m_off, m_len = struct.unpack_from("<ii", data, 4 + 8 * _LUMP_MODELS)
    ents_text = data[e_off:e_off + e_len].rstrip(b"\x00").decode("latin-1")
    entities = [dict(re.findall(r'"([^"]+)"\s+"([^"]*)"', block))
                for block in re.findall(r"\{([^}]*)\}", ents_text)]
    bboxes = []
    for i in range(m_len // 64):
        v = struct.unpack_from("<9f", data, m_off + 64 * i)
        bboxes.append((list(v[0:3]), list(v[3:6])))
    return entities, bboxes


def _model_index(ent):
    m = ent.get("model", "")
    return int(m[1:]) if m.startswith("*") else None


def _kill_entities(ents, models):
    """Pure selection rule, split out for unit testing.

    Under race rules ANY teleport touch fails the episode (teleport_fail),
    so every trigger_teleport WITH a live destination is a kill volume —
    destless pads are inert (GoldSrc TeleportTouch no-ops; mirrored in
    src/env.c). trigger_hurt kills only from dmg >= 90 — that is the
    simulator's own rule (src/env.c trigger test); below 90 the sim models
    no damage at all, so such a brush must NOT become a wall."""
    dests = {e.get("targetname") for e in ents
             if e.get("targetname") and _model_index(e) is None}
    out = []
    for e in ents:
        mi = _model_index(e)
        if mi is None or mi >= len(models):
            continue
        cls = e.get("classname")
        try:
            dmg = float(e.get("dmg", 0.0))
        except (TypeError, ValueError):
            dmg = 0.0                     # kv_float parity: garbage -> 0
        deadly = ((cls == "trigger_teleport" and e.get("target") in dests)
                  or (cls == "trigger_hurt" and dmg >= 90.0))
        if deadly:
            mins, maxs = models[mi]
            org = [0.0, 0.0, 0.0]
            if e.get("origin"):
                org = [float(v) for v in e["origin"].split()[:3]]
            out.append({"mins": list(mins), "maxs": list(maxs),
                        "class": cls, "model": e.get("model"),
                        "origin": org})
    return out


STAND_HALF = (16.0, 16.0, 36.0)   # the standing hull's half extents (HULL 1)


def kill_world_box(k, pad=STAND_HALF):
    """WORLD broadphase box of a kill_zones entry: the model AABB is model-local, so shift it by
    the entity's origin, and grow it by ``pad`` - :func:`hull_probe` walks the HULL-1 clipnodes,
    which accept standing-player origins up to 16 u laterally and 36 u vertically OUTSIDE the
    brush, so a window of the raw brush box misses the origins that actually kill (a thin
    horizontal kill sheet can have no 32 u cell centre inside it at all). Codex 2026-09-27."""
    import numpy as np
    org = np.asarray(k.get("origin", (0.0, 0.0, 0.0)), np.float64)
    p = np.asarray(pad, np.float64)
    return (np.asarray(k["mins"], np.float64) + org - p,
            np.asarray(k["maxs"], np.float64) + org + p)


def kill_zones(bsp_path):
    """Kill volumes for the kill-aware goal graph (docs/research-plan.md
    arm S2): the plain geodesic paints a descending gradient THROUGH fail
    nets, pulling agents into the very volume that kills them.

    Entries carry the model AABB (broadphase only!) and the ``*N`` model
    reference — the sim kills by clipnode-hull containment, not by AABB
    (triggers are often thin curtains inside huge boxes), so callers must
    classify voxels with :func:`hull_probe`, never by the box alone."""
    ents, models = parse_bsp(bsp_path)
    return _kill_entities(ents, models)


_LUMP_PLANES = 1
_LUMP_CLIPNODES = 9


def hull_probe(bsp_path):
    """Return ``contains(model_index, points) -> bool array``: point-in-
    trigger via the model's HULL-1 clipnode tree — the same 32u-standing-
    player-inflated hull src/trace.c walks for the sim's trigger test, so
    the mask matches what actually kills."""
    import numpy as np
    data = Path(bsp_path).read_bytes()
    p_off, p_len = struct.unpack_from("<ii", data, 4 + 8 * _LUMP_PLANES)
    c_off, c_len = struct.unpack_from("<ii", data, 4 + 8 * _LUMP_CLIPNODES)
    m_off, m_len = struct.unpack_from("<ii", data, 4 + 8 * _LUMP_MODELS)
    n_planes = p_len // 20
    pl = np.frombuffer(data, "<f4", count=n_planes * 5,
                       offset=p_off).reshape(n_planes, 5)  # nx ny nz dist type
    normals, dists = pl[:, :3].copy(), pl[:, 3].copy()
    n_clip = c_len // 8
    raw = np.frombuffer(data, "<i4", count=n_clip * 2,
                        offset=c_off).reshape(n_clip, 2)
    planenum = raw[:, 0].copy()
    children = np.frombuffer(data, "<i2", count=n_clip * 4,
                             offset=c_off).reshape(n_clip, 4)[:, 2:4].astype(
                                 np.int32)                 # child0, child1
    headnodes = {}
    for i in range(m_len // 64):
        hn = struct.unpack_from("<4i", data, m_off + 64 * i + 36)
        headnodes[i] = hn[1]                               # hull 1

    def contains(model_index, points):
        pts = np.atleast_2d(np.asarray(points, np.float64))
        node = np.full(len(pts), headnodes[int(model_index)], np.int32)
        active = node >= 0
        while active.any():
            n = node[active]
            p = planenum[n]
            d = (pts[active] * normals[p]).sum(1) - dists[p]
            node[active] = np.where(d >= 0, children[n, 0], children[n, 1])
            active = node >= 0
        return node == -2                                  # CONTENTS_SOLID

    return contains


# User decision (2026-08-23): for THIS phase every map gets the same
# semantics - timer starts at spawn, finish is an ON-TOUCH zone, nothing is
# pressed. So a button finish is inflated until it is comparable to a real
# type-1 touch zone, deliberately trading away direct comparison with world
# records.
#
# 192 is measured, not chosen by feel. Type-1 zones are thin CURTAINS -
# median 14 x 374 x 664 u, i.e. a large face (258,172 u^2) with almost no
# thickness - while a finish button brush is a 32 x 32 x 64 lump. Padding
# the button by 192 gives a ~416 x 416 x 448 box whose face is 186,368 u^2,
# 72% of the type-1 median. Going further buys little and costs safety: at
# pad 320 the box swallows the spawn on 3.8% of maps and exceeds a quarter
# of the map's short axis on 15%.
BUTTON_PAD = 192.0
# Never inflate a finish so far that it contains the spawn - that is an
# instant win at t=0 and would silently poison an aggregate metric. Below
# this floor some finishes have no standable point at all (measured: 9 of
# 171 unpadded, 0 from 32 up), so a map that cannot satisfy both is
# degenerate and is reported rather than fudged.
BUTTON_PAD_MIN = 32.0


#: the standing player hull's half extents: a finish box that reaches within these of a spawn
#: overlaps the player standing there, which the core counts as a finish on tick 1
STAND_HALF_EXTENTS = (16.0, 16.0, 36.0)


def _pad_clear_of_spawns(box, spawns, pad, floor, half=STAND_HALF_EXTENTS):
    """Largest pad <= ``pad`` whose inflated box touches no spawn's standing hull.

    Returns a value below ``floor`` only when even the floor swallows a
    spawn, which marks the map degenerate rather than silently shipping a
    finish the agent is already standing in.

    The hull, not the spawn point (2026-11-30): keeping only the POINT outside
    let surf_shortbox's box stop 1 u from a spawn, so the players standing on
    two of its eleven spawns started inside the finish (0.01 s "finishes").
    """
    if not spawns:
        return pad
    def gap(s):
        # the pad at which the box first reaches the hull standing at s: on SOME
        # axis the box must stay further than the hull's half extent
        return max(max(box["mins"][i] - s[i], s[i] - box["maxs"][i], 0.0) - half[i]
                   for i in range(3))
    worst = min(gap(s) for s in spawns)
    if worst > pad:
        return pad
    # leave a margin so a spawn on the boundary is still outside
    return max(0.0, min(pad, worst - 1.0))


def detect_zones(bsp_path):
    """Auto-detect race start/end zones. Returns {"start": box|None,
    "end": box|None} where box = {"mins": [...], "maxs": [...]}.

    Heuristic (the standard timed-map wiring): a ``func_button`` whose name
    marks it as the timer's start/stop control, touched via a
    ``trigger_multiple`` brush — that brush's AABB is the zone. Falls back to
    name keywords on the trigger target itself."""
    entities, bboxes = parse_bsp(bsp_path)

    def box_of(ent):
        idx = _model_index(ent)
        if idx is None or idx >= len(bboxes):
            return None
        mins, maxs = bboxes[idx]
        # A brush entity built around an ORIGIN BRUSH stores its model
        # vertices relative to that origin and carries the world offset in
        # the "origin" key — world_point = model_point + origin, which is
        # the convention goalfield's kill-volume masking already assumes
        # (`hull_probe.contains(mi, pts - origin)`). Without this the zone
        # AABB lands near the world origin instead of on the map: measured
        # over the 620-map dataset it silently misplaces the finish on 5 of
        # the 47 shortlisted maps (surf_bomzis, surf_sg_china, surf_sg_dash,
        # surf_sg_oldtemple, surf_src_whoknows2_b1) and shifts sidistic's
        # finish 512u. No map in maps/ except sidistic has such a trigger,
        # so every trained checkpoint's zone boxes are unchanged.
        org = [0.0, 0.0, 0.0]
        if ent.get("origin"):
            try:
                v = [float(x) for x in ent["origin"].split()[:3]]
                if len(v) == 3:
                    org = v
            except ValueError:
                pass
        return {"mins": [mins[i] + org[i] for i in range(3)],
                "maxs": [maxs[i] + org[i] for i in range(3)]}

    buttons = {e.get("targetname", ""): e for e in entities
               if e.get("classname") == "func_button" and e.get("targetname")}

    def button_role(name):
        low = name.lower()
        tgt = buttons[name].get("target", "").lower()
        if any(k in low or k in tgt for k in ("stop", "off", "end", "finish")):
            return "end"
        if "start" in low or "start" in tgt:
            return "start"
        return None

    zones = {"start": None, "end": None}
    found = {"start": [], "end": []}
    for ent in entities:
        if ent.get("classname") != "trigger_multiple":
            continue
        target = ent.get("target", "")
        role = button_role(target) if target in buttons else None
        if role is None:
            low = target.lower()
            if any(k in low for k in ("mapend", "map_end", "finishzone", "endzone")):
                role = "end"
        if role:
            b = box_of(ent)
            if b is not None:
                found[role].append((b, _model_index(ent), ent))
    for role, hits in found.items():
        if len(hits) == 1:
            zones[role] = hits[0][0]
        elif hits:
            # SEVERAL triggers on the same timer button (operator, 2026-10-31: surf_za_loop's
            # five finish slabs): the game fires the button from ANY of them. The zone is their
            # union box - what everything box-shaped reads (the goal field seeds each box, the
            # core's goal box) - plus the boxes and their brush models, so the finish test is
            # ANY trigger (SurfCore.set_goal_box arms them), never the union's empty corners.
            # A single trigger keeps the zone it always had (every earlier map unchanged).
            boxes = [h[0] for h in hits]
            org = []
            for h in hits:
                try:
                    v = [float(x) for x in (h[2].get("origin") or "0 0 0").split()[:3]]
                except ValueError:
                    v = [0.0, 0.0, 0.0]
                org.append(v if len(v) == 3 else [0.0, 0.0, 0.0])
            zones[role] = {
                "mins": [min(b["mins"][k] for b in boxes) for k in range(3)],
                "maxs": [max(b["maxs"][k] for b in boxes) for k in range(3)],
                "boxes": boxes,
                "models": [int(h[1]) for h in hits],
                "origins": org,
                "from": f"trigger_multiple x{len(hits)} (union; the finish is ANY of them)",
            }

    # FALLBACK: the timer button ITSELF, when nothing touches it.
    #
    # The rule above needs a trigger_multiple that TARGETS the button, and
    # uses the trigger's brush as the zone. Most timed maps are not wired
    # that way: the player walks up and PRESSES the button, so there is no
    # trigger volume and the loop above finds nothing. That is why 447 of
    # 620 maps read as "no zones" - the detector, not the maps.
    #
    # The convention is universal across the corpus: a func_button whose
    # `target` is `counter_start` starts the timer and one targeting
    # `counter_off` stops it. They are BRUSH entities, so the button's own
    # model AABB (plus the origin-brush offset) is a real box, not a point.
    # 443 of 620 maps carry both, 269 of which no other source covers.
    #
    # PADDED by the engine's +use radius: the raw brush face is ~2,048 u^2
    # at the median, far too small to arrive at by flying, and a human
    # presses it from up to PLAYER_SEARCH_RADIUS away. The unpadded box is
    # returned as `true_aabb` so the honest finish line is never lost.
    if zones["start"] is None or zones["end"] is None:
        spawns = []
        for e in entities:
            if e.get("classname") not in ("info_player_start",
                                          "info_player_deathmatch"):
                continue
            if not e.get("origin"):
                continue
            try:
                v = [float(x) for x in e["origin"].split()[:3]]
            except ValueError:
                continue
            if len(v) == 3:
                spawns.append(v)
        for ent in entities:
            if ent.get("classname") != "func_button":
                continue
            tgt = (ent.get("target") or "").lower()
            role = ("start" if tgt == "counter_start" else
                    "end" if tgt in ("counter_off", "counter_stop") else None)
            if role is None or zones[role] is not None:
                continue
            box = box_of(ent)
            if box is None:
                continue
            pad = BUTTON_PAD
            if role == "end":
                # clamp per map so the finish can never contain a spawn
                pad = _pad_clear_of_spawns(box, spawns, BUTTON_PAD,
                                           BUTTON_PAD_MIN)
            zones[role] = {
                "mins": [box["mins"][i] - pad for i in range(3)],
                "maxs": [box["maxs"][i] + pad for i in range(3)],
                "true_aabb": box,
                "from": "func_button",
                "pad": pad,
                "degenerate": (role == "end" and pad < BUTTON_PAD_MIN),
            }
    return zones


def zones_path(bsp_path) -> Path:
    p = Path(bsp_path)
    return p.parent / f"{p.stem}.zones.json"


def _bsp_sig(bsp_path) -> str:
    st = Path(bsp_path).stat()
    return f"{st.st_size}_{st.st_mtime_ns}"


def load_zones(bsp_path, create: bool = True):
    """Load ``maps/<map>.zones.json``, auto-extracting it from the BSP when
    missing or stale. Only ``"source": "auto"`` files are regenerable from
    the BSP, so only those carry the map's size+mtime signature and
    re-extract when it changes (a recompiled finish must never race against
    a stale zone box). **Every other source is trusted verbatim** -
    ``"manual"`` (hand-labeled) and ``"gateway"`` (the Surf Gateway buttons
    service, ``tools/fetch_gateway_buttons.py``) describe zones the BSP does
    not contain at all, so re-extraction would silently throw them away and
    hand back ``{"start": None, "end": None}``. Failed detections are
    returned but never persisted, so a map that later gains timer triggers
    is retried automatically."""
    zp = zones_path(bsp_path)
    sig = _bsp_sig(bsp_path)
    if zp.exists():
        doc = json.loads(zp.read_text(encoding="utf-8"))
        if doc.get("source") != "auto" or doc.get("bsp_sig") == sig:
            return doc
    zones = detect_zones(bsp_path)
    doc = {"map": Path(bsp_path).stem, "source": "auto", "bsp_sig": sig,
           **zones}
    if create and (zones["start"] or zones["end"]):
        zp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return doc


def main():
    import argparse
    ap = argparse.ArgumentParser(description="extract race zones from a BSP")
    ap.add_argument("bsp")
    ap.add_argument("--force", action="store_true",
                    help="re-extract even if a zones.json exists "
                         "(refuses to clobber source: manual)")
    args = ap.parse_args()
    zp = zones_path(args.bsp)
    if zp.exists() and args.force:
        cur = json.loads(zp.read_text(encoding="utf-8"))
        if cur.get("source") != "auto":
            raise SystemExit(
                f"{zp} is source: {cur.get('source')!r}, which the BSP cannot "
                "reproduce — not overwriting; delete it yourself if you "
                "mean it")
        zp.unlink()
    doc = load_zones(args.bsp)
    print(json.dumps(doc, indent=2))
    print(f"-> {zp}")


if __name__ == "__main__":
    main()


def goal_trigger_model(bsp_path, box, tol: float = 1.0) -> int:
    """--goal-hull (uf2r2b4, 2026-10-31): the brush model whose bounds ARE the finish box - the
    trigger the zone was detected from (type 1: a timer trigger_multiple's brush) - or -1 when no
    trigger model matches (type 2/3 button boxes stay boxes). Generic: no map is named; the zone
    file's own box picks the model."""
    import numpy as np
    ents, bb = parse_bsp(bsp_path)
    lo = np.asarray(box["mins"], np.float64)
    hi = np.asarray(box["maxs"], np.float64)
    best = -1
    for e in ents:
        mdl = e.get("model", "")
        if not mdl.startswith("*") or not e.get("classname", "").startswith("trigger_"):
            continue
        n = int(mdl[1:])
        if n >= len(bb):
            continue
        mn, mx = (np.asarray(v, np.float64) for v in bb[n])
        if np.all(np.abs(mn - lo) <= tol) and np.all(np.abs(mx - hi) <= tol):
            best = n
            break
    return best
