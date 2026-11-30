"""score.py - the deterministic grader J of fork-and-flush (arXiv 2610.07447), on config.map.

One number per GREEDY eval from the TRUE map start - the trajectories the trainer writes every
--record-every steps (runs/<run>/traj_<step>.jsonl, 9 episodes). Higher is better:

    score = best_progress_pct + 10 * finish_frac + (10 * (1 - best_finish_s / 300) if any finish)

* best_progress_pct: max over episodes of 100 * (d0 - min d) / d0 on config.field, the goal
  graph WITHOUT corner cutting (maps/<map>.goalc_32.npz, the field the race reward shapes on
  since round 5; before round 7 the grader read goal_32.npz, which leaks through the finish
  funnel's slanted wall and scored a dead end outside it above the way over the rim), d0 = the
  field at the episode's first row. A finished episode counts 100. This is the honest frontier
  (CLAUDE.md section 3: corridor MAX and finishes), not race/eval_progress's mean.
* only the first config.score_episodes episodes count (header episode index < N; 9 = what
  the trainer records): the score is a max over episodes, so a larger eval would only buy
  more lottery tickets.
* finish_frac: episodes that ended "done" (inside the finish) / episodes. When the finish
  trigger is not a plain box (surf_unitfarmer2's *23: three 1 u curtains whose bounding box adds
  an empty triangle), "done" counts only if the finishing step entered the trigger's CLIP HULL -
  the engine's rule (SV_TouchLinks), surfgym.goalhull; a box-only "done" from a core before the
  clip-hull goal (2026-10-31) scores as progress and is counted in "box_only".
* the time term only exists once something finishes: faster is better, config.time_cap_s = the
  cap (300 s when unset; surf_za_loop's record runs 450 s on our clock, so its cap is longer).
* a finish of SEVERAL triggers (zones.json "end" with "models": surf_za_loop's five finish slabs,
  whose union box is mostly open air): "done" counts only if the finishing step entered ANY of
  them (surfgym.goalhull.GoalSet), the core's surf_set_goal_models rule.

Validation - an eval that fails it scores None and is never selected:
* the header names the map;
* every episode starts at the map start: its first-row d within 2% of config.start_d (the
  geodesic at the spawn), so a reservoir or novel spawn can never be passed off as an eval; a map
  whose spawn points sit at different d (surf_edgeflow_blue200: 16 points, d 2,506 .. 2,840 around
  the mean 2,672) names the span in config.start_d_span = [lo, hi], and the 2% is taken outside it;
* at least 5 episodes.

Also reported per eval: the furthest checkpoint curtain (sgcp_N) any episode entered, the
median progress, the per-episode ends, and best_record_s - the best finish on the RECORD clock,
from the last touch of the start trigger instead of the spawn (surfgym.wrclock: a human record
starts there; None when no finish touched the start zone). The score itself is unchanged.

    python autoresearch/score.py runs/x/traj_0755499008.jsonl [more ...]
    python autoresearch/score.py --best runs/x/                # the best eval in a directory
    python autoresearch/score.py --config cfg_petrus.json --best runs/mm/   # one map of a --maps run

A --maps run writes every map's eval as traj_<step>_<tag>.jsonl (surfgym.mapfleet.map_tag): with
--config naming that map, --best picks that map's files only (mm/s1). autoresearch/score_maps.py
grades every map of such a run, one config per map. .jsonl.gz trajectories are read too.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
CFG = json.loads((REPO / "autoresearch" / "config.json").read_text(encoding="utf-8"))
START_D = float(CFG.get("start_d", 97768.0))
# [lo, hi] of the field at the map's own spawn points, when they differ by more than the 2%
START_SPAN = tuple(float(x) for x in (CFG.get("start_d_span") or (START_D, START_D)))
SCORE_EPISODES = int(CFG.get("score_episodes") or 0)
EP_CAP_S = float(CFG.get("time_cap_s") or 300.0)   # the time term's cap (config.time_cap_s)
MAPS_ROOT = REPO          # what config.map / config.field are relative to
_FIELD = None
_CPS = None
_GOAL = None
_START = None


def use_config(cfg, root=None) -> None:
    """Grade against ``cfg`` (a dict, or a path to a config JSON) instead of
    autoresearch/config.json: map, field, start_d, start_d_span, score_episodes, time_cap_s.
    ``root`` is what its relative map / field paths resolve against (default the repo).
    The cached field, curtains and finish hull are dropped."""
    global CFG, START_D, START_SPAN, SCORE_EPISODES, EP_CAP_S, MAPS_ROOT, _FIELD, _CPS, _GOAL
    global _START
    if not isinstance(cfg, dict):
        cfg = json.loads(Path(cfg).read_text(encoding="utf-8"))
    CFG = cfg
    START_D = float(CFG.get("start_d", 97768.0))
    START_SPAN = tuple(float(x) for x in (CFG.get("start_d_span") or (START_D, START_D)))
    SCORE_EPISODES = int(CFG.get("score_episodes") or 0)
    EP_CAP_S = float(CFG.get("time_cap_s") or 300.0)
    MAPS_ROOT = Path(root) if root is not None else REPO
    _FIELD = _CPS = _GOAL = _START = None


def _in_root(rel) -> Path:
    p = Path(rel)
    if p.is_absolute():
        return p
    q = MAPS_ROOT / p
    # a staging directory may hold the maps flat (no maps/ prefix)
    return q if q.exists() or MAPS_ROOT == REPO else MAPS_ROOT / p.name


def map_tag_of_config() -> str:
    """the tag a --maps run gives this config's map in its file names"""
    from surfgym.mapfleet import map_tag
    return map_tag(Path(CFG["map"]).stem)


def field():
    global _FIELD
    if _FIELD is None:
        from surfgym.goalfield import GoalField
        z = np.load(_in_root(CFG["field"]), allow_pickle=False)
        _FIELD = GoalField(z["grid"].astype(np.float32) * float(z["quant"]), z["mins"],
                           float(z["cell"]), float(z["reach_max"]))
    return _FIELD


def curtains():
    """[(n, lo, hi)] of the map's sgcp_N checkpoint curtains, padded by the player hull."""
    global _CPS
    if _CPS is None:
        from surfgym.zones import parse_bsp
        ents, bb = parse_bsp(str(_in_root(CFG["map"])))
        _CPS = []
        for e in ents:
            tn = e.get("targetname", "")
            if tn.startswith("sgcp") and e.get("model", "").startswith("*"):
                m = int(e["model"][1:])
                _CPS.append((int(tn.split("_")[-1]),
                             np.asarray(bb[m][0]) - [16, 16, 36],
                             np.asarray(bb[m][1]) + [16, 16, 36]))
        # by the curtain number alone: two curtains with the same number (surf_src_yellow has two
        # sgcp_2) made a plain sort compare their boxes, which raises for numpy arrays
        _CPS.sort(key=lambda c: c[0])
    return _CPS


def goal_hull():
    """surfgym.goalhull.GoalHull of the finish trigger when its clip hull is not a plain box
    (then a box-only "done" is no finish), else None."""
    global _GOAL
    if _GOAL is None:
        _GOAL = False
        zp = _in_root(CFG["map"]).with_suffix(".zones.json")
        try:
            end = json.loads(zp.read_text(encoding="utf-8")).get("end")
        except (OSError, ValueError):
            end = None
        if end and end.get("mins") and end.get("maxs"):
            from surfgym.goalhull import for_zone
            _GOAL = for_zone(_in_root(CFG["map"]), end) or False
    return _GOAL or None


def episodes(path: Path):
    """[(header, rows (n, k) float64, trailer)] - the record.py format: a header line, the
    rows, a trailer {"end": fail|done|trunc, ...}."""
    eps, hdr, cur = [], None, []
    _open = gzip.open if str(path).endswith(".gz") else open
    for line in _open(path, "rt", encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        if line[0] == "{":
            d = json.loads(line)
            if "end" in d and hdr is not None:
                eps.append((hdr, np.asarray(cur, np.float64), d))
                hdr, cur = None, []
            else:
                hdr, cur = d, []
            continue
        cur.append(json.loads(line))
    return eps


def first_episodes(eps, n: int):
    """The episodes the score counts: those whose header episode index is below n, so the
    choice does not depend on the order episodes are written in, or the first n in file order
    when a header has no index. n <= 0 keeps them all."""
    if n <= 0:
        return eps
    if all(isinstance(h.get("episode"), int) for h, _, _ in eps):
        return [e for e in eps if e[0]["episode"] < n]
    return eps[:n]


def score_file(path: Path) -> dict:
    path = Path(path)
    out = {"file": str(path), "score": None}
    try:
        eps = first_episodes(episodes(path), SCORE_EPISODES)
    except (OSError, ValueError) as e:
        out["error"] = f"unreadable: {e}"
        return out
    want_map = Path(CFG["map"]).stem
    if len(eps) < 5:
        out["error"] = f"{len(eps)} episodes (< 5)"
        return out
    f, cps, gh, sz = field(), curtains(), goal_hull(), start_zone()
    prog, cp_max, fins, ends, box_only, recs = [], 0, [], [], 0, []
    for hdr, r, tr in eps:
        if hdr.get("map") != want_map:
            out["error"] = f"map {hdr.get('map')!r} is not {want_map!r}"
            return out
        if not len(r):
            out["error"] = "an empty episode"
            return out
        p = r[:, 1:4]
        d = f.sample(p).astype(np.float64)
        d0 = float(d[0])
        # the unreachable sentinel sits just above reach_max, which on sidistic is within 1% of
        # the start distance: an off-field first row must not pass for the map start
        tol = 0.02 * START_D
        if d0 >= f.reach_max - 0.5 * f.cell or not START_SPAN[0] - tol <= d0 <= START_SPAN[1] + tol:
            span = (f"{START_D:,.0f}" if START_SPAN[0] == START_SPAN[1] else
                    f"{START_SPAN[0]:,.0f} .. {START_SPAN[1]:,.0f}")
            out["error"] = (f"an episode starts at d {d0:,.0f}, not the map start "
                            f"({span} +- 2%): not an eval from the true start")
            return out
        ok = d < f.reach_max - 0.5 * f.cell
        dmin = float(d[ok].min()) if ok.any() else d0
        done = tr.get("end") == "done"
        if done and gh is not None:
            pat = hdr.get("tick_pattern_ms")
            tick_s = (float(np.mean(pat)) if pat else float(hdr.get("tick_ms", 10.0))) / 1000.0
            if not gh.finished(r, tick_s):
                done, box_only = False, box_only + 1     # the engine never fires it there
        prog.append(100.0 if done else max(0.0, 100.0 * (d0 - dmin) / d0))
        for n, lo, hi in cps:
            if np.any(np.all((p >= lo) & (p <= hi), axis=1)):
                cp_max = max(cp_max, n)
        if done:
            fins.append(len(r) * float(hdr.get("tick_ms", 10.0)) / 1000.0)
            rt = sz.record_ticks(r) if sz is not None else None
            if rt is not None:
                recs.append(rt * float(hdr.get("tick_ms", 10.0)) / 1000.0)
        ends.append(tr.get("end"))
    best = max(prog)
    frac = len(fins) / len(eps)
    s = best + 10.0 * frac
    if fins:
        s += 10.0 * max(0.0, 1.0 - min(fins) / EP_CAP_S)
    out.update({"score": round(s, 3), "best_progress_pct": round(best, 2),
                "median_progress_pct": round(float(np.median(prog)), 2),
                "finishes": len(fins), "episodes": len(eps),
                "best_finish_s": round(min(fins), 2) if fins else None,
                "max_cp": cp_max, "ends": ends, "box_only": box_only,
                "best_record_s": round(min(recs), 2) if recs else None})
    return out


def start_zone():
    """surfgym.wrclock.StartZone of the map's start trigger (the record clock's origin), else
    None."""
    global _START
    if _START is None:
        from surfgym.wrclock import StartZone
        _START = StartZone.for_map(_in_root(CFG["map"])) or False
    return _START or None


def eval_files(paths, tag=None) -> list:
    """the greedy eval files under ``paths``: traj_<step>.jsonl, and a --maps run's
    traj_<step>_<tag>.jsonl for ``tag`` (the record gate's traj_<step>_rec_*, _stoch and _mirror
    files are not evals); .jsonl.gz too, the plain file winning a tie"""
    files = []
    for p in paths:
        p = Path(p)
        files += (sorted(list(p.glob("traj_*.jsonl")) + list(p.glob("traj_*.jsonl.gz")))
                  if p.is_dir() else [p])
    pat = (r"traj_\d+" + (f"(?:_{re.escape(tag)})?" if tag else "") + r"\.jsonl(?:\.gz)?")
    keep, seen = [], set()
    for x in sorted(files, key=lambda q: (q.name.endswith(".gz"), q.name)):
        if not re.fullmatch(pat, x.name):
            continue
        stem = x.name[:-3] if x.name.endswith(".gz") else x.name
        if stem in seen:
            continue
        seen.add(stem)
        keep.append(x)
    # by the STEP in the name, not the string: the trainer pads to 10 digits, so from 10B steps
    # on traj_10041688064 would sort before traj_1359476736
    return sorted(keep, key=lambda q: (int(re.match(r"traj_(\d+)", q.name).group(1)), q.name))


def best_in(paths) -> dict:
    # greedy evals only (eval_files); this config's map's files of a --maps run too
    files = eval_files(paths, map_tag_of_config())
    scored = [score_file(x) for x in files]
    good = [s for s in scored if s["score"] is not None]
    best = max(good, key=lambda s: s["score"]) if good else None
    return {"best": best, "n_evals": len(scored), "n_valid": len(good),
            "rejected": [s for s in scored if s["score"] is None][:5]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--best", action="store_true", help="only the best eval, as JSON")
    ap.add_argument("--config", default=None,
                    help="grade against this config JSON (one map of a --maps run) instead of "
                         "autoresearch/config.json")
    ap.add_argument("--root", default=None,
                    help="what the config's map / field paths are relative to (default: repo)")
    a = ap.parse_args(argv)
    if a.config or a.root:
        use_config(a.config or CFG, root=a.root)
    if a.best:
        print(json.dumps(best_in(a.paths), indent=1))
        return
    for p in a.paths:
        pp = Path(p)
        listing = (eval_files([pp], map_tag_of_config()) if a.config
                   else sorted(pp.glob("traj_*.jsonl")))
        for x in (listing if pp.is_dir() else [pp]):
            s = score_file(x)
            if s["score"] is None:
                print(f"{x.name}: REJECTED - {s.get('error')}")
            else:
                print(f"{x.name}: score {s['score']:7.3f}  best {s['best_progress_pct']:5.1f}%  "
                      f"median {s['median_progress_pct']:5.1f}%  CP{s['max_cp']}  "
                      f"finishes {s['finishes']}/{s['episodes']}"
                      + (f" best {s['best_finish_s']:.2f} s" if s['finishes'] else "")
                      + (f" (record clock {s['best_record_s']:.2f} s)"
                         if s.get('best_record_s') is not None else ""))


if __name__ == "__main__":
    main()
