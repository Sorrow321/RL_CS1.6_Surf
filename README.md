# RL_Surf: reinforcement learning agents that surf Counter-Strike 1.6

Agents trained from scratch with deep reinforcement learning learn to surf CS 1.6 maps in a fast
re-implementation of the game's movement physics. They use **no human gameplay data**: no
demonstrations, no hand-made routes. Every route is found by the learning algorithm itself. Agents
trained with one generic recipe, with no map-specific tuning, finish **81 maps that have a world record
on speedrun.eu**, and on **11 of them the agent is faster than the world-record run**, timed on the
same clock in our simulator.

![The agent (top) and the world-record run (bottom) on surf_princessburglar_b26](media/readme/princessburglar_finish.jpg)

**Videos**

* [All 81 maps against the world records](https://www.youtube.com/watch?v=PBnrkzJFiJM) (53 min): the
  agent's own runs, including the 11 in the table below.
* [surf_princessburglar_b26](https://www.youtube.com/watch?v=8aJ1ooh3Vvc), considered the hardest map:
  an earlier video of the fastest line the expert loop's search found (59.40 s).
* [surf_src_sidistic](https://www.youtube.com/watch?v=vZkLsSVVvAM), also a hard map: an earlier video.

## Results

Maps where the agent is faster than the world-record run (simulator, one clock for both runs):

| Map | AI agent | World record, our clock | Official record |
|---|---:|---:|---|
| surf_princessburglar_b26 | **1:07.122** | 1:15.180 | 1:15.22 by スズキ (2025-12-20) |
| surf_src_sidistic | **1:50.768** | 1:55.924 | 1:55.99 by krs (2024-07-28) |
| surf_freeland | **34.025 s** | 37.811 s | 38.59 s by Fizz (2024-10-18) |
| surf_sabuleum | **41.009 s** | 45.139 s | 45.15 s by Tomik (2025-08-28) |
| surf_lostgarden_big | **2:26.272** | 2:38.996 | 2:39.79 by Tomik (2023-04-28) |
| surf_whatever | **22.088 s** | 23.925 s | 24.92 s by ÐƐЛØ (2024-06-16) |
| surf_floatstation | **8.081 s** | 8.698 s | 11.00 s by sharLo (2023-08-25) |
| surf_petrus_lite | **26.519 s** | 27.728 s | 27.74 s by SHALL WE? (2022-11-08) |
| surf_sg_guater | **22.387 s** | 23.331 s | 23.36 s by FiZz (2023-08-05) |
| surf_ph_xd | **26.113 s** | 27.104 s | 28.19 s by dawsonn (2025-07-26) |
| surf_prechasm | **15.203 s** | 15.539 s | 15.54 s by JiZz (2025-01-28) |

How to read these numbers:

* **Everything runs in our simulator.** The record runs are replayed from their speedrun.eu demos and
  timed with the same clock as the agent, from leaving the start zone to reaching the finish, so their
  times can differ from the official ones. The agent's runs have not been checked in the real game yet.
* **Buttons are boxes.** For simplicity the agent does not interact with buttons. On maps where the timer
  starts or stops with a button, a box around the button stands in for it, and a run finishes when the
  player enters the box, which can happen through a floor or a wall. Both runs are timed with the same
  box.
* **Not every map is optimized for speed.** These times come from ordinary training runs; pushing every
  map toward the record would take far more compute.

![Both paths through surf_lostgarden_big, bird's-eye view](media/readme/lostgarden_big.jpg)

## How it works

* **Simulator.** A C port of the GoldSrc player movement code (`src/`): air acceleration, surf ramps,
  ducking, ladders, the map's real collision hulls, triggers and teleports. It runs thousands of
  players in parallel at the record demos' frame rate (7.63 ms ticks, about 130 frames per second), and
  it is checked tick by tick against the inputs recorded in human demos.
* **What the agent sees.** A 64x32 depth image rendered on the GPU; an image channel showing how far
  each visible point is from the finish, along a geodesic distance field computed from the map
  geometry; its velocity; and the direction and distance to the finish along that field. It never sees
  its absolute position.
* **What it does.** It aims its view (continuous yaw and pitch, relative to its velocity) and holds or
  releases the movement keys, about 33 decisions per second.
* **Reward.** Mainly progress toward the finish along the distance field, paid only when the agent beats
  its best progress so far in the run, plus a bonus for finishing and a small time penalty.
* **Training.** PPO on one GPU: 1,024 players in parallel, rollouts of 32 decisions, a 20-second
  discount horizon.
* **Exploration.** A novelty bonus over position and speed, and a search stage: when training stalls, a
  tree search in the simulator, started from the agent's own states, looks for a way past the obstacle,
  and the agent then practises along the line its own search found.
* **Faster times (optional, per map).** An expert loop alternates a beam search around the current
  policy with training on the faster lines it finds. On surf_src_jive it cut the median time from
  36.47 s to 35.19 s. None of the runs in the table above used it.

The final per-map recipe ("v14", 160 trainer flags) is `incumbent_recipe` in
[`autoresearch/config.json`](autoresearch/config.json).

**Training cost.** About 370,000 environment steps per second on one RTX 5080 (282,000 on an RTX
4080). With the final recipe, from scratch, the first finish on each benchmark map took:

| Map | Steps | About |
|---|---:|---:|
| surf_petrus_lite | 0.30 B | 15 min |
| surf_src_celestial | 0.68 B | 30 min |
| surf_edgeflow_blue200 | 0.98 B | 45 min |
| surf_src_cannonball | 2.42 B | 1.8 h |
| surf_unitfarmer2 | 3.10 B | 2.3 h |
| surf_src_sidistic | 4.00 B | 3 h |
| surf_princessburglar_b26 | 17.29 B | 13 h |

**Not solved yet.** The main results come from one agent per map. One shared agent finishes all seven
benchmark maps, and a distilled student covers most of its training maps, but no agent yet finishes a
map it has never seen on its own; with test-time search, 3 of 9 held-out maps.

## Repository layout

```
src/            the C simulator core (BSP collision, player movement, the batched environment)
python/         the surfgym package and the trainer (train_fast.py); play.py, a playable client
tools/          launch (run_arm.sh), record (record_ckpt.py), render (render_pov.py), search
                (beam_tas.py), the expert loop (exit_local.py), the dashboard, map and zone tools
autoresearch/   renting GPU boxes and launching the recipe on them (box.py, config.json)
maps/           benchmark maps with their start/finish zones (*.zones.json)
viewer/         a browser viewer for maps and recorded runs
docs/           design notes and the research ledger (research-results.md)
tests/          C and Python tests
```

## Getting started

```bash
./build.sh --test                     # build the core (Linux; build.ps1 on Windows) and run its tests
python python/play.py                 # play a map yourself with CS 1.6 movement

# train from scratch on one map with the final recipe (written for a Linux GPU box, see DEPLOY.md)
RECIPE=$(python3 -c "import json; print(' '.join(json.load(open('autoresearch/config.json'))['incumbent_recipe']))")
SCRATCH=1 MAP=maps/surf_petrus_lite.bsp bash tools/run_arm.sh my_petrus $RECIPE

python tools/record_ckpt.py runs/my_petrus/ckpt_latest.pt --episodes 9   # record greedy runs
python tools/render_pov.py runs/my_petrus/traj_X.jsonl                    # render the agent's view
python tools/dashboard.py                                                 # training dashboard
```

## Research log

[`docs/research-results.md`](docs/research-results.md) records every experiment since August 2026:
what was run, the numbers and the verdict, including the many things that did not work. A paper is in
preparation.

## Credits and license

World-record demos come from [speedrun.eu](https://speedrun.eu); all credit to their holders. They are
used only for analysis and for the comparison videos, never for training. Counter-Strike and Half-Life
are trademarks of Valve Corporation; this project is not affiliated with Valve (see
[NOTICE.md](NOTICE.md)). The code is released under the GNU GPLv3 ([LICENSE](LICENSE)).
