/* surfcore.h — public C API of the surf simulation core (surfcore.dll)
 *
 * Contract for the Python layer (python/surfgym) and tests. See docs/03-env-design.md.
 * All arrays are caller-allocated. All floats are float32. Thread-safety: one SurfSim
 * may be stepped by one caller at a time; internally steps envs in parallel (OpenMP).
 *
 * Action encoding (int32 [num_envs x 6], see docs/03):
 *   a[0] yaw bin   0..14  -> yaw delta deg = YAW_BINS[a0] scaled so max == yaw_rate_max_deg.
 *                            ASCENDING: {-10,-7,-4,-2,-1,-0.5,-0.25, 0, 0.25,0.5,1,2,4,7,10}
 *                            (index 7 = 0 deg, index 14 = +10 deg at default rate)
 *   a[1] pitch bin 0..6   -> view-pitch delta = PITCH_BINS[a1] scaled so max ==
 *                            pitch_rate_max_deg; ASCENDING {-1,-.5,-.2,0,.2,.5,1}x rate
 *                            (index 3 = 0). Positive pitch looks UP. Pitch aims the
 *                            lidar only — it has no effect on movement physics.
 *   a[2] forward   0..2   -> forwardmove = {-400, 0, +400}[a2]
 *   a[3] side      0..2   -> sidemove    = {-400, 0, +400}[a3]
 *   a[4] jump      0..1   -> IN_JUMP held
 *   a[5] duck      0..1   -> IN_DUCK held (vanilla duck state machine when phys.enable_duck)
 *
 * Observation layout (float32 [num_envs x obs_dim], obs_dim = 15 + lidar_w*lidar_h):
 *   [0..2]   velocity in local yaw frame / 1000 (forward, left, up)
 *   [3]      horizontal speed / 1000
 *   [4..6]   flags: onground, ducked, jump_held (0/1)
 *   [7,8]    sin(yaw), cos(yaw)  (absolute heading)
 *   [9]      view pitch / 90
 *   [10]     previous yaw action delta / yaw_rate_max_deg
 *   [11]     previous pitch action delta / pitch_rate_max_deg
 *   [12..14] origin relative to map center / 2000
 *   [15..]   lidar depth image, lidar_h rows x lidar_w cols, row-major.
 *            Ray (r, c): pitch offset = +vfov/2 - vfov*(r+.5)/h (row 0 looks up),
 *            yaw offset = +hfov/2 - hfov*(c+.5)/w (col 0 looks left), offsets
 *            relative to (yaw, pitch). Value = hit distance / lidar_range,
 *            1.0 = no hit within range. Point-hull traces from eye height
 *            (origin + 17 standing / 12 ducked — CS PM_VEC_VIEW values).
 *   The old spline features are gone from obs (never authored for surf maps);
 *   spline machinery remains for progress/reward when waypoints are set.
 */
#ifndef SURFCORE_H
#define SURFCORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  ifdef SURFCORE_BUILD
#    define SURF_API __declspec(dllexport)
#  else
#    define SURF_API
#  endif
#else
#  define SURF_API __attribute__((visibility("default")))
#endif

/* usercmd button bits (HLSDK convention) */
#define SURF_IN_JUMP 2
#define SURF_IN_DUCK 4

/* Bump on EVERY struct/semantic change. The Python binding refuses to load a
 * DLL with a different value — a silently stale DLL once read sv_gravity from
 * a shifted config field and gave the player zero gravity. */
#define SURF_ABI_VERSION 10

typedef struct SurfPhys {
    float sv_gravity;         /* 800 */
    float sv_airaccelerate;   /* 100 (surf standard; engine default 10) */
    float sv_accelerate;      /* 5   (CS stock) */
    float sv_friction;        /* 4 */
    float edgefriction;       /* 2 */
    float sv_stopspeed;       /* 75  (CS stock) */
    float sv_maxspeed;        /* 320 */
    float player_maxspeed;    /* 250 (knife) */
    float sv_maxvelocity;     /* 2000, clamped per-axis */
    float sv_stepsize;        /* 18 */
    float sv_bounce;          /* 1 */
    int32_t msec;             /* 10 -> frametime = (float)(msec*0.001) */
    int32_t enable_stamina;   /* 1 = vanilla CS fuser2 */
    int32_t enable_bhop_cap;  /* 1 = vanilla PM_PreventMegaBunnyJumping (1.2f/0.8) */
    int32_t enable_duck;      /* 1 = vanilla PM_Duck/PM_UnDuck (docs/07) */
} SurfPhys;

typedef struct SurfEnvConfig {
    int32_t num_envs;
    int32_t max_episode_ticks;      /* truncation */
    int32_t lookahead_k;            /* 8 */
    float   lookahead_dt;           /* 0.25 s per lookahead point (arc length = speed*dt) */
    int32_t spawn_mode;             /* 0 = map spawns; 1 = spline curriculum;
                                       2 = spawn pool (surf_set_spawn_pool) */
    float   spawn_curriculum_frac;  /* P(spline spawn) when spawn_mode==1, e.g. 0.99 */
    float   yaw_rate_max_deg;       /* 10 */
    float   yaw_jitter_deg;         /* 5 */
    float   kill_z;                 /* fail below this; <= -1e30f -> auto (map min z - 256) */
    int32_t water_fail;             /* 1 (default): waterlevel>=2 ends the episode (surf
                                       training); 0: swimming allowed (play client) */
    float   pitch_rate_max_deg;     /* 10; max view-pitch delta per tick */
    int32_t lidar_w;                /* 16; 0 disables the lidar block */
    int32_t lidar_h;                /* 8 */
    float   lidar_hfov_deg;         /* 120 */
    float   lidar_vfov_deg;         /* 90 */
    float   lidar_range;            /* 2000; depth normalization + max trace length */
    SurfPhys phys;
    /* adaptive yaw (0 = off): interpret a[0] as a MULTIPLE of the analytic
     * optimal-strafe turn rate w* = atan(30/|v_h|) instead of a fixed
     * deg/tick. At sv_airaccelerate 100 the air impulse is saturated, so the
     * speed-maximizing wishdir is exactly perpendicular to velocity and the
     * view must rotate at w* to hold it -- 6.8 deg/tick at 250 u/s but only
     * 0.57 at 3000. A fixed bin ladder cannot express both, and the gain
     * window is +-arcsin(30/|v|) (+-0.5 deg at racing speed), so quantization
     * error costs the whole air-accel term. With this on, "strafe optimally"
     * is the single constant action k = +-1 at every speed. */
    int32_t yaw_adaptive;
    /* exponential blending of the applied per-tick yaw delta:
     * yd = yaw_blend * yd_cmd + (1 - yaw_blend) * last_applied.
     * 1.0 (default) = off, bit-identical (the branch is skipped). */
    float   yaw_blend;
    /* minimum hold of the side key (A/D) in ticks: a change within this many
     * ticks of the last change is ignored. 0 = off, bit-identical. */
    int32_t side_hold_ticks;
    /* ABI 9: how surf_step_view reads its (yaw, pitch) row. 0 (default) =
     * the continuous DELTA command documented at surf_step_view. 1 / 2 =
     * ABSOLUTE TARGETS, (yaw target deg, pitch target deg): every tick the
     * core turns toward the target by at most yaw_rate_max_deg /
     * pitch_rate_max_deg. 1 = the yaw target is an OFFSET from the heading
     * of the horizontal velocity, atan2(vy, vx) (below 100 u/s the base is
     * the current yaw, so the command is a bounded delta); 2 = the yaw
     * target is the world yaw itself. Ignored by surf_step. */
    int32_t view_mode;
    /* ABI 10: the game's view pitch. 0 (default) = the view pitch only aims
     * the lidar: clamped to [-70, 30] and the movement code gets pitch 0.
     * 1 = as in CS 1.6: the movement code gets the view pitch (GoldSrc sign,
     * + = down), so PM_LadderMove and PM_WaterMove read the full view
     * direction (walk and air movement flatten it, and roll is 0: the record
     * servers send rollangle 0), and the view spans the game's +-89
     * (cl_pitchup / cl_pitchdown). Under view_mode 1 / 2 the pitch TARGET
     * keeps its [-70, 30] command scale and is mapped linearly onto
     * [-89, 89] ((cmd + 20) * 89 / 50), so every tool that turns a policy's
     * z into a command row is unchanged; the delta / bin commands are
     * deg/tick as before. */
    int32_t pitch_physics;
} SurfEnvConfig;

/* Full per-env state — POD, for recording/curriculum/debug and single-step drivers.
 * Will grow duck/waterjump fields when tier-2 replay lands (docs/05). */
typedef struct SurfState {
    float origin[3];
    float velocity[3];
    float basevelocity[3];
    float yaw;                /* deg, kept in [0,360) */
    float pitch;              /* view pitch deg, clamped [-70, +30], + = up; lidar aim
                                 only. Asymmetric: an all-sky view is a sensor-collapse
                                 attractor (constant input, zero look-direction gradient).
                                 cfg.pitch_physics 1: the game's [-89, 89], and it steers
                                 ladder and water movement */
    float fuser2;             /* stamina ms countdown */
    int32_t base_vel_flag;    /* FL_BASEVELOCITY equivalent */
    int32_t onground;         /* -1 airborne, else solid index (0 = world) */
    int32_t oldbuttons;       /* previous cmd buttons (jump edge trigger) */
    int32_t ducked;           /* reserved; 0 while enable_duck == 0 */
    int32_t tick;             /* ticks since episode start */
    int32_t seg_hint;         /* spline segment window anchor */
    float progress;           /* arc length along spline */
    float best_progress;
    int32_t stuck_ticks;      /* consecutive stuck/allsolid ticks (5 -> fail) */
    int32_t induck;           /* bInDuck: duck transition in progress */
    float duck_time;          /* flDuckTime ms countdown (1000 at press) */
    float waterjumptime;      /* ms; > 0 while leaping out of water */
    float movedir[3];         /* waterjump ledge-push direction (-50 * wall normal) */
} SurfState;

typedef struct SurfTrace {
    float endpos[3];
    float normal[3];          /* faces the motion */
    float dist;
    float fraction;           /* 1.0 = clean */
    int32_t startsolid;
    int32_t allsolid;
    int32_t ent;              /* -1 none, 0 world, >0 solid brush entity index */
} SurfTrace;

typedef struct SurfSim SurfSim;

/* ---- lifecycle ---------------------------------------------------------- */
SURF_API int32_t  surf_abi_version(void);           /* returns SURF_ABI_VERSION */
SURF_API SurfSim* surf_create(const char* bsp_path, const SurfEnvConfig* cfg,
                              char* err, int32_t errlen);   /* NULL on error, err filled */
SURF_API void     surf_destroy(SurfSim* s);
SURF_API int32_t  surf_obs_dim(const SurfSim* s);
SURF_API int32_t  surf_num_envs(const SurfSim* s);

/* Track polyline in map units; >= 2 points. Returns 0 ok, -1 bad input. */
SURF_API int32_t  surf_set_waypoints(SurfSim* s, const float* xyz, int32_t count);

/* Spawn pool for spawn_mode 2: resets copy a random pool entry (full SurfState —
 * author origin/yaw/velocity, leave the rest zero), re-zero episode fields, and
 * apply the config yaw jitter. The pool is copied; >= 1 entry. 0 ok, -1 bad. */
SURF_API int32_t  surf_set_spawn_pool(SurfSim* s, const SurfState* pool, int32_t n);

/* enable=1: any benign map teleport ends the episode as a fail in the batch
 * step (surf maps teleport fallers to a jail cell where circling farms
 * path-length reward forever — ending the episode makes falling terminal).
 * Additive opt-in export; default 0. The play client is unaffected. */
SURF_API void surf_set_teleport_fail(SurfSim* s, int32_t enable);

/* Race finish zone: an episode completes (done, not fail) when the player's
 * swept per-tick segment crosses this AABB (hull-inflated, so parity with
 * engine trigger touch; swept, so thin zone brushes can't be tunneled at any
 * speed). Pass NULL to disable. Additive export; default off. */
/* contact telemetry (additive, 2026-09-27): the planes each env's movement hit on the last tick
 * (every FlyMove clip plane + the ground it stands on), with the player origin at impact.
 * counts[num_envs]; normals / points [num_envs][SURF_MAX_TOUCH][3]. */
#define SURF_MAX_TOUCH 8
SURF_API void surf_get_touch(SurfSim* s, int32_t* counts, float* normals, float* points);
SURF_API void surf_set_goal_box(SurfSim* s, const float* mins /*3*/,
                                const float* maxs /*3*/);
/* Per-env view [num_envs]: 1 exactly on the batch tick that env crossed the
 * goal (already autoreset by the time the caller reads it). Valid until
 * surf_destroy; contents mutate every step. */
SURF_API const uint8_t* surf_goal_hits(SurfSim* s);
/* The engine rule for a brush timer trigger (additive, 2026-10-31): with goal_hull on (the
 * default) a goal box that IS a brush model's bounds (zones.json's "end" on a type-1 map) is
 * completed only with the player origin inside that model's clip hull at the end of the move
 * (GoldSrc SV_TouchLinks); a box that is no model's bounds keeps the swept-box rule. 0 = the
 * swept box for every goal (the pre-fix rule). surf_goal_model: the matched model, 0 = none. */
SURF_API void surf_set_goal_hull(SurfSim* s, int32_t on);
SURF_API int32_t surf_goal_model(SurfSim* s);
/* uf2r2b4 (--goal-hull): model >= 1 = that brush model's clip hull decides the finish,
 * whatever the box matched (until the next surf_set_goal_box); else the swept box. A plain
 * box trigger keeps the swept box under the default auto match (its hull IS that box).
 * surf_set_goal_model_origin: the armed model's entity origin (NULL = 0), after it. */
SURF_API void surf_set_goal_model(SurfSim* s, int32_t model);
SURF_API void surf_set_goal_model_origin(SurfSim* s, const float* origin /*3 or NULL*/);
/* A finish of SEVERAL brush triggers (operator, 2026-10-31; surf_za_loop: five trigger_multiples
 * on the stop button): after surf_set_goal_box (their union box, which stays the box for
 * everything box-shaped), the step completes on ANY listed model - a plain box by its swept box,
 * any other shape by its clip hull at the end of the move. origins: 3 floats per model (NULL = 0).
 * Returns the count armed (0 = cleared, -1 = refused: a bad index or more than 32).
 * surf_set_goal_box clears the list. surf_goal_nmodels: the armed count. */
SURF_API int32_t surf_set_goal_models(SurfSim* s, const int32_t* models,
                                      const float* origins /*3*n or NULL*/, int32_t n);
SURF_API int32_t surf_goal_nmodels(SurfSim* s);
/* The engine's +use rule for a BUTTON finish (additive, 2026-12-02): r > 0 = the step completes
 * when the player origin at the end of the move is within r (Euclidean) of the goal box - the
 * button's absmin/absmax, as CBasePlayer::PlayerUse's FindEntityInSphere reaches it, with no
 * line-of-sight test - checked before every other goal rule and kept by surf_set_goal_box;
 * 0 = off (byte-identical). surf_goal_radius: the armed radius. */
SURF_API void surf_set_goal_radius(SurfSim* s, float r);
SURF_API float surf_goal_radius(SurfSim* s);
/* Mark envs (mask[i] != 0) to end as a FAIL on their next batch tick — the
 * Python-side stagnation kill ("no progress toward the goal in N seconds").
 * Consumed once; a goal crossing on the same tick wins over the kill. */
SURF_API void surf_force_fail(SurfSim* s, const uint8_t* mask /*[num_envs]*/);
/* Override the physics tick length (ms, clamped 1..50) for every SUBSEQUENT
 * surf_step. Additive export (--tick-ms): the batch step reads cfg.phys.msec
 * once per call, so a Python driver realises a NON-INTEGER mean tick (the
 * WR demo's 7.63 ms = 131 fps) as a repeating integer sequence - 8,8,7,... -
 * by calling this before each step. Calling it with the config value is a
 * no-op, so the 10 ms path is byte-identical. */
SURF_API void surf_set_msec(SurfSim* s, int32_t msec);

/* ---- hot path ----------------------------------------------------------- */
/* Same-step autoreset: done envs are reset in place; obs row = NEW episode's first obs,
 * terminal_obs row = the ended episode's true final obs (rows for non-done envs untouched). */
SURF_API void surf_reset_all(SurfSim* s, uint64_t seed, float* obs);
SURF_API void surf_step(SurfSim* s, const int32_t* actions,
                        float* obs, float* rewards, uint8_t* done, uint8_t* trunc,
                        float* terminal_obs);
/* CONTINUOUS VIEW (ABI 8): the same step with `view` [num_envs x 2] float32
 * = (yaw command, pitch command) replacing the yaw/pitch BINS of the action
 * row (a[0], a[1] are ignored; a[2..5] keep their meaning):
 *   yaw command k   yaw_adaptive: delta = clamp(k * atan(30/|v_h|) deg,
 *                   +-yaw_rate_max_deg) - the bins' own formula with the
 *                   K_BINS table replaced by k, so K_BINS[b] fed as k IS
 *                   bin b, bit for bit. Fixed bins: delta = clamp((k/2) *
 *                   (yaw_rate_max_deg/10), +-outermost bin), i.e. +-20 is
 *                   the outermost bin and 2*YAW_BINS[b] fed as k IS bin b.
 *   pitch command   delta = clamp(cmd, +-outermost pitch bin), deg/tick.
 * yaw_blend and side_hold_ticks apply exactly as on the discrete path, and
 * the action echo in obs slots 10/11 is the applied delta as before. NaN
 * commands apply 0. surf_step is unchanged and byte-identical to ABI 7.
 * ABSOLUTE TARGETS (ABI 9, cfg.view_mode 1 / 2): the row is (yaw target
 * deg, pitch target deg) instead.
 *   yaw    target = heading(v_h) + cmd (mode 1; heading = atan2(vy, vx) in
 *          deg, or the CURRENT yaw when |v_h| < 100 u/s) or cmd itself
 *          (mode 2); delta = wrap180(target - yaw) clamped to
 *          +-yaw_rate_max_deg, applied where the delta path applies its
 *          delta (yaw_blend filters it, slot 10 echoes it). Recomputed
 *          EVERY tick from the live velocity and yaw, so a row held for
 *          act_every ticks tracks a rotating velocity frame.
 *   pitch  target clamped to [-70, 30] (cfg.pitch_physics 1: then mapped
 *          linearly onto the game's [-89, 89]); delta = clamp(target -
 *          pitch, +-pitch_rate_max_deg). NaN targets apply 0. */
SURF_API void surf_step_view(SurfSim* s, const int32_t* actions,
                             const float* view,
                             float* obs, float* rewards, uint8_t* done,
                             uint8_t* trunc, float* terminal_obs);

/* ---- state access ------------------------------------------------------- */
SURF_API void surf_get_states(SurfSim* s, SurfState* out /* [num_envs] */);
/* ZERO-COPY view of the internal state array [num_envs]. Valid until
 * surf_destroy; contents mutate in place on every step/reset. Read-only use
 * from the caller side (writes belong to surf_set_state). */
SURF_API SurfState* surf_states_ptr(SurfSim* s);
SURF_API void surf_set_state(SurfSim* s, int32_t env, const SurfState* st);

/* ---- exposed internals (tests, tools, parity) --------------------------- */
SURF_API void    surf_trace(SurfSim* s, const float* start, const float* end,
                            int32_t usehull /* 0 stand, 1 duck, 2 point */, SurfTrace* out);
SURF_API int32_t surf_point_contents(SurfSim* s, const float* p); /* CONTENTS_* (world + contents ents) */
/* The goal graph's thin-wall cut (additive, 2026-12-02): out[v] = 1 when voxel v and its neighbour
 * at (dx, dy, dz) are both free[] and the POINT-hull trace between their centres (mins +
 * (i+0.5)*cell) is blocked by the world or a solid entity; 0 otherwise. Layout as
 * surf_occupancy_grid. OpenMP-parallel. */
SURF_API void surf_trace_steps(SurfSim* s, const float* mins, float cell, int32_t nx, int32_t ny,
                               int32_t nz, int32_t dx, int32_t dy, int32_t dz,
                               const uint8_t* free_, uint8_t* out);

/* Solid-occupancy voxel grid for GPU vision precompute: out[ix + nx*(iy + ny*iz)]
 * = 1 if the point mins + (i+0.5)*cell is solid, else 0. OpenMP-parallel. */
SURF_API void surf_occupancy_grid(SurfSim* s, const float* mins, float cell,
                                  int32_t nx, int32_t ny, int32_t nz, uint8_t* out);
/* Additive: the same grid plus the solid only the PLAYER hulls hold (CLIP brushes - hlcsg
 * leaves them out of hull 0): out = 1 point-hull solid (== surf_occupancy_grid), 2 = inside
 * player-hull-only solid (the ducked box centred on the point lies wholly inside the duck
 * hull's solid and holds no point-hull solid), 0 = open. OpenMP-parallel. */
SURF_API void surf_occupancy_grid_player(SurfSim* s, const float* mins, float cell,
                                         int32_t nx, int32_t ny, int32_t nz, uint8_t* out);

/* One physics tick at usercmd level — the parity-harness primitive (docs/05 tier 2). */
SURF_API void surf_pm_step_usercmd(SurfSim* s, SurfState* st, float yaw, float pitch,
                                   float fmove, float smove, int32_t buttons, int32_t msec);

/* One INTERACTIVE tick: usercmd step + live map triggers (teleports/boosters/hurt),
 * using env slot 0's push-once bookkeeping. For the human play client.
 * Returns flags: 1 = teleported, 2 = killed (trigger_hurt; a destless
 * teleport is INERT — GoldSrc TeleportTouch no-ops on missing targets),
 * 4 = waterlevel >= 2 (swimming, unsupported), 8 = stuck/trapped in solid. */
SURF_API int32_t surf_play_step(SurfSim* s, SurfState* st, float yaw, float pitch,
                                float fmove, float smove, int32_t buttons, int32_t msec);
/* Thin discretizing wrapper over the above using the action encoding at top. */
SURF_API void surf_pm_step_single(SurfSim* s, SurfState* st, const int32_t action[6]);

/* ---- map info ----------------------------------------------------------- */
SURF_API int32_t surf_num_spawns(const SurfSim* s);
SURF_API void    surf_get_spawn(const SurfSim* s, int32_t i, float* origin /*3*/, float* yaw);
SURF_API void    surf_map_bounds(const SurfSim* s, float* mins /*3*/, float* maxs /*3*/);

#ifdef __cplusplus
}
#endif
#endif /* SURFCORE_H */
