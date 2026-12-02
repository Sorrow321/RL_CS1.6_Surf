/* env.c — vectorized RL environment over pm.c. Spec: docs/03-env-design.md.
 * Batch step is OpenMP-parallel; envs never interact. Same-step autoreset with
 * terminal_obs. Triggers run AFTER the physics tick (docs/01 §2 step 5). */
#include <stdlib.h>
#include <stdio.h>
#include "sim.h"
#include <math.h>

#define SURF_MAX_GOAL_MODELS 32   /* surf_set_goal_models */

#define OBS_FIXED 15

typedef struct SurfSim {
    BspMap map;
    SurfEnvConfig cfg;
    int obs_dim;
    float frametime;
    float kill_z;
    /* spline */
    float* wp; int nwp;            /* waypoints xyz */
    float* cum;                    /* cumulative arc length per vertex */
    float* tang;                   /* unit tangent per segment [3*(nwp-1)] */
    float total_len;
    /* spawn pool (spawn_mode 2) */
    SurfState* spawn_pool;
    int32_t spawn_pool_n;
    int32_t teleport_fail;         /* 1: benign teleports end the episode */
    /* race goal: crossing this AABB (swept segment, so no tunneling at any
     * speed) ends the episode as a completion */
    int32_t goal_enabled;
    float goal_mins[3], goal_maxs[3];
    /* the engine rule for a brush timer trigger (uf2r2b2, 2026-10-31): when the goal box IS a
     * brush model's bounds (a type-1 map's trigger_multiple, zones.json's "end"), GoldSrc fires
     * it only with the player origin inside the model's CLIP HULL at the end of the move
     * (SV_TouchLinks; the box is the BoundsIntersect pre-check). goal_hull 1 (the default) finds
     * that model (goal_model > 0); 0 keeps the swept box for every goal (the pre-fix rule).
     * surf_unitfarmer2's finish *23 is three 1 u curtains whose box adds an empty triangle: 0 of
     * the round-1 incumbent's 9/9 box finishes ever entered the hull. Harness merge (operator,
     * 2026-10-31): a PLAIN box trigger keeps the swept box (its hull is that box: other maps
     * byte-identical), and uf2r2b4's surf_set_goal_model names the model explicitly. */
    int32_t goal_hull;
    int32_t goal_model;
    float goal_model_origin[3];    /* the trigger entity's origin (surf_set_goal_model; 0 auto) */
    /* a finish of SEVERAL brush triggers (operator, 2026-10-31): surf_za_loop's five
     * trigger_multiples all target the stop button, and their union box (zones.json's "end") is
     * two thirds open air no trigger covers. surf_set_goal_models lists the models and the step
     * completes on ANY of them - a plain box by the swept box (as one plain trigger above), any
     * other shape by its clip hull at the end of the move. surf_set_goal_box clears the list;
     * 0 models = the single-goal rule above (every earlier caller, byte-identical). */
    int32_t goal_nmodels;
    int32_t goal_models[SURF_MAX_GOAL_MODELS];
    uint8_t goal_models_plain[SURF_MAX_GOAL_MODELS];
    float goal_models_origin[SURF_MAX_GOAL_MODELS][3];
    /* the engine's +use rule for a BUTTON finish (2026-12-02, the user: "the engine's rule"):
     * goal_radius > 0 = the tick completes when the player ORIGIN at the end of the move lies
     * within goal_radius (Euclidean) of the goal box - CBasePlayer::PlayerUse's
     * FindEntityInSphere over the button's absmin/absmax, with no line-of-sight test (a record
     * presses surf_skyscrapers_final's stop button through a 10 u wall). Checked before every
     * other goal rule; surf_set_goal_box keeps it; 0 = off (every earlier caller, byte-identical). */
    float goal_radius;
    uint8_t* goal_hit;             /* per env: 1 on the tick it finished */
    uint8_t* pending_fail;         /* per env: force-fail on next step (Python
                                    * stagnation kill); consumed each step */
    float map_center[3];
    /* per env */
    SurfState* st;
    PmPersist* pp;
    PmTouch* touch;                /* per env: the last tick's contact planes (telemetry) */
    float* last_yaw_delta;
    int32_t* side_held;      /* --side-hold: the side bin currently latched */
    int32_t* side_tick;      /* tick of its last change */
    float* last_pitch_delta;
    uint64_t* rng;
    uint64_t (*once_used)[ONCE_WORDS];  /* consumed SF_TRIGGER_PUSH_ONCE triggers per env, 1 bit each */
    PmPersist single_pp;           /* for the single-step API (single caller) */
} SurfSim;

/* yaw action bins, ASCENDING (deg at yaw_rate_max_deg = 10): index 7 = 0, 14 = +10.
 * Must match surfgym.core.YAW_BINS. */
static const float YAW_BINS[15] = { -10.0f, -7.0f, -4.0f, -2.0f, -1.0f, -0.5f, -0.25f,
                                    0.0f, 0.25f, 0.5f, 1.0f, 2.0f, 4.0f, 7.0f, 10.0f };

/* pitch action bins, ASCENDING (deg at pitch_rate_max_deg = 10): index 3 = 0.
 * Must match surfgym.core.PITCH_BINS. */
/* Multiples of the optimal-strafe turn rate, used when cfg.yaw_adaptive.
 * k = +-1 holds wishdir exactly perpendicular (max speed gain) at any speed;
 * |k| > 1 turns harder than free, |k| < 1 lets the velocity outrun the view.
 * Range is measured, not guessed: expressing the CHAMPION's per-tick view
 * turn as a multiple of w* = atan(30/|v|) gives p50 0.87, p75 1.62, p90 2.69,
 * p95 4.23, p99 17.0, max 20.0 - i.e. it sits on the strafe optimum most of
 * the time but needs ~20x it for the top 1% of corrections. A ladder that
 * stops at 4 (the first version of this) silently removed those, capping
 * turn authority at 2.3 deg/tick at 3000 u/s where the stock bins allow 10. */
static const float K_BINS[15] = { -20.0f, -8.0f, -3.0f, -1.5f, -1.0f, -0.75f,
                                  -0.5f, 0.0f, 0.5f, 0.75f, 1.0f, 1.5f, 3.0f,
                                  8.0f, 20.0f };

static const float PITCH_BINS[7] = { -10.0f, -5.0f, -2.0f, 0.0f, 2.0f, 5.0f, 10.0f };

/* View-yaw delta for a yaw bin: fixed deg/tick, or (yaw_adaptive) a multiple
 * of the analytic optimal-strafe rate atan(30/|v_h|), clamped to the same
 * per-tick ceiling so turn authority is never larger than before. */
static float surf_yaw_delta(const SurfSim* s, const SurfState* st, int yb) {
    if (!s->cfg.yaw_adaptive)
        return YAW_BINS[yb] * (s->cfg.yaw_rate_max_deg / 10.0f);
    float vh = sqrtf(st->velocity[0] * st->velocity[0]
                     + st->velocity[1] * st->velocity[1]);
    if (vh < 1.0f) vh = 1.0f;
    float w = atanf(30.0f / vh) * (180.0f / 3.14159265358979f);
    float yd = K_BINS[yb] * w;
    float lim = s->cfg.yaw_rate_max_deg;
    if (yd > lim) yd = lim;
    else if (yd < -lim) yd = -lim;
    return yd;
}

/* CONTINUOUS view (surf_step_view): the same two formulas with the bin
 * table replaced by a float command, so a command equal to a bin's table
 * value reproduces that bin's delta bit for bit (tests/python/
 * test_view_continuous.py):
 *   yaw_adaptive   yd = clamp(k * atan(30/|v_h|) [deg], +-yaw_rate_max_deg)
 *                  - K_BINS[b] fed as k IS bin b;
 *   fixed bins     yd = clamp((k * 0.5) * (yaw_rate_max_deg / 10),
 *                             +-10 * (yaw_rate_max_deg / 10))
 *                  - k is in units where +-20 is the outermost bin, so
 *                  2 * YAW_BINS[b] fed as k IS bin b (k * 0.5 is exact and
 *                  the product is the bins' own expression);
 *   pitch          pd = clamp(cmd, +-10 * (pitch_rate_max_deg / 10)) - the
 *                  ceiling is the outermost bin's own value, so
 *                  PITCH_BINS[b] * (pitch_rate_max_deg / 10) fed as cmd IS
 *                  bin b even where 10 * (rate / 10) rounds off rate.
 * A NaN command applies 0 rather than poisoning the view angle. */
static float surf_yaw_delta_cont(const SurfSim* s, const SurfState* st,
                                 float k) {
    float yd, lim;
    if (!s->cfg.yaw_adaptive) {
        yd = (k * 0.5f) * (s->cfg.yaw_rate_max_deg / 10.0f);
        lim = 10.0f * (s->cfg.yaw_rate_max_deg / 10.0f);
    } else {
        float vh = sqrtf(st->velocity[0] * st->velocity[0]
                         + st->velocity[1] * st->velocity[1]);
        if (vh < 1.0f) vh = 1.0f;
        float w = atanf(30.0f / vh) * (180.0f / 3.14159265358979f);
        yd = k * w;
        lim = s->cfg.yaw_rate_max_deg;
    }
    if (yd != yd) yd = 0.0f;
    if (yd > lim) yd = lim;
    else if (yd < -lim) yd = -lim;
    return yd;
}

static float surf_pitch_delta_cont(const SurfSim* s, float cmd) {
    float lim = 10.0f * (s->cfg.pitch_rate_max_deg / 10.0f);
    float pd = cmd;
    if (pd != pd) pd = 0.0f;
    if (pd > lim) pd = lim;
    else if (pd < -lim) pd = -lim;
    return pd;
}

/* ABSOLUTE view targets (surf_step_view with cfg.view_mode 1 / 2, ABI 9):
 * the row is (yaw target deg, pitch target deg) and each tick moves the
 * view toward it by at most the per-tick ceiling. Recomputed EVERY tick
 * from the live velocity and yaw, so a row held for act_every ticks keeps
 * tracking a rotating velocity frame instead of staircasing.
 *   mode 1  target = heading(v_h) + cmd, heading = atan2(vy, vx) in deg
 *           (the ego frame of write_obs: x' = (cos yaw, sin yaw)); below
 *           100 u/s the base is the CURRENT yaw, so on a start platform
 *           the command is a bounded delta (cmd per tick, clamped);
 *   mode 2  target = cmd, the world yaw itself.
 * delta = wrap180(target - yaw), clamped to +-yaw_rate_max_deg. Across the
 * +-180 seam the shorter way is taken: yaw 170 -> target -170 turns +20,
 * never -340. A NaN (or infinite) command applies 0. */
static float wrap180(float d) {
    d = fmodf(d, 360.0f);
    if (d > 180.0f) d -= 360.0f;
    else if (d < -180.0f) d += 360.0f;
    return d;
}

static float surf_yaw_delta_abs(const SurfSim* s, const SurfState* st,
                                float cmd) {
    float base = 0.0f;                    /* mode 2: cmd IS the world yaw */
    if (s->cfg.view_mode == 1) {
        float vx = st->velocity[0], vy = st->velocity[1];
        float vh = sqrtf(vx * vx + vy * vy);
        base = (vh >= 100.0f)
             ? atan2f(vy, vx) * (180.0f / 3.14159265358979f)
             : st->yaw;
    }
    float yd = wrap180(base + cmd - st->yaw);
    float lim = s->cfg.yaw_rate_max_deg;
    if (yd != yd) yd = 0.0f;
    if (yd > lim) yd = lim;
    else if (yd < -lim) yd = -lim;
    return yd;
}

/* pitch: the target is clamped to the view's own [-70, 30] range first, so
 * a saturated target settles at the bound with a 0 delta (and a 0 echo in
 * obs slot 11) instead of pushing against the clamp every tick. Under
 * cfg.pitch_physics the clamped command is then mapped linearly onto the
 * game's [-89, 89] (-70 -> -89, -20 -> 0, 30 -> 89). */
static float surf_pitch_delta_abs(const SurfSim* s, const SurfState* st,
                                  float cmd) {
    if (cmd > 30.0f) cmd = 30.0f;
    else if (cmd < -70.0f) cmd = -70.0f;
    if (s->cfg.pitch_physics) cmd = (cmd + 20.0f) * (89.0f / 50.0f);
    float pd = cmd - st->pitch;
    float lim = s->cfg.pitch_rate_max_deg;
    if (pd != pd) pd = 0.0f;
    if (pd > lim) pd = lim;
    else if (pd < -lim) pd = -lim;
    return pd;
}

/* the view pitch's range (deg, + = up): the lidar-aim [-70, 30], or under
 * cfg.pitch_physics the game's +-89 (cl_pitchup / cl_pitchdown) */
static void clamp_view_pitch(const SurfSim* s, SurfState* st) {
    if (s->cfg.pitch_physics) {
        if (st->pitch > 89.0f) st->pitch = 89.0f;
        if (st->pitch < -89.0f) st->pitch = -89.0f;
    } else {
        if (st->pitch > 30.0f) st->pitch = 30.0f;
        if (st->pitch < -70.0f) st->pitch = -70.0f;
    }
}

/* the pitch the movement code gets: GoldSrc angles are + = down, the state
 * is + = up; 0 unless cfg.pitch_physics */
static float move_pitch(const SurfSim* s, const SurfState* st) {
    return s->cfg.pitch_physics ? -st->pitch : 0.0f;
}

/* ---- rng ----------------------------------------------------------------- */
static uint64_t sm64(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static float frand01(uint64_t* s) { return (float)((sm64(s) >> 40) * (1.0 / 16777216.0)); }

/* ---- spline -------------------------------------------------------------- */
static void spline_free(SurfSim* s) {
    free(s->wp); free(s->cum); free(s->tang);
    s->wp = NULL; s->cum = NULL; s->tang = NULL; s->nwp = 0; s->total_len = 0;
}

/* closest point on the polyline near seg_hint; returns progress, updates hint,
 * fills lateral (signed horizontal) and height offsets and tangent yaw */
static float spline_project(const SurfSim* s, const float* p, int32_t* hint,
                            float* lateral, float* height, float* tan_out) {
    if (s->nwp < 2) { *lateral = 0; *height = 0; tan_out[0] = 1; tan_out[1] = 0; tan_out[2] = 0; return 0; }
    int nseg = s->nwp - 1;
    if (*hint < 0) *hint = 0;
    if (*hint > nseg - 1) *hint = nseg - 1;          /* stale hints must not empty the window */
    int lo = *hint - 2, hi = *hint + 4;
    if (lo < 0) lo = 0;
    if (hi > nseg - 1) hi = nseg - 1;
    float bestd = 1e30f, bestprog = 0, bestlat = 0, besth = 0;
    int bestseg = *hint;
    const float* bt = &s->tang[0];
    for (int seg = lo; seg <= hi; seg++) {
        const float* a = &s->wp[3 * seg];
        const float* b = &s->wp[3 * (seg + 1)];
        float ab[3] = { b[0]-a[0], b[1]-a[1], b[2]-a[2] };
        float ap[3] = { p[0]-a[0], p[1]-a[1], p[2]-a[2] };
        float len2 = ab[0]*ab[0] + ab[1]*ab[1] + ab[2]*ab[2];
        float t = len2 > 0 ? (ap[0]*ab[0] + ap[1]*ab[1] + ap[2]*ab[2]) / len2 : 0;
        if (t < 0) t = 0; else if (t > 1) t = 1;
        float q[3] = { a[0]+ab[0]*t, a[1]+ab[1]*t, a[2]+ab[2]*t };
        float d[3] = { p[0]-q[0], p[1]-q[1], p[2]-q[2] };
        float dist2 = d[0]*d[0] + d[1]*d[1] + d[2]*d[2];
        if (dist2 < bestd) {
            bestd = dist2;
            bestseg = seg;
            bestprog = s->cum[seg] + sqrtf(len2) * t;
            const float* tg = &s->tang[3 * seg];
            /* signed horizontal lateral: cross(tangent_xy, d_xy).z */
            bestlat = tg[0]*d[1] - tg[1]*d[0];
            besth = d[2];
            bt = tg;
        }
    }
    *hint = bestseg;
    *lateral = bestlat;
    *height = besth;
    tan_out[0] = bt[0]; tan_out[1] = bt[1]; tan_out[2] = bt[2];
    return bestprog;
}

/* position + tangent at arc distance u (clamped) */
static void spline_sample(const SurfSim* s, float u, float* pos, float* tang, int* seg_out) {
    if (s->nwp < 2) { pos[0]=pos[1]=pos[2]=0; tang[0]=1; tang[1]=0; tang[2]=0; if (seg_out) *seg_out = 0; return; }
    if (u < 0) u = 0;
    if (u > s->total_len) u = s->total_len;
    int nseg = s->nwp - 1, seg = 0;
    while (seg < nseg - 1 && s->cum[seg + 1] < u) seg++;
    float seglen = s->cum[seg + 1] - s->cum[seg];
    float t = seglen > 0 ? (u - s->cum[seg]) / seglen : 0;
    const float* a = &s->wp[3 * seg];
    const float* b = &s->wp[3 * (seg + 1)];
    for (int i = 0; i < 3; i++) pos[i] = a[i] + (b[i] - a[i]) * t;
    v3copy(tang, &s->tang[3 * seg]);
    if (seg_out) *seg_out = seg;
}

int32_t surf_set_waypoints(SurfSim* s, const float* xyz, int32_t count) {
    if (!xyz || count < 2) return -1;
    spline_free(s);
    s->wp = (float*)malloc(sizeof(float) * 3 * (size_t)count);
    s->cum = (float*)malloc(sizeof(float) * (size_t)count);
    s->tang = (float*)malloc(sizeof(float) * 3 * (size_t)count);
    if (!s->wp || !s->cum || !s->tang) { spline_free(s); return -1; }
    memcpy(s->wp, xyz, sizeof(float) * 3 * (size_t)count);
    s->nwp = count;
    s->cum[0] = 0;
    for (int i = 0; i < count - 1; i++) {
        float d[3] = { s->wp[3*(i+1)] - s->wp[3*i], s->wp[3*(i+1)+1] - s->wp[3*i+1], s->wp[3*(i+1)+2] - s->wp[3*i+2] };
        float len = sqrtf(d[0]*d[0] + d[1]*d[1] + d[2]*d[2]);
        if (len < 1e-3f) len = 1e-3f;
        s->tang[3*i] = d[0]/len; s->tang[3*i+1] = d[1]/len; s->tang[3*i+2] = d[2]/len;
        s->cum[i+1] = s->cum[i] + len;
    }
    v3copy(&s->tang[3*(count-1)], &s->tang[3*(count-2)]);
    s->total_len = s->cum[count - 1];
    /* teleport destination progress (global projection, no hint window) */
    for (int i = 0; i < s->map.numtriggers; i++) {
        Trigger* t = &s->map.triggers[i];
        if (t->kind != TRIG_TELEPORT || !t->has_dest) continue;
        float best = 1e30f; float prog = 0;
        for (int seg = 0; seg < count - 1; seg++) {
            int32_t h = seg; float lat, hgt, tg[3];
            /* reuse projector with a forced window of one segment */
            int32_t hh = seg;
            (void)h;
            const float* a = &s->wp[3*seg]; const float* b = &s->wp[3*(seg+1)];
            float ab[3] = { b[0]-a[0], b[1]-a[1], b[2]-a[2] };
            float ap[3] = { t->dest[0]-a[0], t->dest[1]-a[1], t->dest[2]-a[2] };
            float len2 = ab[0]*ab[0]+ab[1]*ab[1]+ab[2]*ab[2];
            float tt = len2 > 0 ? (ap[0]*ab[0]+ap[1]*ab[1]+ap[2]*ab[2])/len2 : 0;
            if (tt < 0) tt = 0; else if (tt > 1) tt = 1;
            float q[3] = { a[0]+ab[0]*tt, a[1]+ab[1]*tt, a[2]+ab[2]*tt };
            float dx=t->dest[0]-q[0], dy=t->dest[1]-q[1], dz=t->dest[2]-q[2];
            float d2 = dx*dx+dy*dy+dz*dz;
            if (d2 < best) { best = d2; prog = s->cum[seg] + sqrtf(len2)*tt; }
            (void)lat; (void)hgt; (void)tg; (void)hh;
        }
        t->dest_progress = prog;
    }
    /* re-clamp every env's hint into the new spline and reproject its progress */
    for (int e = 0; e < s->cfg.num_envs; e++) {
        SurfState* st = &s->st[e];
        if (st->seg_hint < 0) st->seg_hint = 0;
        if (st->seg_hint > count - 2) st->seg_hint = count - 2;
        float lat, hgt, tg[3];
        st->progress = spline_project(s, st->origin, &st->seg_hint, &lat, &hgt, tg);
        if (st->best_progress > s->total_len) st->best_progress = st->progress;
    }
    return 0;
}

/* ---- observation --------------------------------------------------------- */
/* Depth "eyes": lidar_h x lidar_w point-hull rays around (yaw, pitch) from eye
 * height (GoldSrc view offsets: 17 standing, 12 ducked). Row 0 looks up,
 * col 0 looks left; value = hit distance / lidar_range, 1.0 = clear. */
static void write_lidar(const SurfSim* s, const SurfState* st, float* o) {
    int W = s->cfg.lidar_w, H = s->cfg.lidar_h;
    if (W <= 0 || H <= 0) return;
    float eye[3];
    v3copy(eye, st->origin);
    eye[2] += st->ducked ? 12.0f : 17.0f;
    float d2r = (float)(M_PI / 180.0);
    float range = s->cfg.lidar_range > 1.0f ? s->cfg.lidar_range : 2000.0f;
    for (int r = 0; r < H; r++) {
        float poff = s->cfg.lidar_vfov_deg * (0.5f - (r + 0.5f) / (float)H);
        float p = (st->pitch + poff) * d2r;
        float cp = cosf(p), sp = sinf(p);
        for (int c = 0; c < W; c++) {
            float yoff = s->cfg.lidar_hfov_deg * (0.5f - (c + 0.5f) / (float)W);
            float yw = (st->yaw + yoff) * d2r;
            float end[3] = { eye[0] + cp * cosf(yw) * range,
                             eye[1] + cp * sinf(yw) * range,
                             eye[2] + sp * range };
            PmTrace tr;
            trace_player(&s->map, 2, eye, end, &tr);   /* 2 = point hull */
            o[r * W + c] = tr.startsolid ? 0.0f : tr.fraction;
        }
    }
}

static void write_obs(const SurfSim* s, const SurfState* st, float last_yd,
                      float last_pd, float* o) {
    float yawr = st->yaw * (float)(M_PI / 180.0);
    float cy = cosf(yawr), sy = sinf(yawr);
    /* ego frame: x' = along yaw, y' = left */
    float vx = st->velocity[0], vy = st->velocity[1], vz = st->velocity[2];
    o[0] = ( vx * cy + vy * sy) / 1000.0f;
    o[1] = (-vx * sy + vy * cy) / 1000.0f;
    o[2] = vz / 1000.0f;
    o[3] = sqrtf(vx*vx + vy*vy) / 1000.0f;
    o[4] = st->onground != -1 ? 1.0f : 0.0f;
    o[5] = st->ducked ? 1.0f : 0.0f;
    o[6] = (st->oldbuttons & SURF_IN_JUMP) ? 1.0f : 0.0f;
    o[7] = sy;                                   /* sin(yaw): absolute heading */
    o[8] = cy;
    o[9] = st->pitch / 90.0f;
    o[10] = s->cfg.yaw_rate_max_deg > 0 ? last_yd / s->cfg.yaw_rate_max_deg : 0.0f;
    o[11] = s->cfg.pitch_rate_max_deg > 0 ? last_pd / s->cfg.pitch_rate_max_deg : 0.0f;
    o[12] = (st->origin[0] - s->map_center[0]) / 2000.0f;
    o[13] = (st->origin[1] - s->map_center[1]) / 2000.0f;
    o[14] = (st->origin[2] - s->map_center[2]) / 2000.0f;
    write_lidar(s, st, &o[OBS_FIXED]);
}

/* ---- spawn / reset ------------------------------------------------------- */
static float wrap_yaw(float y) {
    y = fmodf(y, 360.0f);
    if (y < 0) y += 360.0f;
    return y;
}

static void reset_env(SurfSim* s, int i) {
    SurfState* st = &s->st[i];
    uint64_t* r = &s->rng[i];
    memset(st, 0, sizeof(*st));
    memset(&s->pp[i], 0, sizeof(PmPersist));
    memset(s->once_used[i], 0, sizeof(s->once_used[i]));
    s->last_yaw_delta[i] = 0;
    s->last_pitch_delta[i] = 0;
    s->side_held[i] = 1;   /* neutral */
    s->side_tick[i] = -1000000;
    st->onground = -1;
    if (s->cfg.spawn_mode == 2 && s->spawn_pool_n > 0) {
        int k = (int)(sm64(r) % (uint64_t)s->spawn_pool_n);
        *st = s->spawn_pool[k];
        st->tick = 0;
        st->stuck_ticks = 0;
        st->yaw = wrap_yaw(st->yaw + s->cfg.yaw_jitter_deg * (2.0f * frand01(r) - 1.0f));
        if (s->nwp >= 2) {
            float lat, hgt, tg[3];
            if (st->seg_hint < 0 || st->seg_hint > s->nwp - 2) st->seg_hint = 0;
            st->progress = spline_project(s, st->origin, &st->seg_hint, &lat, &hgt, tg);
        } else {
            st->progress = 0;
        }
        st->best_progress = st->progress;
        return;
    }
    int curriculum = (s->cfg.spawn_mode == 1 && s->nwp >= 2 &&
                      frand01(r) < s->cfg.spawn_curriculum_frac);
    if (curriculum) {
        float u = frand01(r) * s->total_len * 0.98f;
        float pos[3], tg[3]; int seg;
        spline_sample(s, u, pos, tg, &seg);
        st->origin[0] = pos[0]; st->origin[1] = pos[1]; st->origin[2] = pos[2] + 20.0f;
        st->velocity[0] = tg[0] * 250.0f;
        st->velocity[1] = tg[1] * 250.0f;
        st->velocity[2] = tg[2] * 250.0f;
        st->yaw = wrap_yaw(atan2f(tg[1], tg[0]) * (float)(180.0 / M_PI)
                           + s->cfg.yaw_jitter_deg * (2.0f * frand01(r) - 1.0f));
        st->seg_hint = seg;
        st->progress = st->best_progress = u;
        /* settle onto walkable ground if it is just below (not onto ramps) */
        float down[3] = { st->origin[0], st->origin[1], st->origin[2] - 40.0f };
        PmTrace tr;
        trace_player(&s->map, 0, st->origin, down, &tr);
        if (tr.startsolid) st->origin[2] += 40.0f;
        else if (tr.fraction < 1.0f && tr.plane_normal[2] >= 0.7f) v3copy(st->origin, tr.endpos);
    } else {
        int n = s->map.numspawns > 0 ? s->map.numspawns : 1;
        int k = (int)(sm64(r) % (uint64_t)n);
        if (s->map.numspawns > 0) {
            v3copy(st->origin, s->map.spawns[k].origin);
            st->yaw = wrap_yaw(s->map.spawns[k].yaw
                               + s->cfg.yaw_jitter_deg * (2.0f * frand01(r) - 1.0f));
        }
        float lat, hgt, tg[3];
        st->seg_hint = 0;
        st->progress = st->best_progress = spline_project(s, st->origin, &st->seg_hint, &lat, &hgt, tg);
    }
}

/* ---- triggers (post-move; docs/01 §2 step 5) ----------------------------- */
/* returns: 0 none, 1 fail, 2 teleported (benign) */
static int apply_triggers(SurfSim* s, int env, SurfState* st) {
    const BspMap* m = &s->map;
    int uh = (s->cfg.phys.enable_duck && st->ducked) ? 1 : 0;
    for (int i = 0; i < m->numtriggers; i++) {
        const Trigger* t = &m->triggers[i];
        /* player AABB vs trigger AABB precheck */
        if (st->origin[0] + g_player_maxs[uh][0] < t->absmin[0] || st->origin[0] + g_player_mins[uh][0] > t->absmax[0] ||
            st->origin[1] + g_player_maxs[uh][1] < t->absmin[1] || st->origin[1] + g_player_mins[uh][1] > t->absmax[1] ||
            st->origin[2] + g_player_maxs[uh][2] < t->absmin[2] || st->origin[2] + g_player_mins[uh][2] > t->absmax[2])
            continue;
        if (!trigger_contains(m, t, uh, st->origin)) continue;

        if (t->kind == TRIG_HURT) {
            if (t->dmg >= 90.0f) return 1;
        } else if (t->kind == TRIG_PUSH) {
            if (t->push_once) {
                uint64_t* used = &s->once_used[env][i >> 6];
                uint64_t bit = 1ULL << (i & 63);
                if (!(*used & bit)) {
                    *used |= bit;
                    st->velocity[0] += t->pushvel[0];
                    st->velocity[1] += t->pushvel[1];
                    st->velocity[2] += t->pushvel[2];
                    if (t->pushvel[2] > 0) st->onground = -1;
                }
            } else {
                float push[3];
                v3copy(push, t->pushvel);
                if (st->base_vel_flag) {
                    push[0] += st->basevelocity[0];
                    push[1] += st->basevelocity[1];
                    push[2] += st->basevelocity[2];
                }
                v3copy(st->basevelocity, push);
                st->base_vel_flag = 1;
            }
        } else if (t->kind == TRIG_TELEPORT) {
            /* GoldSrc parity: TeleportTouch with an unresolvable target does
             * NOTHING (broken ports keep checkpoint pads whose destinations
             * were stripped — surf_src_cannonball has 5 such pads ON the
             * track; treating them as kills invented walls the real server
             * does not have) */
            if (!t->has_dest) continue;
            if (s->nwp >= 2 && t->dest_progress < st->progress - 500.0f) return 1;   /* jail/restart */
            /* benign teleport: TeleportTouch */
            st->origin[0] = t->dest[0];
            st->origin[1] = t->dest[1];
            st->origin[2] = t->dest[2] - g_player_mins[uh][2]; /* origin at hull center (current hull) */
            st->origin[2] += 1.0f;
            st->yaw = wrap_yaw(t->dest_yaw);
            v3zero(st->velocity);
            v3zero(st->basevelocity);
            st->base_vel_flag = 0;
            st->onground = -1;
            if (s->nwp >= 2) {
                /* remap via the GLOBAL dest projection (computed in surf_set_waypoints) —
                 * a windowed re-projection from a stale hint collapses on far stage jumps */
                int nseg = s->nwp - 1, seg = 0;
                while (seg < nseg - 1 && s->cum[seg + 1] < t->dest_progress) seg++;
                st->seg_hint = seg;
                st->progress = t->dest_progress;
            }
            return 2;
        }
    }
    return 0;
}

/* ---- lifecycle ----------------------------------------------------------- */
int32_t surf_abi_version(void) { return SURF_ABI_VERSION; }

SurfSim* surf_create(const char* bsp_path, const SurfEnvConfig* cfg, char* err, int32_t errlen) {
    SurfSim* s = (SurfSim*)calloc(1, sizeof(SurfSim));
    if (s) s->goal_hull = 1;      /* the engine rule for brush timer triggers (see goal_hull) */
    if (!s) return NULL;
    if (bsp_load(&s->map, bsp_path, err, errlen) != 0) { free(s); return NULL; }
    pm_init();                                 /* stuck table, before any parallel stepping */
    s->cfg = *cfg;
    if (s->cfg.num_envs < 1) s->cfg.num_envs = 1;
    if (s->cfg.lookahead_k < 0) s->cfg.lookahead_k = 0;
    if (s->cfg.phys.msec < 1) s->cfg.phys.msec = 1;
    if (s->cfg.phys.msec > 50) s->cfg.phys.msec = 50;   /* engine chops >50ms; batch path clamps */
    if (s->cfg.lidar_w < 0) s->cfg.lidar_w = 0;
    if (s->cfg.lidar_h < 0) s->cfg.lidar_h = 0;
    if (s->cfg.lidar_w == 0 || s->cfg.lidar_h == 0) s->cfg.lidar_w = s->cfg.lidar_h = 0;
    if (s->cfg.lidar_range <= 1.0f) s->cfg.lidar_range = 2000.0f;
    /* 0 is meaningful: pitch frozen at its spawn value (fixed-gaze mode);
     * only negative means "use the default" */
    if (s->cfg.pitch_rate_max_deg < 0.0f) s->cfg.pitch_rate_max_deg = 10.0f;
    if (s->cfg.view_mode < 0 || s->cfg.view_mode > 2) {
        surf_destroy(s);                  /* the oom path's own cleanup */
        if (err && errlen > 0) {
            strncpy(err, "view_mode must be 0 (delta), 1 (velocity-frame "
                    "target) or 2 (world target)", (size_t)errlen - 1);
            err[errlen - 1] = 0;
        }
        return NULL;
    }
    s->obs_dim = OBS_FIXED + s->cfg.lidar_w * s->cfg.lidar_h;
    s->frametime = (float)(s->cfg.phys.msec * 0.001);
    s->kill_z = s->cfg.kill_z <= -1e30f ? s->map.world_mins[2] - 256.0f : s->cfg.kill_z;
    for (int k = 0; k < 3; k++)
        s->map_center[k] = 0.5f * (s->map.world_mins[k] + s->map.world_maxs[k]);
    int n = s->cfg.num_envs;
    s->st = (SurfState*)calloc((size_t)n, sizeof(SurfState));
    s->pp = (PmPersist*)calloc((size_t)n, sizeof(PmPersist));
    s->touch = (PmTouch*)calloc((size_t)n, sizeof(PmTouch));
    s->last_yaw_delta = (float*)calloc((size_t)n, sizeof(float));
    s->side_held = (int32_t*)calloc((size_t)n, sizeof(int32_t));
    s->side_tick = (int32_t*)calloc((size_t)n, sizeof(int32_t));
    s->last_pitch_delta = (float*)calloc((size_t)n, sizeof(float));
    s->rng = (uint64_t*)calloc((size_t)n, sizeof(uint64_t));
    s->once_used = (uint64_t(*)[ONCE_WORDS])calloc((size_t)n, sizeof(uint64_t[ONCE_WORDS]));
    s->goal_hit = (uint8_t*)calloc((size_t)n, sizeof(uint8_t));
    s->pending_fail = (uint8_t*)calloc((size_t)n, sizeof(uint8_t));
    if (!s->st || !s->pp || !s->last_yaw_delta || !s->last_pitch_delta ||
        !s->rng || !s->once_used || !s->goal_hit || !s->pending_fail) {
        surf_destroy(s);
        if (err && errlen > 0) { strncpy(err, "oom", (size_t)errlen - 1); err[errlen-1] = 0; }
        return NULL;
    }
    return s;
}

void surf_destroy(SurfSim* s) {
    if (!s) return;
    bsp_free(&s->map);
    spline_free(s);
    free(s->spawn_pool);
    free(s->st); free(s->pp); free(s->touch); free(s->last_yaw_delta); free(s->last_pitch_delta); free(s->side_held); free(s->side_tick);
    free(s->rng); free(s->once_used); free(s->goal_hit); free(s->pending_fail);
    free(s);
}

void surf_set_teleport_fail(SurfSim* s, int32_t enable) {
    s->teleport_fail = enable ? 1 : 0;
}

void surf_get_touch(SurfSim* s, int32_t* counts, float* normals, float* points) {
    /* the last tick's contact planes per env (telemetry; see PmTouch in sim.h) */
    for (int i = 0; i < s->cfg.num_envs; i++) {
        counts[i] = s->touch[i].n;
        memcpy(&normals[(size_t)i * PM_MAX_TOUCH * 3], s->touch[i].normal,
               sizeof(s->touch[i].normal));
        memcpy(&points[(size_t)i * PM_MAX_TOUCH * 3], s->touch[i].point,
               sizeof(s->touch[i].point));
    }
}

/* 1 when the model's standing clip hull is exactly its bounds grown by the player hull: six
 * axial planes on the six faces, each node with one EMPTY side - a plain box trigger. Its clip
 * hull IS the box overlap, so the swept box stays its goal test, byte-identical with the core
 * before the clip-hull rule (operator, 2026-10-31: the finishes of the other maps were right). */
static int model_is_plain_box(const BspMap* m, int model) {
    const BModel* bm = &m->models[model];
    Hull h;
    bsp_model_hull(m, bm, 1, &h);
    int num = h.firstclipnode, n = 0, faces = 0;
    while (num >= 0) {
        if (++n > 6) return 0;
        const BClipNode* node = &h.clipnodes[num];
        const BPlane* pl = &h.planes[node->planenum];
        if (pl->type >= 3) return 0;                     /* a non-axial plane */
        int ax = pl->type, c0 = node->children[0], c1 = node->children[1];
        float lo = bm->mins[ax] + g_player_mins[0][ax], hi = bm->maxs[ax] + g_player_maxs[0][ax];
        if (fabsf(pl->dist - lo) <= 0.01f) faces |= 1 << (2 * ax);
        else if (fabsf(pl->dist - hi) <= 0.01f) faces |= 2 << (2 * ax);
        else return 0;                                   /* not a face of the grown bounds */
        if (c0 == CONTENTS_EMPTY) num = c1;
        else if (c1 == CONTENTS_EMPTY) num = c0;
        else return 0;                                   /* both sides go on: not one box */
    }
    return n == 6 && num == CONTENTS_SOLID && faces == 0x3F;
}

/* goal_model = the brush model (index >= 1) whose bounds ARE the goal box (within 0.5 u), when
 * goal_hull is on and that model is not a plain box; 0 = none (a padded button box, a hand-made
 * box, a plain box trigger): the swept box decides. */
static void goal_match_model(SurfSim* s) {
    s->goal_model = 0;
    v3zero(s->goal_model_origin);
    if (!s->goal_enabled || !s->goal_hull) return;
    for (int i = 1; i < s->map.nummodels; i++) {
        const BModel* bm = &s->map.models[i];
        int ok = 1;
        for (int k = 0; k < 3 && ok; k++)
            if (fabsf(bm->mins[k] - s->goal_mins[k]) > 0.5f
                || fabsf(bm->maxs[k] - s->goal_maxs[k]) > 0.5f) ok = 0;
        if (ok) {
            if (!model_is_plain_box(&s->map, i)) s->goal_model = i;
            return;
        }
    }
}

void surf_set_goal_box(SurfSim* s, const float* mins, const float* maxs) {
    s->goal_nmodels = 0;
    if (!mins || !maxs) { s->goal_enabled = 0; s->goal_model = 0; return; }
    v3copy(s->goal_mins, mins);
    v3copy(s->goal_maxs, maxs);
    s->goal_enabled = 1;
    goal_match_model(s);
}

void surf_set_goal_hull(SurfSim* s, int32_t on) {
    s->goal_hull = on ? 1 : 0;
    goal_match_model(s);
}

/* uf2r2b4's export (uf2r2b1's takes a third argument, the entity origin; on x86-64 an extra
 * argument is ignored, so both branches' callers are safe with this two-argument form): model >= 1
 * = that brush model's clip hull decides the finish, whatever the box matched (until the next
 * surf_set_goal_box); anything else = the swept box (goal_hull off). Origin 0. */
void surf_set_goal_model(SurfSim* s, int32_t model) {
    v3zero(s->goal_model_origin);
    if (model >= 1 && model < s->map.nummodels) {
        s->goal_hull = 1;
        s->goal_model = model;
    } else {
        s->goal_hull = 0;
        s->goal_model = 0;
    }
}

/* the armed goal model's entity origin (a trigger with an origin brush; NULL = 0) */
void surf_set_goal_model_origin(SurfSim* s, const float* origin) {
    if (origin) v3copy(s->goal_model_origin, origin); else v3zero(s->goal_model_origin);
}

int32_t surf_goal_model(SurfSim* s) { return s->goal_model; }

/* the finish is ANY of these brush models (see goal_nmodels); origins = their entities' origins,
 * 3 floats each (NULL = 0). Needs an armed goal box (surf_set_goal_box: the union, which the
 * caller keeps for everything box-shaped). Returns the count armed, 0 = cleared, -1 = refused
 * (a bad index or more than SURF_MAX_GOAL_MODELS; the previous list is cleared). */
int32_t surf_set_goal_models(SurfSim* s, const int32_t* models, const float* origins, int32_t n) {
    s->goal_nmodels = 0;
    if (!models || n <= 0) return 0;
    if (n > SURF_MAX_GOAL_MODELS) return -1;
    for (int j = 0; j < n; j++)
        if (models[j] < 1 || models[j] >= s->map.nummodels) return -1;
    for (int j = 0; j < n; j++) {
        s->goal_models[j] = models[j];
        s->goal_models_plain[j] = (uint8_t)model_is_plain_box(&s->map, models[j]);
        if (origins) v3copy(s->goal_models_origin[j], origins + 3 * j);
        else v3zero(s->goal_models_origin[j]);
    }
    s->goal_nmodels = n;
    return n;
}

int32_t surf_goal_nmodels(SurfSim* s) { return s->goal_nmodels; }

/* the engine's +use rule for a button finish (see goal_radius): r > 0 = complete with the origin
 * within r of the goal box at the end of the move; anything else = off */
void surf_set_goal_radius(SurfSim* s, float r) { s->goal_radius = r > 0.0f ? r : 0.0f; }
float surf_goal_radius(SurfSim* s) { return s->goal_radius; }

const uint8_t* surf_goal_hits(SurfSim* s) { return s->goal_hit; }

void surf_force_fail(SurfSim* s, const uint8_t* mask) {
    if (!mask) return;
    for (int i = 0; i < s->cfg.num_envs; i++)
        if (mask[i]) s->pending_fail[i] = 1;
}

/* swept segment vs AABB (slab test) — a 1u-thin finish curtain must register
 * at 3500 u/s (35u/tick), where a point-in-box check tunnels straight through */
static int seg_hits_box(const float* p0, const float* p1,
                        const float* bmin, const float* bmax) {
    float t0 = 0.0f, t1 = 1.0f;
    for (int k = 0; k < 3; k++) {
        float d = p1[k] - p0[k];
        if (d > -1e-9f && d < 1e-9f) {
            if (p0[k] < bmin[k] || p0[k] > bmax[k]) return 0;
        } else {
            float a = (bmin[k] - p0[k]) / d, b = (bmax[k] - p0[k]) / d;
            if (a > b) { float tmp = a; a = b; b = tmp; }
            if (a > t0) t0 = a;
            if (b < t1) t1 = b;
            if (t0 > t1) return 0;
        }
    }
    return 1;
}

int32_t surf_set_spawn_pool(SurfSim* s, const SurfState* pool, int32_t n) {
    if (!pool || n < 1) return -1;
    SurfState* copy = (SurfState*)malloc(sizeof(SurfState) * (size_t)n);
    if (!copy) return -1;
    memcpy(copy, pool, sizeof(SurfState) * (size_t)n);
    free(s->spawn_pool);
    s->spawn_pool = copy;
    s->spawn_pool_n = n;
    return 0;
}

int32_t surf_obs_dim(const SurfSim* s) { return s->obs_dim; }
int32_t surf_num_envs(const SurfSim* s) { return s->cfg.num_envs; }
int32_t surf_num_spawns(const SurfSim* s) { return s->map.numspawns; }
void surf_get_spawn(const SurfSim* s, int32_t i, float* origin, float* yaw) {
    if (i < 0 || i >= s->map.numspawns) { origin[0]=origin[1]=origin[2]=0; *yaw = 0; return; }
    v3copy(origin, s->map.spawns[i].origin);
    *yaw = s->map.spawns[i].yaw;
}
void surf_map_bounds(const SurfSim* s, float* mins, float* maxs) {
    v3copy(mins, s->map.world_mins);
    v3copy(maxs, s->map.world_maxs);
}

void surf_reset_all(SurfSim* s, uint64_t seed, float* obs) {
    for (int i = 0; i < s->cfg.num_envs; i++) {
        /* per-env stream derived through the mixer — a raw gamma-stride seed makes
         * neighboring envs' streams identical one position apart */
        uint64_t t = seed + (uint64_t)i;
        s->rng[i] = sm64(&t) | 1;
        reset_env(s, i);
        write_obs(s, &s->st[i], 0.0f, 0.0f, &obs[(size_t)i * s->obs_dim]);
    }
}

/* ---- the hot path -------------------------------------------------------- */
/* `view` NULL = the discrete action encoding (surf_step, unchanged);
 * otherwise [num_envs x 2] float32 (yaw command k, pitch command deg/tick)
 * replaces a[0] / a[1] (surf_step_view; those two columns are ignored).
 * Under cfg.view_mode 1 / 2 the row is (yaw target deg, pitch target deg)
 * instead - surf_yaw_delta_abs / surf_pitch_delta_abs above. */
static void step_impl(SurfSim* s, const int32_t* actions, const float* view,
                      float* obs, float* rewards, uint8_t* done,
                      uint8_t* trunc, float* terminal_obs) {
    int n = s->cfg.num_envs;
    int i;
#pragma omp parallel for schedule(static)
    for (i = 0; i < n; i++) {
        SurfState* st = &s->st[i];
        const int32_t* a = &actions[(size_t)i * 6];

        /* decode action */
        float yd, pd;
        if (view) {
            const float* v = &view[(size_t)i * 2];
            if (s->cfg.view_mode == 0) {
                yd = surf_yaw_delta_cont(s, st, v[0]);
                pd = surf_pitch_delta_cont(s, v[1]);
            } else {                      /* ABI 9: absolute targets */
                yd = surf_yaw_delta_abs(s, st, v[0]);
                pd = surf_pitch_delta_abs(s, st, v[1]);
            }
        } else {
            int yb = a[0] < 0 ? 0 : (a[0] > 14 ? 14 : a[0]);
            yd = surf_yaw_delta(s, st, yb);
            int pb = a[1] < 0 ? 0 : (a[1] > 6 ? 6 : a[1]);
            pd = PITCH_BINS[pb] * (s->cfg.pitch_rate_max_deg / 10.0f);
        }
        if (s->cfg.yaw_blend < 1.0f)   /* low-pass the turn-rate command */
            yd = s->cfg.yaw_blend * yd + (1.0f - s->cfg.yaw_blend) * s->last_yaw_delta[i];
        float fmove = (a[2] <= 0) ? -400.0f : (a[2] >= 2 ? 400.0f : 0.0f);
        int sb = a[3] <= 0 ? 0 : (a[3] >= 2 ? 2 : 1);
        if (s->cfg.side_hold_ticks > 0) {   /* --side-hold: latch the side key */
            if (sb != s->side_held[i]) {
                if (st->tick - s->side_tick[i] < s->cfg.side_hold_ticks) sb = s->side_held[i];
                else { s->side_held[i] = sb; s->side_tick[i] = st->tick; }
            }
        }
        float smove = (sb == 0) ? -400.0f : (sb == 2 ? 400.0f : 0.0f);
        int buttons = 0;
        if (a[4]) buttons |= SURF_IN_JUMP;
        if (a[5]) buttons |= SURF_IN_DUCK;   /* inert while enable_duck == 0 */
        st->yaw = wrap_yaw(st->yaw + yd);
        s->last_yaw_delta[i] = yd;
        st->pitch += pd;
        /* asymmetric view clamp: staring at featureless sky is a sensor-
         * collapse attractor (constant input -> zero gradient on where to
         * look -> permanently blind). +30 up keeps 15 deg of below-horizon
         * world in the 90-deg vfov; -70 covers every downward surf view.
         * cfg.pitch_physics: the game's +-89 instead */
        clamp_view_pitch(s, st);
        s->last_pitch_delta[i] = pd;

        /* SV_CheckMovingGround basevelocity fold */
        if (!st->base_vel_flag) {
            float sc = s->frametime * 0.5f + 1.0f;
            st->velocity[0] += sc * st->basevelocity[0];
            st->velocity[1] += sc * st->basevelocity[1];
            st->velocity[2] += sc * st->basevelocity[2];
            v3zero(st->basevelocity);
        }
        st->base_vel_flag = 0;   /* Touch re-sets it post-move */

        s->goal_hit[i] = 0;
        int forced = s->pending_fail[i];
        s->pending_fail[i] = 0;
        float prev_org[3];
        v3copy(prev_org, st->origin);
        float prev_progress = st->progress;
        int wl = 0, blocked = 0;
        /* pitch stays out of pm_tick unless cfg.pitch_physics (the contract
         * was "lidar aim only"); move_pitch negates it, the state being +up
         * and GoldSrc angles +down */
        pm_tick(&s->map, &s->cfg.phys, st, &s->pp[i],
                st->yaw, move_pitch(s, st), fmove, smove, buttons, s->cfg.phys.msec, &wl, &blocked,
                &s->touch[i]);
        st->tick++;

        int fail = 0, complete = 0;
        if (s->goal_enabled) {
            /* hull-inflated box: origin in [gmin - pmaxs, gmax - pmins] is the
             * same condition as the trigger AABB-overlap precheck above */
            int uh = (s->cfg.phys.enable_duck && st->ducked) ? 1 : 0;
            float bmin[3], bmax[3];
            for (int k = 0; k < 3; k++) {
                bmin[k] = s->goal_mins[k] - g_player_maxs[uh][k];
                bmax[k] = s->goal_maxs[k] - g_player_mins[uh][k];
            }
            if (s->goal_radius > 0.0f) {
                /* a button: the origin within goal_radius of the box (see goal_radius) */
                float d2 = 0.0f;
                for (int k = 0; k < 3; k++) {
                    float e = st->origin[k] < s->goal_mins[k] ? s->goal_mins[k] - st->origin[k]
                            : (st->origin[k] > s->goal_maxs[k] ? st->origin[k] - s->goal_maxs[k] : 0.0f);
                    d2 += e * e;
                }
                if (d2 <= s->goal_radius * s->goal_radius) {
                    complete = 1;
                    s->goal_hit[i] = 1;
                }
            } else if (s->goal_nmodels > 0) {
                /* several finish triggers: ANY of them, each by its own rule */
                for (int j = 0; j < s->goal_nmodels && !complete; j++) {
                    const BModel* gbm = &s->map.models[s->goal_models[j]];
                    const float* go = s->goal_models_origin[j];
                    float mmin[3], mmax[3];
                    for (int k = 0; k < 3; k++) {
                        mmin[k] = gbm->mins[k] + go[k] - g_player_maxs[uh][k];
                        mmax[k] = gbm->maxs[k] + go[k] - g_player_mins[uh][k];
                    }
                    if (s->goal_models_plain[j]) {
                        if (seg_hits_box(prev_org, st->origin, mmin, mmax)) complete = 1;
                    } else {
                        int inbox = 1;
                        for (int k = 0; k < 3; k++)
                            if (st->origin[k] < mmin[k] || st->origin[k] > mmax[k]) inbox = 0;
                        if (inbox) {
                            Trigger gt;
                            memset(&gt, 0, sizeof(gt));
                            gt.model = s->goal_models[j];
                            v3copy(gt.origin, go);
                            if (trigger_contains(&s->map, &gt, uh, st->origin)) complete = 1;
                        }
                    }
                }
                if (complete) s->goal_hit[i] = 1;
            } else if (s->goal_model > 0) {
                /* the engine rule (goal_hull): the box pre-check at the end of the move, then
                 * the origin inside the trigger model's clip hull for this stance */
                int inbox = 1;
                for (int k = 0; k < 3; k++)
                    if (st->origin[k] < bmin[k] || st->origin[k] > bmax[k]) inbox = 0;
                if (inbox) {
                    Trigger gt;
                    memset(&gt, 0, sizeof(gt));
                    gt.model = s->goal_model;
                    v3copy(gt.origin, s->goal_model_origin);
                    if (trigger_contains(&s->map, &gt, uh, st->origin)) {
                        complete = 1;
                        s->goal_hit[i] = 1;
                    }
                }
            } else if (seg_hits_box(prev_org, st->origin, bmin, bmax)) {
                /* pre-trigger positions: a fail teleport must not fake a finish
                 * by sweeping the respawn jump across the map */
                complete = 1;
                s->goal_hit[i] = 1;
            }
        }
        int trig = complete ? 0 : apply_triggers(s, i, st);
        if (trig == 1) fail = 1;
        if (trig == 2 && s->teleport_fail) fail = 1;   /* jail-farm guard */
        if (forced && !complete) fail = 1;             /* stagnation kill */

        /* progress + reward */
        float r = 0;
        if (s->nwp >= 2) {
            float lat, hgt, tg[3];
            st->progress = spline_project(s, st->origin, &st->seg_hint, &lat, &hgt, tg);
            if (trig != 2) r = 0.05f * (st->progress - prev_progress);
            if (st->progress > st->best_progress) st->best_progress = st->progress;
            if (st->progress >= s->total_len - 50.0f) {
                /* clamped projections report progress==total from anywhere past the
                 * last segment — completion also requires being NEAR the finish */
                const float* fin = &s->wp[3 * (s->nwp - 1)];
                float dx = st->origin[0] - fin[0], dy = st->origin[1] - fin[1], dz = st->origin[2] - fin[2];
                if (dx * dx + dy * dy + dz * dz < 150.0f * 150.0f) { complete = 1; r += 50.0f; }
            }
        }

        /* fail conditions (docs/03; water_fail=0 lets the agent swim) */
        if (wl >= 2 && s->cfg.water_fail) fail = 1;
        if (st->origin[2] < s->kill_z) fail = 1;
        st->stuck_ticks = blocked ? st->stuck_ticks + 1 : 0;
        if (st->stuck_ticks >= 5) fail = 1;

        int truncated = st->tick >= s->cfg.max_episode_ticks;
        int d = fail || complete;
        rewards[i] = r;
        done[i] = (uint8_t)d;
        trunc[i] = (uint8_t)(truncated && !d);

        float* orow = &obs[(size_t)i * s->obs_dim];
        if (d || truncated) {
            write_obs(s, st, s->last_yaw_delta[i], s->last_pitch_delta[i],
                      &terminal_obs[(size_t)i * s->obs_dim]);
            reset_env(s, i);
            write_obs(s, &s->st[i], 0.0f, 0.0f, orow);
        } else {
            write_obs(s, st, s->last_yaw_delta[i], s->last_pitch_delta[i], orow);
        }
    }
}

void surf_step(SurfSim* s, const int32_t* actions,
               float* obs, float* rewards, uint8_t* done, uint8_t* trunc,
               float* terminal_obs) {
    step_impl(s, actions, NULL, obs, rewards, done, trunc, terminal_obs);
}

void surf_step_view(SurfSim* s, const int32_t* actions, const float* view,
                    float* obs, float* rewards, uint8_t* done, uint8_t* trunc,
                    float* terminal_obs) {
    step_impl(s, actions, view, obs, rewards, done, trunc, terminal_obs);
}

void surf_set_msec(SurfSim* s, int32_t msec) {
    /* same clamp as surf_create; frametime is the cached basevelocity-fold
     * factor, pm_tick reads cfg.phys.msec itself */
    if (msec < 1) msec = 1;
    if (msec > 50) msec = 50;
    s->cfg.phys.msec = msec;
    s->frametime = (float)(msec * 0.001);
}

/* ---- state access -------------------------------------------------------- */
SurfState* surf_states_ptr(SurfSim* s) { return s->st; }

void surf_get_states(SurfSim* s, SurfState* out) {
    memcpy(out, s->st, sizeof(SurfState) * (size_t)s->cfg.num_envs);
}
void surf_set_state(SurfSim* s, int32_t env, const SurfState* st) {
    if (env < 0 || env >= s->cfg.num_envs) return;
    s->st[env] = *st;
    if (s->st[env].seg_hint < 0) s->st[env].seg_hint = 0;
    if (s->nwp >= 2 && s->st[env].seg_hint > s->nwp - 2) s->st[env].seg_hint = s->nwp - 2;
}

/* ---- exposed internals --------------------------------------------------- */
void surf_trace(SurfSim* s, const float* start, const float* end, int32_t usehull, SurfTrace* out) {
    PmTrace tr;
    trace_player(&s->map, usehull, start, end, &tr);
    v3copy(out->endpos, tr.endpos);
    v3copy(out->normal, tr.plane_normal);
    out->dist = tr.plane_dist;
    out->fraction = tr.fraction;
    out->startsolid = tr.startsolid;
    out->allsolid = tr.allsolid;
    out->ent = tr.ent;
}
int32_t surf_point_contents(SurfSim* s, const float* p) { return point_contents(&s->map, p); }

/* the goal graph's thin-wall cut (additive, 2026-12-02; surfgym.goalfield.wall_edge_bits): for each
 * voxel of an (nz, ny, nx) grid of centres mins + (i + 0.5) * cell that is free[] and whose
 * neighbour at (dx, dy, dz) is in the grid and free too, out = 1 when the POINT-hull trace between
 * the two centres is blocked by the world or a solid entity (the clip the movement physics and
 * surf_occupancy_grid use), else 0 - exact, where a sampled lattice threads past a 1 u sliver */
void surf_trace_steps(SurfSim* s, const float* mins, float cell, int32_t nx, int32_t ny, int32_t nz,
                      int32_t dx, int32_t dy, int32_t dz, const uint8_t* free_, uint8_t* out) {
    int iz;
#pragma omp parallel for schedule(dynamic, 1)
    for (iz = 0; iz < nz; iz++) {
        for (int iy = 0; iy < ny; iy++) {
            for (int ix = 0; ix < nx; ix++) {
                size_t v = ((size_t)iz * ny + iy) * nx + ix;
                out[v] = 0;
                int jx = ix + dx, jy = iy + dy, jz = iz + dz;
                if (!free_[v] || jx < 0 || jy < 0 || jz < 0 || jx >= nx || jy >= ny || jz >= nz)
                    continue;
                if (!free_[((size_t)jz * ny + jy) * nx + jx]) continue;
                float a[3] = { mins[0] + (ix + 0.5f) * cell, mins[1] + (iy + 0.5f) * cell,
                               mins[2] + (iz + 0.5f) * cell };
                float b[3] = { a[0] + dx * cell, a[1] + dy * cell, a[2] + dz * cell };
                PmTrace tr;
                trace_player(&s->map, 2, a, b, &tr);
                out[v] = (tr.fraction < 1.0f || tr.startsolid || tr.allsolid) ? 1 : 0;
            }
        }
    }
}

void surf_occupancy_grid(SurfSim* s, const float* mins, float cell,
                         int32_t nx, int32_t ny, int32_t nz, uint8_t* out) {
    int iz;
#pragma omp parallel for schedule(static)
    for (iz = 0; iz < nz; iz++) {
        for (int iy = 0; iy < ny; iy++) {
            for (int ix = 0; ix < nx; ix++) {
                float p[3] = { mins[0] + (ix + 0.5f) * cell,
                               mins[1] + (iy + 0.5f) * cell,
                               mins[2] + (iz + 0.5f) * cell };
                /* point_contents covers only the world hull; a zero-length
                 * point trace also clips solid brush entities (func_wall &
                 * co) exactly like movement physics and the C lidar do */
                int pc = point_contents(&s->map, p);
                int solid = (pc == -2 || pc == -6);
                if (!solid) {
                    PmTrace tr;
                    trace_player(&s->map, 2, p, p, &tr);
                    solid = tr.startsolid;
                }
                out[(size_t)ix + (size_t)nx * ((size_t)iy + (size_t)ny * iz)] =
                    (uint8_t)solid;
            }
        }
    }
}

/* surf_occupancy_grid's test at one point: world solid / sky, or a solid brush entity */
static int occ_point_solid(const BspMap* m, const float* p) {
    int pc = point_contents(m, p);
    if (pc == -2 || pc == -6) return 1;
    PmTrace tr;
    trace_player(m, 2, p, p, &tr);
    return tr.startsolid ? 1 : 0;
}

/* surf_occupancy_grid plus the solid that exists only in the PLAYER hulls (additive export).
 * hlcsg compiles CLIP brushes into clip hulls 1-3 and leaves them out of hull 0 (the render
 * nodes point_contents walks), so a point-hull grid shows a clip-brush ramp as open air while
 * the player surfs it: surf_src_utopia's curved ramps are CLIP brushes dressed with non-solid
 * func_illusionary pieces, and on some pool maps most ramps are built that way. The ducked hull
 * is the geometry grown by the ducked box, so a point lies inside the geometry iff the box
 * centred on it lies wholly inside the duck hull's solid: tested at the box's 8 corners (exact
 * for one convex brush). A voxel is marked only when, in addition, the box holds no point-hull
 * solid: 27 point traces cross it, 9 along each axis (a 3x3 grid of lines over the other two:
 * the faces' mid-lines and the centre), so a visible wall of ANY thickness through the box is
 * crossed. A gap narrower than the box between visible brushes, or a compiled hull that
 * overhangs a ramp's ridge (a missing edge bevel), is then left as it was, so a map with no
 * player-only solid gets exactly surf_occupancy_grid's grid.
 * out: 1 = point-hull solid (== surf_occupancy_grid), 2 = player-hull-only solid, 0 = open. */
void surf_occupancy_grid_player(SurfSim* s, const float* mins, float cell,
                                int32_t nx, int32_t ny, int32_t nz, uint8_t* out) {
    const float* bmn = g_player_mins[1];     /* the ducked box */
    const float* bmx = g_player_maxs[1];
    int iz;
#pragma omp parallel for schedule(dynamic, 1)
    for (iz = 0; iz < nz; iz++) {
        for (int iy = 0; iy < ny; iy++) {
            for (int ix = 0; ix < nx; ix++) {
                float p[3] = { mins[0] + (ix + 0.5f) * cell,
                               mins[1] + (iy + 0.5f) * cell,
                               mins[2] + (iz + 0.5f) * cell };
                uint8_t v = 0;
                if (occ_point_solid(&s->map, p)) {
                    v = 1;
                } else {
                    PmTrace tr;
                    trace_player(&s->map, 1, p, p, &tr);
                    int inside = tr.startsolid;
                    for (int k = 0; k < 8 && inside; k++) {
                        float q[3] = { p[0] + ((k & 1) ? bmx[0] : bmn[0]),
                                       p[1] + ((k & 2) ? bmx[1] : bmn[1]),
                                       p[2] + ((k & 4) ? bmx[2] : bmn[2]) };
                        trace_player(&s->map, 1, q, q, &tr);
                        inside = tr.startsolid;
                    }
                    for (int k = 0; k < 27 && inside; k++) {
                        int ax = k / 9, u = ax == 0 ? 1 : 0, w = ax == 2 ? 1 : 2;
                        float a0[3], a1[3];
                        a0[ax] = p[ax] + bmn[ax];
                        a1[ax] = p[ax] + bmx[ax];
                        a0[u] = a1[u] = p[u] + 0.5f * (bmn[u] + bmx[u])
                                      + (float)(k % 3 - 1) * 0.5f * (bmx[u] - bmn[u]);
                        a0[w] = a1[w] = p[w] + 0.5f * (bmn[w] + bmx[w])
                                      + (float)((k / 3) % 3 - 1) * 0.5f * (bmx[w] - bmn[w]);
                        if (occ_point_solid(&s->map, a0)) { inside = 0; break; }
                        trace_player(&s->map, 2, a0, a1, &tr);
                        if (tr.startsolid || tr.allsolid || tr.fraction < 1.0f) inside = 0;
                    }
                    if (inside) v = 2;
                }
                out[(size_t)ix + (size_t)nx * ((size_t)iy + (size_t)ny * iz)] = v;
            }
        }
    }
}

void surf_pm_step_usercmd(SurfSim* s, SurfState* st, float yaw, float pitch,
                          float fmove, float smove, int32_t buttons, int32_t msec) {
    /* SV_RunCmd duties: msec>50 chop into two halves, basevelocity fold, pm tick.
     * No triggers/env logic. */
    if (msec > 50) {
        int32_t half = (int32_t)(uint8_t)(msec / 2.0);
        surf_pm_step_usercmd(s, st, yaw, pitch, fmove, smove, buttons, half);
        surf_pm_step_usercmd(s, st, yaw, pitch, fmove, smove, buttons, half);
        return;
    }
    float ft = (float)(msec * 0.001);
    if (!st->base_vel_flag) {
        float sc = ft * 0.5f + 1.0f;
        st->velocity[0] += sc * st->basevelocity[0];
        st->velocity[1] += sc * st->basevelocity[1];
        st->velocity[2] += sc * st->basevelocity[2];
        v3zero(st->basevelocity);
    }
    st->base_vel_flag = 0;
    int wl, blocked;
    pm_tick(&s->map, &s->cfg.phys, st, &s->single_pp, yaw, pitch, fmove, smove, buttons, msec, &wl, &blocked,
            NULL);
    st->tick++;
}

int32_t surf_play_step(SurfSim* s, SurfState* st, float yaw, float pitch,
                       float fmove, float smove, int32_t buttons, int32_t msec) {
    if (msec > 50) {                                 /* SV_RunCmd chop */
        int32_t half = (int32_t)(uint8_t)(msec / 2.0);
        int32_t f = surf_play_step(s, st, yaw, pitch, fmove, smove, buttons, half);
        return f | surf_play_step(s, st, yaw, pitch, fmove, smove, buttons, half);
    }
    float ft = (float)(msec * 0.001);
    if (!st->base_vel_flag) {                        /* basevelocity fold */
        float sc = ft * 0.5f + 1.0f;
        st->velocity[0] += sc * st->basevelocity[0];
        st->velocity[1] += sc * st->basevelocity[1];
        st->velocity[2] += sc * st->basevelocity[2];
        v3zero(st->basevelocity);
    }
    st->base_vel_flag = 0;
    int wl = 0, blocked = 0;
    pm_tick(&s->map, &s->cfg.phys, st, &s->single_pp, yaw, pitch, fmove, smove, buttons, msec,
            &wl, &blocked, NULL);
    st->tick++;
    int trig = apply_triggers(s, 0, st);             /* post-move, like SV_TouchLinks */
    int32_t flags = 0;
    if (trig == 2) flags |= 1;
    if (trig == 1) flags |= 2;
    if (wl >= 2) flags |= 4;
    if (blocked) flags |= 8;
    return flags;
}

void surf_pm_step_single(SurfSim* s, SurfState* st, const int32_t action[6]) {
    int yb = action[0] < 0 ? 0 : (action[0] > 14 ? 14 : action[0]);
    float yd = surf_yaw_delta(s, st, yb);
    int pb = action[1] < 0 ? 0 : (action[1] > 6 ? 6 : action[1]);
    float pd = PITCH_BINS[pb] * (s->cfg.pitch_rate_max_deg / 10.0f);
    float fmove = (action[2] <= 0) ? -400.0f : (action[2] >= 2 ? 400.0f : 0.0f);
    float smove = (action[3] <= 0) ? -400.0f : (action[3] >= 2 ? 400.0f : 0.0f);
    int buttons = 0;
    if (action[4]) buttons |= SURF_IN_JUMP;
    if (action[5]) buttons |= SURF_IN_DUCK;
    st->yaw = wrap_yaw(st->yaw + yd);
    st->pitch += pd;
    clamp_view_pitch(s, st);
    /* pitch is lidar-aim only (and +up vs GoldSrc's +down): physics at 0
     * unless cfg.pitch_physics */
    surf_pm_step_usercmd(s, st, st->yaw, move_pitch(s, st), fmove, smove, buttons, s->cfg.phys.msec);
}
