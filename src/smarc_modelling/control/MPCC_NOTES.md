# MPCC formulation notes

Design facts and reverted experiments that used to live in long comments in
`control.py` and `sam_diving_controller/controllers/DiveControllerMPC.py`.
The step-by-step tuning history (which value came after which, and why) is in
git: see `git log -p` on both files before 2026-12-10, in particular
smarc_modelling `0db4121` and smarc2 `1d897dcc`.

All observations below were made in the Unity sim with the model **before**
the handoff-02 fixes (wrong stern sign, 79 mm CG height), mostly on
`gentle_dive_test_wide_2*`. They explain the current structure; they are not
evidence about the fixed model.

## Two tangents

(History: the track tube was removed in handoff 07; the lookahead tangent
stays. See "Add-on review".)

- `t_hat` (lookahead tangent, `addons.lookahead_tangent.distance` ahead of
  `theta_hat`) feeds every cost residual. `t_local_hat` (tangent at
  `theta_hat`) feeds only the track tube.
- Feeding the lookahead tangent into the tube let the vehicle sit far from the
  spline on curves while satisfying the tube, because the perpendicular was
  measured to a line pointing off-path.
- Feeding the local tangent into the attitude/sync residuals was tried and
  reverted: the hairpin's 180 deg yaw change could no longer be spread over
  enough arc length to stay below rudder saturation, it produced tail-first
  cruising on the return leg, and a transient reverse surge at the start of the
  dive.
- Long lookahead distances (2.0, 1.0 m) made the yaw reference swing to the
  next leg while the vehicle was still on the straight dive (premature
  rotation; rudder steering against the coming turn). 0.3 m keeps the
  lookahead inside the dive approach.
- The lookahead tangent is used only if it does not point backwards relative to
  the local one (`dot > 0`); at sharp reversals the local tangent is used.
- The tube on the local tangent has an error of order
  curvature * (theta - theta_hat)^2; the trace columns `e_c_local`,
  `path_dist_actual`, `track_h_*` and `theta_pred_minus_hat_max` exist to see it.

## Residual design

(History: of these, only the heading residual is left after handoff 07;
see "Add-on review".)

- **Heading** is `atan2(cross, dot)` of the horizontal projections: one basin,
  maximum cost reverse-aligned. A direction-symmetric form (`sin(yaw_err)`)
  plus a forward-bias weight was tried: it gives two zero-cost basins separated
  by a ridge at +/-90 deg, the SQP warm start picks one at random (270 deg
  over-rotation on the return leg, or no pivot), and the ridge only disappears
  when the bias weight >= heading/2, which makes K-turns prohibitively
  expensive. Sharp turns should be shaped in the trajectory instead.
- **Pitch** residual multiplies the nose pitch by a smooth `sign(cos_align)`,
  so a descending path driven tail-first asks for nose up.
- **Speed sync** `v_theta - u*cos_align` is signed. It has a second minimum at
  u < 0 when reverse-aligned: a transient over-rotation past 90 deg can trap
  the solver in reverse (rudder authority flips with u). Seen: yaw error -113
  deg, full reverse, 17 s, 1.27 m off path. The magnitude form removes the trap
  but also the forward preference. A direction flag per path segment was the
  suggested fix.
- **Rudder/stern angle** penalties are on the raw deflection. An earlier form
  gated them by `exp(-3 rpm^2/rpm_dz^2)` (no penalty at low RPM); at cruise RPM
  that removed the penalty and the rudder parked at +/-7 deg.
- **Yaw-rate** penalty: too high (30) creates "hold a wrong heading" equilibria
  (yaw error stable at -144 deg); too low lets a runaway over-rotation grow.
  20 was the last compromise; the next knob suggested was the rudder rate
  weight, not this one.

## Area turn: stalls (handoff 06)

SAM's tightest turn (radius about 2.4 m) is wider than the area, so the turn
is a sequence of forward and reverse legs. Two kinds of stall were found.

1. Geometric trap (the handoff-05 stall, R 1.5 to 2.0). The hull lies
   tangential, nose and tail both on the inner circle (origin at
   sqrt(r_in^2 - L^2) from the centre). Every move SAM can make pushes one
   end outward to first order; only a turn about the area centre would not,
   and that is tighter than SAM can turn. The solver holds still and lets the
   heading reference run away. At the stall `diagnose()` showed circle_nose
   and circle_tail active on 41 to 50 of 60 stages with zero slack; cost
   progress_speed ~2600, centre ~1600, heading ~500; the plan stays put.
   More generally, a path that starts tangent to any circle smaller than the
   turning radius moves outward at second order. So any distance cost or
   distance bound has local minima at tangential poses. Results:
   - A pivot bound (origin within a disc) only moved the trap onto its own
     circle (R2.0 stalled at 227 to 303 deg).
   - A stronger isotropic centre weight traded it for interior stalls (1000
     and 5000 stalled everywhere).
   - A cost on the cross-hull offset was reducible only at second order.
   Fix: a soft bound |e_c| <= area.cross_offset_max on the cross-hull offset
   (the centre's distance from the hull axis line). Driving straight leaves
   it unchanged, and at the bound a leg with the required turn reduces it to
   first order. Nose and tail cannot both be on the circle when |e_c| is
   small, so the trap poses are excluded.

2. Deferred manoeuvre (R 1.5, after the fix above). The plan always starts
   its next reversal a few stages ahead, so the first control hardly changes
   and the closed loop never starts the reversal. The plan advanced by 10
   stages re-solves to a lower cost (1010 vs 1074 at the R1.5 stall at
   t = 250 s). The plan is therefore a local optimum, and warm-started RTI
   stays in its basin. A terminal weight of 0 or 10 and a 90-stage horizon
   did not help. Fix: the stall watchdog (AreaTurnController._try_shifted).
   While progress is under 3 deg per 6.6 s, it re-solves from the previous
   plan advanced by 5/10/20 stages (one per check) and keeps that if the
   cost is lower.
   Since handoff 07 these extra solves run on a second solver instance in a
   background thread (ShiftedPlanWorker): the tick that detects the stall
   hands the job over and does not wait; a later tick takes the result
   before its own solve and uses it as the warm start if it cost less than
   that tick's normal solve. In the sim the result is taken at the next tick
   (deterministic). Applying it in the tick that found it (the handoff-06
   way) made no difference: both test runs (rate weight 1e-5) stalled
   either way.

Also (handoff 06): the thrust ~ n|n| has zero gradient at n = 0. The
controller model used n*sqrt(n^2 + n0^2) with n0 = 100 rpm
(ocp.thrust_n0_rpm). On the Unity-like plant at R 1.5 the solver then settled
on 0 to 60 rpm, inside that plant's 200 rpm dead band, and nothing moved.

## Propellers and the dead band (handoff 07)

- Area mode: the solver's propeller input is s = n|n| / 500 (ocp.thrust_input
  n2). Thrust is linear in s, so the model is smooth through zero thrust
  with a physical gradient. thrust_n0_rpm is gone: it made small RPM look
  up to 2x more effective than it is (at 50 rpm), i.e. it planned on
  thrust the vehicle does not get. (The h06 code also needed it: without
  it, physical plant R 1.5: 184 deg in 900 s.)
- Path mode keeps the rpm input (the h06 path model): with n2, the turn90
  dive gave HPIPM QP failures (MINSTEP or NaN at QP iteration 1) with all
  depth actuators saturated, which no QP option removed (iteration limit,
  mu0, warm start, hpipm_mode, partial condensing); the QP data were finite
  and the bounds consistent. Path mode runs the propellers far from zero.
- RPM published: controller_base.ThrusterMap, outside the solver. Per
  propeller, the platform's thruster_deadband_rpm. Above the dead band the
  request is published; below it, a first-order sigma-delta in n|n| emits
  pulses at deadband + 10 rpm in the request's direction, each pulse and
  gap at least 0.3 s, so the average thrust is the request and the
  published RPM is never inside the dead band. The solver's stage-0
  propeller state is the request, not the pulse.
- prop_balance (1e-3 on (s1 - s2)^2) fixes the otherwise free split between
  the two propellers (h06: opposite signs on 7-22 % of ticks).
- Area mode propeller rate weight 1e-3 (was 1e-5): with the n2 input and
  1e-5 the request flipped sign every tick and the turn froze (physical
  plant, R 1.5 m: 0/6); 1e-3 completes.
- The complementarity "rpm_deadzone" constraint is removed (it was disabled
  in both modes).

## End of the path (handoff 07, 2a)

- The h06 Unity straight dive (neutral start, trace
  `h06_sd_default_neutralstart`):
  - At 25 s the vehicle was 0.5 m before the end at u = 0.34 m/s; the
    brake funnel allows about 0.14 m/s there.
  - The QP failed at that point, with LCG swinging 12 → 100 %.
  - The emergency state (VBS 0) lifted the vehicle from 1.37 m to 0.63 m.
  - It then sat 0.3 m past the end, with VBS 35–77 % and LCG 9–95 %, for
    70 s without completing.
- Causes:
  - The reference kept moving past the end of the path. Progress (theta)
    was not bounded by the path length; the progress-speed floor and the
    terminal progress target asked for 0.1 m/s at the end. The linearised
    reference therefore pointed beyond the last waypoint [I: from the h06
    code and the trace; not isolated in a test].
  - With VBS and LCG rate weights of 5e-4 and 2e-3, the Unity-like plant
    falls into a pitch/LCG limit cycle near the end [V: h07 p2/review3,
    variant "default_rates": both 90° dives fail]. The rate weights went
    to 5e-3 and 0.2, which is section 2b.
  - The old completion check (within 1 m of the last waypoint and slow)
    could not see where the vehicle was relative to the end.
- Changes:
  - **Progress is bounded.** Theta now lies between 0 and the path length
    (`set_theta_max`). The bound is soft (slack `theta`): with a hard bound,
    stage 1 became infeasible at the end, because x0 carries the previous
    v_theta.
  - **Progress target.** The target is v_target until the reference reaches
    the end, then 0. The terminal target is the smaller of
    `terminal_v_theta` and that.
  - **Completion check.** Completion needs all of the following for
    `debounce` ticks:
    - along the end tangent, within `completion.position` (0.25 m) of the
      end point;
    - across it, within `completion.lateral` (0.4 m);
    - hull axis within 10° of the end tangent (3-D angle);
    - |(u, v, w)| < 0.1 m/s;
    - not in the emergency state.
  - Why a separate lateral tolerance: a 90° turn can end 0.3 m wide of
    the path (physical plant, damping ×1.2). With a single 0.25 m radius
    that run never completed, and the solver backed the vehicle up 2 m to
    reduce the cross-track (h07 p2/cand).
  - **Metrics.** `end_errors` gives distance, along, across, angle and
    speed. The sim summary carries `end_angle_deg` and `cross_track_rms_m`.

## Test paths and the turn radius (handoff 07, 2c)

- Nose-first, the vehicle turns at a radius of about 2.4 m (h06 sweep).
- The old `turn90_dive.csv` (length 6.66 m) had a smallest horizontal
  spline radius of 0.80 m [V], a third of that, so the vehicle could not
  follow it nose-first.
- The new `turn90_dive.csv`:
  - start y = −1.8 (the sim's `PATH_START`), then a 2.6 m straight;
  - a 2.9 m-radius arc, then a 0.4 m tail;
  - smallest spline radius 2.48 m, length 7.84 m;
  - depth 0 → 1.5 m (smoothstep between 0.5 and 5.0 m of arc).
- The 2.9 m radius fills the tank's half-width:
  - the end at y = 1.5 leaves the nose 0.3 m clear of the y = 2.5 wall;
  - a longer tail after the turn does not fit.
- The 360° loop is retired from acceptance. A full loop at R ≥ 2.4 m
  needs a 4.8 m diameter, the whole 5 m tank width.

## Add-on review (handoff 07, 2b)

### Method

- Start from a plain contouring controller:
  - contour, lag and progress terms, and the heading term;
  - only the real limits: actuator bounds and rates, nose/tail against the
    walls, the platform pitch limit, the surge limit ±0.4 m/s;
  - VBS and LCG rate weights 5e-3 and 0.2.
- Add each add-on alone and run 4 cases: straight dive (S) and 90° dive
  (T), on the physical (p) and the Unity-like (u) plant.
- Settings: timeout 150 s, 20 s post-completion hold.
- Traces: `~/dev/traces/pysim/h07/p2/review3` (and `review2`: the same
  without the heading term).
- Columns: completed of 4; time (s) as Sp / Su / Tp / Tu; max cross-track
  (m) after joining, same order.

### Results

| Variant | Purpose (notes, git) | Done | Time (s) | Max cross-track (m) | Decision |
|---|---|---|---|---|---|
| plain without the heading term | — | 0/4 | — | — | the heading term is part of the core |
| plain (heading term) | yaw toward the tangent (one-basin atan2) | 4/4 | 47 / 59 / 104 / 47 | 0.54 / 0.43 / 0.60 / 0.17 | base |
| + brake funnel | stop at the end: u² ≤ 2a(d + ε) | 4/4 | 39 / 37 / 114 / 48 | **0.21 / 0.12** / 0.60 / 0.17 | **keep**: without it the straight dive runs 0.54 m past the end and reverses at −260 rpm |
| + lookahead tangent | turn early enough for the next leg | 4/4 | 50 / 39 / **41** / 38 | 0.61 / 0.39 / **0.19** / 0.13 | **keep**: the 90° turn starts on time (physical 104 → 41 s) |
| + track tube | hard-ish corridor around the path | **3/4** | 47 / 59 / ✗ / 47 | 0.54 / 0.43 / 0.59 / 0.17 | drop: Tp stops 1.3 m short |
| + angle penalties | keep stern/rudder off the stops | **3/4** | 46 / 47 / 105 / ✗ | 0.53 / 0.43 / 0.46 / 0.53 | drop: Tu stops 1.0 m short |
| + yaw-rate penalty | damp over-rotation | 4/4 | 47 / 59 / 106 / 47 | same ±0.005 | drop: no effect |
| + speed sync | tie progress to surge | 4/4 | 47 / 59 / 107 / 47 | same ±0.005 | drop: no effect |
| + pitch term | pitch along the path slope | 4/4 | 26 / 54 / 111 / 115 | 0.26 / 0.16 / 0.72 / 0.23 | drop: pitch to −25…−28°, 2 % emergency on Tu, 0.28 m depth loss after the end (Sp) |
| + end speed ramp | slow down over the last 1.5 m | 4/4 | 44 / 60 / 98 / 50 | 0.57 / 0.42 / 0.54 / 0.21 | drop: the brake funnel does this |
| + progress ratchet | theta never decreases | 4/4 | 47 / 59 / 137 / 47 | 0.54 / 0.43 / 0.50 / 0.17 | drop: Tp 30 s slower |
| + progress-speed floor | v_theta fed back ≥ 0.1 m/s | 4/4 | 47 / 60 / 105 / 47 | same | drop: no effect |
| + centre box | box on the vehicle centre | 4/4 | 45 / 57 / 124 / 48 | 0.49 / 0.38 / 0.76 / 0.17 | drop: the nose/tail limits cover the walls (brief) |
| + RPM kick | leave the zero-thrust stationary point | 4/4 | identical | identical | drop in path mode (kept in area mode) |
| VBS/LCG rate weights back to 5e-4 / 2e-3 | — | **2/4** | 56 / 35 / ✗ / ✗ | — | **retuned** to 5e-3 / 0.2 |

### Final path configuration

- The plain controller, with the brake funnel and the lookahead tangent.
- Removed from the code and the config:
  - the track tube with its `t_local_hat` parameter, and `set_track_radius`;
  - the pitch, speed-sync, rudder/stern-angle and yaw-rate residuals, with
    their weights and `smooth_sign_eps`;
  - the progress ratchet, progress-speed floor and end speed ramp;
  - the position box (`bounds.limits`, `bounds.position_box`, the slacks
    `pos_*`; `surface_z` moved to `bounds.body_points`);
  - the path-mode RPM kick;
  - `mpcc_h05_depth.yaml`: its rate weights are the default now.
- The area-turn solver loses the inactive position bounds too. Area R 1.5 m
  is unchanged (h07 p2/accept, 4/4).
- The trace keeps `e_c_local`, `track_h_*` (horizon cross-track) and
  `e_sync` as diagnostics; it loses `track_su_*`.
- The earlier sections "Two tangents" and "Residual design" describe the
  removed terms; they stay as history.

## Missions: path and area-turn segments (handoff 07, Part 3)

### Structure

- `mission.py` `MissionController` runs a list of segments. Each segment
  is a full `MPCCController` (path) or `AreaTurnController`, built at
  start.
- The ROS node (`mission` parameter) and the sim (`--mission`) run the
  same class.
- The ROS trigger (`set_path`) starts the mission; the path the client
  sends is ignored.

### Handover

- When a segment completes, the mission publishes the neutral state for
  `hold_s`.
- During the hold the next segment already steps every tick from the
  measured state (seeding, warm-up solves). What it commands is
  discarded, and its actuator memory is overwritten with what was really
  published.
- It takes over once the hold is over and its last `warm_successes`
  solves succeeded.
- The actuator state carries over: published commands, the actuator
  position estimates, the propeller requests and the dead-band pulse
  state.

### Hold length

- With `hold_s` 3 s, 1 of 12 Python runs stalled at 139° of the 180°
  turn: physical plant, start A (h07 p3/missions).
  - It sat with the heading on the reference and the propellers
    opposing, and the watchdog found nothing better.
- The same run completes with any of these [V: p3/diag]:
  - a 6 s hold;
  - `ramp_deg` 15 or 60 (instead of 30);
  - propeller rate weight 1e-2.
- So it is a fragile equilibrium, not a limit.
- The missions use `hold_s` 6. That changes no mode default.
  12/12 Python runs complete (p3/missions_hold6).

### Missions

- Mission 1, `dive_turn180_return`: path `mission_out` from (1.0, 0) at
  the surface to (4.5, 0) at 1.5 m (max slope 30°); 180° turn in a
  1.5 m-radius area at (4.5, 0); path `mission_back` to (1.5, 0) at
  1.5 m.
- Mission 2, `dive_turn360_continue`: the same dive; 360° turn; path
  `mission_on` to (7.0, 0).
- The area turn completes within `heading_tol_deg` of the target, so it
  ends 176–179° (180) or 355–359° (360). The next path segment starts
  from there; its start offset is 0.2–0.6 m from the path.

## Reverted experiments (no trace left in the code)

- **Gated anti-reverse residual** `straight_gate * max(0, -u)`, weight 100:
  no observable effect on reverse during the dive.
- **LCG-to-neutral trim attractor** `(lcg - 50) * gate_flat` and a
  pitch-toward-zero residual, `gate_flat = 1/(1 + K t_z^2)`, aimed at the LCG
  parking forward and the surge-coupled depth oscillation:
  - ungated, weight 0.02 and 0.05: LCG still parked at 95;
  - gate on horizontal tangent, weights 0.5 / 5000: fought the dive, no descent;
  - `gate_flat` with K = 200, weights 0.5 / 5000: no dive-fighting, but no
    measurable improvement of the LCG parking.
  Suggested instead: a depth-hold mode routing depth through VBS, or pitch
  toward zero everywhere with contour/lag doing the path tracking.
- **Progress target `v_target`** (with `bounds.surge` lowered in lockstep):
  0.4 -> 0.3 on the 180-degree-return trajectory, because at 0.4 the vehicle
  carried enough lateral momentum out of the pivot to overshoot the line
  ("oversteer, can't rejoin"). 0.3 -> 0.2 was tried against post-pivot sway
  and reverted: rudder force scales with v^2, so at 0.2 the yaw moment
  (~44 % of the 0.3 value) could not complete the U-turn. Post-pivot sway
  was handled instead by a shorter tail on the trajectory
  (gentle_dive_test_wide_2_pchip_y_short_tail).

## Couplings between settings

- `bounds.surge[1]` is also the v_theta upper bound and caps the lookahead
  propagation speed. Asymmetric surge bounds (e.g. +0.3/-0.4) biased the
  solver toward reverse.
- `progress.v_target` near `bounds.surge[1]` leaves no headroom; this was
  chosen to make end-of-path braking clean.
- The progress-speed floor and the forward-only ratchet were both added after
  stalls where v_theta collapsed to 0 and the reference geometry froze. The
  lookahead runs at `v_target`, not at the solver's v_theta, for the same
  reason (with v_theta at the floor the whole horizon sat inside the pivot).
- The projection window is symmetric around the last theta; a forward-only
  2 m window let the 1-D search jump to another branch of the spline at tight
  pivots (phantom 1 m theta jumps).
- `addons.end_speed_ramp` (stage targets ramp to `floor`) and
  `progress.terminal_v_theta` are set equal on purpose: a stage target of 0
  against a terminal target of 0.1 produced a 0.05 m/s creep equilibrium at
  the goal; a terminal target of 0 made the solver plan zero RPM 3 s early.
- The brake funnel with `a_brake = 0.01`, `d_eps = 0.5` caps surge at
  `sqrt(2 a (d + d_eps))`: 0.1 m/s at the goal, 0.4 m/s from about 7.5 m out.
  (The old comment described `a_brake = 0.1`, which bites only in the last
  0.3 m; the code value 0.01 bites much earlier.)
- (Removed in handoff 07.) The RPM deadzone constraint at 50 rpm was
  effectively inactive; at 300 on the real vehicle it made small positive RPM
  expensive enough that the vehicle coasted to a stop short of the goal.
- `bounds.position_box` is a soft box with penalties up to 1e9; once the
  vehicle is outside it, these penalties dominate every other cost.
