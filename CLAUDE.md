# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`armik` — a from-scratch Cartesian IK control layer for the myCobot 280 (Jetson Nano), built on `pymycobot`, for a university thesis on human-likeness in robot-arm reaching motions. `pymycobot` is used only as a serial codec (`send_angles()`/`send_angle()`); this package reimplements FK/IK/planning in Python because the firmware's own `send_coords()` has no partial constraints, fails silently on unreachable targets, and can't be inspected or debugged.

The whole repo is one Python package, `thesis_armik_pkg/` — there is no other subproject.

## Commands

Install (from `thesis_armik_pkg/`):
```bash
pip install numpy pymycobot
pip install -e .
```

First-time hardware bring-up, in this order (not optional — step 2 validates the DH table against the physical arm):
```bash
python3 scripts/test_arm.py --mock --yes             # 1. maths + flow, no hardware
python3 scripts/verify_fk.py --port /dev/ttyTHS1     # 2. does the DH table match THIS arm?
python3 scripts/test_arm.py --port /dev/ttyTHS1      # 3. does it actually move?
```

The Jetson is shared: another student's robot server, `shared-growth-workstation.service`, starts at boot and keeps `/dev/ttyTHS1` open, so armik's reads fail and streamed moves stutter while it runs. Run `scripts/take_arm.sh` before a hardware session (stops it, checks the port is free) and `scripts/release_arm.sh` after (starts it again). armik's `ArmConnection` also refuses to open a port another process holds, and `sudo python3 scripts/diag_port.py` reports who holds it and how it was started.

**Laptop as the brain.** The Jetson is slow at planning, so the laptop can run any armik script while the Jetson only relays the serial port. On the Jetson, `scripts/arm_bridge.py` pipes TCP ⇄ `/dev/ttyTHS1` byte for byte. It listens on the direct-cable address `192.168.50.2:9000`, with the laptop at `192.168.50.1` through a USB Ethernet adapter. `ArmConnection` accepts `socket://host:port` (or `tcp://`) ports and hands pymycobot a pyserial socket with `TCP_NODELAY` set (`_open_mycobot` in `connection.py`), so the protocol and no-wait writes are unchanged. The RealSense plugs into the laptop. `scripts/Vision/base_calib.json` is optional: without it the demo uses the measured `BASE_MARKER_POSE` alone. Two wrapper scripts do everything; run each with `--setup` once first:
- `jetson_bridge.sh` sets up the static cable address, then runs `take_arm.sh` → `arm_bridge.py` → `release_arm.sh` (the release always runs on exit).
- `laptop_demo.sh` sets up a Python 3.12 venv at `~/.venv-py/armik312` (pyrealsense2 / mediapipe have no 3.14 wheels), the RealSense udev rules and the `jetson-link` nmcli profile. It reports whether a `base_calib.json` is in use, waits up to 30 s for the bridge, then runs the demo: `human` / `robot` as the first argument picks `demo_human.py` / `demo_robot.py`, otherwise `demo_no-profiles.py`. Extra arguments go to the demo.
```bash
./scripts/jetson_bridge.sh               # on the Jetson (Ctrl-C when done)
./scripts/laptop_demo.sh [human|robot] [--on-hand]     # on the laptop
```

There is no pytest/unittest suite and no CI. Validation is done by standalone, self-contained scripts in `scripts/` (`test_arm.py`, `test_lock.py`, `test_path.py`, `test_gripper_tcp.py`, `verify_fk.py`, ...), each printing its own PASS/FAIL stage banners; most support `--mock` (no hardware) and `--yes` (skip the confirmation prompt). There's no "run a single test" — each script *is* one suite; run the whole script.

Movement-profile scripts (the current focus of thesis work) live in `scripts/Profiles/` and run the same way:
```bash
python3 scripts/Profiles/<name>.py --mock --yes            # simulate, no hardware
python3 scripts/Profiles/<name>.py --port /dev/ttyTHS1     # real hardware
python3 scripts/Profiles/<name>.py --mock --yes --rviz     # simulate + stream to RViz2 (needs Study-docker, see below)
python3 scripts/Profiles/<name>.py --compile-only          # rehearse + save the run, no arm connected
python3 scripts/Profiles/<name>.py --recompile ...         # ignore the saved run, rehearse again
```

**Compiled runs** (`HighH-LowR.py`, `HighH-HighR.py`, `LowH-HighR_v2.py`, `LowH-LowR.py`): each rehearses its whole run on a simulated arm into a "tape" of finished plans, then plays it back. `scripts/Profiles/_compiled.py` saves that tape to `scripts/Profiles/compiled/<name>.json` (portable JSON, committed to git) keyed by a SHA-256 of the script, every `armik/*.py`, every `scripts/Profiles/_*.py` except `_rviz_bridge.py`, and `RANDOM_SEED`. A matching key loads the tape and skips the rehearsal; any edit to those files (even a comment) re-rehearses and re-saves. `RANDOM_SEED = None` is never cached. Workflow: `--compile-only` on the laptop → commit `compiled/` → pull on the Jetson, which then only plays back.

## Architecture

### `armik/` package — read in this order (bottom-up dependency order, per its own README)

1. `config.py` — DH table, joint limits, and every tuning constant (single-joint timing, jerk dials, IK weights). **Read this first** — almost all package behavior is a constant here, not code.
2. `kinematics.py` — FK, geometric/task Jacobian, Euler↔matrix, `check_joint_limits`/`check_workspace_bounds`.
3. `ik.py` — weighted damped-least-squares IK with partial (per-axis) constraints.
4. `connection.py` — `ArmConnection`: thread-safe wrapper around pymycobot (or the mock), converts float deg/s to the firmware's integer 0–100 speed field. Streamed setpoints and gripper commands are written **without waiting for the firmware's reply** (`config.ASYNC_SEND` / `ASYNC_GRIPPER`): pymycobot's default call waits up to 0.5 s for a reply and re-sends, and an occasional lost reply froze the stream mid-move (the long-standing random stutter; measured with `scripts/diag_stream.py`). `config.MIN_COMMAND_GAP_S` keeps a short quiet time after each such write, because the firmware drops a command that arrives right behind another.
5. `mock.py` — `MockMyCobot`, an offline stand-in with instantaneous/perfect tracking, used whenever `--mock` is passed.
6. `blending.py` — Hermite multi-waypoint blending, used by `Arm.send_path`.
7. `jerk.py` — `JerkInjector`, the deliberate-jitter engine (tremor/twitch/stutter) — the *opposite* of the package's internal min-jerk smoothing, used to make motion visibly shaky for comparison. All-zero dials = byte-identical smooth motion.
8. `arm.py` — the public API, class `Arm`.

### `Arm` (`armik/arm.py`)

Talks to hardware only through `ArmConnection`, guarded by a single lock. Two motion regimes, toggled with `set_single_joint(bool)`:
- **Blended/Cartesian** (`_execute`): streams a planned path at `config.CONTROL_RATE_HZ` on an absolute-deadline schedule.
- **Single-joint** (`_execute_single_joint` / `_drive_joint`): moves one joint at a time, blocking until arrival. `_drive_joint` re-sends a stalled command (stall detected via `SINGLE_JOINT_STALL_S`/`SINGLE_JOINT_PROGRESS_DEG`, up to `SINGLE_JOINT_RESEND_MAX` retries) to work around a firmware quirk where a motion packet is occasionally dropped.

Every plan is validated end-to-end (`plan_coords`/`plan_path`: IK-solve → check → stream) before anything is sent to hardware — planning and execution are deliberately separate steps.

Jerk dials live directly on the `Arm` instance (`arm.jerk`, `arm.random_twitch`, `arm.twitch_intensity`, `arm.jerk_seed`), backed by one persistent `JerkInjector`. In single-joint mode there's no control-rate stream to carry a tremor, so jerk instead shows up as a "stutter": `config.STUTTER_TYPE` selects a lateral WOBBLE (jittered sub-commands before a clean settle) vs. a STOP-and-go hesitation (the joint halts at random points mid-travel via `conn.stop()`, then resumes) — both implemented inside `_drive_joint`'s poll loop together with `_jerk_stutter()`.

### Units (easy to get wrong)

Internally everything is **mm and degrees**. The public `Arm` API (`send_coords`/`get_coords`) uses **cm** for position, degrees for orientation/joints, cm/s for speed — the conversion happens only in `_cm_to_mm`/`_mm_to_cm` in `arm.py`. **Naming hazard:** `arm.send_coords(...)` (cm, partial constraints) vs. `arm.conn.raw.send_coords(...)` (pymycobot's own, mm, full pose only) — confusing the two is a silent 10x error, not a crash.

`config.JOINT_1_HEIGHT_CM` is documentation-only — do **not** add it to z; the DH table's `d1` already accounts for the base height (see the comment above it in `config.py`).

### Movement-profile scripts (`scripts/Profiles/`)

Standalone and deliberately copy-pasted rather than sharing a base class — each script's docstring says which sibling it "mirrors." Common shape: CONSTANTS → geometry/state-check helpers → MOTION functions (drive the `Arm` directly) → PREFLIGHT (dry-run every waypoint with `plan_coords`/`plan_path` before any real motion) → MAIN (argparse, build segments, instantiate `Arm`, optionally wire up `RvizBridge`, run the cycle loop, home, `finally: arm.close()`). All import `armik` via a `sys.path.insert` hack (they sit two levels below the package root).

Current family, by choreography:
- `LowH-HighR.py` — single-joint SWING(J1) / DESCEND / LIFT(J2..J4).
- `LowH-HighR_v2.py` — coordinated grab: J1+J6 co-rotated swing, multi-joint lift/descent.
- `LowH-HighR_v3.py` — like v1 but lift is J2-only.
- `HighH-LowR.py` — randomized parabolic arcs, jittered apex/position, random pick order, scripted "recoil" nudge.
- `HighH-LowR_v2.py` — same arcs, J6 hard-frozen at HOME for the whole run.
- `HighH-HighR.py` — deterministic clone of `HighH-LowR.py`: fixed apex (`APEX_Z_CM`), constant tip speed, no randomness — same every run.
- `LowH-LowR_v2.py` — "animal" profile built on `HighH-LowR.py`: gripper shut the whole run, used as a beak to push each cube in a straight line to its target, with random pull-back "adjustments" mid-push (`ADJUST_*`); ends looking straight ahead (no nod).

Shared dials worth knowing: `NUDGE_CYCLE` (which "reach" cycle triggers a scripted interruption; `-1` disables) appears in every profile script; `STUTTER_TYPE` lives centrally in `armik/config.py` rather than per-script.

### Vision (`scripts/Vision/`)

Camera-guided pick-and-place (OpenCV, kept out of `armik`). ArUco DICT_4X4_50: one ID per cube — cube k carries ID k on all six faces (0-5; 0-2 the robot's, 3-5 the participant's: `_vision.ROBOT_CUBE_IDS`/`HUMAN_CUBE_IDS`, `cube_owner()`), 2.85 cm on 3.4 cm tiles; BASE 10 and TARGET 11 (8 cm). `make_markers.py` prints BASE/TARGET + cube 0 on one A4 page; `--cubes-only` prints a page with only the cube tiles (one column per cube; `--cube-ids 4 5` picks which). Because a cube shows the same ID on every face, `_vision.detect_all()` keeps every sighting and `cubes_from_faces()` returns `{cube_id: estimate}`; `reach_cube.py`/`capture_scene.py`/`calibrate_base.py` track one cube, chosen with `--cube-id` (default 0). `_vision.py` holds the shared constants (incl. `BASE_MARKER_POSE`, the base marker's pose in the robot frame), the camera layer (`--source realsense` via pyrealsense2, or `v4l2`) and the pose maths. Order: `make_markers.py` → `calibrate_camera.py --from-realsense` (factory intrinsics; the chessboard flow is the fallback) → `calibrate_base.py` (hand-guided teach pairs → `base_calib.json`) → `reach_cube.py` (SPACE starts / stops a pick-and-place; state machine tracks whether a cube is held; the tip aims at cube centre + `GRASP_OFFSET_MM`, a gripper-frame pad offset, and beyond ~28 cm the gripper leans outward about the pad line, up to `MAX_GRASP_TILT_DEG`, ~33 cm; `--cube-z depth` (default with a RealSense) measures each cube face's height above a table plane fitted in the same depth image (bias cancels) and places it on its colour ray at that height — exactly table mode when resting, but the cube can be held in the air, `table` assumes it rests on the table (what `calibrate_base.py`/`capture_scene.py` use); `--on-hand` carries the cube to `DROP_POS_CM` and opens once a hand is held still under it — MediaPipe Hands in `_hands.py`, distance from depth). `reach_cube.py` stops mid-move through `AbortableConnection`, an `ArmConnection` subclass whose `send_angles()` raises once SPACE is pressed — no `armik/` change needed. The study-like demo: robot and participant exchange every cube in turn; cubes always in table mode, SPACE once then automatic, `--on-hand` for the robot's hand-overs. Its shared part is `_demo.py`: the exchange constants (`ROBOT_CUBE_IDS`/`HUMAN_CUBE_IDS`/`ROBOT_FIRST`, an `EXCHANGE_AREA_CM` rectangle, `HUMAN_PUTAWAY_CM` slots — used in list order, the first participant cube handed over goes to the first slot whatever its ID (`Exchange.slot_of`), `PICKUP_DELAY_S`), `DemoScene`, `Exchange`, the overlay and `run_demo()`. It also holds its own copy of everything the demos used to take from `reach_cube.py` (HOME, the grasp geometry `GRASP_OFFSET_MM`/tilt/`plan_orientation`, gripper handling `GRIP_*`, `DROP_POS_CM`/`HandWatch`, `AbortableConnection`, the scene/runner logic, now in standalone `DemoScene`/`DemoRunner`); the demos don't import `reach_cube`, so tune those in `_demo.py` (reach_cube.py keeps its own copy, for `sim_pick_rviz.py` etc.). Profile-specific dials (speeds, arcs, gaze, legs, jerk) live in `demo_human.py` / `demo_robot.py`. A demo script subclasses `DemoRunner` and overrides `_steps(t)` (the moves of one transfer, from `_plan_transfer`'s dict) and, with `REST_WHILE_WAITING`, `_rest()` (the idle pose: the end of every transfer, and where the arm waits while the participant is due). The study now uses only two profiles (the online study found human-like and robot-like to be opposites, so the Low-Low / High-High scripts are no longer used): `demo_human.py` (Humanlike: parabolic arcs that gaze at the cube / landing spot via `scripts/Profiles/_gaze.py` and level to the grasp orientation on arrival, falling back to weaker gaze (`GAZE_STRENGTHS`, `GAZE_MAX_JOINT_DPS`), then no gaze, then a straight line; while carrying it tilts at most `CARRY_MAX_TILT_DEG` from straight down; rests in the look configuration `IDLE_CONFIG_J123_DEG`, head on the Exchange Area, gripper nearly shut; every pick goes rest → looks at the cube (wrist only) → reaches, the arc running on into the final straight descent in the same move (the carry likewise starts with its lift; on the last turn the return and the nod are one stream, `NOD_START_DELAY_S`); every move of a transfer is planned ahead before the first one (`PREPLAN_ENABLED`, on a simulated planner arm, `DemoRunner.plan_from(q, fn)`) and used only if the arm is within `PREPLAN_TOL_DEG` of its planned start; the gripper opens during the reach and closes on the way back, sent mid-move by `_GripTimer` as in `HighH-LowR.py`; after a release it returns to the look configuration looking back at the cube (a port of `HighH-LowR.py`'s `_return_looking_back`); after putting a participant's cube away that return has its own `PUTAWAY_*` dials and, when the robot's turn is next, the head turns from the placed cube straight to the robot's next cube (`DemoRunner.next_cube_center`, from `Exchange.robot_cube_seen`, the last steady sighting) so the next look is skipped, and after the exchange's last turn it plays that profile's nod, the `NOD_*` dials, ending straight ahead (`NOD_END_LOOK_AREA = False`); every joint move and arc is slowed to the servos' real top speed, `HW_MAX_JOINT_DPS = DEG_PER_S_AT_SPEED_100 / STREAM_SPEED_GAIN` (`HW_SPEED_CAP`), since armik's `MAX_JOINT_SPEED_DPS = 500` lets plans ask for more than the firmware can do (saturated setpoints, then catch-up = stutter), and tiny moves are sped up out of the crawl zone (`CRAWL_FIELD`, `LOOK_SKIP_DEG`); the return is timed by joint travel, not by waypoint; a look target more than `LOOK_WRIST_MAX_BEARING_DEG` round from the head's heading (e.g. a cube at -x, +y) turns J1 too, like turning the body (`_base_turn_for`), or no reach is plannable from the look) and `demo_robot.py` (Robotlike: straight legs along one axis at a time — up, along x and y (the order whose corner can be followed), down in one descent from the travel height (no stop above the cube / spot, `HOVER_STOP`) — each leg at a constant speed with short smooth ramps (`LEG_PROFILE = "trapezoid"`, `LEG_RAMP_S`, `LEG_RATE_HZ`; `retime()` re-times armik's `plan_coords` line, armik itself untouched, because armik's min-jerk timing crawls at each end where the servos jitter), slowing down only where a joint would exceed the servos' top speed (`LEG_SPEED_LIMIT = "local"`; near the edge of reach) with ramps long enough for `LEG_MAX_JOINT_ACCEL_DPS2` (a hard stop overshoots: the wiggle at HOME), and of the x / y orders and U transits that can be followed the one the servos drive fastest (`ROUTE_CHOICE = "fastest"`), gripper always down, stop-and-go jerk toggled by `JERK_ENABLED`, rests at HOME — except when the next turn is the robot's, `SKIP_HOME_BEFORE_ROBOT_TURN`: it goes on at the carry height to its next cube along a U of straight legs — out along x to `U_TRANSIT_X_CM`, across along y, along x to the cube — clear of the base; returns to HOME as straight legs x → y → z, on every return with `HOME_LINEAR_PATH`, else only after the last turn, stopping within `HOME_TOL_CM` of HOME with no settling move; an x / y leg shorter than `MIN_LEG_CM` is folded into the other and the wrist turns during the longest leg (`YAW_ON_LONGEST_LEG`), both to avoid correction-like motion; every transfer is rehearsed first on the planner arm (`PREPLAN_ENABLED`), recording each step's leg plans and holds, which are replayed if the arm is within `PREPLAN_TOL_DEG` of their start). Hooks for this in `_demo.py`: `DemoRunner._lead_steps(t)` (steps before `_steps`, default HOME when needed) and `next_turn_is_robot` / `is_last_turn` (set by `Exchange._go`). `_demo.TIMING_LOG` prints, before every move, where the time since the last one went (`[gap]`: serial reads, planning, gripper, waits). `_demo.MOTION_LOG` writes every streamed move (run clock, step, live / replayed / reanchored, start deviation, commanded setpoints) to `scripts/Vision/logs/<profile>_<date>.jsonl` (git-ignored); the `[run]` lines and the overlay show the same run clock, and `V` toggles a minimal overlay (clock + step only) for filming. Plans made ahead are bent onto the measured pose before streaming (`_demo.anchor_plan`, `REANCHOR_REPLAY`) instead of jumping to their planned start. `diag_robot_profile.py` diagnoses `demo_robot.py`'s stutter / stops / wrong-way hops: `--analyze [LOG]` reads the motion logs offline; on the arm (`--port`, `--mock --yes`) it tests twelve candidate causes R1..R12 (R10: low-speed jitter, plus an `old` variant with the previous dials; R11: whole-leg vs local slowdown and the corner rule; R12: background planning vs stream timing) (each explained in plain words) by temporary overrides of the demo's dials, on made-up transfers in the air, no camera. **Planning ahead across turns** (`_demo.PlanAhead`, both profiles): at start-up (`PLAN_AT_START`) every robot turn whose cube is seen and whose start pose the profile can predict (`start_pose_for_turn` hook) is planned; while a transfer runs, the next robot turn is planned from its planned end (`PLAN_NEXT_IN_BACKGROUND`, via `DemoRunner.on_planned` / `notify_planned`); cubes hidden at the start are planned once seen (`PLAN_HIDDEN_CUBES`). The planning runs on a shadow runner (the profile's class on a mock arm) in a separate spawned process (`PLAN_IN_PROCESS`; a thread competes for the GIL and bunches the stream's setpoints). Profiles provide `prepare(t, q_arm)` (picklable result, robot: the rehearsal tape, human: the `_Seg`s as tuples), `planned_start(t)` and use the result in their "plan ahead" step; `Exchange._go` hands it to `start_transfer(prepared=)` only if the cube is within `PLAN_CUBE_TOL_CM` / `PLAN_YAW_TOL_DEG` of where it was planned for and the planned start within `PLAN_START_TOL_DEG`; the overlay shows `planning trajectories ...` / `trajectories ready`. Dials changed at run time are not seen by the planning process. `diag_human_profile.py` is the human profile's diagnostic (H1 the servos' real speed at speed 100 -- the basis of both profiles' cap, H2 `--analyze` crawling / saturated setpoints, H3 old vs new dials on made-up transfers, H4 background planning vs stream timing, H5 the -x, +y cube); it imports `diag_robot_profile`'s helpers (`run_variant(runner_cls=, transfers=)`, `analyze`, `background_planning_test`). `demo_no-profiles.py` keeps the plain linear moves. `aruco_cube.py` is the older stage-1 overlay demo (6x6 by default). Without the robot: `capture_scene.py` (host, laptop webcam; saves `scene.json` once BASE/TARGET/cube are steady for 3 s, robot placed on the BASE marker's centre) → `sim_pick_rviz.py` (in the Study-docker container: same `Runner` on a mock arm, streamed to RViz through `_rviz_bridge.py`'s optional `target_zone` / `reach_ring` / `live_cube_source`; terminal keys SPACE, R, WASD/ZX).

### Study profiles (`scripts/Vision/Profiles/`)

The simpler, self-contained rewrite of the two study demos: `study_human.py` (Humanlike) and `study_robot.py` (Robotlike). `demo_human.py`, `demo_robot.py` and `_demo.py` are kept only as a reference. The two scripts don't import each other.
- **Shared code:** `study_robot.py` was assembled from `study_human.py`'s runner, perception, exchange and IK / grasp helpers, so those parts are identical copies. A fix to one of them must be made in both scripts by hand.
- **Starting from the last setpoint:** both scripts compare a plan's start with the **last commanded** setpoint (`Runner.q_now()`), never the measured pose. The servos droop 1–2° short, and planning from the reading caused correction hops.
- **Holds:** a hold (an identical setpoint) is not re-sent.
- **`study_robot.py`'s legs:** straight legs as `demo_robot.py`, with the same dials. Each leg is built as follows:
  - polished IK every `LEG_IK_SPACING_CM`, checked against the straight line (`LEG_MAX_DEV_MM`);
  - Savitzky–Golay smoothing;
  - joints that barely move made exactly constant or linear (`LINEARIZE_DEG`): the descent jitter was J1 / J5 / J6 dithering;
  - demo_robot's trapezoid timing (`_speed_profile`) at `LEG_RATE_HZ`.
- **Routes:** each is chosen by a quick coarse-IK check of the candidates (`_route_tiers`: single line, x / y orders, U transits, diagonal), at the travel height or else after a straight drop to the approach height. A transfer is a few streams (to cube / to spot / retreat + IDLE), with the `PHASE_DELAY_S` holds inside them.
- **Gripper:** it opens while moving (`GRIP_OPEN_WHILE_MOVING`).
- **Put-aways:** participant cubes are put away squared (`SQUARE_PUTAWAY`), so the pose after a put-away (`above_slot_pose`) is known ahead and every robot turn can be pre-computed (`Exchange.start_pose_for`).
- **Jerk:** the stops (`JERK_ENABLED`) are inserted at plan time.
- **Shared constants only:** `_study_config.py` (cube IDs, Exchange Area, put-away slots, `PICKUP_DELAY_S`, cube stability), with no code. Everything that may differ per profile, the grasp offset and gripper values included, lives in each script.
- **Idle poses:** each profile has its own; there is no shared HOME. `study_robot.py`'s `IDLE_ROBOT` is a joint pose (the old HOME moved 2 cm toward the base along x; at 5 cm the straight x → y legs at the carry height have no IK), and the robot profile's dials and labels say IDLE, not HOME (`IDLE_LINEAR_PATH`, `SKIP_IDLE_BEFORE_ROBOT_TURN`, `start_idle()`, ...). `study_human.py`'s `IDLE_HUMAN` holds J1..J3, and the full pose is `rest_pose(table_z)`, with the head on the Exchange Area. `H` goes to the profile's idle pose. At start-up both go there `STARTUP_IDLE_DELAY_S` (2 s) after launch, before SPACE; the robot uses a joint move for this, since its start pose is unknown.
- **Camera overlay:** the BASE marker is outlined where it is detected (`SHOW_BASE_OUTLINE`). The reach circle (`MAX_DOWN_REACH_CM`, `SHOW_REACH_CIRCLE`) is drawn 1 px wide in a fixed dark green. The tip dot (`SHOW_TIP`) is the FK of the last commanded setpoint, so there is no serial read; the arm is read only when that setpoint is unknown, every `TIP_POLL_S`. As with the rest of the overlay, none of these are drawn while the arm moves (`QUIET_CAMERA_WHILE_MOVING`).
- **Imports:** `study_human.py` imports only `armik`, `_study_config` and `../_vision.py` (perception and drawing). It does **not** import `_demo.py`, `Profiles/_gaze.py` or `_celebrate.py`; the gaze maths it needs is copied in.
- **Moves:** every move is a finished joint-space stream built in the script:
  - dense-Cartesian IK, polished to `IK_POLISH_TOL`;
  - a Savitzky–Golay-smoothed joint path (`SMOOTH_WINDOW`, checked against `SMOOTH_MAX_DEV_MM`);
  - timing by tip arc length with eased ends, sampled at `CONTROL_RATE_HZ`;
  - slowed to `HW_MAX_JOINT_DPS`. Arcs and returns slow down only where a joint would exceed it (`SHORT_MOVE_SPEEDUP`: 0 = the whole move evenly, the old behaviour, 1 = only where needed; `SPEEDUP_SMOOTH_S` sets how gradually). Otherwise a short path with a big J2 / wrist swing crawls. Looks and the nod are slowed evenly.
- **Grasp / release overlap:** the close command goes out `GRASP_CLOSE_LEAD_S` before the reach ends, as a grip on the reach's stream (`Move.add_grip`, step `("grasp", lead)`), and the arm waits only `GRIP_WAIT_S - lead`. After a release the return starts `RELEASE_MOVE_AFTER_S` after the open command, with the jaws still opening (the check only asks that they started).
- **Streaming:** its own absolute-deadline loop (`Runner._stream`), with gripper commands sent inline at their tick.
- **Arcs:** they swing round the base (`ARC_CYLINDRICAL`). The gaze is a pure swing of the tool axis toward the cube (no twist), fading in and out by path fraction (`GAZE_LOCK_FRAC` / `GAZE_LEVEL_FRAC`).
- **Neck:** looks keep J4/J5 inside `NECK_J4_RANGE_DEG` / `NECK_J5_RANGE_DEG`; when that isn't enough, J1 turns by the smallest amount that aims (`look_pose`).
- **Planning:** a whole transfer (a `Tape`) is planned before its first move, and nothing is planned while the arm moves.
  - `PRECOMPUTE_TRAJECTORIES` (or `--precompute on|off`): every robot turn whose cube is seen at start-up is planned in a SCAN / PLANNING phase before SPACE is accepted.
  - Participant turns are planned during the `PICKUP_DELAY_S` countdown.
- **Camera:** while the arm moves, the camera loop skips marker detection (`QUIET_CAMERA_WHILE_MOVING`).
- **Reporting:** every move prints and logs (`scripts/Vision/logs/study_human_*.jsonl`) its peak deg/s, reversals, zig-zags (back-and-forth under `ZIGZAG_DEG`: jitter) and late ticks.
- **Running it:** `--sim-scene` runs without a camera (made-up cubes, a simulated participant), and `--sim-scene --no-window` runs headless to FINISHED:
```bash
python3 scripts/Vision/Profiles/study_human.py --mock --sim-scene --no-window   # flow + smoothness check
python3 scripts/Vision/Profiles/study_robot.py --mock --sim-scene --no-window   # (same for the robot)
python3 scripts/Vision/Profiles/study_human.py --port socket://192.168.50.2:9000  # laptop + bridge
./scripts/Vision/Profiles/run_study.sh human|robot [args]   # same, via the laptop_demo.sh-style launcher
```
`run_study.sh` is the study scripts' counterpart of `laptop_demo.sh`. It activates the venv, brings up the cable link, waits for the bridge and runs `study_<profile>.py` with the bridge port. Its `--setup` runs `laptop_demo.sh --setup`.

### RViz mock visualization (`--rviz`)

Mock-only — profile scripts force it off unless `--mock` is also passed. `scripts/Profiles/_rviz_bridge.py` (`RvizBridge`) is the only place `rclpy` is imported anywhere in the repo, guarded so `armik` itself stays ROS-free. It does not launch RViz itself — it only publishes `/joint_states` (polled from the mock `Arm`'s live state — deliberately not `joint_state_publisher`, to avoid a duplicate publisher) and `visualization_msgs/Marker` (planned path, cube markers, live tip). RViz2 + `robot_state_publisher` are started separately via `thesis_armik_pkg/ros/launch/mock_display.launch.py`, using the URDF/RViz config under `thesis_armik_pkg/ros/`.

This needs `rclpy`, which only exists inside the sibling **Study-docker** `hri_thesis` container (ROS2 Humble; `docker-compose.yml`/`enter-docker.sh` live in `../Study-docker/`, one directory above this repo, which is bind-mounted read-write into the container at `/thesis`). Run sequence inside the container:
```bash
source /opt/ros/humble/setup.bash
cd /ros2_ws && colcon build --symlink-install --packages-select mycobot_description && source install/setup.bash
ros2 launch /thesis/thesis_armik_pkg/ros/launch/mock_display.launch.py
# in a second shell:
cd /thesis/thesis_armik_pkg
python3 scripts/Profiles/HighH-LowR.py --mock --yes --rviz
```
