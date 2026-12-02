#!/usr/bin/env python3
"""
STUDY, ROBOTLIKE profile: the cube exchange, moved like an industrial robot
==========================================================================

A fresh, self-contained rewrite of ../demo_robot.py: the same choreography,
much less machinery between the plan and the motors. It does NOT import
_demo.py or study_human.py (the runner, the perception and the exchange are
copied from study_human.py, so changing one profile never changes the other).
It shares only plain constants (_study_config.py) and the camera / marker code
(../_vision.py).

HOW IT MOVES (as demo_robot.py)
  * Every move is a STRAIGHT LINE along one axis at a time:
    - up to the travel height;
    - along x and along y at that height (of the orders that can be
      followed, the one the servos drive fastest, ROUTE_CHOICE);
    - straight down onto the cube / spot in ONE descent (HOVER_STOP = False).
    When neither x / y order can be followed it uses a U of legs (out along x
    to U_TRANSIT_X_CM, across along y, along x), and as a last resort one
    diagonal line. A leg shorter than MIN_LEG_CM is folded into the other.
  * Each leg runs at a constant speed with short smooth ramps (LEG_RAMP_S),
    slowing only where a joint would exceed the servos' top speed
    (LEG_SPEED_LIMIT = "local"). PHASE_DELAY_S is held between legs.
  * The gripper stays straight down. The wrist turns to meet the cube during
    the longest leg (YAW_ON_LONGEST_LEG). A participant's cube is set down in
    its slot SQUARED to the robot's axes (SQUARE_PUTAWAY).
  * The arm rests at IDLE_ROBOT, reached by straight legs x -> y -> z
    (IDLE_LINEAR_PATH). When the next turn is the robot's own
    (SKIP_IDLE_BEFORE_ROBOT_TURN), it goes straight on to its next cube from
    the carry height. At start-up (STARTUP_IDLE_DELAY_S after launch) and on
    the H key it goes to IDLE_ROBOT.
  * Deliberate stop-and-go JERK (JERK_ENABLED): JERK_STREAM_STOPS random
    stops per leg, decided when the leg is planned.

WHY IT SHOULD NOT STOP OR STUTTER (what is different from demo_robot.py)
  * Every leg is built here:
    - IK every LEG_IK_SPACING_CM, polished to IK_POLISH_TOL;
    - the joint path smoothed;
    - every joint that should stay still on the leg (J1 / J5 / J6 on a
      descent) made EXACTLY constant, or exactly linear. armik's per-sample
      IK left them dithering by a fraction of a degree: the jitter on the
      descents.
  * A whole transfer is planned BEFORE its first motion; nothing is planned,
    read or re-planned between legs. The legs, and the holds between them,
    are one stream per phase (to the cube / to the spot / back).
  * A planned move starts from the last COMMANDED pose, never the measured
    one. The servos stop 1-2 deg short (they droop): demo_robot saw that
    gap, re-planned live or bent the plan, and the arm stopped and made a
    small correction hop.
  * The gripper opens while the first leg toward the cube runs
    (GRIP_OPEN_WHILE_MOVING), not in a 1.4 s stop before it.
  * Its own streaming loop; holds are not re-sent; the camera rests while
    the arm moves (QUIET_CAMERA_WHILE_MOVING). Every move prints and logs its
    peak joint speed, zig-zags and late ticks.

PRE-COMPUTATION (PRECOMPUTE_TRAJECTORIES)
    Once the base is locked and the robot's cubes are steady, every robot
    turn is planned in full, before SPACE is accepted. Each turn starts at
    IDLE_ROBOT, or above the put-away slot just used (the slots are used in order,
    and the cube is set down squared, so that pose is known), or where the
    previous robot turn ended. A cube not seen then gets no pre-computed
    turn. A pre-computed turn is used only if its cube hasn't moved
    (PRECOMPUTE_CUBE_TOL_CM / PRECOMPUTE_YAW_TOL_DEG) and the arm is where it
    starts (START_SNAP_DEG); otherwise the turn is planned live, with the arm
    standing still. A participant's turn is planned during the
    PICKUP_DELAY_S countdown.

    python3 scripts/Vision/Profiles/study_robot.py --mock                  # camera, simulated arm
    python3 scripts/Vision/Profiles/study_robot.py --mock --sim-scene      # no camera either
    python3 scripts/Vision/Profiles/study_robot.py --mock --sim-scene --no-window   # headless run
    python3 scripts/Vision/Profiles/study_robot.py --port socket://192.168.50.2:9000   # via the bridge
    ... --precompute off                 # this run without pre-computation (A/B)

KEYS
    SPACE   idle -> start | waiting -> pause | moving -> STOP | paused / failed -> resume
    N skip the turn   H idle   O open the gripper   V minimal overlay   Q / Esc quit

Units: cm and degrees, robot frame.
"""

from __future__ import annotations

import os as _os
import sys as _sys

_HERE = _os.path.dirname(_os.path.abspath(__file__))            # scripts/Vision/Profiles
_VISION = _os.path.dirname(_HERE)                                # scripts/Vision
_PKG_ROOT = _os.path.dirname(_os.path.dirname(_VISION))          # thesis_armik_pkg
for _p in (_PKG_ROOT, _VISION, _HERE):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import functools
import json
import math
import threading
import time
from collections import deque

import numpy as np

from armik import Arm, ArmConnection, ArmError, config, ik
from armik.kinematics import (check_joint_limits, check_workspace_bounds, forward_kinematics,
                              forward_kinematics_batch, matrix_to_rpy, rpy_to_matrix)
import _study_config as S

try:                                  # camera / markers (not needed with --sim-scene)
    import cv2
    import _vision as V
except ImportError:                   # pragma: no cover
    cv2 = V = None


# =============================================================================
# CONSTANTS
# =============================================================================

# -- pre-computation ------------------------------------------------------------------
PRECOMPUTE_TRAJECTORIES = True   # plan every robot turn in full once the robot's cubes are seen
                                 # (before SPACE); False = plan each turn when it is due (arm still)
PRECOMPUTE_CUBE_TOL_CM = 0.8     # a pre-computed turn is used only if its cube is within this ...
PRECOMPUTE_YAW_TOL_DEG = 4.0     # ... and this of where it was planned for ...
START_SNAP_DEG = 1.5             # ... and the arm (its last setpoint) within this of its start
SCAN_WAIT_S = 3.0                # after the base is locked, wait at most this long for every
                                 # robot cube to be seen steadily before planning the ones seen
SETTLE_SPEED_DPS = 30.0          # (rare) joint move onto a plan's start when the arm isn't there

# -- jerk -------------------------------------------------------------------------------
JERK_ENABLED = False             # False = perfectly smooth (no stops at all)
JERK_STREAM_STOPS = 4            # stops per leg, at random points of its travel ...
JERK_STOP_S = config.JERK_SUBSTEP_DWELL_S   # ... each this long
JERK_SEED = config.JERK_SEED     # the same stops every run (None = fresh each run)

# -- legs ---------------------------------------------------------------------------------
TRAVEL_SPEED_CM_S = 10.0         # cruise speed of the up / across legs (and the IDLE legs)
APPROACH_SPEED_CM_S = 8.0        # the descent onto a cube / lowering it onto the table
LEG_RAMP_S = 0.25                # speed-up / slow-down time at each end of a leg
LEG_RATE_HZ = 15.0               # setpoints per second along a leg (as demo_robot)
LEG_SPEED_LIMIT = "local"        # a joint would need more than the servos' top speed (near the
                                 # edge of reach): "local" = slow down only there; "whole" = the
                                 # whole leg as slow as its worst point
LEG_MAX_JOINT_ACCEL_DPS2 = 150.0 # the ramps last long enough that no joint changes speed faster
                                 # than this (a fast wrist braking hard overshoots and wiggles)
ROTATE_SPEED_DPS = 45.0          # a wrist turn on the spot (no travel), if one is ever needed
LEG_IK_SPACING_CM = 1.0          # IK every this along a leg (halved until the tip stays within
LEG_MAX_DEV_MM = 0.5             # ... this of the straight line between the IK points)
IK_POLISH_TOL = 0.1              # each IK point polished to this (mm and deg; armik's 0.5 / 0.5
                                 # left the joints dithering); where it doesn't converge, armik's own
LEG_SMOOTH_WINDOW = 5            # joint-path smoothing over IK points (Savitzky-Golay); 1 = off
LINEARIZE_DEG = 0.3              # a joint that strays less than this from a straight joint-space
LINEARIZE_MAX_DEV_MM = 1.0       # line along a leg is made exactly linear (constant, if it ends
                                 # where it started) -- if the tip stays within this of the line

# -- routes -------------------------------------------------------------------------------
ROUTE_CHOICE = "fastest"         # of the x / y orders (and U transits) that can be followed:
                                 # "fastest" = the one the servos drive quickest; "far_corner" =
                                 # the corner farther from the base first
ROUTE_CHECK_SPACING_CM = 2.0     # the quick check of each candidate route (coarse IK)
HOVER_STOP = False               # True: stop HOVER_ABOVE_CM above the cube / spot, then the
                                 # approach; False: ONE straight descent from the travel height
HOVER_ABOVE_CM = 6.0             # approach / carry height above the grasp / place height
PHASE_DELAY_S = 0.15             # hold between two legs
SKIP_IDLE_BEFORE_ROBOT_TURN = True   # the next turn is the robot's: don't go to IDLE in between --
                                 # the next pick goes across from the carry height
U_TRANSIT_X_CM = 16.0            # when no x / y order can be followed: along x to this x (then
                                 # -/+ 2 cm), along y, along x to the target
IDLE_LINEAR_PATH = True          # True: every return to IDLE is straight legs x -> y -> z;
                                 # False: only after the last turn (else one joint move)
IDLE_JOINT_DPS = 35.0            # a joint move to IDLE: largest joint travel / this ...
IDLE_MIN_S = 2.5                 # ... but never quicker than this
# Where the arm rests (the old HOME [0, 0, -90, 0, 0, 0] moved 2 cm toward the base along x):
# tip (14.4, -6.5, 10.3) cm, gripper straight down (rpy -180, 0, -45). (5 cm was too close: the
# straight legs x -> y at the carry height then have no IK near the base.)
IDLE_ROBOT = np.array([0.0, 10.43, -99.34, -1.09, 0.0, 0.0])
STARTUP_IDLE_DELAY_S = 2.0       # at start-up, wait this long, then go to IDLE_ROBOT (a joint
                                 # move: the start pose is unknown); None = don't
MIN_LEG_CM = 2.0                 # an x / y leg shorter than this rides along the other one (it
                                 # would look like the arm correcting itself); a traverse within
                                 # this of the descent height is flown AT that height
YAW_ON_LONGEST_LEG = True        # turn the wrist during the longest horizontal leg (False: the first)
SQUARE_PUTAWAY = True            # set the participant's cubes down squared to the robot's axes
                                 # (also makes the pose after a put-away known ahead)

# -- grasp geometry (this profile's; calibrated as in _demo.py) --------------------
PICK_ORIENTATION_DEG = (180.0, 0.0, -45.0)   # gripper straight down
GRIP_SQUARE_YAW_DEG = 0.0        # cube yaw that the gripper at PICK_ORIENTATION_DEG grabs squarely
YAW_SIGN = 1.0                   # flip to -1 if the gripper turns the wrong way to meet the cube
ALIGN_YAW = True                 # False = always grab at PICK_ORIENTATION_DEG's rz
GRASP_OFFSET_MM = (17.5, 0.0)    # pads' centre vs the TCP, gripper frame (along, across the pads)
PAD_LINE_AT_DEFAULT_DEG = 0.0    # pad-line direction (robot frame) at the default rz
MAX_GRASP_TILT_DEG = 30.0        # far cubes / spots: lean the gripper outward up to this ...
TILT_STEP_DEG = 5.0              # ... in these steps
MAX_DOWN_REACH_CM = 28.0         # (the refusal message and the reach circle)

# -- heights (cm) -----------------------------------------------------------------------
CUBE_SIDE_CM = 3.5               # = _vision.CUBE_SIDE_CM
GRASP_Z_OFFSET_CM = 0.0          # grasp tip z = cube centre z + this
RELEASE_CLEARANCE_CM = 0.5       # cube bottom this far above the table when it is let go

# -- gripper ------------------------------------------------------------------------------
GRIP_OPEN_DEG = 100.0
GRIP_CLOSED_DEG = 15.0           # closed ON a 3.5 cm cube
GRIP_OPEN_WHILE_MOVING = True    # open during the first leg toward the cube (False: stop and open)
GRIP_MOVING_SPEED = 50           # gripper speed (0-100) for that opening
GRIP_MOVING_REPEAT_S = 0.12      # a mid-move command is sent twice, this far apart (a dropped packet)
GRIP_SETTLE_S = 0.15             # quiet time after a move before a grasp / release command
GRIP_WAIT_S = 1.2                # time given to the gripper to open / close
GRIP_RESEND_MAX = 3              # re-sends when the reading shows the gripper didn't move
GRIP_MOVED_TOL = 8               # 0-100 scale (see grip_reached)

# -- hardware speed -----------------------------------------------------------------------------
# The firmware's speed field tops out at 100 = config.DEG_PER_S_AT_SPEED_100, and a
# streamed setpoint asks for STREAM_SPEED_GAIN x its own speed: a joint planned faster
# than this gets a saturated setpoint, falls behind and catches up -- a stutter.
HW_MAX_JOINT_DPS = config.DEG_PER_S_AT_SPEED_100 / config.STREAM_SPEED_GAIN

# -- run time -----------------------------------------------------------------------------------
QUIET_CAMERA_WHILE_MOVING = True # while the arm moves: show frames only, no marker detection
SHOW_BASE_OUTLINE = True         # outline the BASE marker where it is detected in the image
BASE_OUTLINE_COLOR = (255, 255, 0)   # BGR (cyan)
SHOW_REACH_CIRCLE = True         # the straight-down reach circle (MAX_DOWN_REACH_CM) on the table
REACH_CIRCLE_COLOR = (0, 100, 0) # BGR, dark green, fixed
SHOW_TIP = True                  # the tip's position (FK of the last setpoint)
TIP_COLOR = (255, 0, 200)        # BGR (as the demos)
TIP_POLL_S = 0.5                 # refresh period; only when the last setpoint is unknown is the
                                 # arm read (start-up, after a stop)
MOTION_LOG = True                # one JSON line per streamed move -> scripts/Vision/logs/
LOG_DIR = _os.path.join(_VISION, "logs")
ZIGZAG_DEG = 1.0                 # a joint going back and forth by less than this in a move counts
                                 # as a ZIG-ZAG in the per-move report (should be 0 on a leg)
SWITCH_INTERVAL_S = 0.001        # Python thread switch interval: the stream thread gets the GIL
                                 # back sooner when it wakes for a setpoint (default 0.005)

# -- --sim-scene (no camera) ----------------------------------------------------------------------
SIM_ROBOT_CUBES_CM = [(14.0, 16.0, 0.0), (24.0, 12.0, 10.0), (-2.0, 20.0, 0.0)]  # (x, y, yaw)
SIM_HUMAN_DELAY_S = 2.0          # the simulated participant takes the robot's cube / puts theirs
SIM_TABLE_Z_CM = -6.0            # (= _vision.BASE_MARKER_POSE's z)

_T0 = time.monotonic()           # the run clock

def clock():
    return time.monotonic() - _T0

_ZOFF_MM = config.JOINT_1_HEIGHT_CM * 10.0 if config.Z_RELATIVE_TO_JOINT1 else 0.0
ALL_CUBE_IDS = tuple(S.ROBOT_CUBE_IDS) + tuple(S.HUMAN_CUBE_IDS)


# =============================================================================
# THE EXCHANGE'S GEOMETRY
# =============================================================================

def area_bounds():
    (x0, y0), (x1, y1) = S.EXCHANGE_AREA_CM
    return min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)


def area_center():
    x0, x1, y0, y1 = area_bounds()
    return (x0 + x1) / 2.0, (y0 + y1) / 2.0


def in_area(xy):
    x0, x1, y0, y1 = area_bounds()
    return x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1


def place_z(table_z):
    """Tip z when a cube is set down on the table."""
    return table_z + CUBE_SIDE_CM / 2.0 + RELEASE_CLEARANCE_CM + GRASP_Z_OFFSET_CM


def build_turns():
    """[("robot", cube_id) | ("human", None), ...]: the sides alternate, then the rest."""
    queues = {"robot": [("robot", c) for c in sorted(S.ROBOT_CUBE_IDS)],
              "human": [("human", None) for _ in S.HUMAN_CUBE_IDS]}
    order = ("robot", "human") if S.ROBOT_FIRST else ("human", "robot")
    turns = []
    while queues["robot"] or queues["human"]:
        for side in order:
            if queues[side]:
                turns.append(queues[side].pop(0))
    return turns


def wrap90(deg):
    return (deg + 45.0) % 90.0 - 45.0


# =============================================================================
# KINEMATICS HELPERS (cm / deg in, armik's mm / deg inside)
# =============================================================================

def _fk_cm(q):
    """(tip xyz cm, tool rotation) of joint pose q."""
    T = forward_kinematics(q)
    p = T[:3, 3].copy()
    p[2] -= _ZOFF_MM
    return p / 10.0, T[:3, :3].copy()


def _mm(p_cm):
    p = np.asarray(p_cm, dtype=float) * 10.0
    p[..., 2] += _ZOFF_MM
    return p


def _ik_desired(p_cm, rpy):
    return np.concatenate([_mm(p_cm), np.asarray(rpy, dtype=float)])
_IK_LOCK = threading.Lock()          # (the polish swaps armik's tolerances for a moment)

def _ik_solve(desired, mask, seed):
    """armik's IK, polished to IK_POLISH_TOL when it converges there."""
    sol = ik.try_solve(desired, mask, seed)
    if sol is None or IK_POLISH_TOL >= min(config.POS_TOL_MM, config.ROT_TOL_DEG):
        return sol
    with _IK_LOCK:
        tol = (config.POS_TOL_MM, config.ROT_TOL_DEG)
        config.POS_TOL_MM = config.ROT_TOL_DEG = IK_POLISH_TOL
        try:
            fine = ik.try_solve(desired, mask, sol, max_iters=40)
        finally:
            config.POS_TOL_MM, config.ROT_TOL_DEG = tol
    return sol if fine is None or check_joint_limits(fine) else fine


def _ik_chain(q0, pts_cm, Rs, max_step_deg=25.0, polish=True):
    """IK of every point (with its tool rotation), each seeded from the one
    before (polished, unless polish=False: a quick check). (rows incl. q0,
    None) or (None, why)."""
    mask = np.ones(6, dtype=bool)
    q = np.asarray(q0, dtype=float)
    out = [q]
    for k, (p, R) in enumerate(zip(pts_cm, Rs)):
        why = check_workspace_bounds(_mm(p))
        if why:
            return None, f"point {k + 1}: {why}"
        d = _ik_desired(p, matrix_to_rpy(R))
        sol = _ik_solve(d, mask, q) if polish else ik.try_solve(d, mask, q)
        if sol is None:
            return None, f"point {k + 1}/{len(pts_cm)} ({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f}): no IK"
        problems = check_joint_limits(sol)
        if problems:
            return None, f"point {k + 1}: {'; '.join(problems)}"
        if float(np.max(np.abs(sol - q))) > max_step_deg:
            return None, f"point {k + 1}: the IK jumped to another branch"
        out.append(sol)
        q = sol
    return np.asarray(out), None


# =============================================================================
# GRASP GEOMETRY (as _demo.py)
# =============================================================================

def grip_rz(cube_yaw):
    rz0 = PICK_ORIENTATION_DEG[2]
    if not ALIGN_YAW:
        return rz0
    return rz0 + YAW_SIGN * wrap90(cube_yaw - GRIP_SQUARE_YAW_DEG)


def _angle_diff(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def _down(rz):
    rx, ry, _ = PICK_ORIENTATION_DEG
    return (rx, ry, float(rz))
_PAD_AXIS_TOOL = rpy_to_matrix(*PICK_ORIENTATION_DEG).T @ np.array(
    [math.cos(math.radians(PAD_LINE_AT_DEFAULT_DEG)),
     math.sin(math.radians(PAD_LINE_AT_DEFAULT_DEG)), 0.0])

def grasp_offset_xy(orient):
    """GRASP_OFFSET_MM turned with the gripper -> (dx, dy) robot cm."""
    u = (rpy_to_matrix(*orient) @ _PAD_AXIS_TOOL)[:2]
    u = u / max(np.linalg.norm(u), 1e-9)
    along, across = GRASP_OFFSET_MM
    return (along * u + across * np.array([-u[1], u[0]])) / 10.0


def _rot_axis(axis, deg):
    a = math.radians(deg)
    x, y, z = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * K @ K


def tilted(rz, tilt, toward_xy):
    """Straight down at yaw rz, leaned `tilt` deg about the pad line, tip outward."""
    if tilt <= 0.0:
        return _down(rz)
    R = rpy_to_matrix(*_down(rz))
    u = R @ _PAD_AXIS_TOOL
    for sign in (1.0, -1.0):
        Rt = _rot_axis(u, sign * tilt) @ R
        if float(np.dot(Rt[:2, 2], toward_xy)) >= 0.0:
            break
    return tuple(float(v) for v in matrix_to_rpy(Rt))


def ik_check(points, orient, q_seed):
    """IK each (name, x, y, z) at orient, chained. (None, last q) or (why, None)."""
    mask = np.ones(6, dtype=bool)
    q = np.asarray(q_seed, dtype=float)
    for name, x, y, z in points:
        why = check_workspace_bounds(_mm((x, y, z)))
        if why:
            return f"{name} ({x:.1f}, {y:.1f}, {z:.1f}) cm: {why}", None
        sol = ik.try_solve(_ik_desired((x, y, z), orient), mask, q)
        if sol is None:
            return f"{name} ({x:.1f}, {y:.1f}, {z:.1f}) cm: no IK solution", None
        problems = check_joint_limits(sol)
        if problems:
            return f"{name}: " + "; ".join(problems), None
        q = sol
    return None, q


def plan_orientation(build, yaw, seeds, toward_xy, what):
    """The gripper orientation for one group of points: straight down at yaw,
    then the other pair of faces, then leaned more each round. build(orient)
    -> [(name, x, y, z)]. (dict(orient, yaw, tilt, q), None) or (None, why)."""
    alt = yaw - 90.0 if yaw > PICK_ORIENTATION_DEG[2] else yaw + 90.0
    first_why = None
    n = int(round(MAX_GRASP_TILT_DEG / TILT_STEP_DEG))
    for tilt in (k * TILT_STEP_DEG for k in range(n + 1)):
        for rz in (yaw, alt):
            orient = tilted(rz, tilt, toward_xy)
            for seed in seeds:
                why, q = ik_check(build(orient), orient, seed)
                if why is None:
                    return {"orient": orient, "yaw": rz, "tilt": tilt, "q": q}, None
                first_why = first_why or why
    r = math.hypot(*toward_xy)
    if r > MAX_DOWN_REACH_CM:
        return None, (f"{what} is {r:.1f} cm from the base axis -- the gripper reaches "
                      f"~{MAX_DOWN_REACH_CM:.0f} cm straight down; move it closer")
    return None, f"{what}: {first_why} (also tried tilting up to {MAX_GRASP_TILT_DEG:.0f} deg)"


# =============================================================================
# ROTATIONS
# =============================================================================

def _smootherstep(p):
    p = np.clip(p, 0.0, 1.0)
    return 6 * p ** 5 - 15 * p ** 4 + 10 * p ** 3


def _mat_to_quat(R):
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s,
                         (R[1, 0] - R[0, 1]) / s])
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s,
                         (R[0, 2] + R[2, 0]) / s])
    if R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        return np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s,
                         (R[1, 2] + R[2, 1]) / s])
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
    return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s,
                     0.25 * s])


def _quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _slerp(R0, R1, a):
    if a >= 1.0:
        return R1
    if a <= 0.0:
        return R0
    q0, q1 = _mat_to_quat(R0), _mat_to_quat(R1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + a * (q1 - q0)
        return _quat_to_mat(q / np.linalg.norm(q))
    th = math.acos(min(dot, 1.0)) * a
    q2 = q1 - q0 * dot
    q2 = q2 / np.linalg.norm(q2)
    return _quat_to_mat(q0 * math.cos(th) + q2 * math.sin(th))


def _rot_angle(R0, R1):
    """Angle (deg) of the rotation between two tool orientations."""
    c = (float(np.trace(R0.T @ R1)) - 1.0) / 2.0
    return math.degrees(math.acos(float(np.clip(c, -1.0, 1.0))))


# =============================================================================
# MOVES: finished joint-space streams
# =============================================================================

class Move:
    """One stream: tick times t (s, from 0), joint rows (row 0 = the start
    pose) and gripper commands [(tick, deg, speed)] sent at those ticks."""

    def __init__(self, name, t, rows, grips=(), note=""):
        self.name, self.note = name, note
        self.t = np.asarray(t, dtype=float)
        self.rows = np.asarray(rows, dtype=float)
        self.grips = list(grips)

    @classmethod
    def timed(cls, name, t, rows, grip_specs=(), note=""):
        """grip_specs: [(delay_s, deg, speed)] -> each sent at its tick, twice
        GRIP_MOVING_REPEAT_S apart."""
        t = np.asarray(t, dtype=float)
        grips = []
        for delay, deg, speed in grip_specs:
            for d in (delay, delay + GRIP_MOVING_REPEAT_S):
                k = int(np.clip(np.searchsorted(t, d), 1, len(t) - 1))
                grips.append((k, float(deg), int(speed)))
        return cls(name, t, rows, grips, note)

    @property
    def q_start(self):
        return self.rows[0].copy()

    @property
    def q_end(self):
        return self.rows[-1].copy()

    @property
    def duration(self):
        return float(self.t[-1])

    def then(self, other, name=None):
        """This move and then `other` as ONE stream (other starts where this ends)."""
        if other is None:
            return self
        n = len(self.t) - 1
        return Move(name or self.name, np.concatenate([self.t, self.t[-1] + other.t[1:]]),
                    np.vstack([self.rows, other.rows[1:]]),
                    self.grips + [(k + n, d, s) for k, d, s in other.grips],
                    "; ".join(x for x in (self.note, other.note) if x))

    def metrics(self):
        dq = np.diff(self.rows, axis=0)
        dt = np.maximum(np.diff(self.t), 1e-6)
        v = dq / dt[:, None]
        peak = float(np.max(np.abs(v))) if len(v) else 0.0
        rev = zig = 0
        for j in range(v.shape[1]):
            moving = dq[:, j][np.abs(dq[:, j]) > 0.02]
            if len(moving) < 2:
                continue
            flips = np.flatnonzero(np.diff(np.sign(moving)) != 0) + 1
            rev += len(flips)
            # a run between two direction changes shorter than ZIGZAG_DEG = a zig-zag
            runs = [float(np.abs(r).sum()) for r in np.split(moving, flips)]
            zig += sum(1 for r in runs[1:-1] if r < ZIGZAG_DEG)
        acc = float(np.max(np.abs(np.diff(v, axis=0)) / dt[1:, None])) if len(v) > 1 else 0.0
        return {"duration_s": round(self.duration, 2), "peak_dps": round(peak, 1),
                "reversals": rev, "zigzags": zig, "peak_acc_dps2": round(acc, 0),
                "j4": [round(float(self.rows[:, 3].min()), 1), round(float(self.rows[:, 3].max()), 1)],
                "j5": [round(float(self.rows[:, 4].min()), 1), round(float(self.rows[:, 4].max()), 1)]}


def hold(q, seconds):
    return Move("hold", [0.0, max(float(seconds), 1e-3)], [q, q])


@functools.lru_cache(maxsize=16)
def _sg_kernel(window):
    """Quadratic Savitzky-Golay smoothing weights (centre value of a local
    least-squares parabola): removes point-to-point noise, keeps curvature."""
    half = window // 2
    x = np.arange(-half, half + 1, dtype=float)
    A = np.vstack([np.ones_like(x), x, x * x]).T
    return (np.linalg.pinv(A)[0])[::-1].copy()


def _smooth_rows(rows, window):
    """Savitzky-Golay smoothing of a joint path, odd-reflected at both ends (so
    the ends stay exactly where they are and straight ends stay straight)."""
    half = int(window) // 2
    if half < 1 or len(rows) < 2 * half + 2:
        return rows.copy()
    out = rows.copy()
    kern = _sg_kernel(2 * half + 1)
    for j in range(rows.shape[1]):
        x = rows[:, j]
        pad = np.concatenate([2 * x[0] - x[half:0:-1], x, 2 * x[-1] - x[-2:-half - 2:-1]])
        out[:, j] = np.convolve(pad, kern, mode="valid")
    out[0], out[-1] = rows[0], rows[-1]
    return out


def _check_rows(name, rows):
    for r in rows:
        problems = check_joint_limits(r)
        if problems:
            raise ValueError(f"{name}: joint limits: {'; '.join(problems)}")


def _with_grips(move, grip_specs):
    """move with [(delay_s, deg, speed)] gripper commands added at their ticks
    (each sent twice, GRIP_MOVING_REPEAT_S apart)."""
    for delay, deg, speed in grip_specs:
        for d in (delay, delay + GRIP_MOVING_REPEAT_S):
            k = int(np.clip(np.searchsorted(move.t, d), 1, len(move.t) - 1))
            move.grips.append((k, float(deg), int(speed)))
    return move


def _rows_at(path, fr, u):
    return np.column_stack([np.interp(u, fr, path[:, j]) for j in range(path.shape[1])])


def _peak_dps(t, rows):
    return float(np.max(np.max(np.abs(np.diff(rows, axis=0)), axis=1)
                        / np.maximum(np.diff(t), 1e-6)))


def joint_move(name, q0, q1, speed_dps, min_s=0.5):
    """An eased (smootherstep) straight joint-space move -- only for IDLE without
    the straight legs, and the rare settle onto a plan's start."""
    q0, q1 = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
    travel = float(np.max(np.abs(q1 - q0)))
    if travel < 0.3:
        return None
    T = max(min_s, travel / max(speed_dps, 1e-6))
    for _ in range(4):
        t = np.linspace(0.0, T, max(3, int(math.ceil(T * LEG_RATE_HZ)) + 1))
        rows = q0[None, :] + (q1 - q0)[None, :] * _smootherstep(t / T)[:, None]
        peak = _peak_dps(t, rows)
        if peak <= HW_MAX_JOINT_DPS * 1.001:
            break
        T *= peak / HW_MAX_JOINT_DPS * 1.02
    _check_rows(name, rows)
    return Move(name, t, rows)


def _line_dev_mm(path, fr, p0, p1):
    """Largest distance (mm) of the tip from the straight line p0 -> p1 (cm),
    with the joints interpolated between the IK points."""
    rows = _rows_at(path, fr, np.linspace(0.0, 1.0, 4 * len(fr)))
    tip = forward_kinematics_batch(rows)[:, :3, 3]
    a, b = _mm(p0), _mm(p1)
    ab = b - a
    w = np.clip((tip - a) @ ab / max(float(ab @ ab), 1e-9), 0.0, 1.0)
    return float(np.max(np.linalg.norm(tip - (a + w[:, None] * ab), axis=1)))


def _leg_path(q0, p_end, R_end, spacing, polish=True, max_step_deg=25.0):
    """(joint rows incl. q0 at the IK points, their path fractions, length cm,
    None) or (None, None, length, why). The orientation turns from q0's to
    R_end by smootherstep of the path fraction (none if they match)."""
    p0, R0 = _fk_cm(q0)
    p_end = np.asarray(p_end, dtype=float)
    L = float(np.linalg.norm(p_end - p0))
    rot = _rot_angle(R0, R_end)
    n = (max(2, int(math.ceil(L / spacing))) if L > 0.05
         else max(2, int(math.ceil(rot / 5.0))))
    fr = np.linspace(0.0, 1.0, n + 1)
    pts = p0[None, :] + (p_end - p0)[None, :] * fr[1:, None]
    Rs = ([_slerp(R0, R_end, float(w)) for w in _smootherstep(fr[1:])] if rot > 0.2
          else [R0] * n)
    chain, why = _ik_chain(q0, pts, Rs, max_step_deg=max_step_deg, polish=polish)
    if chain is None:
        return None, None, L, why
    return chain, fr, L, None


def _clean_path(path, fr, p0, p1, straight):
    """Smooth the joint path; then every joint that barely strays from a
    straight joint-space line is made exactly linear (a joint that ends where
    it started: exactly constant) -- no dither of the joints that should be
    still. straight: check the tip still follows the line."""
    def ok(rows, tol):
        return not straight or _line_dev_mm(rows, fr, p0, p1) <= tol
    out = path
    if LEG_SMOOTH_WINDOW > 1 and len(path) > LEG_SMOOTH_WINDOW + 1:
        sm = _smooth_rows(path, LEG_SMOOTH_WINDOW)
        if ok(sm, LEG_MAX_DEV_MM) and not any(check_joint_limits(r) for r in sm):
            out = sm
    lin_joints = []
    for j in range(path.shape[1]):
        lin = out[0, j] + (out[-1, j] - out[0, j]) * fr
        if np.max(np.abs(out[:, j] - lin)) < LINEARIZE_DEG:
            trial = out.copy()
            trial[:, j] = lin
            if ok(trial, LINEARIZE_MAX_DEV_MM):
                out = trial
                lin_joints.append(j + 1)
    return out, lin_joints


def _speed_profile(length_cm, v_lim, v_cm_s, ramp_s):
    """(distance grid, speed) of a leg (as demo_robot.py): as fast as v_lim
    allows, never above v_cm_s, starting and ending at rest; speed changes take
    at least ramp_s for a change of v_cm_s, with rounded corners."""
    S_ = np.linspace(0.0, length_cm, len(v_lim))
    dS = float(S_[1] - S_[0])
    a = v_cm_s / max(ramp_s, 1e-3)
    v = np.minimum(v_lim, v_cm_s).astype(float)
    v[0] = v[-1] = 0.0
    for i in range(1, len(v)):
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2.0 * a * dS))
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2.0 * a * dS))
    w = max(1, int(round(0.25 * v_cm_s * ramp_s / dS)))
    if w > 1 and len(v) > 2 * w:
        k = np.ones(2 * w + 1) / (2 * w + 1)
        v = np.minimum(np.convolve(np.pad(v, w, mode="edge"), k, mode="valid"), v_lim)
        v[0] = v[-1] = 0.0
    return S_, v


def _leg_timing(path, fr, L, speed):
    """(t, rows) of a straight leg: constant `speed` with short ramps, slowed
    where a joint would exceed the servos (LEG_SPEED_LIMIT), LEG_RATE_HZ."""
    top = HW_MAX_JOINT_DPS * 0.97
    S_ = fr * L
    rate_k = np.max(np.abs(np.gradient(path, S_, axis=0)), axis=1)      # deg per cm
    grid = np.linspace(0.0, L, 400)
    rate = np.interp(grid, S_, rate_k)
    v_lim = np.minimum(speed, top / np.maximum(rate, 1e-9))
    if LEG_SPEED_LIMIT == "whole":
        v_lim[:] = float(v_lim.min())
    ramp = max(LEG_RAMP_S, float(np.max(v_lim * rate)) / max(LEG_MAX_JOINT_ACCEL_DPS2, 1e-6))
    grid, vel = _speed_profile(L, v_lim, speed, ramp)
    vm = np.maximum((vel[1:] + vel[:-1]) / 2.0, 1e-3)
    T = np.concatenate([[0.0], np.cumsum(np.diff(grid) / vm)])
    total = float(T[-1])
    for _ in range(4):
        t = np.linspace(0.0, total, max(3, int(math.ceil(total * LEG_RATE_HZ)) + 1))
        u = np.interp(t / total * T[-1], T, grid) / L
        rows = _rows_at(path, fr, u)
        rows[0], rows[-1] = path[0], path[-1]
        peak = _peak_dps(t, rows)
        if peak <= HW_MAX_JOINT_DPS * 1.001:
            break
        total *= peak / HW_MAX_JOINT_DPS * 1.02      # (sampling made a joint too fast)
    return t, rows


def _turn_timing(path, fr, rot):
    T = max(0.3, rot / max(ROTATE_SPEED_DPS, 1e-6))
    for _ in range(4):
        t = np.linspace(0.0, T, max(3, int(math.ceil(T * LEG_RATE_HZ)) + 1))
        rows = _rows_at(path, fr, _smootherstep(t / T))
        peak = _peak_dps(t, rows)
        if peak <= HW_MAX_JOINT_DPS * 1.001:
            break
        T *= peak / HW_MAX_JOINT_DPS * 1.02
    return t, rows


_JERK_RNG = np.random.default_rng(JERK_SEED)


def _jerk(move):
    """JERK_ENABLED: JERK_STREAM_STOPS holds of JERK_STOP_S at random points of
    the leg's joint travel (decided now, so they are pre-computable)."""
    if not JERK_ENABLED or JERK_STREAM_STOPS <= 0 or len(move.t) < 4:
        return move
    step = np.max(np.abs(np.diff(move.rows, axis=0)), axis=1)
    travel = np.cumsum(step) / max(float(step.sum()), 1e-9)
    ks = sorted({int(np.searchsorted(travel, float(_JERK_RNG.random()))) + 1
                 for _ in range(int(JERK_STREAM_STOPS))})
    t, rows = list(move.t), list(move.rows)
    for k in reversed([k for k in ks if 1 <= k < len(t) - 1]):
        rows.insert(k + 1, rows[k])
        t.insert(k + 1, t[k] + JERK_STOP_S)
        for i in range(k + 2, len(t)):
            t[i] += JERK_STOP_S
    return Move(move.name, t, rows, move.grips, move.note + f", {len(ks)} jerk stops")


def leg_move(name, q0, p_end, R_end, speed):
    """(Move, None) of one straight leg from joint pose q0 to p_end (cm) at
    orientation R_end; (None, None) if there is nothing to move; (None, why)."""
    p0, R0 = _fk_cm(q0)
    L = float(np.linalg.norm(np.asarray(p_end, dtype=float) - p0))
    rot = _rot_angle(R0, R_end)
    if L < 0.3 and rot < 0.5:
        return None, None
    spacing = LEG_IK_SPACING_CM
    for _ in range(3):
        path, fr, L, why = _leg_path(q0, p_end, R_end, spacing)
        if path is None:
            return None, f"{name}: {why}"
        if L < 0.05 or _line_dev_mm(path, fr, p0, p_end) <= LEG_MAX_DEV_MM:
            break
        spacing /= 2.0
    path, lin = _clean_path(path, fr, p0, np.asarray(p_end, dtype=float), L >= 0.05)
    t, rows = _leg_timing(path, fr, L, speed) if L >= 0.05 else _turn_timing(path, fr, rot)
    _check_rows(name, rows)
    note = (f"{L:.1f} cm" + (f", wrist {rot:.0f} deg" if rot >= 0.5 else "")
            + (f", J{''.join(map(str, lin))} still/linear" if lin else ""))
    return _jerk(Move(name, t, rows, note=note)), None


def chain_legs(name, q0, legs):
    """(Move, None) of legs [(p_end, R_end, speed, label)] driven one after the
    other as ONE stream, PHASE_DELAY_S held between them; or (None, why)."""
    m, q, done = None, np.asarray(q0, dtype=float), []
    for p_end, R_end, speed, label in legs:
        leg, why = leg_move(label, q, p_end, R_end, speed)
        if leg is None:
            if why:
                return None, why
            continue
        m = leg if m is None else m.then(hold(m.q_end, PHASE_DELAY_S)).then(leg)
        q = leg.q_end
        done.append(f"{label} ({leg.note})")
    if m is not None:
        m.name, m.note = name, "; ".join(done)
    return m, None


# =============================================================================
# ROUTES: which straight legs, chosen before anything moves
# =============================================================================

def _quick_cost(q0, legs):
    """Seconds the legs would take (an estimate from a coarse IK), or None if
    one of them can't be followed."""
    q, total, top = np.asarray(q0, dtype=float), 0.0, HW_MAX_JOINT_DPS * 0.97
    for p_end, R_end, speed, _ in legs:
        p0, _ = _fk_cm(q)
        if np.linalg.norm(np.asarray(p_end) - p0) < 0.3 and _rot_angle(_fk_cm(q)[1], R_end) < 0.5:
            continue
        path, fr, L, why = _leg_path(q, p_end, R_end, ROUTE_CHECK_SPACING_CM, polish=False,
                                     max_step_deg=40.0)
        if path is None:
            return None
        if L >= 0.05:
            ds = np.maximum(np.diff(fr) * L, 1e-9)
            rate = np.max(np.abs(np.diff(path, axis=0)), axis=1) / ds
            total += float(np.sum(ds / np.minimum(speed, top / np.maximum(rate, 1e-9))))
        total += LEG_RAMP_S + PHASE_DELAY_S
        q = path[-1]
    return total


def _orient_legs(points, R0, R_end):
    """The orientation each leg through points (start first) ends at: the wrist
    turns during the longest (YAW_ON_LONGEST_LEG) or the first one."""
    n = len(points) - 1
    lens = [float(np.linalg.norm(np.subtract(points[i + 1], points[i]))) for i in range(n)]
    k = lens.index(max(lens)) if YAW_ON_LONGEST_LEG and n > 1 else 0
    return [R0 if i < k else R_end for i in range(n)]


def _route_tiers(p, x, y, z):
    """Candidate routes from p to above (x, y) at height z, in tiers: a single
    line (when an x / y leg would be shorter than MIN_LEG_CM), the two x / y
    orders, the U transits, one diagonal line."""
    sx, sy = float(p[0]), float(p[1])
    tiers = []
    if MIN_LEG_CM > 0.0 and min(abs(x - sx), abs(y - sy)) < MIN_LEG_CM:
        tiers.append([("straight", [(x, y, z)])])
    xy = [("x then y", [(x, sy, z), (x, y, z)]), ("y then x", [(sx, y, z), (x, y, z)])]
    if ROUTE_CHOICE != "fastest":
        xy.sort(key=lambda c: -math.hypot(c[1][0][0], c[1][0][1]))   # far corner first
    tiers.append(xy)
    tiers.append([(f"U via x {xt:g}", [(xt, sy, z), (xt, y, z), (x, y, z)])
                  for xt in (U_TRANSIT_X_CM, U_TRANSIT_X_CM - 2.0, U_TRANSIT_X_CM + 2.0)])
    tiers.append([("diagonal", [(x, y, z)])])
    return tiers


def approach(name, q0, x, y, z_travel, z_final, R_end, final_speed):
    """(Move, None) from q0 to (x, y, z_final): up to the travel height
    max(tip z, z_travel) if lower, across along the chosen route, then the
    vertical leg to z_final (at final_speed) -- one stream; or (None, why)."""
    q0 = np.asarray(q0, dtype=float)
    p0, R0 = _fk_cm(q0)
    z = max(float(p0[2]), z_travel)
    if z - z_travel < MIN_LEG_CM:
        z = z_travel                          # no hair-thin settling drop afterwards
    whys = []
    # the travel height first; if no route can be flown there (e.g. from IDLE's high tip to a
    # far cube), straight down to z_travel first and the routes at that height
    for zt in ([z, z_travel] if z - z_travel > 0.3 else [z]):
        m, why = _approach_at(name, q0, p0, R0, x, y, zt, z_travel, z_final, R_end, final_speed)
        if m is not None:
            return m, None
        whys.append(f"at z {zt:.1f}: {why}")
    return None, " | ".join(whys)


def _approach_at(name, q0, p0, R0, x, y, z, z_travel, z_final, R_end, final_speed):
    """approach() with the route flown at height z."""
    pre, start = [], (float(p0[0]), float(p0[1]), float(p0[2]))
    if p0[2] - z > MIN_LEG_CM or z - p0[2] > 0.3:      # (a smaller drop rides along the first
        start = (start[0], start[1], z)                 # leg -- no hair-thin settling move)
        pre.append((start, R0, TRAVEL_SPEED_CM_S, f"{'up' if z > p0[2] else 'down'} to z {z:.1f}"))
    post = []
    if HOVER_STOP and z - z_travel > 0.3:
        post.append(((x, y, z_travel), R_end, TRAVEL_SPEED_CM_S, f"down to z {z_travel:.1f}"))
        z_hover = z_travel
    else:
        z_hover = z
    if abs(z_hover - z_final) > 0.3:
        post.append(((x, y, z_final), R_end, final_speed, f"down to z {z_final:.1f}"))
    whys = []
    for tier in _route_tiers(start, x, y, z):
        options = []
        for label, pts in tier:
            ors = _orient_legs([start] + pts, R0, R_end)
            legs = [(p, R, TRAVEL_SPEED_CM_S, f"along {'x' if abs(p[0] - q[0]) > abs(p[1] - q[1]) else 'y'}"
                     if label not in ("straight", "diagonal") else label)
                    for p, R, q in zip(pts, ors, [start] + pts[:-1])]
            cost = _quick_cost(q0, pre + legs + post)
            if cost is None:
                whys.append(f"{label}: can't be followed")
                continue
            options.append((cost, label, legs))
            if ROUTE_CHOICE != "fastest":
                break
        for cost, label, legs in sorted(options, key=lambda o: o[0]):
            m, why = chain_legs(name, q0, pre + legs + post)
            if m is not None:
                others = [f"{c:.1f} s" for c, lb, _ in options if lb != label]
                m.note = (f"route {label} (~{cost:.1f} s" + (f"; other {', '.join(others)}"
                          if others else "") + f"): {m.note}")
                return m, None
            whys.append(f"{label}: {why}")
        if options:
            break                             # (a tier with an option that failed finely: next)
    return None, "; ".join(whys) or "no route"


def idle_move(q0):
    """To IDLE_ROBOT by straight legs (along x to its x, along y to its y, then
    to its height, turning to its orientation; a leg shorter than
    MIN_LEG_CM rides along the next) ending EXACTLY at its joint angles; a
    joint move if the legs can't be followed. None if already there."""
    q0 = np.asarray(q0, dtype=float)
    if float(np.max(np.abs(q0 - IDLE_ROBOT))) < 0.3:
        return None
    hp, hR = _fk_cm(IDLE_ROBOT)
    p0, R0 = _fk_cm(q0)
    cx, cy, cz = (float(v) for v in p0)
    legs = []
    if abs(hp[0] - cx) >= MIN_LEG_CM:
        legs.append(((float(hp[0]), cy, cz), R0, TRAVEL_SPEED_CM_S, "IDLE: along x"))
        cx = float(hp[0])
    if abs(hp[1] - cy) >= MIN_LEG_CM:
        legs.append(((float(hp[0]), float(hp[1]), cz), R0, TRAVEL_SPEED_CM_S, "IDLE: along y"))
    m1, why = chain_legs("idle", q0, legs) if legs else (None, None)
    if why is None:
        q1 = m1.q_end if m1 is not None else q0
        m2, why = leg_move("IDLE: to IDLE", q1, hp, hR, TRAVEL_SPEED_CM_S)
        if why is None:
            last = m2 if m2 is not None else m1
            gap = IDLE_ROBOT - last.q_end
            if float(np.max(np.abs(gap))) < 3.0:          # fade onto the exact IDLE angles
                w = _smootherstep(last.t / last.t[-1])
                last.rows = last.rows + w[:, None] * gap[None, :]
                m = last if m1 is None or last is m1 else m1.then(hold(m1.q_end, PHASE_DELAY_S)).then(last)
                m.name = "idle"
                m.note = "; ".join(n for n in ((m1.note if m1 is not None else ""),
                                               (m2.note if m2 is not None else "")) if n)
                return m
            why = f"the legs end {np.max(np.abs(gap)):.1f} deg from IDLE"
    print(f"[plan]  idle: straight legs refused ({why}) -- joint move")
    return joint_move("idle", q0, IDLE_ROBOT, IDLE_JOINT_DPS, IDLE_MIN_S)


# =============================================================================
# TRANSFERS: a tape of finished moves, planned before the first one runs
# =============================================================================

class Tape:
    """One transfer, ready to play: steps [("move", Move) | ("open",) |
    ("grasp",) | ("release",)], starting at q_start."""

    def __init__(self, steps, q_start, planned_for, end_mode, plan_s):
        self.steps, self.q_start = steps, np.asarray(q_start, dtype=float)
        self.planned_for, self.end_mode, self.plan_s = planned_for, end_mode, plan_s
        self.source = "live"

    @property
    def q_end(self):
        moves = [st[1] for st in self.steps if st[0] == "move"]
        return moves[-1].q_end if moves else self.q_start

    def fits(self, center, yaw):
        c0, y0 = self.planned_for
        return (np.linalg.norm(np.subtract(center, c0)) <= PRECOMPUTE_CUBE_TOL_CM
                and abs(wrap90(yaw - y0)) <= PRECOMPUTE_YAW_TOL_DEG)


def _dest_plan(tx, ty, yaw, seeds, pz, carry_z):
    def dest_points(o):
        dx, dy = grasp_offset_xy(o)                 # the CUBE, not the tip, lands on the spot
        return [("above spot", tx + dx, ty + dy, carry_z), ("place", tx + dx, ty + dy, pz)]
    dp, why = plan_orientation(dest_points, yaw, seeds, (tx, ty), f"the spot ({tx:.1f}, {ty:.1f})")
    if why:
        return None, why
    _, px, py, _ = dest_points(dp["orient"])[0]
    return (dp["orient"], px, py), None


def above_slot_pose(k, table_z):
    """Joint pose above put-away slot k at the carry height, the cube set down
    squared: where a put-away ends -- the start of the robot turn after it."""
    pz = place_z(table_z)
    carry = pz + HOVER_ABOVE_CM
    tx, ty = S.HUMAN_PUTAWAY_CM[k]
    d, why = _dest_plan(float(tx), float(ty), grip_rz(0.0), [IDLE_ROBOT], pz, carry)
    if why:
        return None
    po, px, py = d
    sol = _ik_solve(_ik_desired((px, py, carry), po), np.ones(6, dtype=bool), IDLE_ROBOT)
    return None if sol is None else np.asarray(sol, dtype=float)


def plan_transfer(cube_center, cube_yaw, dest_xy, table_z, end_mode, q_from, putaway=False,
                  holding=False):
    """(Tape, None) or (None, why): from joint pose q_from, pick the cube (unless
    holding), set it down at dest_xy, retreat; end_mode "idle" = then IDLE_ROBOT,
    "stay" = stay at the carry height."""
    t0 = time.monotonic()
    pz = place_z(table_z)
    q_start = np.asarray(q_from, dtype=float)
    steps = []
    if not holding:
        cx, cy, cz = (float(v) for v in cube_center)
        grasp_z = cz + GRASP_Z_OFFSET_CM
        hover_z = grasp_z + HOVER_ABOVE_CM
        carry_z = max(pz + HOVER_ABOVE_CM, hover_z)

        def cube_points(o):
            dx, dy = grasp_offset_xy(o)
            return [("above cube", cx + dx, cy + dy, hover_z), ("grasp", cx + dx, cy + dy, grasp_z),
                    ("lift", cx + dx, cy + dy, carry_z)]

        cp, why = plan_orientation(cube_points, grip_rz(cube_yaw), [q_start, IDLE_ROBOT], (cx, cy),
                                   "the cube")
        if why:
            return None, why
        o, yaw = cp["orient"], cp["yaw"]
        _, gx, gy, _ = cube_points(o)[0]
        seeds = [cp["q"]]
    else:
        carry_z = pz + HOVER_ABOVE_CM
        yaw = PICK_ORIENTATION_DEG[2]
        seeds = [q_start, IDLE_ROBOT]
    tx, ty = (float(v) for v in dest_xy)
    d, why = _dest_plan(tx, ty, grip_rz(0.0) if putaway and SQUARE_PUTAWAY else yaw, seeds, pz,
                        carry_z)
    if why:
        return None, why
    po, px, py = d
    q = q_start
    try:
        if not holding:
            if not GRIP_OPEN_WHILE_MOVING:
                steps.append(("open",))
            m, why = approach("to cube", q, gx, gy, hover_z, grasp_z, rpy_to_matrix(*o),
                              APPROACH_SPEED_CM_S)
            if m is None:
                return None, f"to the cube: {why}"
            if GRIP_OPEN_WHILE_MOVING:
                _with_grips(m, [(0.0, GRIP_OPEN_DEG, GRIP_MOVING_SPEED)])
            steps += [("move", m), ("grasp",)]
            q = m.q_end
        m, why = approach("to spot", q, px, py, carry_z, pz, rpy_to_matrix(*po), APPROACH_SPEED_CM_S)
        if m is None:
            return None, f"to the spot: {why}"
        steps += [("move", m), ("release",)]
        back, why = leg_move("retreat", m.q_end, (px, py, carry_z), rpy_to_matrix(*po),
                             TRAVEL_SPEED_CM_S)
        if why:
            return None, f"retreat: {why}"
        q = back.q_end if back is not None else m.q_end
        if end_mode in ("idle", "idle_joint"):
            h = (idle_move(q) if end_mode == "idle"
                 else joint_move("idle", q, IDLE_ROBOT, IDLE_JOINT_DPS, IDLE_MIN_S))
            if h is not None:
                back = h if back is None else back.then(hold(back.q_end, PHASE_DELAY_S)).then(h)
                back.name = "retreat + idle"
        if back is not None:
            steps.append(("move", back))
    except ValueError as exc:
        return None, str(exc)
    return Tape(steps, q_start, (tuple(cube_center or (0.0, 0.0, 0.0)), float(cube_yaw)),
                end_mode, time.monotonic() - t0), None


def describe(tape):
    out = []
    for st in tape.steps:
        if st[0] == "move":
            m = st[1].metrics()
            out.append(f"{st[1].name} {m['duration_s']:.1f}s/{m['peak_dps']:.0f}dps/"
                       f"{m['zigzags']}zz")
        else:
            out.append(st[0])
    return ", ".join(out)


# =============================================================================
# THE RUNNER: plays tapes on the arm
# =============================================================================

def grip_reached(v, deg):
    open_v = round(GRIP_OPEN_DEG / config.MAX_GRIPPER_DEG * 100.0)
    target_v = round(deg / config.MAX_GRIPPER_DEG * 100.0)
    if deg >= GRIP_OPEN_DEG:
        return v >= open_v - GRIP_MOVED_TOL
    return v <= open_v - max(1.0, min(2.0 * GRIP_MOVED_TOL, (open_v - target_v) / 2.0))


class MotionLog:
    def __init__(self):
        _os.makedirs(LOG_DIR, exist_ok=True)
        self.path = _os.path.join(LOG_DIR, f"study_robot_{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
        self._f = open(self.path, "w")
        print(f"motion log: {self.path}")

    def write(self, rec):
        try:
            self._f.write(json.dumps(rec) + "\n")
            self._f.flush()
        except (OSError, ValueError):
            pass

    def close(self):
        self._f.close()


class Runner:
    """Runs one job at a time in a worker thread; abort (SPACE) stops a stream
    within one tick."""

    def __init__(self, arm):
        self.arm, self.conn = arm, arm.conn
        self.abort = threading.Event()
        self.holding = False
        self.status, self.step, self.message = "IDLE", "", ""
        self.pose = "other"           # "idle" / "stay" / "other": where the arm is
        self.turn_label = ""
        self.q_cmd = None             # the last setpoint sent (None: unknown -- start-up, after a stop)
        self.log = MotionLog() if MOTION_LOG else None
        self._thread = None
        self.on_done = None           # callback(ok) from the worker, when a job ends

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def stop(self):
        self.abort.set()

    def join(self, timeout=None):
        if self._thread is not None:
            self._thread.join(timeout)

    def _start(self, name, fn):
        self.abort.clear()
        self.status, self.step, self.message = "RUNNING", "", name

        def work():
            try:
                ok = fn()
            except Exception as exc:                 # noqa: BLE001 -- never kill the UI
                print(f"[run] {name}: {type(exc).__name__}: {exc}")
                self.arm.last_error = str(exc)
                ok = False
            if self.abort.is_set():
                self.status = "STOPPED"
                self.message = f"stopped during '{self.step}' -- SPACE resumes"
            elif not ok:
                self.status = "FAILED"
                self.message = f"'{self.step}' failed: {self.arm.last_error}"
            else:
                self.status, self.message = "DONE", "done"
            print(f"[run {clock():6.1f}] {name}: {self.status}"
                  + ("" if self.status == "DONE" else f" ({self.message})"))
            self.step = ""

        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()

    # -- jobs ---------------------------------------------------------------------

    def start_turn(self, label, tape, build=None):
        """Play `tape` (or build() it first, the arm standing still). The tape
        starts where the arm's last setpoint was; only if it doesn't (start-up,
        after a stop) a slow joint move onto its start comes first."""
        def job():
            nonlocal tape
            if tape is None:
                self.step = "planning"
                tape, why = build()
                if tape is None:
                    self.arm.last_error = why
                    return False
                print(f"[plan]  {label}: planned in {tape.plan_s:.1f} s ({describe(tape)})")
            q = self.q_now()
            dev = float(np.max(np.abs(q - tape.q_start)))
            if dev > START_SNAP_DEG:
                lead = joint_move("settle", q, tape.q_start, SETTLE_SPEED_DPS)
                if lead is not None and not self._stream(lead, "live", dev):
                    return False
            ok = self._play(tape)
            if ok:
                self.pose = tape.end_mode if tape.end_mode == "stay" else "idle"
            return ok
        self.turn_label = label
        self._start(label, job)

    def start_idle(self, delay_s=0.0, joint=False):
        """To IDLE_ROBOT by straight legs (or a joint move if they can't be
        followed); joint=True: one eased joint move (start-up, pose unknown).
        delay_s: wait this long first (SPACE cancels)."""
        def job():
            if delay_s:
                self.step = f"to IDLE_ROBOT in {delay_s:.0f} s"
                if not self._wait(delay_s):
                    return False
                self.step = "to IDLE_ROBOT"
            q = self.q_now()
            m = (joint_move("idle", q, IDLE_ROBOT, IDLE_JOINT_DPS, IDLE_MIN_S) if joint
                 else idle_move(q))
            if m is not None and not self._stream(m, "live"):
                return False
            self.pose = "idle"
            return True
        self.pose = "other"
        self._start("idle", job)

    # -- playing --------------------------------------------------------------------

    def _wait(self, seconds):
        return not self.abort.wait(seconds)

    def q_now(self):
        """Where the arm is meant to be: the last setpoint sent. Only when that is
        unknown (start-up, after a stop) the measured pose -- the servos stop
        1-2 deg short of a setpoint (they droop), and planning from that reading
        would add a 'correction' move every time."""
        if self.q_cmd is not None:
            return np.asarray(self.q_cmd, dtype=float).copy()
        return np.asarray(self.arm.get_angles(), dtype=float)

    def _play(self, tape):
        self.pose = "other"
        for st in tape.steps:
            if self.abort.is_set():
                return False
            kind = st[0]
            if kind == "move":
                if not self._stream(st[1], tape.source):
                    return False
            elif kind == "open":
                self.step = "open gripper"
                if not self._gripper(GRIP_OPEN_DEG):
                    return False
            elif kind == "grasp":
                self.step = "grasp"
                if not self._grasp():
                    return False
            elif kind == "release":
                self.step = "release"
                if not self._release():
                    return False
        return True

    def _stream(self, move, source, start_dev=None):
        """Stream a Move on an absolute-deadline schedule, its gripper commands
        inline at their ticks. False if stopped or a send failed."""
        self.step = move.name
        t, rows = move.t, move.rows
        grips = {}
        for k, deg, spd in move.grips:
            grips.setdefault(k, []).append((deg, spd))
        gain = config.STREAM_SPEED_GAIN
        late = blocked = 0
        t_clock = clock()
        ok, err = True, None
        try:
            t0 = time.perf_counter()
            prev = rows[0]
            for k in range(1, len(t)):
                if self.abort.is_set():
                    self.conn.stop()
                    self.q_cmd = None             # (stopped somewhere along the way)
                    ok, err = False, "stopped"
                    break
                deadline = t0 + t[k]
                now = time.perf_counter()
                dt = max(t[k] - t[k - 1], 1e-6)
                if now < deadline:
                    time.sleep(deadline - now)
                elif now > deadline + dt:
                    late += 1
                q = rows[k]
                step = float(np.max(np.abs(q - prev)))
                if step > 1e-6:                   # a hold: nothing is re-sent -- the same
                    ts = time.perf_counter()      # target at speed 1 would make the servo
                    self.conn.send_angles(q, max(step / dt * gain, 1.0))   # crawl its last bit
                    if time.perf_counter() - ts > 1.0 / config.CONTROL_RATE_HZ:
                        blocked += 1
                    self.q_cmd = q
                for deg, spd in grips.get(k, ()):
                    self.arm.send_gripper(deg, speed=spd)
                prev = q
        except (ArmError, ValueError) as exc:
            ok, err = False, f"{type(exc).__name__}: {exc}"
            self.arm.last_error = err
            self.conn.stop()
            self.q_cmd = None
        m = move.metrics()
        print(f"[move {t_clock:6.1f}] {move.name:<14} {m['duration_s']:5.2f} s  peak "
              f"{m['peak_dps']:5.1f} deg/s  reversals {m['reversals']:2d}  zigzags {m['zigzags']}  "
              f"late {late}"
              + (f"  blocked {blocked}" if blocked else "") + f"  [{source}]"
              + (f"  {move.note}" if move.note else ""))
        if self.log is not None:
            self.log.write(dict(t=round(t_clock, 3), turn=self.turn_label, step=move.name,
                                source=source, ok=ok, error=err, late_ticks=late,
                                blocked_sends=blocked, n=len(t),
                                start_dev_deg=None if start_dev is None else round(start_dev, 2),
                                note=move.note, **m,
                                q=[[round(float(v), 2) for v in r] for r in rows]))
        return ok

    # -- gripper (arm still) -------------------------------------------------------------

    def _gripper(self, deg):
        if not self._wait(GRIP_SETTLE_S):
            return False
        v = None
        for attempt in range(1 + GRIP_RESEND_MAX):
            if not self.arm.send_gripper(deg):
                return False
            if not self._wait(GRIP_WAIT_S):
                return False
            v = self.arm.get_gripper_value()
            if v is None or grip_reached(v, deg):
                return True
            print(f"[run]   gripper not at {deg:.0f} deg (value {v}), re-sending")
        self.arm.last_error = f"gripper still at {v} after {GRIP_RESEND_MAX} re-sends"
        return False

    def _grasp(self):
        ok = self._gripper(GRIP_CLOSED_DEG)
        self.holding = True               # (the jaws close even if this was stopped)
        return ok

    def _release(self):
        if not self._gripper(GRIP_OPEN_DEG):
            return False
        self.holding = False
        return True

    def close(self):
        if self.log is not None:
            self.log.close()


# =============================================================================
# PERCEPTION
# =============================================================================

class Scene:
    """Per frame: base lock and an estimate of every cube (resting on the table)."""

    def __init__(self, K, dist, calib, args):
        self.K, self.dist, self.calib, self.args = K, dist, calib, args
        self.detector = V.make_detector()
        self.base_hist = deque(maxlen=S.BASE_LOCK_FRAMES)
        self.hist = {cid: deque(maxlen=S.STABLE_FRAMES) for cid in ALL_CUBE_IDS}
        self.T_robot_cam = None
        self.cubes, self.all_markers = {}, {}

    @property
    def table_z(self):
        return V.table_z(self.calib, V.BASE_MARKER_POSE)

    def relock(self):
        self.base_hist.clear()
        self.T_robot_cam = None

    def update(self, frame):
        self.all_markers = V.detect_all(self.detector, frame)
        m = V.first_sightings(self.all_markers)
        if V.BASE_ID in m:
            self.base_hist.append(V.marker_pose(m[V.BASE_ID], self.args.big_marker_cm,
                                                self.K, self.dist))
            self.T_robot_cam = V.robot_from_camera(V.mean_pose(list(self.base_hist)), self.calib,
                                                   V.BASE_MARKER_POSE)
        self.cubes = {} if self.T_robot_cam is None else V.cubes_from_faces(
            self.all_markers, self.K, self.dist, self.T_robot_cam, cube_ids=ALL_CUBE_IDS,
            side=V.CUBE_SIDE_CM, marker_len=self.args.cube_marker_cm, table_z=self.table_z)
        for cid, h in self.hist.items():
            c = self.cubes.get(cid)
            if c is None:
                h.clear()
            else:
                h.append((c["center"].copy(), c["yaw"]))

    def stable(self, cid):
        h = self.hist.get(cid)
        if h is None or len(h) < S.STABLE_FRAMES:
            return None
        centers = np.array([c for c, _ in h])
        med = np.median(centers, axis=0)
        if np.max(np.linalg.norm(centers - med, axis=1)) > S.STABLE_TOL_CM:
            return None
        a = np.radians(4.0 * np.array([y for _, y in h]))
        return med, wrap90(math.degrees(math.atan2(np.sin(a).mean(), np.cos(a).mean())) / 4.0)


class SimScene:
    """--sim-scene: made-up cubes and a simulated participant (no camera)."""

    T_robot_cam = "sim"

    def __init__(self):
        self.table_z = SIM_TABLE_Z_CM
        cz = self.table_z + CUBE_SIDE_CM / 2.0
        self.pos = {cid: (np.array([x, y, cz]), float(yaw))
                    for cid, (x, y, yaw) in zip(sorted(S.ROBOT_CUBE_IDS), SIM_ROBOT_CUBES_CM)}
        self._due = None              # (time, action) of the participant's next move

    @property
    def cubes(self):
        return {cid: {"center": c, "yaw": y} for cid, (c, y) in self.pos.items()}

    def stable(self, cid):
        p = self.pos.get(cid)
        return None if p is None else (p[0].copy(), p[1])

    def placed(self, cid, dest_xy):
        cz = self.table_z + CUBE_SIDE_CM / 2.0
        self.pos[cid] = (np.array([dest_xy[0], dest_xy[1], cz]), 0.0)

    def update(self, ex, now):
        """The simulated participant: on their turn, take the robot's cube out of
        the area, then put one of theirs in."""
        if ex.turn is None or ex.turn[0] != "human" or ex.phase not in ("WAIT",) \
                or ex.runner.running:
            return
        in_a = [c for c, (p, _) in self.pos.items() if in_area(p)]
        if self._due is None:
            self._due = now + SIM_HUMAN_DELAY_S
        if now < self._due:
            return
        self._due = None
        if in_a:
            for c in in_a:
                del self.pos[c]
                print(f"[sim]   participant took cube {c} from the area")
        else:
            left = [c for c in S.HUMAN_CUBE_IDS if c not in ex.done and c not in self.pos]
            if left:
                ax, ay = area_center()
                self.pos[left[0]] = (np.array([ax + 1.0, ay - 1.5, self.table_z
                                               + CUBE_SIDE_CM / 2.0]), 8.0)
                print(f"[sim]   participant put cube {left[0]} in the area")


# =============================================================================
# THE EXCHANGE
# =============================================================================

class Exchange:
    """Turn-taking state machine, ticked once per frame.

    phase: SCAN -> PLANNING (pre-computation) -> IDLE -> WAIT (-> COUNTDOWN)
           -> RUNNING -> WAIT ... -> FINISHED; PAUSED / FAILED until SPACE."""

    def __init__(self, runner, scene):
        self.runner, self.scene = runner, scene
        self.turns = build_turns()
        self.i = 0
        self.done = set()
        self.phase = "SCAN" if PRECOMPUTE_TRAJECTORIES else "IDLE"
        self.active = None
        self.countdown = None         # (cid, t0, center)
        self.slot_of = {}
        self.robot_seen = {}          # robot cube -> (centre, yaw), last steady sighting
        self.tapes = {}               # turn -> pre-computed Tape
        self.job = None               # participant turn planned during the countdown
        self.idle_sent = False
        self._scan_t0 = None
        self._planned_n = (0, 0)
        self.info = "looking for the base and the robot's cubes" if PRECOMPUTE_TRAJECTORIES \
            else "press SPACE to start the exchange"

    @property
    def turn(self):
        return self.turns[self.i] if self.i < len(self.turns) else None

    def turn_label(self):
        if self.turn is None:
            return f"all {len(self.turns)} turns done"
        side, cid = self.turn
        return (f"turn {self.i + 1}/{len(self.turns)}: "
                + ("ROBOT" if side == "robot" else "PARTICIPANT")
                + (f" (cube {cid})" if cid is not None else ""))

    def pending_human(self):
        return [c for c in S.HUMAN_CUBE_IDS if c not in self.done]

    def dest_for(self, side, cid):
        if side == "robot":
            return area_center()
        if cid not in self.slot_of:
            self.slot_of[cid] = len(self.slot_of)
        return tuple(S.HUMAN_PUTAWAY_CM[self.slot_of[cid]])

    def end_of(self, j):
        """How turn j ends: "stay" (the robot's turn is next), else IDLE."""
        if j + 1 < len(self.turns) and self.turns[j + 1][0] == "robot" \
                and SKIP_IDLE_BEFORE_ROBOT_TURN:
            return "stay"
        if IDLE_LINEAR_PATH or j + 1 >= len(self.turns):
            return "idle"
        return "idle_joint"

    def start_pose_for(self, j, table_z):
        """The joint pose robot turn j starts from, as far as it can be known."""
        if j == 0 or self.end_of(j - 1) != "stay":
            return IDLE_ROBOT.copy()
        if self.turns[j - 1][0] == "robot":
            tape = self.tapes.get(j - 1)
            return None if tape is None else tape.q_end
        k = sum(1 for side, _ in self.turns[:j] if side == "human") - 1
        return above_slot_pose(k, table_z)

    # -- pre-computation ---------------------------------------------------------------

    def _scan(self, now):
        sc = self.scene
        if sc.T_robot_cam is None:
            self.info = "BASE marker not seen"
            return
        if self._scan_t0 is None:
            self._scan_t0 = now
        seen = [c for c in S.ROBOT_CUBE_IDS if c in self.robot_seen]
        if len(seen) < len(S.ROBOT_CUBE_IDS) and now - self._scan_t0 < SCAN_WAIT_S:
            self.info = f"scanning the robot's cubes ({len(seen)}/{len(S.ROBOT_CUBE_IDS)} seen)"
            return
        missing = [c for c in S.ROBOT_CUBE_IDS if c not in self.robot_seen]
        if missing:
            print(f"[plan]  cube(s) {missing} not seen: their turns are planned when due")
        self.phase = "PLANNING"
        jobs = [(j, cid) for j, (side, cid) in enumerate(self.turns)
                if side == "robot" and cid in self.robot_seen]
        self._planned_n = (0, len(jobs))
        snapshot = dict(self.robot_seen)
        tz = sc.table_z

        def work():
            t0 = time.monotonic()
            for n, (j, cid) in enumerate(jobs):          # in turn order: a turn may start where
                center, yaw = snapshot[cid]              # the one before it ends
                q0 = self.start_pose_for(j, tz)
                if q0 is None:
                    print(f"[plan]  turn {j + 1} (cube {cid}): its start pose isn't known ahead")
                else:
                    tape, why = plan_transfer(tuple(float(v) for v in center), yaw, area_center(),
                                              tz, self.end_of(j), q0)
                    if tape is None:
                        print(f"[plan]  turn {j + 1} (cube {cid}): not pre-computed -- {why}")
                    else:
                        tape.source = "precomputed"
                        self.tapes[j] = tape
                        print(f"[plan]  turn {j + 1} (cube {cid}) pre-computed in "
                              f"{tape.plan_s:.1f} s: {describe(tape)}")
                self._planned_n = (n + 1, len(jobs))
            print(f"[plan]  pre-computation done in {time.monotonic() - t0:.1f} s "
                  f"({len(self.tapes)}/{len(jobs)} turns)")
            self.phase = "IDLE"
            self.info = (f"trajectories ready ({len(self.tapes)} turns) -- press SPACE "
                         f"to start the exchange")

        threading.Thread(target=work, daemon=True).start()

    def planning_label(self):
        if self.phase == "PLANNING":
            return f"planning trajectories ... ({self._planned_n[0]}/{self._planned_n[1]})"
        return None

    # -- transitions ---------------------------------------------------------------------

    def start(self):
        if self.phase in ("SCAN", "PLANNING"):
            return
        self.phase = "WAIT" if self.turn is not None else "FINISHED"
        self.countdown, self.idle_sent = None, False
        if self.runner.pose != "idle" and not self.runner.holding:
            self.idle_sent = True
            self.runner.start_idle()

    def pause(self):
        if self.runner.running:
            self.runner.stop()
        if self.phase in ("WAIT", "COUNTDOWN"):
            self.phase, self.countdown, self.job = "PAUSED", None, None
            self.info = "paused -- SPACE to resume"

    def resume(self):
        if self.runner.holding and self.active is not None:
            side = "robot" if self.active in S.ROBOT_CUBE_IDS else "human"
            dest = self.dest_for(side, self.active)
            mode, tz = self.end_of(self.i), self.scene.table_z
            self._run(None, lambda: plan_transfer(None, 0.0, dest, tz, mode, self.runner.q_now(),
                                                  putaway=side == "human", holding=True))
        else:
            self.phase, self.countdown, self.job, self.idle_sent = "WAIT", None, None, False

    def skip(self):
        if self.turn is None:
            return
        print(f"[demo] turn {self.i + 1} skipped by hand")
        if self.turn[1] is not None:
            self.done.add(self.turn[1])
        self._advance()

    def _advance(self):
        self.i += 1
        self.active, self.countdown, self.job, self.idle_sent = None, None, None, False
        self.phase = "WAIT" if self.turn is not None else "FINISHED"
        if self.phase == "FINISHED":
            self.info = "exchange finished"
            print("[demo] FINISHED")

    def _run(self, tape, build):
        self.phase = "RUNNING"
        self.info = f"moving cube {self.active}"
        self.runner.start_turn(f"turn {self.i + 1}", tape, build)

    # -- per frame -------------------------------------------------------------------------

    def tick(self, now):
        r, sc = self.runner, self.scene
        if not r.running:
            for cid in S.ROBOT_CUBE_IDS:          # where the robot's cubes are, while seen
                if cid != self.active and cid not in self.done:
                    s = sc.stable(cid)
                    if s is not None:
                        self.robot_seen[cid] = (s[0].copy(), float(s[1]))
        if self.phase == "SCAN":
            if r.running:                         # (the start-up move: nothing is planned while
                self.info = "moving to IDLE_ROBOT"   # the arm moves)
                return
            self._scan(now)
            return
        if self.phase == "RUNNING" and not r.running:
            if r.status == "DONE":
                print(f"[demo] {self.turn_label()} done (cube {self.active})")
                if isinstance(sc, SimScene):
                    side = "robot" if self.active in S.ROBOT_CUBE_IDS else "human"
                    sc.placed(self.active, self.dest_for(side, self.active))
                self.done.add(self.active)
                self._advance()
            elif r.status == "STOPPED":
                self.phase, self.info = "PAUSED", "stopped -- SPACE to resume"
            else:
                self.phase, self.info = "FAILED", "SPACE to retry this turn (N skips it)"
        if self.phase not in ("WAIT", "COUNTDOWN") or r.running:
            return
        if sc.T_robot_cam is None:
            self.info = "BASE marker not seen"
            return
        side, cid = self.turn
        if side == "robot":
            self._robot_wait(cid)
        else:
            self._human_wait(now)

    def _idle_if_needed(self):
        r = self.runner
        if not self.idle_sent and r.pose != "idle" and not r.running and not r.holding:
            self.idle_sent = True
            self.info = "going to IDLE_ROBOT"
            r.start_idle()

    def _robot_wait(self, cid):
        self.active = cid
        s = self.scene.stable(cid)
        if s is None:
            self.info = f"waiting to see robot cube {cid} steady"
            return
        blocking = [c for c, e in self.scene.cubes.items() if c != cid and in_area(e["center"])]
        if blocking:
            self.info = f"waiting for the Exchange Area to be cleared (cube {sorted(blocking)})"
            self._idle_if_needed()
            return
        center, yaw = tuple(float(v) for v in s[0]), float(s[1])
        mode, tz = self.end_of(self.i), self.scene.table_z
        tape = self.tapes.pop(self.i, None) if PRECOMPUTE_TRAJECTORIES else None
        if tape is not None and not tape.fits(center, yaw):
            print(f"[plan]  turn {self.i + 1}: cube {cid} moved since it was pre-computed "
                  f"-- planning it now")
            tape = None
        if tape is not None:
            dev = float(np.max(np.abs(self.runner.q_now() - tape.q_start)))
            if dev > START_SNAP_DEG:
                print(f"[plan]  turn {self.i + 1}: the arm is {dev:.1f} deg from the pre-computed "
                      f"start -- planning it now")
                tape = None
        self._run(tape, lambda: plan_transfer(center, yaw, area_center(), tz, mode,
                                              self.runner.q_now()))

    def _human_wait(self, now):
        self._idle_if_needed()
        if self.runner.running:
            return
        sc = self.scene
        cd = self.countdown
        if cd is not None:
            cid, t0, c0 = cd
            s = sc.stable(cid)
            if s is None or not in_area(s[0]) or np.linalg.norm(s[0] - c0) > S.STABLE_TOL_CM:
                self.countdown, self.phase, self.job = None, "WAIT", None
                return
            left = S.PICKUP_DELAY_S - (now - t0)
            job = self.job
            if left > 0.0:
                self.info = f"picking cube {cid} in {left:.1f} s"
                return
            if job is None or not job["done"].is_set():
                self.info = f"planning the pick of cube {cid} ..."
                return
            if job["tape"] is None:
                self.phase = "FAILED"
                self.runner.status, self.runner.message = "FAILED", f"refused: {job['why']}"
                self.info = "fix it, then SPACE to retry (N skips this turn)"
                print(f"[demo] refused: {job['why']}")
                return
            self.active = cid
            print(f"[plan]  turn {self.i + 1}: planned during the countdown in "
                  f"{job['tape'].plan_s:.1f} s ({describe(job['tape'])})")
            self._run(job["tape"], None)
            return
        for cid in self.pending_human():
            s = sc.stable(cid)
            if s is not None and in_area(s[0]):
                self.countdown = (cid, now, s[0].copy())
                self.phase, self.active = "COUNTDOWN", cid
                self.info = f"cube {cid} in the Exchange Area"
                self._plan_human(cid, s)
                return
        self.active = None
        self.info = (f"waiting for a participant's cube ({', '.join(map(str, self.pending_human()))})"
                     " in the Exchange Area")

    def _plan_human(self, cid, s):
        """Plan the participant's turn now (the arm is standing still)."""
        center, yaw = tuple(float(v) for v in s[0]), float(s[1])
        dest = self.dest_for("human", cid)
        mode, tz = self.end_of(self.i), self.scene.table_z
        q0 = self.runner.q_now()
        job = {"done": threading.Event(), "tape": None, "why": None}
        self.job = job

        def work():
            job["tape"], job["why"] = plan_transfer(center, yaw, dest, tz, mode, q0, putaway=True)
            job["done"].set()

        threading.Thread(target=work, daemon=True).start()


# =============================================================================
# CHECKS, OVERLAY, MAIN
# =============================================================================

def check_config(table_z):
    errors = []
    both = set(S.ROBOT_CUBE_IDS) & set(S.HUMAN_CUBE_IDS)
    if both:
        errors.append(f"cube IDs {sorted(both)} are in both ROBOT_CUBE_IDS and HUMAN_CUBE_IDS")
    if len(S.HUMAN_PUTAWAY_CM) < len(S.HUMAN_CUBE_IDS):
        errors.append("HUMAN_PUTAWAY_CM needs one slot per participant cube")
    if V is not None:
        for cid in ALL_CUBE_IDS:
            if cid in (V.BASE_ID, V.TARGET_ID):
                errors.append(f"cube ID {cid} clashes with the BASE / TARGET marker IDs")
    pz = place_z(table_z)
    for what, (x, y) in [("the Exchange Area centre", area_center())] + \
            [(f"put-away slot {i + 1}", xy) for i, xy in enumerate(S.HUMAN_PUTAWAY_CM)]:
        _, why = _dest_plan(float(x), float(y), PICK_ORIENTATION_DEG[2], [IDLE_ROBOT], pz,
                            pz + HOVER_ABOVE_CM)
        if why:
            errors.append(f"{what} ({x:.1f}, {y:.1f}): {why}")
    return errors


def _text(frame, s, org, color=(255, 255, 255), scale=0.55):
    cv2.putText(frame, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
PHASE_COLORS = {"SCAN": (0, 200, 255), "PLANNING": (0, 200, 255), "IDLE": (255, 255, 255),
                "WAIT": (255, 255, 255), "COUNTDOWN": (255, 200, 0), "RUNNING": (0, 220, 255),
                "PAUSED": (0, 140, 255), "FAILED": (0, 0, 255), "FINISHED": (0, 220, 0)}

def draw_reach_circle(frame, T, K, dist, z, radius_cm, color):
    """Circle of radius_cm around the base axis at height z (the table), 1 px."""
    a = np.linspace(0.0, 2.0 * math.pi, 73)[:-1]
    ring = np.stack([radius_cm * np.cos(a), radius_cm * np.sin(a), np.full_like(a, z)], axis=1)
    px = V.project_robot_points(ring, T, K, dist)
    cv2.polylines(frame, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], True, color, 1,
                  cv2.LINE_AA)
    label = V.project_robot_points([[radius_cm, 0.0, z]], T, K, dist)[0]
    _text(frame, f"reach {radius_cm:.0f} cm", V._pt(label + [6, -6]), color)


def draw_base_outline(frame, all_markers, color):
    """Outline the BASE marker where it is detected (image corners: shown even
    before the base pose is locked)."""
    for c in all_markers.get(V.BASE_ID, []):
        pts = np.round(c).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame, [pts], True, color, 2, cv2.LINE_AA)
        _text(frame, "BASE", V._pt(c[0] + [0, -8]), color)


def draw_overlay(frame, scene, ex, runner, minimal, tip=None):
    if minimal or (runner.running and QUIET_CAMERA_WHILE_MOVING):
        step = runner.step if runner.running else ex.phase
        _text(frame, f"t={clock():6.1f} s  [{step}]", (10, frame.shape[0] - 12), scale=0.5)
        return
    T = scene.T_robot_cam
    if isinstance(scene, Scene) and SHOW_BASE_OUTLINE:
        draw_base_outline(frame, scene.all_markers, BASE_OUTLINE_COLOR)
    if isinstance(scene, Scene) and T is not None:
        K, dist, z = scene.K, scene.dist, scene.table_z
        V.draw_robot_axes(frame, T, K, dist)
        if SHOW_REACH_CIRCLE:
            draw_reach_circle(frame, T, K, dist, z, MAX_DOWN_REACH_CM, REACH_CIRCLE_COLOR)
        x0, x1, y0, y1 = area_bounds()
        rect = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
        px = V.project_robot_points(rect, T, K, dist)
        cv2.polylines(frame, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], True,
                      (255, 0, 0), 2, cv2.LINE_AA)
        for i, (x, y) in enumerate(S.HUMAN_PUTAWAY_CM):
            V.draw_point(frame, [x, y, z], T, K, dist, (200, 120, 255), f"slot {i + 1}", radius=3)
        for cid, c in sorted(scene.cubes.items()):
            col = ((255, 255, 255) if cid == ex.active else (140, 140, 140) if cid in ex.done
                   else (0, 200, 255) if cid in S.ROBOT_CUBE_IDS else (200, 120, 255))
            V.draw_cube_box(frame, c["center"], c["yaw"], V.CUBE_SIDE_CM, T, K, dist, col)
            V.draw_point(frame, c["center"], T, K, dist, col, str(cid), radius=2)
        if SHOW_TIP and tip is not None:
            V.draw_point(frame, tip, T, K, dist, TIP_COLOR, "tip (FK)", radius=5)
    y = 25
    col = PHASE_COLORS.get(ex.phase, (255, 255, 255))
    lines = [(f"{ex.phase}   {ex.turn_label()}", col), (ex.info, col)]
    pl = ex.planning_label()
    if pl:
        lines.append((pl, (0, 200, 255)))
    lines.append((f"arm: {runner.status}" + (f" [{runner.step}]" if runner.step else "")
                  + f"   holding: {'YES' if runner.holding else 'no'}", (255, 255, 255)))
    if runner.status in ("FAILED", "STOPPED"):
        lines.append((runner.message, (0, 0, 255)))
    for s, c in lines:
        _text(frame, s, (10, y), c)
        y += 24
    _text(frame, f"t={clock():6.1f} s", (10, frame.shape[0] - 12))


def main():
    global PRECOMPUTE_TRAJECTORIES, _T0
    ap = argparse.ArgumentParser(description="Robot <-> participant cube exchange (Robotlike).")
    ap.add_argument("--port", default=config.DEFAULT_PORT)
    ap.add_argument("--mock", action="store_true", help="simulated arm")
    ap.add_argument("--sim-scene", action="store_true",
                    help="no camera: made-up cubes (SIM_ROBOT_CUBES_CM) and a simulated participant")
    ap.add_argument("--no-window", action="store_true",
                    help="with --sim-scene: no window, start at once, exit when finished")
    ap.add_argument("--precompute", choices=("on", "off"), default=None,
                    help="override PRECOMPUTE_TRAJECTORIES for this run (A/B comparisons)")
    if V is not None:
        V.add_camera_args(ap)
        ap.add_argument("--calib", default=None)
        ap.add_argument("--base-calib", default=V.BASE_CALIB_PATH)
        ap.add_argument("--cube-marker-cm", type=float, default=V.CUBE_MARKER_CM)
        ap.add_argument("--big-marker-cm", type=float, default=V.BIG_MARKER_CM)
    args = ap.parse_args()
    if args.no_window and not args.sim_scene:
        ap.error("--no-window needs --sim-scene")
    if not args.sim_scene and V is None:
        ap.error("the camera needs OpenCV / _vision (or use --sim-scene)")
    _sys.setswitchinterval(SWITCH_INTERVAL_S)
    if args.precompute is not None:
        PRECOMPUTE_TRAJECTORIES = args.precompute == "on"

    if args.sim_scene:
        scene, cam, calib = SimScene(), None, None
        table_z = scene.table_z
    else:
        calib = V.load_base_calib(args.base_calib)
        table_z = V.table_z(calib, V.BASE_MARKER_POSE)
    errors = check_config(table_z)
    if errors:
        for e in errors:
            print(f"CONFIG ERROR: {e}", file=_sys.stderr)
        return 2
    turns = build_turns()
    print("turns: " + "  ".join(f"R{cid}" if side == "robot" else "P" for side, cid in turns))
    print(f"pre-computation: {'ON' if PRECOMPUTE_TRAJECTORIES else 'OFF'};  servo cap "
          f"{HW_MAX_JOINT_DPS:.0f} deg/s;  jerk: "
          + (f"ON ({JERK_STREAM_STOPS} stops per leg)" if JERK_ENABLED else "off"))

    if not args.sim_scene:
        cam = V.open_camera(args.source, args.camera, args.width, args.height, depth=False)
        scene = None
    conn = ArmConnection(args.port, mock=args.mock)
    arm = Arm(connection=conn)
    runner = Runner(arm)
    if STARTUP_IDLE_DELAY_S is not None:
        print(f"[start] moving to IDLE_ROBOT in {STARTUP_IDLE_DELAY_S:.0f} s")
        runner.start_idle(delay_s=STARTUP_IDLE_DELAY_S, joint=True)
    ex = Exchange(runner, scene) if scene is not None else None
    window = "study_robot  (SPACE start/pause/resume, N skip, H idle, O open, V overlay, Q quit)"
    show = not args.no_window
    minimal = False
    tip, t_tip = None, 0.0
    _T0 = time.monotonic()
    code = 0
    try:
        while True:
            now = time.monotonic()
            if args.sim_scene:
                frame = np.zeros((360, 760, 3), dtype=np.uint8) if show else None
                scene.update(ex, now)
                if not show:
                    time.sleep(1.0 / 30.0)
            else:
                ok, frame = cam.read()
                if not ok:
                    print("Camera frame grab failed", file=_sys.stderr)
                    return 1
                if scene is None:
                    h, w = frame.shape[:2]
                    K, dist, how = V.camera_model(cam, w, h, args.calib)
                    print(f"camera {cam.name}: {w}x{h}, {how}")
                    scene = Scene(K, dist, calib, args)
                    ex = Exchange(runner, scene)
                if not (runner.running and QUIET_CAMERA_WHILE_MOVING):
                    scene.update(frame)
            ex.tick(now)

            if not show:
                if ex.phase == "IDLE" and not runner.running:
                    ex.start()
                elif ex.phase == "FINISHED" and not runner.running:
                    break
                elif ex.phase == "FAILED":
                    print(f"[sim] FAILED: {runner.message}")
                    code = 1
                    break
                continue
            if SHOW_TIP and not runner.running and now - t_tip > TIP_POLL_S:
                t_tip = now
                q = runner.q_cmd                 # the last setpoint: no serial read
                if q is None:                    # unknown (start-up, after a stop): read the arm
                    try:
                        q = arm.get_angles()
                    except Exception as exc:     # noqa: BLE001 -- a missed read: skip the dot
                        print(f"[tip] read failed: {exc}")
                tip = None if q is None else _fk_cm(q)[0]
            draw_overlay(frame, scene, ex, runner, minimal, tip)
            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("v"):
                minimal = not minimal
            elif key == ord(" "):
                if runner.running or ex.phase in ("WAIT", "COUNTDOWN"):
                    print("[key] SPACE -> pause")
                    ex.pause()
                elif ex.phase == "IDLE":
                    print("[key] SPACE -> start")
                    ex.start()
                elif ex.phase in ("PAUSED", "FAILED"):
                    print("[key] SPACE -> resume")
                    ex.resume()
                elif ex.phase in ("SCAN", "PLANNING"):
                    print("[key] SPACE: still planning the trajectories")
            elif runner.running:
                continue
            elif key == ord("n"):
                ex.skip()
            elif key == ord("o"):
                arm.send_gripper(GRIP_OPEN_DEG)
                runner.holding = False
            elif key == ord("h"):
                if ex.phase in ("WAIT", "COUNTDOWN", "FAILED"):
                    ex.phase, ex.countdown, ex.job = "PAUSED", None, None
                runner.start_idle()
            elif key == ord("b") and isinstance(scene, Scene):
                scene.relock()
    finally:
        runner.stop()
        runner.join(timeout=3.0)
        runner.close()
        if cam is not None:
            cam.release()
        if show and cv2 is not None:
            cv2.destroyAllWindows()
        arm.close()
    return code


if __name__ == "__main__":
    _sys.exit(main())
