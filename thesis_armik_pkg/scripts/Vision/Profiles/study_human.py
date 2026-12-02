#!/usr/bin/env python3
"""
STUDY, HUMANLIKE profile: the cube exchange, moved like a person would
======================================================================

A fresh, self-contained rewrite of ../demo_human.py. Same exchange, much less
machinery between the plan and the motors. It does NOT import _demo.py,
Profiles/_gaze.py or _celebrate.py, so edits made there for other scripts can't
change how this profile moves. It shares only plain constants
(_study_config.py) and the camera / marker code (../_vision.py).

HOW IT MOVES
  * Every reach and carry is one smooth ARC: a parabola above the straight
    chord that runs on, in the same move, into a short straight descent onto
    the cube or spot (the carry starts with a straight lift off the table).
  * The gripper LOOKS at the cube while reaching for it (and, with
    CARRY_GAZE_ENABLED, at the landing spot while carrying it, tilting at most
    CARRY_MAX_TILT_DEG). Over the last GAZE_LEVEL_FRAC of the path it levels
    out to the grasp orientation, so the jaws arrive square.
  * The grasp and the release overlap the moves: the jaws start closing
    GRASP_CLOSE_LEAD_S before the reach ends, and the arm moves away
    RELEASE_MOVE_AFTER_S after the jaws start opening.
  * At rest it stands in its idle pose, IDLE_HUMAN (J1..J3), with the head
    looking at the Exchange Area (rest_pose). It goes there at start-up
    (STARTUP_IDLE_DELAY_S after launch) and on the H key. Before a reach it
    LOOKS at the cube by turning its head (J4 / J5) within the NECK limits.
    When the head alone can't aim there, the BODY (J1) turns, by as little
    as possible.
  * After a release it RETURNS looking back at the cube it just left, then
    turns its head to the next thing: the Exchange Area (the rest pose), or
    the robot's next cube when that turn is next.
  * After the last turn it NODS twice, quickly, and ends with the gripper
    pointing straight ahead.

WHY IT SHOULD NOT JITTER (what is different from demo_human.py)
  * Every move is one finished joint-space stream, built here:
    - IK on a dense Cartesian path;
    - the joint path SMOOTHED, which removes the solver's small
      point-to-point noise that armik's per-waypoint IK + Hermite blending
      turned into joint zig-zags;
    - timed by tip arc length with eased ends;
    - sampled at exactly CONTROL_RATE_HZ;
    - slowed until no joint asks for more than the servos can do
      (HW_MAX_JOINT_DPS): arcs and returns only where a joint would
      (SHORT_MOVE_SPEEDUP, so a short path with a big joint swing doesn't
      crawl), looks and the nod evenly.
  * A whole transfer is planned BEFORE its first motion, and nothing is ever
    planned while the arm moves: no background planner, no re-anchoring, no
    serial reads between moves.
  * The streaming loop is our own, about 30 lines. Gripper commands go out
    inline, at their tick (no gripper thread).
  * While the arm moves, the camera loop only shows frames
    (QUIET_CAMERA_WHILE_MOVING): no marker detection competes with the
    stream.
  * Every move prints, and logs, its peak joint speed, its number of
    direction reversals (a jitter shows up as many) and its late ticks. Any
    jitter that is left can be traced to one move.

PRE-COMPUTATION (PRECOMPUTE_TRAJECTORIES)
    The robot's cubes don't move during the study. Once the base is locked
    and they are steady, every robot turn is planned in full: look, reach,
    grasp, carry to the Exchange Area, release, and the return to idle (and
    the nod, on the last turn). This happens before SPACE is accepted; the
    overlay says "planning trajectories". A cube not seen then gets no
    pre-computed turn and is planned when its turn comes (the arm standing
    still). A pre-computed turn is used only if its cube is still within
    PRECOMPUTE_CUBE_TOL_CM / PRECOMPUTE_YAW_TOL_DEG of where it was planned.
    A participant's turn is planned during the PICKUP_DELAY_S countdown,
    while the arm stands still.

    python3 scripts/Vision/Profiles/study_human.py --mock                  # camera, simulated arm
    python3 scripts/Vision/Profiles/study_human.py --mock --sim-scene      # no camera either
    python3 scripts/Vision/Profiles/study_human.py --mock --sim-scene --no-window   # headless run
    python3 scripts/Vision/Profiles/study_human.py --port /dev/ttyTHS1     # real arm
    python3 scripts/Vision/Profiles/study_human.py --port socket://192.168.50.2:9000   # via the bridge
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
                              forward_kinematics_batch, matrix_to_rpy, rpy_to_matrix,
                              workspace_ok_batch)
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
PRECOMPUTE_YAW_TOL_DEG = 4.0     # ... and this of where it was planned for
SCAN_WAIT_S = 3.0                # after the base is locked, wait at most this long for every
                                 # robot cube to be seen steadily before planning the ones seen
START_SNAP_DEG = 1.5             # the arm within this of a turn's planned start: just start it;
                                 # farther: a look / settle move onto the start first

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
GRIP_CLOSED_DEG = 35.0           # closed ON a 3.5 cm cube
GRIP_IDLE_DEG = 1.0              # nearly shut while looking around / resting
GRIP_MOVING_SPEED = 20           # gripper speed (0-100) for the gradual open / close DURING a move
GRIP_OPEN_DELAY_S = 0.0          # seconds into the reach that the gripper starts opening
GRIP_CLOSE_DELAY_S = 0.6         # seconds into the return that it starts closing
GRIP_MOVING_REPEAT_S = 0.12      # a mid-move command is sent twice, this far apart (a dropped packet)
GRIP_SETTLE_S = 0.15             # quiet time after a move before a grasp / release command
GRIP_WAIT_S = 0.5                # time given to the gripper to open / close
GRASP_CLOSE_LEAD_S = 0.15        # the gripper starts closing this long BEFORE the reach ends (the
                                 # arm then waits GRIP_WAIT_S minus this); 0 = close once arrived
RELEASE_MOVE_AFTER_S = 0.5       # the arm starts moving away this long after the gripper starts
                                 # opening (it opens on the way up)
GRIP_RESEND_MAX = 3              # re-sends when the reading shows the gripper didn't move
GRIP_MOVED_TOL = 8               # 0-100 scale (see grip_reached)

# -- arcs ---------------------------------------------------------------------------------
TRAJECTORY_DEGREE = 2            # lift above the chord = h * (1 - |x|^degree); 2 = parabola
ARC_HEIGHT_PER_CM = 0.4          # apex height above the chord per cm of horizontal travel ...
ARC_MIN_HEIGHT_CM = 5.0          # ... clipped to this range
ARC_MAX_HEIGHT_CM = 10.0
CRUISE_SPEED_CM_S = 22.0         # peak tip speed along an arc (then slowed if a joint can't follow)
SHORT_MOVE_SPEEDUP = 1.0         # [0,1] how an arc / return is slowed when a joint would pass the
                                 # servos' top speed: 0 = the WHOLE move evenly (a short path with a
                                 # big joint swing then crawls); 1 = only where a joint needs it
                                 # (short paths move nearly as fast as long ones); between: a blend
SPEEDUP_SMOOTH_S = 0.15          # with SHORT_MOVE_SPEEDUP: how gradually the speed changes where it
                                 # slows down (s); lower = faster moves, harder speed changes (0.05
                                 # saves ~0.2 s more per reach at ~1.4x the joint acceleration)
EASE_IN = 3.0                    # [0,10] start-of-arc acceleration shape (0 abrupt, 10 long S)
EASE_OUT = 3.0                   # [0,10] end-of-arc deceleration shape
FINAL_DESCENT_CM = 2.0           # the last cm onto the grasp / place height are straight down
LIFT_CM = 2.0                    # straight lift off the table at the start of the carry
ARC_CYLINDRICAL = True           # arcs swing round the base (radius and bearing interpolated)
                                 # instead of following the straight chord: a chord passing near
                                 # the base axis (a cube behind-left) makes J1 spin
ARC_POINT_SPACING_CM = 0.4       # IK point spacing along an arc (denser than the 25 Hz ticks)
IK_POLISH_TOL = 0.1              # each arc point's IK is polished to this (mm and deg) -- armik's
                                 # 0.5 / 0.5 left ~0.5 deg of point-to-point noise (zig-zags);
                                 # where it doesn't converge, armik's own tolerance is used
SMOOTH_WINDOW = 11               # joint-path smoothing window (IK points; odd; quadratic
                                 # Savitzky-Golay, keeps the corners); 1 = off
SMOOTH_MAX_DEV_MM = 2.0          # ... narrowed until the tip stays within this of the path

# -- gaze ---------------------------------------------------------------------------------
GAZE_ENABLED = True              # False = arcs ease straight to the grasp orientation, no looks
CARRY_GAZE_ENABLED = False       # also look at the landing spot while carrying the cube (off: as
                                 # HighH-HighR.py; near straight down any tilt makes the wrist
                                 # swing -- the carries came out ~2.4x slower with it)
GAZE_LOCK_FRAC = 0.3             # the head locks onto the target over this first fraction of the path
GAZE_LEVEL_FRAC = 0.3           # ... and levels out to the grasp orientation over this last one.
                                 # By PATH fraction, not time: a time constant put a big turn into
                                 # the slow first mm of an arc (the wrist whipped, the IK jumped)
GAZE_STRENGTHS = (1.0, 0.6, 0.3) # tried in turn (1 = look straight at it); then no gaze
GAZE_MAX_STRETCH = 1.3           # a gazing arc that takes more than this x the same arc without
                                 # the gaze (the wrist whips, the servo cap slows it) is dropped
                                 # for the next, weaker strength
CARRY_MAX_TILT_DEG = 10.0        # while carrying, tilt at most this far from straight down

# -- the neck: how far the head may turn when LOOKING --------------------------------------
# J4 / J5 ranges allowed for a look (and the look-back on a return, and a gazing
# arc), so the gripper never folds back into the arm. At the idle configuration
# J4 = 60 points straight ahead, 0 is 60 deg down, -51 would look back under the
# base (a cube at -x, +y) -- that is what the J4 floor stops. When the head alone
# can't aim at a target within these, the body (J1) turns, as little as possible.
NECK_J4_RANGE_DEG = (-35.0, 75.0)
NECK_J5_RANGE_DEG = (-45.0, 45.0)
LOOK_MAX_AIM_ERROR_DEG = 3.0     # a look is "on target" within this
BODY_TURN_MAX_DEG = 120.0        # the body turns at most this far from IDLE_HUMAN's J1
BODY_TURN_STEP_DEG = 3.0         # search step (then refined to ~0.5 deg)

# -- idle, looks ----------------------------------------------------------------------------
IDLE_HUMAN = (0.0, 50.0, -110.0)   # the idle pose's J1, J2, J3 (resting / looking); its head
                                 # (J4 / J5) looks at the Exchange Area: rest_pose()
STARTUP_IDLE_DELAY_S = 2.0       # at start-up, wait this long, then go to the idle pose; None = don't
IDLE_LOOK_HEIGHT_CM = 0.0        # at rest the head looks at the Exchange Area centre, this high
LOOK_MIN_TIP_Z_CM = 8.0          # a look may not put the tip lower than this above the table
LOOK_SPEED_DPS = 45.0            # average speed of a look (largest joint travel / time)
LOOK_EASE = (2.0, 2.0)           # [0,10] ease in / out
LOOK_PAUSE_S = 0.3               # beat held on the cube before reaching
REST_SPEED_DPS = 40.0            # the move to the rest pose
MIN_MOVE_S = 0.5                 # no joint move quicker than this
CRAWL_FIELD = 4                  # a joint move whose typical setpoint would go out at a firmware
                                 # speed field below this is sped up (a crawling servo jitters)

# -- the return after a release -------------------------------------------------------------
RETREAT_CM = 4.0                 # straight lift off the released cube (same move)
RETURN_SPEED_DPS = 50.0          # average speed (largest joint travel / time)
RETURN_EASE = (2.0, 3.0)
RETURN_WAYPOINTS = 60
TURN_START_FRAC = 0.75           # fraction of the return after which the head leaves the cube
HEAD_SWING_SPEED_DPS = 55.0      # ... and turns to the next thing at this average speed
HEAD_SWING_EASE = (2.5, 2.5)

# -- the nod after the last turn --------------------------------------------------------------
NOD_ENABLED = True
NOD_CENTRE_J456_DEG = (60.0, 0.0, 0.0)   # J4..J6 at the idle configuration: gripper horizontal,
                                 # straight ahead -- where the nod starts and ends
NOD_COUNT = 3                    # nods (down and back up)
NOD_DOWN_DEG = 20.0              # J4 down from the centre on each nod
NOD_UP_DEG = 10.0                 # J4 up past the centre between nods (0 = only back to centre)
NOD_UP_J4_SIGN = 1.0             # +1: increasing J4 tilts the gripper up
NOD_SPEED_DPS = 190.0            # AVERAGE J4 speed of a stroke, then capped by NOD_MAX_JOINT_DPS
NOD_EASE = (1.0, 1.0)            # low = energetic
NOD_START_DELAY_S = 0.3          # held at the centre before the first stroke

# -- hardware speed -----------------------------------------------------------------------------
# The firmware's speed field tops out at 100 = config.DEG_PER_S_AT_SPEED_100, and a
# streamed setpoint asks for STREAM_SPEED_GAIN x its own speed: a joint planned faster
# than this gets a saturated setpoint, falls behind and catches up -- a stutter.
HW_MAX_JOINT_DPS = config.DEG_PER_S_AT_SPEED_100 / config.STREAM_SPEED_GAIN
NOD_MAX_JOINT_DPS = HW_MAX_JOINT_DPS   # raise for a snappier nod (setpoints then saturate)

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
                                 # as a ZIG-ZAG in the per-move report. One or two (a joint turning
                                 # round smoothly at the top of its travel) are fine; jitter shows
                                 # as many
SWITCH_INTERVAL_S = 0.001       # Python thread switch interval: the stream thread gets the GIL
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


def _ik_chain(q0, pts_cm, Rs, max_step_deg=25.0):
    """IK of every point (with its tool rotation), each seeded from the one
    before. (rows incl. q0, None) or (None, why)."""
    mask = np.ones(6, dtype=bool)
    q = np.asarray(q0, dtype=float)
    out = [q]
    for k, (p, R) in enumerate(zip(pts_cm, Rs)):
        why = check_workspace_bounds(_mm(p))
        if why:
            return None, f"point {k + 1}: {why}"
        sol = _ik_solve(_ik_desired(p, matrix_to_rpy(R)), mask, q)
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
# ORIENTATION MATHS (slerp etc. copied from Profiles/_gaze.py, on rotation matrices)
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


def _ramp(p, start, length):
    """0 before start, smootherstep up to 1 over `length` (path fractions)."""
    if length <= 1e-9:
        return np.where(np.asarray(p) >= start, 1.0, 0.0)
    return _smootherstep((np.asarray(p, dtype=float) - start) / length)


def _swing_to(R, direction):
    """R turned by the smallest rotation that points its tool axis (3rd column)
    along `direction`: a pure swing, no twist about the axis -- so a gaze only
    tilts the gripper toward the target and never spins J6."""
    z = R[:, 2]
    d = np.asarray(direction, dtype=float)
    d = d / max(np.linalg.norm(d), 1e-9)
    axis = np.cross(z, d)
    s, c = float(np.linalg.norm(axis)), float(np.dot(z, d))
    if s < 1e-9:
        return R
    return _rot_axis(axis / s, math.degrees(math.atan2(s, c))) @ R


def gaze_schedule(pts, target, R_base, frac, strength=1.0):
    """Tool rotations along pts (frac = each point's fraction of the path): the
    no-gaze schedule R_base, swung toward `target` -- fading in over the first
    GAZE_LOCK_FRAC, out over the last GAZE_LEVEL_FRAC (so it still arrives at
    R_base's end, the grasp orientation), `strength` of the way."""
    lock = _ramp(frac, 0.0, GAZE_LOCK_FRAC)
    level = _ramp(frac, 1.0 - GAZE_LEVEL_FRAC, GAZE_LEVEL_FRAC)
    out = []
    for p, Rb, a, b in zip(pts, R_base, lock, level):
        w = float(strength) * float(a) * (1.0 - float(b))
        out.append(_slerp(Rb, _swing_to(Rb, np.asarray(target) - np.asarray(p)), w)
                   if w > 1e-6 else Rb)
    return out


def ease_schedule(R_level, R_start, frac):
    """Tool rotations easing from R_start onto R_level over the whole path."""
    return [_slerp(R_start, R_level, float(w)) for w in _smootherstep(np.asarray(frac))]


def _tilt_deg(R):
    return math.degrees(math.acos(float(np.clip(-R[2, 2], -1.0, 1.0))))


def limit_tilt(base, Rs, cap_deg):
    """Pull each rotation back toward base just enough to tilt at most cap_deg."""
    cap = float(np.clip(cap_deg, 0.0, 90.0))
    out = []
    for Rb, Rg in zip(base, Rs):
        if _tilt_deg(Rg) <= cap + 1e-6:
            out.append(Rg)
        elif _tilt_deg(Rb) >= cap:
            out.append(Rb)
        else:
            lo, hi = 0.0, 1.0
            for _ in range(20):
                mid = 0.5 * (lo + hi)
                if _tilt_deg(_slerp(Rb, Rg, mid)) <= cap:
                    lo = mid
                else:
                    hi = mid
            out.append(_slerp(Rb, Rg, lo))
    return out


# =============================================================================
# THE NECK: looks within the head's limits, the body turning when it must
# =============================================================================

def _neck_box():
    lim = config.joint_limits_array()
    lo4, hi4 = max(lim[3, 0], NECK_J4_RANGE_DEG[0]), min(lim[3, 1], NECK_J4_RANGE_DEG[1])
    lo5, hi5 = max(lim[4, 0], NECK_J5_RANGE_DEG[0]), min(lim[4, 1], NECK_J5_RANGE_DEG[1])
    return lo4, hi4, lo5, hi5


def in_neck(rows, tol=0.5):
    lo4, hi4, lo5, hi5 = _neck_box()
    r = np.asarray(rows, dtype=float)
    return bool(np.all((r[:, 3] >= lo4 - tol) & (r[:, 3] <= hi4 + tol)
                       & (r[:, 4] >= lo5 - tol) & (r[:, 4] <= hi5 + tol)))


def wrist_look(q, target_cm, floor_cm):
    """(q_look, aim error deg) turning only J4 / J5 within the neck, or (None, None).
    A coarse 3 deg grid, then 0.5 deg around the best, one batched FK each."""
    q0 = np.asarray(q, dtype=float)
    tgt = _mm(target_cm)
    floor = float(_mm((0.0, 0.0, floor_cm))[2])
    lo4, hi4, lo5, hi5 = _neck_box()

    def search(j4s, j5s, best):
        g4, g5 = np.meshgrid(j4s, j5s, indexing="ij")
        qq = np.tile(q0, (g4.size, 1))
        qq[:, 3], qq[:, 4] = g4.ravel(), g5.ravel()
        T = forward_kinematics_batch(qq)
        tip = T[:, :3, 3]
        d = tgt[None, :] - tip
        n = np.linalg.norm(d, axis=1)
        ok = (tip[:, 2] >= floor) & workspace_ok_batch(tip) & (n >= 1e-6)
        if not ok.any():
            return best
        err = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", d, T[:, :3, 2])
                                           / np.where(n > 0, n, 1.0), -1.0, 1.0)))
        cost = np.where(ok, err + 0.02 * (np.abs(qq[:, 3] - q0[3]) + np.abs(qq[:, 4] - q0[4])),
                        np.inf)
        i = int(np.argmin(cost))
        if best is None or cost[i] < best[0]:
            return float(cost[i]), float(err[i]), qq[i].copy()
        return best

    best = search(np.arange(lo4, hi4 + 1e-9, 3.0), np.arange(lo5, hi5 + 1e-9, 3.0), None)
    if best is None:
        return None, None
    c4, c5 = best[2][3], best[2][4]
    best = search(np.clip(np.arange(c4 - 3.0, c4 + 3.01, 0.5), lo4, hi4),
                  np.clip(np.arange(c5 - 3.0, c5 + 3.01, 0.5), lo5, hi5), best)
    return best[2], best[1]


def _idle_q():
    return np.asarray(list(IDLE_HUMAN) + [0.0, 0.0, 0.0], dtype=float)


@functools.lru_cache(maxsize=64)
def _look_pose_cached(target, table_z):
    q = _idle_q()
    floor = table_z + LOOK_MIN_TIP_Z_CM
    q_look, err = wrist_look(q, target, floor)
    if q_look is not None and err <= LOOK_MAX_AIM_ERROR_DEG:
        return q_look, err, 0.0
    best = (q_look, err, 0.0)
    # the body turns, toward the target's side first, as little as possible
    straight = q.copy()
    straight[3:5] = 0.0
    head, _ = _fk_cm(straight)
    diff = _angle_diff(math.degrees(math.atan2(target[1], target[0])),
                       math.degrees(math.atan2(head[1], head[0])))
    lo1, hi1 = config.joint_limits_array()[0]
    for sign in (math.copysign(1.0, diff), -math.copysign(1.0, diff)):
        prev, d = 0.0, BODY_TURN_STEP_DEG
        while d <= BODY_TURN_MAX_DEG + 1e-9:
            q1 = q.copy()
            q1[0] = q[0] + sign * d
            if not lo1 <= q1[0] <= hi1:
                break
            r = wrist_look(q1, target, floor)
            if r[0] is not None and (best[0] is None or r[1] < best[1]):
                best = (r[0], r[1], sign * d)
            if r[0] is not None and r[1] <= LOOK_MAX_AIM_ERROR_DEG:
                lo, hi, hit = prev, d, r
                while hi - lo > 0.5:                 # the smallest turn that still aims
                    mid = 0.5 * (lo + hi)
                    q1[0] = q[0] + sign * mid
                    rm = wrist_look(q1, target, floor)
                    if rm[0] is not None and rm[1] <= LOOK_MAX_AIM_ERROR_DEG:
                        hi, hit = mid, rm
                    else:
                        lo = mid
                return hit[0], hit[1], sign * hi
            prev, d = d, d + BODY_TURN_STEP_DEG
    return best


def look_pose(target, table_z):
    """(q, aim error | None, body turn deg): the idle configuration with the
    head on target, J1 turned as little as possible when the neck can't reach.
    Without GAZE_ENABLED (or no aim at all): the idle configuration, wrist at 0."""
    if GAZE_ENABLED:
        key = tuple(round(float(v), 2) for v in target)
        q, err, turn = _look_pose_cached(key, round(float(table_z), 2))
        if q is not None:
            return np.asarray(q, dtype=float).copy(), err, turn
    q = _idle_q()
    q[3:5] = 0.0
    return q, None, 0.0


def rest_pose(table_z):
    ax, ay = area_center()
    return look_pose((ax, ay, table_z + IDLE_LOOK_HEIGHT_CM), table_z)[0]


def nod_pose():
    return np.asarray(list(IDLE_HUMAN) + list(NOD_CENTRE_J456_DEG), dtype=float)


def wrist_track(rows, target_cm, floor_cm, window_deg=6.0, hold_within_cm=4.0, smooth_rows=11):
    """Re-choose J4 / J5 of every row after the first so the head keeps
    looking at target while J1..J3 move; small local steps (no snapping),
    within the neck; held while the target is right under the gripper."""
    rows = np.array(rows, dtype=float)
    tgt = _mm(target_cm)
    floor = float(_mm((0.0, 0.0, floor_cm))[2])
    hold = hold_within_cm * 10.0
    lo4, hi4, lo5, hi5 = _neck_box()
    lim = config.joint_limits_array()
    offs = np.arange(-window_deg, window_deg + 1e-9, 1.0)
    d4, d5 = (g.ravel() for g in np.meshgrid(offs, offs, indexing="ij"))
    move = np.abs(d4) + np.abs(d5)
    j4, j5 = float(rows[0, 3]), float(rows[0, 4])
    for i in range(1, len(rows)):
        c4, c5 = j4 + d4, j5 + d5
        qq = np.tile(rows[i], (len(d4), 1))
        qq[:, 3], qq[:, 4] = c4, c5
        T = forward_kinematics_batch(qq)
        tip = T[:, :3, 3]
        ok = ((c4 >= lim[3, 0]) & (c4 <= lim[3, 1]) & (c5 >= lim[4, 0]) & (c5 <= lim[4, 1])
              & (tip[:, 2] >= floor) & workspace_ok_batch(tip))
        # outside the neck (e.g. a gripper-down pose near the base starts there): steer back in
        outside = (np.maximum(lo4 - c4, 0.0) + np.maximum(c4 - hi4, 0.0)
                   + np.maximum(lo5 - c5, 0.0) + np.maximum(c5 - hi5, 0.0))
        if ok.any():
            d = tgt[None, :] - tip
            n = np.linalg.norm(d, axis=1)
            aim = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", d, T[:, :3, 2])
                                               / np.where(n > 0, n, 1.0), -1.0, 1.0)))
            cost = np.where(ok, np.where(n < hold, move, aim + 0.05 * move) + 10.0 * outside,
                            np.inf)
            k = int(np.argmin(cost))
            j4, j5 = float(c4[k]), float(c5[k])
        rows[i, 3], rows[i, 4] = j4, j5
    half = int(smooth_rows) // 2
    if half > 0 and len(rows) > 2:
        kern = np.ones(2 * half + 1) / (2 * half + 1)
        for j in (3, 4):
            pad = np.concatenate([np.full(half, rows[0, j]), rows[:, j], np.full(half, rows[-1, j])])
            rows[1:, j] = np.convolve(pad, kern, mode="valid")[1:]
    return rows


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

    def add_grip(self, delay_s, deg, speed):
        """One more gripper command at delay_s into the move (sent twice,
        GRIP_MOVING_REPEAT_S apart, clamped to the last tick)."""
        for d in (delay_s, delay_s + GRIP_MOVING_REPEAT_S):
            k = int(np.clip(np.searchsorted(self.t, d), 1, len(self.t) - 1))
            self.grips.append((k, float(deg), int(speed)))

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


@functools.lru_cache(maxsize=32)
def _ease_profile(ease_in, ease_out):
    """(tau, progress) on [0,1]: cruise at 1 with eased ramps ([0,10] dials)."""
    a = float(np.clip(ease_in, 0.0, 10.0)) / 10.0
    b = float(np.clip(ease_out, 0.0, 10.0)) / 10.0
    r_in, r_out = 0.05 + 0.45 * a, 0.05 + 0.45 * b
    if r_in + r_out > 1.0:
        k = 1.0 / (r_in + r_out)
        r_in, r_out = r_in * k, r_out * k
    tau = np.linspace(0.0, 1.0, 2001)
    v = np.ones_like(tau)
    m = tau < r_in
    p = tau[m] / r_in
    v[m] = (1.0 - a) * p + a * _smootherstep(p)
    m = tau > 1.0 - r_out
    p = (1.0 - tau[m]) / r_out
    v[m] = (1.0 - b) * p + b * _smootherstep(p)
    v = np.maximum(v, 1e-6)
    s = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(tau))])
    return tau, s / s[-1], float(s[-1])        # (time, progress, mean speed / peak)


def _progress_at(x, ease):
    tau, s, _ = _ease_profile(*ease)
    return np.interp(np.clip(x, 0.0, 1.0), tau, s)


def _time_at(p, ease):
    tau, s, _ = _ease_profile(*ease)
    return np.interp(np.clip(p, 0.0, 1.0), s, tau)


def _ticks(T):
    n = max(1, int(math.ceil(T * config.CONTROL_RATE_HZ)))
    return np.linspace(0.0, T, n + 1)


def _sample_path(path, param, T, ease):
    """Rows of `path` (parametrised 0..1 by param) at the ticks of a T-second
    eased move."""
    t = _ticks(T)
    u = _progress_at(t / T, ease)
    rows = np.column_stack([np.interp(u, param, path[:, j]) for j in range(path.shape[1])])
    rows[0], rows[-1] = path[0], path[-1]
    return t, rows


def _peak_dps(t, rows):
    return float(np.max(np.max(np.abs(np.diff(rows, axis=0)), axis=1)
                        / np.maximum(np.diff(t), 1e-6)))


def _local_slowdown(sample, T0, s, cap, local, window_s=None):
    """(t, rows) of the T0-second move slowed only where a joint would pass
    cap (local = 1), or blended with the even slowdown s (local in (0, 1))."""
    window_s = SPEEDUP_SMOOTH_S if window_s is None else window_s
    tt, r0 = sample(4.0 * T0)                     # the same eased path, 4x denser
    t0 = tt / 4.0
    dt0 = np.maximum(np.diff(t0), 1e-6)
    f_req = np.maximum(1.0, np.max(np.abs(np.diff(r0, axis=0)), axis=1) / (cap * 0.97) / dt0)
    w = max(1, int(round(window_s / float(np.mean(dt0)))))
    if len(f_req) > 2 * w:                        # a gentle speed change: running max, then mean
        win = np.lib.stride_tricks.sliding_window_view(np.pad(f_req, w, mode="edge"), 2 * w + 1)
        f_s = np.convolve(np.pad(win.max(axis=1), w, mode="edge"),
                          np.ones(2 * w + 1) / (2 * w + 1), mode="valid")
        f_s = np.maximum(f_s, f_req)
    else:
        f_s = np.full_like(f_req, float(f_req.max()))
    f = (1.0 - local) * s + local * f_s
    tau = np.concatenate([[0.0], np.cumsum(dt0 * f)])
    total = float(tau[-1])
    for _ in range(5):
        t = _ticks(total)
        x = t / total * tau[-1]
        rows = np.column_stack([np.interp(x, tau, r0[:, j]) for j in range(r0.shape[1])])
        rows[0], rows[-1] = r0[0], r0[-1]
        peak = _peak_dps(t, rows)
        if peak <= cap * 1.001:
            break
        total *= peak / cap * 1.02                # (the resampling made a joint too fast)
    return t, rows


def _fit_speed(sample, T0, cap, min_s=MIN_MOVE_S, crawl=False, local=0.0):
    """sample(T) -> (t, rows) at T0 seconds (>= min_s), stretched uniformly until
    no joint exceeds cap -- or, with local > 0, slowed only where a joint would
    (SHORT_MOVE_SPEEDUP); with crawl, sped up out of the crawl zone."""
    T = T_base = max(T0, min_s)
    t, rows = sample(T)
    for _ in range(5):
        peak = _peak_dps(t, rows)
        if peak <= cap * 1.001:
            break
        T *= peak / cap * 1.02
        t, rows = sample(T)
    if local > 0.0 and T > T_base * 1.001 and len(t) > 3:
        lt, lrows = _local_slowdown(sample, T_base, T / T_base, cap, min(float(local), 1.0))
        if lt[-1] < t[-1]:
            t, rows = lt, lrows
    if crawl and len(t) > 3:
        step = np.max(np.abs(np.diff(rows, axis=0)), axis=1) / np.maximum(np.diff(t), 1e-6)
        moving = step[step > 1e-3]
        if len(moving):
            field = 100.0 * float(np.median(moving)) * config.STREAM_SPEED_GAIN \
                / config.DEG_PER_S_AT_SPEED_100
            if field < CRAWL_FIELD:
                T2 = max(T * field / CRAWL_FIELD, T * _peak_dps(t, rows) / cap * 1.02, 0.3)
                if T2 < T:
                    t, rows = sample(T2)
    return t, rows


def _param(path):
    """0..1 along a joint path, by the largest joint step."""
    step = np.max(np.abs(np.diff(path, axis=0)), axis=1)
    c = np.concatenate([[0.0], np.cumsum(np.maximum(step, 1e-9))])
    return c / c[-1]


def _line_to(q_from, q_to, n):
    a, b = np.asarray(q_from, dtype=float), np.asarray(q_to, dtype=float)
    return a[None, :] + (b - a)[None, :] * np.linspace(0.0, 1.0, int(n) + 1)[1:, None]


def _check_rows(name, rows):
    for r in rows:
        problems = check_joint_limits(r)
        if problems:
            raise ValueError(f"{name}: joint limits: {'; '.join(problems)}")


def joint_move(name, q0, q1, speed_dps, ease, grip_specs=(), cap=HW_MAX_JOINT_DPS,
               min_s=MIN_MOVE_S, crawl=True, note=""):
    """An eased straight joint-space move q0 -> q1 at speed_dps average (largest
    joint travel / time). None if there is (almost) nothing to move."""
    q0, q1 = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
    travel = float(np.max(np.abs(q1 - q0)))
    if travel < 0.3:
        return None
    path = np.vstack([q0, q1])
    t, rows = _fit_speed(lambda T: _sample_path(path, np.array([0.0, 1.0]), T, ease),
                         travel / max(speed_dps, 1e-6), cap, min_s, crawl)
    _check_rows(name, rows)
    return Move.timed(name, t, rows, grip_specs, note)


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


def _smooth_checked(q_path, pts_cm):
    """The widest smoothing (<= SMOOTH_WINDOW) that keeps the tip within
    SMOOTH_MAX_DEV_MM of the path and every row inside the joint limits."""
    target = _mm(pts_cm)
    w = int(SMOOTH_WINDOW) | 1
    while w >= 3:
        qs = _smooth_rows(q_path, w)
        tip = forward_kinematics_batch(qs)[:, :3, 3]
        dev = float(np.max(np.linalg.norm(tip - target, axis=1)))
        if dev <= SMOOTH_MAX_DEV_MM and not any(check_joint_limits(r) for r in qs):
            return qs, w
        w -= 2
    return q_path, 1


def arc_height(a, b):
    d = math.hypot(b[0] - a[0], b[1] - a[1])
    return float(np.clip(ARC_HEIGHT_PER_CM * d, ARC_MIN_HEIGHT_CM, ARC_MAX_HEIGHT_CM))


def _arc_dense(start, end, h, rise_cm, drop_to_z, cylindrical=None):
    """(points, arc length at each, total) evenly spaced along: a straight rise
    of rise_cm, the arc to end (lift h * (1 - |x|^TRAJECTORY_DEGREE)), a
    straight drop to drop_to_z. cylindrical (default ARC_CYLINDRICAL): the arc
    swings round the base (radius and bearing interpolated) instead of the
    straight chord -- a chord passing near the base axis makes J1 spin."""
    o, t = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    parts = []
    if rise_cm > 1e-3:
        w = np.linspace(0.0, 1.0, 60)
        r = np.tile(o, (60, 1))
        r[:, 2] += rise_cm * w
        parts.append(r[:-1])
        o = r[-1].copy()
    u = np.linspace(0.0, 1.0, 1500)
    cyl = ARC_CYLINDRICAL if cylindrical is None else cylindrical
    r0, r1 = math.hypot(o[0], o[1]), math.hypot(t[0], t[1])
    if cyl and min(r0, r1) > 3.0:
        a0 = math.atan2(o[1], o[0])
        a1 = a0 + math.radians(_angle_diff(math.degrees(math.atan2(t[1], t[0])), math.degrees(a0)))
        rr, aa = r0 + (r1 - r0) * u, a0 + (a1 - a0) * u
        arc = np.column_stack([rr * np.cos(aa), rr * np.sin(aa), o[2] + (t[2] - o[2]) * u])
    else:
        arc = o[None, :] + (t - o)[None, :] * u[:, None]
    arc[:, 2] += h * (1.0 - np.abs(2.0 * u - 1.0) ** float(TRAJECTORY_DEGREE))
    parts.append(arc)
    if drop_to_z is not None and t[2] - drop_to_z > 1e-3:
        w = np.linspace(0.0, 1.0, 60)[1:]
        d = np.tile(t, (len(w), 1))
        d[:, 2] = t[2] + (float(drop_to_z) - t[2]) * w
        parts.append(d)
    fine = np.vstack(parts)
    seg = np.linalg.norm(np.diff(fine, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-9])
    fine = fine[keep]
    cum = np.concatenate([[0.0], np.cumsum(seg[seg > 1e-9])])
    L = float(cum[-1])
    n = max(20, int(math.ceil(L / ARC_POINT_SPACING_CM))) + 1
    s = np.linspace(0.0, L, n)
    pts = np.column_stack([np.interp(s, cum, fine[:, j]) for j in range(3)])
    return pts, s, L


def arc_move(name, q0, end, level_orient, gaze_target=None, max_tilt=None, rise_cm=0.0,
             drop_to_z=None, grip_specs=(), straight=False):
    """(Move, None) of one arc from joint pose q0 to end (x, y, z cm) -- then
    straight down to drop_to_z -- arriving at level_orient, looking at
    gaze_target on the way; or (None, why). Tries the gaze at GAZE_STRENGTHS,
    then without it; straight=True: a straight line, no gaze."""
    q0 = np.asarray(q0, dtype=float)
    start, R0 = _fk_cm(q0)
    final = np.array(end if drop_to_z is None else (end[0], end[1], drop_to_z), dtype=float)
    if np.linalg.norm(final - start) < 0.5 and rise_cm <= 0.0:
        return None, None
    raised = start + np.array([0.0, 0.0, max(rise_cm, 0.0)])
    h = 0.0 if straight else arc_height(raised, end)
    pts, s, L = _arc_dense(start, end, h, rise_cm, drop_to_z)
    ease = (EASE_IN, EASE_OUT)
    speed = CRUISE_SPEED_CM_S if not straight else 0.5 * CRUISE_SPEED_CM_S
    T0 = L / (speed * _ease_profile(*ease)[2])
    tail, frac = pts[1:], s[1:] / L
    R_level = rpy_to_matrix(*level_orient)
    R_ease = ease_schedule(R_level, R0, frac)
    param = s / L

    def build(Rs, gazing):
        """(t, rows, smoothing window) or (None, why)."""
        q_path, why = _ik_chain(q0, tail, Rs)
        if q_path is None:
            return None, why
        if gazing and not in_neck(q_path[1:]):
            return None, "the head would turn past the neck limits"
        qs, w = _smooth_checked(q_path, pts)
        t, rows = _fit_speed(lambda T: _sample_path(qs, param, T, ease), T0, HW_MAX_JOINT_DPS,
                             local=SHORT_MOVE_SPEEDUP)
        return (t, rows, w), None

    def done(label, res, whys):
        t, rows, w = res
        stretch = t[-1] / max(T0, MIN_MOVE_S)
        note = (f"{label}, {L:.1f} cm, smoothed over {w} pts"
                + (f", slowed {stretch:.2f}x for the servos" if stretch > 1.01 else ""))
        if whys:
            print(f"[plan]  {name}: " + "; ".join(whys))
        return Move.timed(name, t, rows, grip_specs, note), None

    # the arc without the gaze first: the yardstick for how much a gaze may slow it
    plain, plain_why = build(R_ease, False)
    whys = []
    if gaze_target is not None and GAZE_ENABLED and not straight:
        for g in GAZE_STRENGTHS:
            Rs = gaze_schedule(tail, np.asarray(gaze_target, dtype=float), R_ease, frac, g)
            if max_tilt is not None:
                Rs = limit_tilt(R_ease, Rs, max_tilt)
            res, why = build(Rs, True)
            label = f"gaze {g:.0%}"
            if res is None:
                whys.append(f"{label}: {why}")
                continue
            if plain is not None and res[0][-1] > GAZE_MAX_STRETCH * plain[0][-1]:
                whys.append(f"{label}: {res[0][-1] / plain[0][-1]:.1f}x slower than without it")
                continue
            return done(label, res, whys)
    if plain is None:
        whys.append(f"{'straight' if straight else 'no gaze'}: {plain_why}")
        return None, "; ".join(whys)
    return done("straight" if straight else "no gaze", plain, whys)


def return_move(name, q0, look_back, q_end, release_z, retreat_cm, grip_specs=(),
                turn_frac=TURN_START_FRAC):
    """After a release, from q0: a straight lift of retreat_cm, then J1..J3 / J6
    travel to q_end's while the head keeps looking back at `look_back`; from
    turn_frac of the way the head turns to q_end's J4..J6 on its own clock.
    One stream, ending exactly at q_end."""
    q0, q_end = np.asarray(q0, dtype=float), np.asarray(q_end, dtype=float)
    head = q0[None, :]
    if retreat_cm > 0.0:
        p0, R0 = _fk_cm(q0)
        n = max(3, int(math.ceil(retreat_cm / ARC_POINT_SPACING_CM)))
        pts = [p0 + np.array([0.0, 0.0, retreat_cm * k / n]) for k in range(1, n + 1)]
        chain, why = _ik_chain(q0, pts, [R0] * n)
        if chain is not None:
            head = chain
        else:
            print(f"[plan]  {name}: no straight lift ({why}) -- without it")
    q_lift = head[-1]
    q_tgt = q_lift.copy()
    q_tgt[[0, 1, 2, 5]] = q_end[[0, 1, 2, 5]]
    rest = np.vstack([q_lift[None, :], _line_to(q_lift, q_tgt, RETURN_WAYPOINTS)])
    if GAZE_ENABLED and look_back is not None:
        rest = wrist_track(rest, look_back, release_z - 0.2)
    path = _smooth_rows(np.vstack([head, rest[1:]]), 7)   # rounds the lift -> travel corner
    idx = _param(path)
    travel = float(np.max(np.sum(np.abs(np.diff(path, axis=0)), axis=0)))
    ret_s = max(travel / max(RETURN_SPEED_DPS, 1e-6), MIN_MOVE_S)
    frac = float(np.clip(turn_frac, 0.0, 1.0))
    trig_s = float(_time_at(frac, RETURN_EASE)) * ret_s
    at_trig = np.array([np.interp(frac, idx, path[:, j]) for j in (3, 4, 5)])
    nxt = q_end[3:6]
    turn_s = max(float(np.max(np.abs(nxt - at_trig))) / max(HEAD_SWING_SPEED_DPS, 1e-6), 0.2)
    base_s = max(ret_s, trig_s + turn_s)

    def sample(T):
        k = T / base_s
        t = _ticks(T)
        u = _progress_at(t / (ret_s * k), RETURN_EASE)
        rows = np.column_stack([np.interp(u, idx, path[:, j]) for j in range(6)])
        w = _progress_at((t - trig_s * k) / (turn_s * k), HEAD_SWING_EASE)
        rows[:, 3:6] += w[:, None] * (nxt[None, :] - rows[:, 3:6])
        rows[0], rows[-1] = path[0], q_end
        return t, rows

    t, rows = _fit_speed(sample, base_s, HW_MAX_JOINT_DPS, local=SHORT_MOVE_SPEEDUP)
    _check_rows(name, rows)
    return Move.timed(name, t, rows, grip_specs,
                      f"looking back, head turning from {frac:.0%} of the way")


def nod_move(q0):
    """From q0 (the nod centre): hold, then NOD_COUNT quick J4 nods, back to the
    centre -- the gripper ends pointing straight ahead. One stream."""
    base = np.asarray(q0, dtype=float)
    c = float(base[3])
    down, up = c - NOD_UP_J4_SIGN * NOD_DOWN_DEG, c + NOD_UP_J4_SIGN * NOD_UP_DEG
    keys = [c]
    for i in range(int(NOD_COUNT)):
        keys.append(down)
        keys.append(up if (i < NOD_COUNT - 1 and NOD_UP_DEG > 0.0) else c)
    m = hold(base, NOD_START_DELAY_S) if NOD_START_DELAY_S > 0.0 else None
    for a, b in zip(keys[:-1], keys[1:]):
        qa, qb = base.copy(), base.copy()
        qa[3], qb[3] = a, b
        stroke = joint_move("nod", qa, qb, NOD_SPEED_DPS, NOD_EASE, cap=NOD_MAX_JOINT_DPS,
                            min_s=0.1, crawl=False)
        m = stroke if m is None else m.then(stroke)
    if m is not None:
        m.name, m.note = "nod", f"J4 {' -> '.join(f'{k:.0f}' for k in keys)}"
    return m


# =============================================================================
# TRANSFERS: a tape of finished moves, planned before the first one runs
# =============================================================================

class Tape:
    """One transfer, ready to play: steps [("move", Move) | ("grasp", close lead s) |
    ("release",) | ("pause", s)], starting at q_start."""

    def __init__(self, steps, q_start, planned_for, end_mode, plan_s):
        self.steps, self.q_start = steps, np.asarray(q_start, dtype=float)
        self.planned_for, self.end_mode, self.plan_s = planned_for, end_mode, plan_s
        self.source = "live"

    def fits(self, center, yaw, end_target):
        c0, y0, e0 = self.planned_for
        if np.linalg.norm(np.subtract(center, c0)) > PRECOMPUTE_CUBE_TOL_CM:
            return False
        if abs(wrap90(yaw - y0)) > PRECOMPUTE_YAW_TOL_DEG:
            return False
        if (e0 is None) != (end_target is None):
            return False
        return e0 is None or np.linalg.norm(np.subtract(end_target, e0)) <= PRECOMPUTE_CUBE_TOL_CM


def end_pose(end_mode, end_target, table_z):
    """Where a transfer's return ends: 'rest' (looking at the Exchange Area),
    'look' (already looking at end_target, the robot's next cube) or 'nod'."""
    if end_mode == "look" and end_target is not None:
        return look_pose(end_target, table_z)[0]
    if end_mode == "nod":
        return nod_pose()
    return rest_pose(table_z)


def plan_transfer(cube_center, cube_yaw, dest_xy, table_z, end_mode, end_target=None,
                  q_from=None):
    """(Tape, None) or (None, why). A pick (q_from None) starts at the cube's
    look pose; a carry of a held cube (q_from = the arm's pose) starts there."""
    t0 = time.monotonic()
    holding = q_from is not None
    pz = place_z(table_z)
    q_idle = _idle_q()
    steps = []
    if not holding:
        q_start = look_pose(cube_center, table_z)[0]
        cx, cy, cz = (float(v) for v in cube_center)
        grasp_z = cz + GRASP_Z_OFFSET_CM

        def cube_points(o):
            dx, dy = grasp_offset_xy(o)
            return [("grasp", cx + dx, cy + dy, grasp_z),
                    ("lift", cx + dx, cy + dy, grasp_z + LIFT_CM + 3.0)]

        cp, why = plan_orientation(cube_points, grip_rz(cube_yaw), [q_start, q_idle], (cx, cy),
                                   "the cube")
        if why:
            return None, why
        o, yaw = cp["orient"], cp["yaw"]
        _, gx, gy, _ = cube_points(o)[0]
        seeds = [cp["q"]]
    else:
        q_start = np.asarray(q_from, dtype=float)
        seeds = [q_start, q_idle]
        yaw = PICK_ORIENTATION_DEG[2]
    tx, ty = (float(v) for v in dest_xy)

    def dest_points(o):
        dx, dy = grasp_offset_xy(o)                 # the CUBE, not the tip, lands on the spot
        return [("above spot", tx + dx, ty + dy, pz + FINAL_DESCENT_CM + 3.0),
                ("place", tx + dx, ty + dy, pz)]

    dp, why = plan_orientation(dest_points, yaw, seeds, (tx, ty), f"the spot ({tx:.1f}, {ty:.1f})")
    if why:
        return None, why
    po = dp["orient"]
    _, px, py, _ = dest_points(po)[0]
    dest_center = (tx, ty, pz - GRASP_Z_OFFSET_CM)

    q = q_start
    try:
        if not holding:
            reach, why = arc_move("reach", q, (gx, gy, grasp_z + FINAL_DESCENT_CM), o,
                                  gaze_target=cube_center, drop_to_z=grasp_z,
                                  grip_specs=[(GRIP_OPEN_DELAY_S, GRIP_OPEN_DEG, GRIP_MOVING_SPEED)])
            if reach is None and why:
                reach, why = arc_move("reach", q, (gx, gy, grasp_z + FINAL_DESCENT_CM), o,
                                      drop_to_z=grasp_z, straight=True,
                                      grip_specs=[(0.0, GRIP_OPEN_DEG, GRIP_MOVING_SPEED)])
            if reach is None and why:
                return None, f"reach: {why}"
            lead = 0.0
            if reach is not None:
                if GRASP_CLOSE_LEAD_S > 0.0:      # close on the last bit of the descent
                    lead = min(float(GRASP_CLOSE_LEAD_S), reach.duration)
                    reach.add_grip(reach.duration - lead, GRIP_CLOSED_DEG,
                                   config.GRIPPER_DEFAULT_SPEED)
                steps.append(("move", reach))
                q = reach.q_end
            steps.append(("grasp", lead))
        rise = 0.0 if holding else LIFT_CM
        look = dest_center if CARRY_GAZE_ENABLED else None
        carry, why = arc_move("carry", q, (px, py, pz + FINAL_DESCENT_CM), po, gaze_target=look,
                              max_tilt=CARRY_MAX_TILT_DEG, rise_cm=rise, drop_to_z=pz)
        if carry is None and why:
            carry, why = arc_move("carry", q, (px, py, pz + FINAL_DESCENT_CM), po, rise_cm=rise,
                                  drop_to_z=pz, straight=True)
        if carry is None and why:
            return None, f"carry: {why}"
        if carry is not None:
            steps.append(("move", carry))
            q = carry.q_end
        steps.append(("release",))
        q_end = end_pose(end_mode, end_target, table_z)
        ret = return_move("return", q, dest_center, q_end, pz, RETREAT_CM,
                          grip_specs=[(GRIP_CLOSE_DELAY_S, GRIP_IDLE_DEG, GRIP_MOVING_SPEED)])
        if end_mode == "nod" and NOD_ENABLED:
            ret = ret.then(nod_move(q_end), name="return + nod")
        steps.append(("move", ret))
    except ValueError as exc:
        return None, str(exc)
    tape = Tape(steps, q_start, (tuple(cube_center), float(cube_yaw),
                                 None if end_target is None else tuple(end_target)),
                end_mode, time.monotonic() - t0)
    return tape, None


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
        self.path = _os.path.join(LOG_DIR, f"study_human_{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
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
        self.pose = "other"           # "rest" / "look" / "nod" / "other": where the arm is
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
        """Play `tape` (or build() it first, the arm standing still), after a
        look / settle move onto its start when the arm isn't there."""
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
                lead = joint_move("look at cube" if not self.holding else "settle", q,
                                  tape.q_start, LOOK_SPEED_DPS, LOOK_EASE,
                                  grip_specs=[(0.0, GRIP_IDLE_DEG, GRIP_MOVING_SPEED)]
                                  if not self.holding else ())
                if lead is not None and not self._stream(lead, "live", dev):
                    return False
                if not self.holding and not self._wait(LOOK_PAUSE_S):
                    return False
            ok = self._play(tape)
            if ok:
                self.pose = tape.end_mode
            return ok
        self.turn_label = label
        self._start(label, job)

    def start_pose(self, name, q_target, pose_kind, speed=REST_SPEED_DPS, delay_s=0.0):
        """A joint move to q_target; delay_s: wait this long first (SPACE cancels)."""
        def job():
            if delay_s:
                self.step = f"to the idle pose in {delay_s:.0f} s"
                if not self._wait(delay_s):
                    return False
                self.step = "to the idle pose"
            q = self.q_now()
            m = joint_move(name, q, q_target, speed, LOOK_EASE,
                           grip_specs=[] if self.holding
                           else [(0.0, GRIP_IDLE_DEG, GRIP_MOVING_SPEED)])
            if m is None:
                if not self.holding:
                    self.arm.send_gripper(GRIP_IDLE_DEG, speed=GRIP_MOVING_SPEED)
            elif not self._stream(m, "live"):
                return False
            self.pose = pose_kind
            return True
        self.pose = "other"
        self._start(name, job)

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
            elif kind == "grasp":
                self.step = "grasp"
                if not self._grasp(st[1] if len(st) > 1 else 0.0):
                    return False
            elif kind == "release":
                self.step = "release"
                if not self._release():
                    return False
            elif kind == "pause":
                if not self._wait(st[1]):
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

    def _gripper(self, deg, sent=False, wait_s=GRIP_WAIT_S, reached=None):
        """Command the gripper to deg (sent=True: already sent mid-move), wait
        wait_s, then check it moved (re-sends, GRIP_WAIT_S each, if not)."""
        reached = reached or (lambda v: grip_reached(v, deg))
        if not sent and not self._wait(GRIP_SETTLE_S):
            return False
        v = None
        for attempt in range(1 + GRIP_RESEND_MAX):
            if (attempt > 0 or not sent) and not self.arm.send_gripper(deg):
                return False
            if not self._wait(wait_s if attempt == 0 else GRIP_WAIT_S):
                return False
            v = self.arm.get_gripper_value()
            if v is None or reached(v):
                return True
            print(f"[run]   gripper not at {deg:.0f} deg (value {v}), re-sending")
        self.arm.last_error = f"gripper still at {v} after {GRIP_RESEND_MAX} re-sends"
        return False

    def _grasp(self, lead=0.0):
        """lead > 0: the close went out that long before the reach ended."""
        ok = (self._gripper(GRIP_CLOSED_DEG, sent=True, wait_s=max(GRIP_WAIT_S - lead, 0.0))
              if lead > 0.0 else self._gripper(GRIP_CLOSED_DEG))
        self.holding = True               # (the jaws close even if this was stopped)
        return ok

    def _release(self):
        # move away RELEASE_MOVE_AFTER_S after the open command, the jaws still opening:
        # enough that they have started (the command arrived), not that they are open
        closed_v = round(GRIP_CLOSED_DEG / config.MAX_GRIPPER_DEG * 100.0)
        if not self._gripper(GRIP_OPEN_DEG, wait_s=RELEASE_MOVE_AFTER_S,
                             reached=lambda v: v >= closed_v + GRIP_MOVED_TOL):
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
        self.rest_sent = False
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
        """(end_mode, end_target) of turn j's return, from the turn after it."""
        if j + 1 >= len(self.turns):
            return ("nod" if NOD_ENABLED else "rest"), None
        side, cid = self.turns[j + 1]
        if side == "robot" and cid in self.robot_seen:
            return "look", tuple(float(v) for v in self.robot_seen[cid][0])
        return "rest", None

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
            for n, (j, cid) in enumerate(jobs):
                center, yaw = snapshot[cid]
                mode, tgt = self.end_of(j)
                tape, why = plan_transfer(tuple(float(v) for v in center), yaw, area_center(), tz,
                                          mode, tgt)
                if tape is None:
                    print(f"[plan]  turn {j + 1} (cube {cid}): not pre-computed -- {why}")
                else:
                    tape.source = "precomputed"
                    self.tapes[j] = tape
                    print(f"[plan]  turn {j + 1} (cube {cid}) pre-computed in {tape.plan_s:.1f} s: "
                          f"{describe(tape)}")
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
        self.countdown, self.rest_sent = None, False
        if self.runner.pose != "rest" and not self.runner.holding and self.scene.table_z is not None:
            self.rest_sent = True
            self.runner.start_pose("rest", rest_pose(self.scene.table_z), "rest")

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
            mode, tgt = self.end_of(self.i)
            tz = self.scene.table_z
            self._run(None, lambda: plan_transfer((0.0, 0.0, 0.0), 0.0, dest, tz, mode, tgt,
                                                  q_from=self.runner.q_now()))
        else:
            self.phase, self.countdown, self.job, self.rest_sent = "WAIT", None, None, False

    def skip(self):
        if self.turn is None:
            return
        print(f"[demo] turn {self.i + 1} skipped by hand")
        if self.turn[1] is not None:
            self.done.add(self.turn[1])
        self._advance()

    def _advance(self):
        self.i += 1
        self.active, self.countdown, self.job, self.rest_sent = None, None, None, False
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
                self.info = "moving to the idle pose"   # the arm moves)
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

    def _rest_if_needed(self):
        r = self.runner
        if not self.rest_sent and r.pose != "rest" and not r.running and not r.holding:
            self.rest_sent = True
            self.info = "going to the rest pose"
            r.start_pose("rest", rest_pose(self.scene.table_z), "rest")

    def _robot_wait(self, cid):
        self.active = cid
        s = self.scene.stable(cid)
        if s is None:
            self.info = f"waiting to see robot cube {cid} steady"
            return
        blocking = [c for c, e in self.scene.cubes.items() if c != cid and in_area(e["center"])]
        if blocking:
            self.info = f"waiting for the Exchange Area to be cleared (cube {sorted(blocking)})"
            self._rest_if_needed()
            return
        center, yaw = tuple(float(v) for v in s[0]), float(s[1])
        mode, tgt = self.end_of(self.i)
        tape = self.tapes.pop(self.i, None) if PRECOMPUTE_TRAJECTORIES else None
        if tape is not None and not tape.fits(center, yaw, tgt):
            print(f"[plan]  turn {self.i + 1}: cube {cid} moved since it was pre-computed "
                  f"-- planning it now")
            tape = None
        tz = self.scene.table_z
        self._run(tape, lambda: plan_transfer(center, yaw, area_center(), tz, mode, tgt))

    def _human_wait(self, now):
        self._rest_if_needed()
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
        mode, tgt = self.end_of(self.i)
        tz = self.scene.table_z
        job = {"done": threading.Event(), "tape": None, "why": None}
        self.job = job

        def work():
            job["tape"], job["why"] = plan_transfer(center, yaw, dest, tz, mode, tgt)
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
    seeds = [_idle_q(), rest_pose(table_z)]
    for what, (x, y) in [("the Exchange Area centre", area_center())] + \
            [(f"put-away slot {i + 1}", xy) for i, xy in enumerate(S.HUMAN_PUTAWAY_CM)]:
        def pts(o, x=x, y=y):
            dx, dy = grasp_offset_xy(o)
            return [("above", x + dx, y + dy, pz + 5.0), ("place", x + dx, y + dy, pz)]
        _, why = plan_orientation(pts, PICK_ORIENTATION_DEG[2], seeds, (x, y), what)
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
    ap = argparse.ArgumentParser(description="Robot <-> participant cube exchange (Humanlike).")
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
          f"{HW_MAX_JOINT_DPS:.0f} deg/s;  neck J4 {NECK_J4_RANGE_DEG}, J5 {NECK_J5_RANGE_DEG}")

    if not args.sim_scene:
        cam = V.open_camera(args.source, args.camera, args.width, args.height, depth=False)
        scene = None
    conn = ArmConnection(args.port, mock=args.mock)
    arm = Arm(connection=conn)
    runner = Runner(arm)
    if STARTUP_IDLE_DELAY_S is not None:
        print(f"[start] moving to IDLE_HUMAN in {STARTUP_IDLE_DELAY_S:.0f} s")
        runner.start_pose("idle", rest_pose(table_z), "rest", delay_s=STARTUP_IDLE_DELAY_S)
    ex = Exchange(runner, scene) if scene is not None else None
    window = "study_human  (SPACE start/pause/resume, N skip, H idle, O open, V overlay, Q quit)"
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
                runner.start_pose("idle", rest_pose(table_z), "rest")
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
