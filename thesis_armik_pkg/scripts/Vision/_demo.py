"""
THE CUBE EXCHANGE, shared by demo_no-profiles.py / demo_human.py / demo_robot.py
================================================================================

Everything of the study's demo except HOW the arm moves: the exchange (turns,
Exchange Area, put-away slots), perception, the overlay, the keys and main().
Each demo script subclasses DemoRunner -- overriding _steps() (the moves of
one transfer) and, if it wants, _rest() (the idle pose while the participant
is due) -- and calls run_demo(). Change the exchange constants HERE and every
profile follows.

Cubes are found the way reach_cube.py --cube-z table finds them: each cube is
assumed to rest on the table, the depth stream is not used for them.

    python3 scripts/Vision/demo_<name>.py --mock                  # real camera, simulated arm
    python3 scripts/Vision/demo_<name>.py --port /dev/ttyTHS1     # real arm (take_arm.sh first)
    python3 scripts/Vision/demo_<name>.py --port /dev/ttyTHS1 --on-hand   # hand it over

THE EXCHANGE
    The turns come from ROBOT_CUBE_IDS / HUMAN_CUBE_IDS / ROBOT_FIRST: the two
    sides alternate (ROBOT_FIRST picks who starts); once one side has no cubes
    left the other takes its remaining turns. Add an ID to either tuple and
    the demo expects one more exchange.

    robot turn        the robot picks its next cube (ascending ID) wherever it
                      is in reach, and leaves it in the centre of the
                      Exchange Area -- or, with --on-hand, carries it to
                      DROP_POS_CM and opens once a hand is held still
                      under it. Before placing on the table it waits for the
                      Exchange Area to be clear of other cubes.
    participant turn  the participant takes the robot's cube away and puts one
                      of their own (any of HUMAN_CUBE_IDS, any order) in the
                      Exchange Area. Once it has been steady inside the area for
                      PICKUP_DELAY_S, the robot picks it and puts it in the
                      next free HUMAN_PUTAWAY_CM slot (list order, whatever
                      the cube's ID).

    Every transfer ends at the runner's REST pose (HOME unless the profile
    says otherwise). With REST_WHILE_WAITING the arm also goes there whenever
    it waits for the participant and is not there yet. After the last turn:
    FINISHED.

KEYS
    SPACE   idle            -> start the exchange
            waiting         -> pause the exchange (nothing moving)
            moving          -> STOP the arm at once (paused)
            paused / failed -> resume the current turn (re-planned from the
                               arm's pose; if a cube is held it is carried on)
    N       skip the current turn (not while moving)
    G       toggle "holding a cube" by hand
    O       open the gripper (and clear "holding")
    H       go HOME (pauses the exchange)
    B       forget the locked base pose and re-acquire it
    V       overlay: full <-> minimal (only the run clock and the step, for
            filming; the same clock is in the [run] lines and the motion log)
    Q / Esc stop and quit

MOTION LOG
    With MOTION_LOG every streamed move is appended as one JSON line to
    scripts/Vision/logs/<profile>_<date>-<time>.jsonl: the run clock t, the
    step, where its plan came from (live / replayed / reanchored), how far the
    arm was from the plan's start, and every commanded setpoint.

This file is the one place for everything the demos share: the exchange,
the Exchange Area, and the hardware side copied from reach_cube.py -- HOME,
the grasp geometry (GRASP_OFFSET_MM, tilt, ...), gripper handling (GRIP_*),
DROP_POS_CM / hand watching, perception, the stop-able connection. The demos
do NOT import reach_cube.py: calibrate those HERE (reach_cube.py keeps its own
copy). How each profile moves (speeds, arcs, legs, ...) lives in its script.

Units: cm and degrees (armik's public API), robot frame.
"""

from __future__ import annotations

import os as _os, sys as _sys
# scripts/Vision/ is two levels below the package root -> three dirname() calls
_PKG_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
if _PKG_ROOT not in _sys.path:
    _sys.path.insert(0, _PKG_ROOT)

import argparse
import copy
import json
import math
import queue
import threading
import time
from collections import deque

import cv2
import numpy as np

from armik import Arm, ArmConnection, ArmError, config, ik
from armik.kinematics import (check_joint_limits, check_workspace_bounds, matrix_to_rpy,
                              pose_coords, rpy_to_matrix)
import _vision as V
import _hands as H


# =============================================================================
# CONSTANTS
# =============================================================================

# -- the exchange ---------------------------------------------------------------
ROBOT_CUBE_IDS = (0, 1, 2)       # the robot's cubes (ArUco ID = cube); picked in ascending order
HUMAN_CUBE_IDS = (3, 4, 5)       # the participant's cubes; they may hand them over in any order
ROBOT_FIRST = True               # True: the robot exchanges first; False: the participant does

# Exchange Area: two opposite corners (x, y) of a rectangle on the table, robot
# frame cm (axes-aligned). The robot leaves its cubes in its centre and picks
# the participant's cubes from it.
EXCHANGE_AREA_CM = [(16.0, -6.0), (24.0, 6.0)]

# Where the robot puts the participant's cubes it took: table-level (x, y)
# robot-frame cm, one slot per participant cube, USED IN THIS ORDER -- the
# first participant cube handed over (whatever its ID) goes to the first slot.
HUMAN_PUTAWAY_CM = [(8.0, -12.0), (8.0, -20.0), (15.0, -16.0)]

PICKUP_DELAY_S = 2.0             # participant's cube steady in the area this long -> robot reaches

# -- arm --------------------------------------------------------------------------
HOME = [0.0, 0.0, -90.0, 0.0, 0.0, 0.0]
HOME_MOVE_S = 2.5                # minimum duration of the joint-space move home
JOINT_MOVE_DPS = 35.0            # ... longer if the biggest joint travel needs it
MAX_DOWN_REACH_CM = 28.0         # a straight-down grasp reaches ~28 cm from the J1 axis ...
MAX_TILTED_REACH_CM = 33.0       # ... and ~33 cm leaned MAX_GRASP_TILT_DEG (IK scan); only
                                 # used to word the refusal message

# -- grasp geometry -----------------------------------------------------------------
# Gripper straight down (rx, ry, rz) -- same as the profiles' PICK_ORIENTATION_DEG.
PICK_ORIENTATION_DEG = (180.0, 0.0, -45.0)
ORIENT_DOWN_TOL_DEG = 10.0       # rx/ry within this of PICK_ORIENTATION = "already pointing down"
# Cube yaw (robot frame, mod 90) that the gripper at PICK_ORIENTATION_DEG's rz
# grabs squarely. With the profiles' TOOL_RPY the jaws close along a robot axis
# at rz = -45, i.e. a cube squared up with the robot axes (yaw 0). Tune if the
# jaws land on the cube's corners.
GRIP_SQUARE_YAW_DEG = 0.0
YAW_SIGN = 1.0                   # flip to -1 if the gripper turns the wrong way to meet the cube
ALIGN_YAW = True                 # False = always grab at PICK_ORIENTATION_DEG's rz

# Where the pads' centre sits relative to armik's tip (TCP), in the GRIPPER's
# frame, mm: (along the pad line toward the RIGHT pad, across it toward the
# robot's left at the default rz). At PICK_ORIENTATION_DEG's rz the pad line
# points along robot +x (right pad = the one further from the robot, seen
# from +x); both directions turn with the gripper. The tip is sent to cube
# centre + this offset, and at a spot to spot + this offset, so the CUBE
# lands on the spot. (reach_cube.py's overlay helps tune it: copy the value.)
GRASP_OFFSET_MM = (17.5, 0.0)
PAD_LINE_AT_DEFAULT_DEG = 0.0    # pad-line direction (robot frame) at the default rz

# Tilt when needed: a cube or spot too far for a straight-down gripper is
# reached by leaning the gripper outward about the pad line (the pads stay
# flat on the cube's faces), smallest tilt first.
MAX_GRASP_TILT_DEG = 30.0
TILT_STEP_DEG = 5.0

# -- heights (cm) -------------------------------------------------------------------
GRASP_Z_OFFSET_CM = 0.0          # grasp tip z = cube centre z + this. 0 after calibrate_base.py
                                 # (its fit already puts the tip where the hand-guided grasp was)
HOVER_ABOVE_CM = 6.0             # approach / carry height above the grasp / place height
RELEASE_CLEARANCE_CM = 0.5       # cube bottom this far above the table when it's let go

# -- gripper ------------------------------------------------------------------------
GRIP_OPEN_DEG = 100.0            # as the profiles
GRIP_CLOSED_DEG = 15.0           # closed ON a 3.5 cm cube
GRIP_WAIT_S = 1.2                # time given to the gripper to open / close
GRIP_SETTLE_S = 0.15             # quiet time after a move before the gripper command (the
                                 # firmware drops a command that lands right behind the stream)
GRIP_RESEND_MAX = 3              # re-sends when the reading shows the gripper didn't move
GRIP_MOVED_TOL = 8               # 0-100 scale: open = within this of the open value; closed =
                                 # at least 2x this below it (a cube stops the jaws early)

# -- on hand (--on-hand) --------------------------------------------------------------
DROP_POS_CM = (20.0, 0.0, 16.0)  # tip waits here (gripper down) for a hand underneath
HAND_XY_TOL_CM = 6.0             # palm centre within this of the cube's x/y ...
HAND_BELOW_CM = (3.0, 25.0)      # ... and this far below the cube's bottom (min, max) ...
HAND_STABLE_TOL_CM = 2.0         # ... and still (within this radius) ...
HAND_STABLE_S = 1.0              # ... for this long -> ready
HAND_DROP_DELAY_S = 0.7          # then wait this long (hand still ready) before opening

# -- perception ---------------------------------------------------------------------
BASE_LOCK_FRAMES = 15            # base pose = average of the last N idle sightings
STABLE_FRAMES = 10               # a cube estimate must be steady this many frames ...
STABLE_TOL_CM = 0.5              # ... within this radius
TIP_POLL_S = 0.5                 # idle FK-tip overlay refresh period

# -- default straight-line moves (DemoRunner._steps, demo_no-profiles.py) -------------
# The profiles (demo_human.py / demo_robot.py) set their own speeds.
TRAVEL_SPEED_CM_S = 6.0
APPROACH_SPEED_CM_S = 3.0        # descend onto a cube / lower it onto the table

# -- overlay ----------------------------------------------------------------------
TIMING_LOG = True                # print, at the start of every move, where the time since the
                                 # last move went (serial reads, planning, gripper, waits)
SHOW_REACH_CIRCLE = True         # draw the straight-down reach circle (MAX_DOWN_REACH_CM)

MOTION_LOG = True                # write every streamed move to scripts/Vision/logs/*.jsonl
LOG_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "logs")

# -- replaying plans made ahead -------------------------------------------------------
REANCHOR_REPLAY = True           # a move planned ahead starts where the arm WAS PREDICTED to be;
                                 # True: bend its start onto where the arm really is (the gap
                                 # fades out along the move) instead of jumping across it in the
                                 # first setpoint. False = the old jump (up to PREPLAN_TOL_DEG)

# -- planning the robot's transfers before they are due (PlanAhead) --------------------
PLAN_AT_START = True             # as soon as the base is locked: plan every robot turn whose cube
                                 # is seen and whose start pose can be predicted (the overlay
                                 # shows "planning trajectories ..." -> "trajectories ready")
PLAN_NEXT_IN_BACKGROUND = True   # while a transfer runs, plan the next one (if it is the robot's)
                                 # from where this one will end -- no planning stop between them.
                                 # It runs while the arm moves: if streamed moves get late ticks /
                                 # stutter (motion log late_deadlines), set False
PLAN_HIDDEN_CUBES = True         # a robot cube first seen later (hidden behind another at the
                                 # start) is planned as soon as it is seen steadily (False: only
                                 # the cubes seen when the base was first locked)
PLAN_IN_PROCESS = True           # plan in a separate process (True) -- a thread competes with the
                                 # streaming thread for Python's GIL, so setpoints go out late
                                 # and in bursts while it plans (measured: up to ~1 s of joint
                                 # catch-up in a reach)
PLAN_CUBE_TOL_CM = 0.5           # a plan made ahead is used only if its cube is still within this
PLAN_YAW_TOL_DEG = 3.0           # ... and this of where it was planned for,
PLAN_START_TOL_DEG = 5.0         # ... and the arm within this (every joint) of the planned start

WINDOW_KEYS = "(SPACE start/pause/resume, N skip, G holding, O open, H home, V overlay, Q quit)"

_T0 = time.monotonic()           # the run clock (reset by run_demo)


def clock():
    """Seconds since the demo started: shown by the overlay, the [run] lines and the
    motion log, so a video frame can be matched with the log."""
    return time.monotonic() - _T0

ALL_CUBE_IDS = tuple(ROBOT_CUBE_IDS) + tuple(HUMAN_CUBE_IDS)

# colours (BGR)
COL_ROBOT_CUBE = (0, 200, 255)
COL_HUMAN_CUBE = (200, 120, 255)
COL_DONE_CUBE = (140, 140, 140)
COL_ACTIVE_CUBE = (255, 255, 255)
COL_IN = (255, 0, 0)             # blue: cube inside the circle / area
COL_OUT = (0, 0, 255)            # red


def owner(cid):
    return "robot" if cid in ROBOT_CUBE_IDS else "participant"


def area_bounds():
    (x0, y0), (x1, y1) = EXCHANGE_AREA_CM
    return min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)


def area_center():
    x0, x1, y0, y1 = area_bounds()
    return (x0 + x1) / 2.0, (y0 + y1) / 2.0


def in_area(xy):
    x0, x1, y0, y1 = area_bounds()
    return x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1


def anchor_plan(plan, q_now):
    """A copy of `plan` (a streamed joint plan) that starts at q_now, the arm's
    measured pose, instead of at its planned start: the gap fades out along the
    move with a min-jerk weight, so the end and the timing are unchanged."""
    q = np.asarray(plan.q_waypoints, dtype=float)
    off = np.asarray(q_now, dtype=float) - q[0]
    n = len(q)
    if n < 2:
        return plan
    if plan.timestamps is not None:
        ts = np.asarray(plan.timestamps, dtype=float)
        u = (ts - ts[0]) / max(ts[-1] - ts[0], 1e-9)
    else:
        u = np.linspace(0.0, 1.0, n)
    w = 1.0 - (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)          # 1 at the start, 0 at the end
    out = copy.copy(plan)
    out.q_waypoints = q + w[:, None] * off[None, :]
    return out


def place_heights(table_z):
    """(place tip z, carry tip z) for a cube set down on the table."""
    place_z = table_z + V.CUBE_SIDE_CM / 2.0 + RELEASE_CLEARANCE_CM + GRASP_Z_OFFSET_CM
    return place_z, place_z + HOVER_ABOVE_CM


def build_turns(robot_ids=ROBOT_CUBE_IDS, human_ids=HUMAN_CUBE_IDS, robot_first=ROBOT_FIRST):
    """[("robot", cube_id) | ("human", None), ...]: alternate, then the rest.
    A participant's turn has no fixed cube -- any of theirs not yet exchanged."""
    queues = {"robot": [("robot", c) for c in sorted(robot_ids)],
              "human": [("human", None) for _ in human_ids]}
    order = ("robot", "human") if robot_first else ("human", "robot")
    turns = []
    while queues["robot"] or queues["human"]:
        for side in order:
            if queues[side]:
                turns.append(queues[side].pop(0))
    return turns


def check_config(table_z, on_hand):
    """(errors, warnings) for the constants above; errors stop the script."""
    errors, warnings = [], []
    if not ROBOT_CUBE_IDS and not HUMAN_CUBE_IDS:
        errors.append("no cubes: ROBOT_CUBE_IDS and HUMAN_CUBE_IDS are both empty")
    both = set(ROBOT_CUBE_IDS) & set(HUMAN_CUBE_IDS)
    if both:
        errors.append(f"cube IDs {sorted(both)} are in both ROBOT_CUBE_IDS and HUMAN_CUBE_IDS")
    if len(set(ALL_CUBE_IDS)) != len(ALL_CUBE_IDS):
        errors.append("a cube ID is listed twice")
    for cid in ALL_CUBE_IDS:
        if cid in (V.BASE_ID, V.TARGET_ID):
            errors.append(f"cube ID {cid} clashes with the BASE / TARGET marker IDs")
    if len(HUMAN_PUTAWAY_CM) < len(HUMAN_CUBE_IDS):
        errors.append(f"HUMAN_PUTAWAY_CM has {len(HUMAN_PUTAWAY_CM)} slots for "
                      f"{len(HUMAN_CUBE_IDS)} participant cubes (need one slot per cube)")
    if len(EXCHANGE_AREA_CM) != 2:
        errors.append("EXCHANGE_AREA_CM needs exactly two corner points")
    else:
        x0, x1, y0, y1 = area_bounds()
        if x1 - x0 < V.CUBE_SIDE_CM or y1 - y0 < V.CUBE_SIDE_CM:
            errors.append(f"EXCHANGE_AREA_CM is {x1 - x0:.1f} x {y1 - y0:.1f} cm -- smaller "
                          f"than a cube")
        far = max(math.hypot(x, y) for x in (x0, x1) for y in (y0, y1))
        if far > MAX_TILTED_REACH_CM:
            warnings.append(f"a Exchange Area corner is {far:.1f} cm from the base -- a cube "
                            f"there is out of reach (~{MAX_TILTED_REACH_CM:.0f} cm)")
    if errors:
        return errors, warnings

    # every fixed place the robot sets a cube down must solve (from HOME)
    place_z, carry_z = place_heights(table_z)
    spots = [("the Exchange Area centre", area_center())] if not on_hand else []
    spots += [(f"HUMAN_PUTAWAY_CM slot {i + 1}", xy) for i, xy in enumerate(HUMAN_PUTAWAY_CM)]
    for what, (x, y) in spots:
        def pts(orient, x=x, y=y):
            dx, dy = grasp_offset_xy(orient)
            return [("above", x + dx, y + dy, carry_z), ("place", x + dx, y + dy, place_z)]
        _, why = plan_orientation(pts, PICK_ORIENTATION_DEG[2],
                                     [np.array(HOME, dtype=float)], (x, y), what)
        if why:
            errors.append(f"{what} ({x:.1f}, {y:.1f}): {why}")
    for i, xy in enumerate(HUMAN_PUTAWAY_CM):
        if in_area(xy):
            warnings.append(f"put-away slot {i + 1} is inside the Exchange Area")
    if on_hand:
        dpx, dpy, dpz = DROP_POS_CM
        _, why = plan_orientation(lambda o: [("drop", dpx, dpy, dpz)],
                                     PICK_ORIENTATION_DEG[2],
                                     [np.array(HOME, dtype=float)], (dpx, dpy), "DROP_POS_CM")
        if why:
            errors.append(f"DROP_POS_CM: {why}")
    return errors, warnings


# =============================================================================
# CONNECTION THAT CAN BE STOPPED MID-STREAM
# =============================================================================

class AbortableConnection(ArmConnection):
    """ArmConnection whose send_angles() raises once `abort` is set.

    Arm._execute() streams by calling send_angles() once per setpoint and
    catches ArmError by stopping the arm (conn.stop()) and returning
    ok=False -- so setting `abort` halts any streamed move (send_coords,
    move_joints) within one control period."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.abort = threading.Event()

    def send_angles(self, angles_deg, deg_per_s):
        if self.abort.is_set():
            raise ArmError("stopped (SPACE)")
        return super().send_angles(angles_deg, deg_per_s)


# =============================================================================
# GRASP GEOMETRY
# =============================================================================

def grip_rz(cube_yaw):
    """Gripper rz that meets the cube square-on, within +-45 deg of the default."""
    rz0 = PICK_ORIENTATION_DEG[2]
    if not ALIGN_YAW:
        return rz0
    return rz0 + YAW_SIGN * V.wrap90(cube_yaw - GRIP_SQUARE_YAW_DEG)


def _angle_diff(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def _down(rz):
    """Straight-down gripper orientation (rx, ry, rz) at yaw rz."""
    rx, ry, _ = PICK_ORIENTATION_DEG
    return (rx, ry, float(rz))


# The pad line in the gripper's own frame (constant): robot-frame direction
# PAD_LINE_AT_DEFAULT_DEG seen from the default straight-down orientation.
_PAD_AXIS_TOOL = rpy_to_matrix(*PICK_ORIENTATION_DEG).T @ np.array(
    [math.cos(math.radians(PAD_LINE_AT_DEFAULT_DEG)),
     math.sin(math.radians(PAD_LINE_AT_DEFAULT_DEG)), 0.0])


def pad_line(orient):
    """Unit vector (robot frame) from the left pad to the right pad."""
    return rpy_to_matrix(*orient) @ _PAD_AXIS_TOOL


def grasp_offset_xy(orient):
    """GRASP_OFFSET_MM turned with the gripper -> (dx, dy) robot cm."""
    u = pad_line(orient)[:2]
    u = u / max(np.linalg.norm(u), 1e-9)
    along, across = GRASP_OFFSET_MM
    return (along * u + across * np.array([-u[1], u[0]])) / 10.0


def grip_yaw_of(orient):
    """The straight-down yaw rz whose pad line matches this orientation's."""
    u = pad_line(orient)
    a = math.degrees(math.atan2(u[1], u[0]))
    return PICK_ORIENTATION_DEG[2] + _angle_diff(a, PAD_LINE_AT_DEFAULT_DEG)


def _tilt_deg(orient):
    """How far the gripper is from straight down."""
    return math.degrees(math.acos(float(np.clip(-rpy_to_matrix(*orient)[2, 2], -1.0, 1.0))))


def _rot_axis(axis, deg):
    a = math.radians(deg)
    x, y, z = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * K @ K


def tilted(rz, tilt, toward_xy):
    """Straight down at yaw rz, then leaned `tilt` deg about the pad line so the
    gripper's tip points away from the base (toward_xy = where it is going)."""
    if tilt <= 0.0:
        return _down(rz)
    R = rpy_to_matrix(*_down(rz))
    u = R @ _PAD_AXIS_TOOL
    for sign in (1.0, -1.0):
        Rt = _rot_axis(u, sign * tilt) @ R
        if float(np.dot(Rt[:2, 2], toward_xy)) >= 0.0:        # tool z (the tip) leans outward
            break
    return tuple(float(v) for v in matrix_to_rpy(Rt))


def _pointing_down(tip):
    """Is the gripper down, or leaned no more than a tilted grasp? tip = get_coords()."""
    return _tilt_deg(tip[3:6]) <= MAX_GRASP_TILT_DEG + ORIENT_DOWN_TOL_DEG


def joint_move_duration(q_from, q_to):
    travel = float(np.max(np.abs(np.asarray(q_to) - np.asarray(q_from))))
    return max(HOME_MOVE_S, travel / JOINT_MOVE_DPS)


def _ik_target(x, y, z, rx, ry, rz):
    """armik's internal desired vector (mm / deg), as Arm._plan builds it."""
    z_mm = z * 10.0 + (config.JOINT_1_HEIGHT_CM * 10.0 if config.Z_RELATIVE_TO_JOINT1 else 0.0)
    return np.array([x * 10.0, y * 10.0, z_mm, rx, ry, rz], dtype=float)


def ik_check(points, orient, q_seed):
    """IK-solve each (name, x, y, z) point at orientation (rx, ry, rz) in order, seeding
    each from the previous solution. Returns (None, last_q) if all are fine, else
    (reason, None)."""
    mask = np.ones(6, dtype=bool)
    q = np.asarray(q_seed, dtype=float)
    for name, x, y, z in points:
        why = check_workspace_bounds([x * 10.0, y * 10.0, z * 10.0])
        if why:
            return f"{name} ({x:.1f}, {y:.1f}, {z:.1f}) cm: {why}", None
        sol = ik.try_solve(_ik_target(x, y, z, *orient), mask, q)
        if sol is None:
            return f"{name} ({x:.1f}, {y:.1f}, {z:.1f}) cm: no IK solution", None
        problems = check_joint_limits(sol)
        if problems:
            return f"{name}: " + "; ".join(problems), None
        q = sol
    return None, q


def plan_orientation(build, yaw, seeds, toward_xy, what):
    """Find the gripper orientation for one group of points (the cube's, or a
    spot's): straight down at `yaw` first, then the other pair of faces
    (yaw -+ 90), then leaned TILT_STEP_DEG more each round up to
    MAX_GRASP_TILT_DEG. build(orient) -> [(name, x, y, z)] (the points move
    with the grasp offset). Each orientation is tried from every seed.

    Returns (plan, None), plan = dict(orient, yaw, tilt, q, seed), or (None, reason)."""
    alt = yaw - 90.0 if yaw > PICK_ORIENTATION_DEG[2] else yaw + 90.0
    first_why = None
    n = int(round(MAX_GRASP_TILT_DEG / TILT_STEP_DEG))
    for tilt in (k * TILT_STEP_DEG for k in range(n + 1)):
        for rz in (yaw, alt):
            orient = tilted(rz, tilt, toward_xy)
            pts = build(orient)
            for seed in seeds:
                why, q = ik_check(pts, orient, seed)
                if why is None:
                    return {"orient": orient, "yaw": rz, "tilt": tilt, "q": q, "seed": seed}, None
                first_why = first_why or why
    r = math.hypot(*toward_xy)
    if r > MAX_DOWN_REACH_CM:
        return None, (f"{what} ({toward_xy[0]:.1f}, {toward_xy[1]:.1f}) is {r:.1f} cm from the "
                      f"base axis -- the gripper reaches ~{MAX_DOWN_REACH_CM:.0f} cm straight down, "
                      f"~{MAX_TILTED_REACH_CM:.0f} cm tilted {MAX_GRASP_TILT_DEG:.0f} deg; "
                      f"move {what} closer")
    return None, f"{first_why} (also tried tilting up to {MAX_GRASP_TILT_DEG:.0f} deg)"


# =============================================================================
# PERCEPTION
# =============================================================================

class DemoScene:
    """Per-frame marker detection -> base lock and an estimate of every cube of
    the exchange. Cubes are taken to rest on the table (reach_cube.py's
    --cube-z table); with --on-hand the depth stream also fits the table plane,
    only for the hand's distance."""

    def __init__(self, K, dist, base_calib, args, base_pose=V.BASE_MARKER_POSE, point_fn=None,
                 on_hand=False):
        """base_pose: the BASE marker's pose in the robot frame (x, y, z cm, yaw deg).
        point_fn: the camera's depth lookup (camera.point_at), used with on_hand."""
        self.K, self.dist = K, dist
        self.point_fn = point_fn
        self.calib = base_calib
        self.args = args
        self.base_pose = base_pose
        self.on_hand = on_hand
        self.detector = V.make_detector()
        self.base_hist = deque(maxlen=BASE_LOCK_FRAMES)      # T_cam_base
        self.plane_hist = deque(maxlen=BASE_LOCK_FRAMES)     # table plane (n, d) from depth
        self.hist = {cid: deque(maxlen=STABLE_FRAMES) for cid in ALL_CUBE_IDS}
        self.T_robot_cam = None
        self.table_plane = None          # on hand: table plane in the camera frame (n, d)
        self.base_depth_diff = None      # on hand: BASE centre range, depth minus marker (cm)
        self.cubes = {}                                      # {cube_id: estimate}, every visible cube
        self.markers = {}                                    # {id: corners}, first sighting
        self.all_markers = {}                                # {id: [corners, ...]}, every sighting

    def relock(self):
        self.base_hist.clear()
        self.plane_hist.clear()
        self.T_robot_cam = None
        self.table_plane = None
        self.base_depth_diff = None

    # -- depth (on hand): heights above the table, measured inside the depth image --

    def _update_table_plane(self, m):
        """Fit the table plane (camera frame) to depth on the BASE (+ TARGET) marker."""
        pts = V.marker_grid_points(m[V.BASE_ID], self.point_fn)
        if V.TARGET_ID in m:
            pts += V.marker_grid_points(m[V.TARGET_ID], self.point_fn)
        plane = V.fit_plane(pts)
        if plane is not None:
            self.plane_hist.append(plane)
            n = np.mean([pl[0] for pl in self.plane_hist], axis=0)
            self.table_plane = (n / np.linalg.norm(n),
                                float(np.mean([pl[1] for pl in self.plane_hist])))
        c = V.marker_depth_point(m[V.BASE_ID], self.point_fn)
        if c is not None:
            T_cb = V.mean_pose(list(self.base_hist))
            self.base_depth_diff = float(np.linalg.norm(c) - np.linalg.norm(T_cb[:3, 3]))

    def _height(self, p_cam):
        n, d = self.table_plane
        return float(np.dot(n, p_cam) + d)

    def locate(self, pixels):
        """Robot-frame point (cm) for a blob of pixels (e.g. a palm): the median
        depth height above the table, placed along the ray of their mean pixel.
        None without plane / depth."""
        if self.table_plane is None or self.T_robot_cam is None:
            return None
        hs = [self._height(p) for p in (self.point_fn(*q) for q in pixels) if p is not None]
        if len(hs) < 2:
            return None
        u, v = np.mean(np.asarray(pixels, dtype=float), axis=0)
        return V.point_at_height(self.T_robot_cam, V.pixel_ray(u, v, self.K, self.dist),
                                 self.table_z + float(np.median(hs)))

    @property
    def table_z(self):
        return V.table_z(self.calib, self.base_pose)

    def update(self, frame, frozen):
        """frozen=True while the arm moves: the base lock is not updated."""
        self.all_markers = V.detect_all(self.detector, frame)
        self.markers = V.first_sightings(self.all_markers)
        m = self.markers
        if not frozen and V.BASE_ID in m:
            self.base_hist.append(V.marker_pose(m[V.BASE_ID], self.args.big_marker_cm,
                                                self.K, self.dist))
            self.T_robot_cam = V.robot_from_camera(V.mean_pose(list(self.base_hist)), self.calib,
                                                   self.base_pose)
            if self.on_hand:
                self._update_table_plane(m)              # only for the hand's distance
        if self.T_robot_cam is None:
            self.cubes = {}
        else:
            # every ID of the exchange (V.CUBE_IDS may not list newly added cubes)
            self.cubes = V.cubes_from_faces(
                self.all_markers, self.K, self.dist, self.T_robot_cam, cube_ids=ALL_CUBE_IDS,
                side=V.CUBE_SIDE_CM, marker_len=self.args.cube_marker_cm, table_z=self.table_z)
        for cid, h in self.hist.items():
            c = self.cubes.get(cid)
            if c is None:
                h.clear()
            else:
                h.append((c["center"].copy(), c["yaw"]))

    def stable(self, cid):
        """(center, yaw) median of the last STABLE_FRAMES if steady, else None."""
        h = self.hist.get(cid)
        if h is None or len(h) < STABLE_FRAMES:
            return None
        centers = np.array([c for c, _ in h])
        med = np.median(centers, axis=0)
        if np.max(np.linalg.norm(centers - med, axis=1)) > STABLE_TOL_CM:
            return None
        a = np.radians(4.0 * np.array([y for _, y in h]))
        yaw = math.degrees(math.atan2(np.sin(a).mean(), np.cos(a).mean())) / 4.0
        return med, V.wrap90(yaw)


# =============================================================================
# MOTION
# =============================================================================

def _timed(name, fn):
    """fn, printing how long it took (each step's own moves include their planning)."""
    def run():
        t0 = time.monotonic()
        ok = fn()
        print(f"[run]   {name} took {time.monotonic() - t0:.2f} s")
        return ok
    return run


class DemoRunner:
    """Runs one transfer at a time in a worker thread (SPACE sets conn.abort):
    pick a cube (unless held) and set it down at a table spot or hand it over
    at DROP_POS_CM.

    A profile subclasses this and overrides:
      _steps(t)  the [(name, fn)] moves of one transfer, from the plan dict t
                 that _plan_transfer() built (the default: straight lines);
      _rest()    the idle pose (default HOME), the last step of a transfer
                 when REST_WHILE_WAITING -- and where the arm waits while the
                 participant is due;
      _seeds()   IK seeds for the endpoint checks."""

    REST_WHILE_WAITING = False       # True: end each transfer at _rest(), and go there while waiting

    def __init__(self, arm: Arm, conn: AbortableConnection, on_hand=False):
        self.arm, self.conn = arm, conn
        self.on_hand = on_hand
        self.hand_ready = threading.Event()   # --on-hand: set by the main loop (HandWatch)
        self.drop_cube = None                 # --on-hand: cube (x, y, bottom z) cm at DROP_POS_CM
        self.holding = False
        self.step = ""
        self.status = "IDLE"           # IDLE / RUNNING / STOPPED / DONE / HOLDING / FAILED
        self.message = "press SPACE to start the exchange"
        self.at_rest = False             # the last run was a completed _rest()
        self.table_z = None              # table height of the last transfer / rest (cm)
        self.next_turn_is_robot = False  # set by Exchange: the turn after this transfer is the robot's
        self.is_last_turn = False        # set by Exchange: this transfer is the exchange's last turn
        self.transfer_side = None        # set by Exchange: "robot" / "human" -- whose cube this is
        self.next_cube_center = None     # set by Exchange: where the robot's next cube is (x, y, z),
                                         # when the next turn is the robot's; else None
        self._prepared = None            # PlanAhead result for the transfer being built
        self.on_planned = None           # callback(q_end) once a transfer has been planned
        self._mlog = None                # motion log file (start_motion_log)
        self._mlog_note = None           # the next logged move's source / start deviation
        self._mlog_prev_end = None       # last logged move's final setpoint
        self._grip_unmoved = False       # last _gripper() failed because the reading never moved
        self._thread = None
        self._planner = None             # a simulated arm to plan from a predicted pose (planner())
        self._tl = None
        if TIMING_LOG:
            self._install_timing_log()

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def stop(self):
        self.conn.abort.set()

    def join(self, timeout=None):
        if self._thread is not None:
            self._thread.join(timeout)

    # -- planning from a predicted pose -------------------------------------------

    def planner(self):
        """A simulated arm (same kinematics and limits) used only to plan."""
        if self._planner is None:
            self._planner = Arm(connection=ArmConnection("mock", mock=True, quiet_mock=True))
            self._planner.set_single_joint(0)
            if self._tl is not None:
                self._wrap(self._planner, "_plan", "planning")
                self._wrap(self._planner, "_plan_path", "planning")
        return self._planner

    def plan_from(self, q, fn):
        """fn(planner arm) with the planner arm standing at joint pose q --
        e.g. lambda a: a.plan_path(...) plans as if the real arm were at q."""
        a = self.planner()
        prev = [float(v) for v in a.conn.get_angles()]
        a.conn.raw.set_angles_directly([float(v) for v in q])
        try:
            return fn(a)
        finally:
            a.conn.raw.set_angles_directly(prev)      # (a rehearsal may be using it)

    # -- motion log (MOTION_LOG) ----------------------------------------------------------

    def start_motion_log(self, name):
        """Log every streamed move of the real arm to LOG_DIR/<name>_<date>.jsonl."""
        _os.makedirs(LOG_DIR, exist_ok=True)
        path = _os.path.join(LOG_DIR, f"{name}_{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
        self._mlog = open(path, "w")
        print(f"motion log: {path}")
        execute = self.arm._execute

        def logged(plan):
            note, self._mlog_note = self._mlog_note or {}, None
            q = np.asarray(plan.q_waypoints, dtype=float)
            t = clock()
            ex = execute(plan)
            rec = {"t": round(t, 3), "step": self.step,
                   "source": note.get("source", "live"),
                   "start_dev_deg": note.get("start_dev_deg"),
                   "from_last_end_deg": (None if self._mlog_prev_end is None else
                                         round(float(np.max(np.abs(q[0] - self._mlog_prev_end))), 2)),
                   "n": len(q), "duration_s": round(float(plan.duration_s or 0.0), 3),
                   "peak_joint_dps": round(float(plan.peak_joint_dps or 0.0), 1),
                   "ok": bool(ex.ok), "error": ex.error,
                   "late_deadlines": ex.late_deadlines, "blocked_sends": ex.blocked_sends,
                   "q_start": [round(float(v), 2) for v in q[0]],
                   "t_cmd": [round(float(v), 3) for v in ex.t_cmd],
                   "q_cmd": [[round(float(v), 2) for v in row] for row in ex.q_cmd]}
            if ex.q_cmd:
                self._mlog_prev_end = np.asarray(ex.q_cmd[-1], dtype=float)
            try:
                self._mlog.write(json.dumps(rec) + "\n")
                self._mlog.flush()
            except (OSError, ValueError):
                pass
            return ex

        self.arm._execute = logged

    def note_move(self, source, start_dev_deg=None):
        """Tag the next streamed move in the motion log (e.g. a replayed plan)."""
        self._mlog_note = {"source": source,
                           "start_dev_deg": None if start_dev_deg is None
                           else round(float(start_dev_deg), 2)}

    def replay(self, plan, label, q=None):
        """q now (read if not given) vs the plan's start: (plan to stream,
        deviation deg). With REANCHOR_REPLAY the plan is bent onto the
        measured pose."""
        q = np.asarray(self.arm.get_angles() if q is None else q, dtype=float)
        dev = float(np.max(np.abs(q - np.asarray(plan.q_waypoints[0], dtype=float))))
        if REANCHOR_REPLAY and dev > 0.05:
            self.note_move("reanchored", dev)
            return anchor_plan(plan, q), dev
        self.note_move("replayed", dev)
        return plan, dev

    def close_motion_log(self):
        if self._mlog is not None:
            self._mlog.close()
            self._mlog = None

    # -- timing log (TIMING_LOG) --------------------------------------------------------

    def _install_timing_log(self):
        """Wrap the arm / connection / runner calls so that, at the start of
        every move, the time since the last move is split into serial reads,
        planning, gripper handling and waits (runner thread only; nested calls
        count once, under the outermost)."""
        self._tl = {"depth": 0, "last_end": None, "since": "", "acc": {}, "n_reads": 0}
        self._wrap(self.conn, "get_angles", "reads")
        self._wrap(self.conn, "get_gripper_value", "reads")
        self._wrap(self.arm, "_plan", "planning")
        self._wrap(self.arm, "_plan_path", "planning")
        self._wrap(self, "_gripper", "gripper")
        self._wrap(self, "_wait", "waits")
        self._wrap(self, "_wait_hand", "waits")
        self._wrap(self.arm, "_execute", "move")

    def _wrap(self, obj, name, cat):
        f = getattr(obj, name)
        tl = self._tl

        def wrapped(*a, **k):
            if threading.current_thread() is not getattr(self, "_thread", None):
                return f(*a, **k)
            outer = tl["depth"] == 0
            t0 = time.perf_counter()
            if outer and cat == "move":
                self._log_gap(t0)
            tl["depth"] += 1
            try:
                return f(*a, **k)
            finally:
                tl["depth"] -= 1
                t1 = time.perf_counter()
                if outer:
                    if cat == "move":
                        tl["last_end"], tl["since"] = t1, "the last move"
                        tl["acc"], tl["n_reads"] = {}, 0
                    else:
                        tl["acc"][cat] = tl["acc"].get(cat, 0.0) + (t1 - t0)
                        if cat == "reads":
                            tl["n_reads"] += 1

        setattr(obj, name, wrapped)

    def _log_gap(self, now):
        tl = self._tl
        if tl["last_end"] is None:
            return
        gap = now - tl["last_end"]
        acc = tl["acc"]
        parts = [f"reads {acc.get('reads', 0.0):.2f} ({tl['n_reads']})"]
        for cat in ("planning", "gripper", "waits"):
            if acc.get(cat, 0.0) > 0.0:
                parts.append(f"{cat} {acc[cat]:.2f}")
        other = gap - sum(acc.values())
        parts.append(f"other {max(other, 0.0):.2f}")
        print(f"[gap]   {gap:.2f} s since {tl['since']} (step '{self.step}'): " + ", ".join(parts))

    # -- planning whole transfers ahead (PlanAhead) ------------------------------------

    def prepare(self, t, q_arm):
        """Profile hook, run on PlanAhead's shadow runner (a simulated arm at
        q_arm): plan transfer t completely and return what the real runner needs
        to skip its "plan ahead" step -- a dict with at least "q_arm" and
        "q_end" (the planned final joint pose). None = not supported."""
        return None

    def start_pose_for_turn(self, prev_side, cube_center):
        """Profile hook: (joint pose, at_rest) the arm will be in when a robot
        turn starts, the turn before being prev_side's (None = first turn), or
        None if that can't be known ahead."""
        return None

    def planned_start(self, t):
        """Profile hook: the joint pose transfer t's planned moves start from,
        given the lead steps it will run first (default: where the arm is)."""
        return np.asarray(t["q0"], dtype=float)

    def notify_planned(self, q_end):
        """A transfer has been planned: tell the Exchange (it may plan the next
        one from q_end in the background)."""
        if self.on_planned is not None and q_end is not None:
            try:
                self.on_planned(np.asarray(q_end, dtype=float))
            except Exception as exc:                  # noqa: BLE001 -- never break a run
                print(f"[plan]  could not queue the next transfer: {exc}")

    # -- planning -----------------------------------------------------------------

    def _seeds(self, q0, down, home_q):
        """IK seeds for the endpoint checks: the current pose if it is a good
        start (gripper down), else HOME (and the run goes HOME first)."""
        return [q0, home_q] if down else [home_q]

    def _plan_transfer(self, cube_center, cube_yaw, dest, table_z):
        """Every waypoint of the transfer, IK-checked. Returns (t, None), t a
        dict of the transfer's geometry, or (None, reason)."""
        q0 = np.array(self.arm.get_angles(), dtype=float)
        tip = self.arm.get_coords()
        down = _pointing_down(tip)
        home_q = np.array(HOME, dtype=float)
        seeds = self._seeds(q0, down, home_q)

        place_z, carry_z = place_heights(table_z)
        t = {"holding": self.holding, "dest": dest, "table_z": table_z, "q0": q0, "tip": tip,
             "down": down, "home_q": home_q, "place_z": place_z}
        cube_plan, seed = None, None
        if not self.holding:
            if cube_center is None:
                return None, "cube not seen"
            cx, cy = float(cube_center[0]), float(cube_center[1])
            grasp_z = float(cube_center[2]) + GRASP_Z_OFFSET_CM
            hover_z = grasp_z + HOVER_ABOVE_CM
            carry_z = max(carry_z, hover_z)

            def cube_points(orient):
                dx, dy = grasp_offset_xy(orient)
                return [("above cube", cx + dx, cy + dy, hover_z),
                        ("grasp", cx + dx, cy + dy, grasp_z),
                        ("lift", cx + dx, cy + dy, carry_z)]

            cube_plan, why = plan_orientation(cube_points, grip_rz(cube_yaw), seeds,
                                                 (cx, cy), "the cube")
            if why:
                return None, why
            _, gx, gy, _ = cube_points(cube_plan["orient"])[0]
            seed, yaw = cube_plan["seed"], cube_plan["yaw"]
            t.update(o=cube_plan["orient"], gx=gx, gy=gy, grasp_z=grasp_z, hover_z=hover_z,
                     cube_center=(cx, cy, float(cube_center[2])))
        else:
            yaw = grip_yaw_of(tip[3:6]) if down else PICK_ORIENTATION_DEG[2]
        next_seeds = [cube_plan["q"]] if cube_plan else seeds

        if dest[0] == "hand":
            dpx, dpy, dpz = (float(v) for v in DROP_POS_CM)
            dest_plan, why = plan_orientation(lambda o: [("drop", dpx, dpy, dpz)], yaw,
                                                 next_seeds, (dpx, dpy), "DROP_POS_CM")
            if why:
                return None, why
            ox, oy = grasp_offset_xy(dest_plan["orient"])
            self.drop_cube = (dpx - ox, dpy - oy,
                              dpz - GRASP_Z_OFFSET_CM - V.CUBE_SIDE_CM / 2.0)
            t.update(dpx=dpx, dpy=dpy, dpz=dpz,
                     dest_center=(dpx - ox, dpy - oy, dpz - GRASP_Z_OFFSET_CM))
        else:
            _, tx, ty = dest

            def dest_points(orient):
                dx, dy = grasp_offset_xy(orient)   # the CUBE, not the tip, lands on the spot
                return [("above spot", tx + dx, ty + dy, carry_z),
                        ("place", tx + dx, ty + dy, place_z)]

            dest_plan, why = plan_orientation(dest_points, yaw, next_seeds, (tx, ty),
                                                 f"the spot ({tx:.1f}, {ty:.1f})")
            if why:
                return None, why
            _, px, py, _ = dest_points(dest_plan["orient"])[0]
            t.update(px=px, py=py, dest_center=(tx, ty, place_z - GRASP_Z_OFFSET_CM))
        if seed is None:
            seed = dest_plan["seed"]
        t.update(po=dest_plan["orient"], carry_z=carry_z, seed=seed,
                 start_home=seed is home_q or (seed is None and not down))
        return t, None

    # -- the moves ------------------------------------------------------------------

    def _steps(self, t):
        """Straight lines (as reach_cube.py): up, across, down onto the cube;
        up, across, down onto the spot (or to DROP_POS_CM); release; end."""
        steps = []
        carry_z, place_z = t["carry_z"], t["place_z"]
        if not t["holding"]:
            o, gx, gy = t["o"], t["gx"], t["gy"]
            hover_z, grasp_z = t["hover_z"], t["grasp_z"]
            steps += [("rise", lambda: self._rise(hover_z, o)),
                      ("open gripper", lambda: self._grip(GRIP_OPEN_DEG)),
                      ("above cube", lambda: self._move(gx, gy, hover_z, o)),
                      ("descend", lambda: self._move(gx, gy, grasp_z, o, APPROACH_SPEED_CM_S)),
                      ("grasp", self._grasp),
                      ("lift", lambda: self._move(gx, gy, carry_z, o))]
        else:
            steps.append(("rise", lambda: self._rise(carry_z, t["po"])))
        po = t["po"]
        if t["dest"][0] == "hand":
            dpx, dpy, dpz = t["dpx"], t["dpy"], t["dpz"]
            # step names match HandWatch.WATCH_STEPS
            steps += [("drop pos", lambda: self._move(dpx, dpy, dpz, po)),
                      ("wait for hand", self._wait_hand),
                      ("release", self._release),
                      self._end_step()]
        else:
            px, py = t["px"], t["py"]
            steps += [("above spot", lambda: self._move(px, py, carry_z, po)),
                      ("lower", lambda: self._move(px, py, place_z, po, APPROACH_SPEED_CM_S)),
                      ("release", self._release),
                      ("retreat", lambda: self._move(px, py, carry_z, po)),
                      self._end_step()]
        return steps

    def _lead_steps(self, t):
        """Steps run before _steps(t): HOME first when the plan needs it."""
        if not t["start_home"]:
            return []
        print("[run] starting from HOME ("
              + ("gripper not pointing down" if not t["down"]
                 else "no plan from the current pose")
              + ")")
        return [("home", self._home)]

    def _end_step(self):
        """The last step of a transfer: HOME, or the rest pose."""
        if self.REST_WHILE_WAITING:
            return ("rest", self._rest_step)
        return ("home", self._home)

    def _rest(self):
        """Go to the idle pose (default HOME). Override per profile."""
        return self._home()

    def _rest_step(self):
        ok = self._rest()
        self.at_rest = bool(ok) and not self.conn.abort.is_set()
        return ok

    # -- starting runs ----------------------------------------------------------------

    def start_transfer(self, cube_center, cube_yaw, dest, table_z, prepared=None):
        """dest = ("table", x, y) or ("hand",). Plans from the current pose and
        starts the run; returns an error string (nothing moves) or None.
        prepared: a PlanAhead result for this transfer -- used (no "plan ahead"
        pause) if the arm is within PLAN_START_TOL_DEG of its start."""
        t_plan = time.monotonic()
        self.table_z = table_z
        t, why = self._plan_transfer(cube_center, cube_yaw, dest, table_z)
        if why:
            return why
        self._prepared = None
        if prepared is not None and not self.holding:
            dev = float(np.max(np.abs(self.planned_start(t)
                                      - np.asarray(prepared["q_plan_start"], dtype=float))))
            if dev <= PLAN_START_TOL_DEG:
                self._prepared = prepared
                print(f"[plan]  using the transfer planned ahead (arm {dev:.1f} deg from its start)")
            else:
                print(f"[plan]  the transfer planned ahead starts {dev:.1f} deg from the arm "
                      f"-- planning it now")
        steps = self._lead_steps(t) + self._steps(t)
        self._prepared = None
        print(f"[run] {'carry' if self.holding else 'pick'} -> {dest}; planned in "
              f"{time.monotonic() - t_plan:.2f} s; steps: {', '.join(n for n, _ in steps)}")
        self._start(steps)
        return None

    def start_rest(self, table_z):
        """Go to the rest pose (one-step run)."""
        self.table_z = table_z
        print("[run] to the rest pose")
        self._start([("rest", self._rest_step)])
        self.message = "going to the rest pose"

    def start_home(self):
        self.at_rest = False
        self.conn.abort.clear()
        self.status, self.message = "RUNNING", "going home"
        self._thread = threading.Thread(target=self._run, args=([("home", self._home)],),
                                        daemon=True)
        self._thread.start()

    def _start(self, steps):
        steps = [(n, _timed(n, fn)) for n, fn in steps]
        if self._tl is not None:
            self._tl.update(last_end=time.perf_counter(), since="the run started", acc={},
                            n_reads=0, depth=0)
        self.at_rest = False
        self.conn.abort.clear()
        self.status, self.step = "RUNNING", ""
        self._thread = threading.Thread(target=self._run, args=(steps,), daemon=True)
        self._thread.start()

    # -- worker ---------------------------------------------------------------------

    def _run(self, steps):
        for name, fn in steps:
            self.step = name
            print(f"[run {clock():6.1f}]   {name}")
            ok = fn()
            if self.conn.abort.is_set():
                self.status = "STOPPED"
                self.message = (f"stopped during '{name}' -- SPACE: "
                                + ("carry the held cube on" if self.holding else "reach again"))
                print(f"[run] STOPPED during {name} (holding={self.holding})")
                return
            if not ok:
                self.status = "FAILED"
                self.message = f"'{name}' failed: {self.arm.last_error}"
                print(f"[run] FAILED during {name}: {self.arm.last_error}")
                return
        self.step = ""
        if self.holding:
            self.status, self.message = "HOLDING", "holding the cube -- SPACE: carry it on"
        else:
            self.status, self.message = "DONE", "done"
        print(f"[run] {self.status}")

    def _move(self, x, y, z, orient, speed=TRAVEL_SPEED_CM_S):
        """Tip to (x, y, z) cm at orientation (rx, ry, rz)."""
        if self.arm.send_coords(x, y, z, *orient, speed=speed):
            return True
        return "already at the requested coordinates" in (self.arm.last_error or "")

    def _rise(self, z, orient):
        """Straight up to height z (skipped if already at least that high)."""
        tip = self.arm.get_coords()
        if tip[2] >= z - 0.3:
            return True
        return self._move(tip[0], tip[1], z, orient)

    def _home(self):
        q0 = self.arm.get_angles()
        return bool(self.arm.move_joints(HOME, joint_move_duration(q0, HOME)))

    def _wait(self, seconds):
        """Abortable sleep: True if it ran out normally."""
        return not self.conn.abort.wait(seconds)

    def _wait_hand(self):
        """--on-hand: wait (abortable) until the main loop reports a steady hand
        under the cube, then HAND_DROP_DELAY_S; if the hand has gone by then,
        wait again."""
        self.message = "hold your hand still under the cube"
        while True:
            while not self.hand_ready.wait(0.05):
                if self.conn.abort.is_set():
                    return False
            if not self._wait(HAND_DROP_DELAY_S):
                return False
            if self.hand_ready.is_set():
                self.message = "dropping the cube into the hand"
                return True
            print("[run]   hand moved away -- waiting again")

    # -- gripper --------------------------------------------------------------------

    @staticmethod
    def grip_reached(v, deg):
        """Is a 0-100 gripper reading v where a command to `deg` should put it?
        Open = within GRIP_MOVED_TOL of the open value; closed = at least 2 x
        GRIP_MOVED_TOL below open -- or, when open and the target are closer
        together than that (a small GRIP_OPEN_DEG), at least halfway from open
        to the target (a cube stops the jaws early)."""
        open_v = round(GRIP_OPEN_DEG / config.MAX_GRIPPER_DEG * 100.0)
        target_v = round(deg / config.MAX_GRIPPER_DEG * 100.0)
        if deg >= GRIP_OPEN_DEG:
            return v >= open_v - GRIP_MOVED_TOL
        close_by = max(1.0, min(2.0 * GRIP_MOVED_TOL, (open_v - target_v) / 2.0))
        return v <= open_v - close_by

    def _gripper(self, deg, closing, on_sent=None):
        """Send the gripper to `deg` and check its reading (grip_reached); re-send
        if it didn't move (a dropped packet). closing: only for the messages.
        on_sent() runs after the first send. False if stopped, the send failed,
        or it still hasn't moved after the re-sends."""
        self._grip_unmoved = False
        if not self._wait(GRIP_SETTLE_S):
            return False
        v = None
        for attempt in range(1 + GRIP_RESEND_MAX):
            if not self.arm.send_gripper(deg):
                return False
            if attempt == 0 and on_sent:
                on_sent()
            if not self._wait(GRIP_WAIT_S):
                return False
            v = self.arm.get_gripper_value()
            if v is None:
                print("[run]   gripper reading missed")
            elif self.grip_reached(v, deg):
                return True
            if attempt < GRIP_RESEND_MAX:
                print(f"[run]   gripper didn't {'close' if closing else 'open'} "
                      f"(value {v}), re-sending")
        if v is None:
            print("[run]   gripper never reported its value -- carrying on unchecked")
            return True
        self.arm.last_error = (f"gripper still at {v} (0-100) after {GRIP_RESEND_MAX} re-sends "
                               f"-- SPACE to retry")
        self._grip_unmoved = True
        return False

    def _grip(self, deg):
        return self._gripper(deg, closing=deg < GRIP_OPEN_DEG)

    def _grasp(self):
        def sent():
            self.holding = True           # the gripper closes even if the arm is stopped now
        if self._gripper(GRIP_CLOSED_DEG, closing=True, on_sent=sent):
            return True
        if self._grip_unmoved:
            self.holding = False          # seen still open: SPACE reaches for the cube again
        return False

    def _release(self):
        if not self._gripper(GRIP_OPEN_DEG, closing=False):
            return False
        self.holding = False              # only once the gripper is seen open
        return True


# =============================================================================
# THE EXCHANGE
# =============================================================================

def _plan_on(sh, job):
    """Plan one PlanAhead job on shadow runner sh: the profile's prepare()
    result (plain, picklable data) plus where its planned moves start."""
    sh.conn.raw.set_angles_directly([float(v) for v in job["q_arm"]])
    sh.holding, sh.at_rest, sh.table_z = False, job["at_rest"], job["table_z"]
    for k in ("next_turn_is_robot", "is_last_turn", "transfer_side", "next_cube_center"):
        setattr(sh, k, job[k])
    t, why = sh._plan_transfer(job["center"], job["yaw"], job["dest"], job["table_z"])
    if why:
        print(f"[plan*] turn {job['turn'] + 1}: {why}")
        return None
    result = sh.prepare(t, np.asarray(job["q_arm"], dtype=float))
    if result is not None:
        result["q_arm"] = np.asarray(job["q_arm"], dtype=float)
        t["q0"] = result["q_arm"]
        result["q_plan_start"] = np.asarray(sh.planned_start(t), dtype=float)
    return result


def _shadow(module_file, cls_name):
    """A runner of the profile's class on a simulated arm (planning only)."""
    import importlib.util
    mod = _sys.modules.get("__main__")
    cls = getattr(mod, cls_name, None) if getattr(mod, "__file__", None) == module_file else None
    if cls is None:
        name = "_plan_" + _os.path.splitext(_os.path.basename(module_file))[0]
        mod = _sys.modules.get(name)
        if mod is None:
            spec = importlib.util.spec_from_file_location(name, module_file)
            mod = importlib.util.module_from_spec(spec)
            _sys.modules[name] = mod
            spec.loader.exec_module(mod)
        cls = getattr(mod, cls_name)
    conn = AbortableConnection("mock", mock=True, quiet_mock=True)
    arm = Arm(connection=conn)
    arm.set_single_joint(0)
    return cls(arm, conn)


def _plan_process(module_file, cls_name, jobs, results):
    """PLAN_IN_PROCESS worker: plan jobs until None arrives."""
    sh = _shadow(module_file, cls_name)
    while True:
        job = jobs.get()
        if job is None:
            return
        t0 = time.monotonic()
        try:
            result = _plan_on(sh, job)
        except Exception as exc:                     # noqa: BLE001 -- the run plans it then
            print(f"[plan*] turn {job['turn'] + 1}: planning ahead failed ({exc})", flush=True)
            result = None
        results.put((job["id"], result, time.monotonic() - t0))


class PlanAhead:
    """Plans the robot's transfers before they are due.

    The planning runs on a SHADOW runner (the profile's class on a simulated
    arm), so nothing it does touches the real arm or runner -- by default in a
    separate process (PLAN_IN_PROCESS): a thread would compete with the
    streaming thread for Python's GIL and make setpoints late (a stutter). A
    job is one robot turn: the cube where it was seen, the turn's flags, and
    the joint pose the arm will be in when the turn starts (q_arm). The result
    (the profile's prepare()) is kept per turn and handed to start_transfer()
    by Exchange._go -- only if the cube hasn't moved (PLAN_CUBE_TOL_CM /
    PLAN_YAW_TOL_DEG) and the flags match; start_transfer() checks the start
    pose (PLAN_START_TOL_DEG). Dials changed at run time (e.g. by a
    diagnostic) are not seen by the planning process."""

    def __init__(self, runner):
        self.runner = runner
        self._lock = threading.Lock()
        self.ready = {}              # turn -> (job, result)
        self.pending = {}            # turn -> job (queued or being planned)
        self._ids = iter(range(1, 1 << 30))
        module_file = _os.path.abspath(_sys.modules[type(runner).__module__].__file__)
        cls_name = type(runner).__name__
        if PLAN_IN_PROCESS:
            import multiprocessing as mp
            ctx = mp.get_context("spawn")            # (no fork of a threaded process)
            self._jobs, self._results = ctx.Queue(), ctx.Queue()
            self._proc = ctx.Process(target=_plan_process, daemon=True,
                                     args=(module_file, cls_name, self._jobs, self._results))
            self._proc.start()
            self._thread = threading.Thread(target=self._collect, daemon=True)
        else:
            self._jobs, self._results = queue.Queue(), queue.Queue()
            self._proc = None
            self._shadow_args = (module_file, cls_name)
            self._thread = threading.Thread(target=self._work_here, daemon=True)
        self._thread.start()

    # -- jobs -----------------------------------------------------------------------

    @staticmethod
    def same(a, b):
        """Same cube / flags (the start pose is not compared)."""
        if a["cid"] != b["cid"] or a["dest"] != b["dest"]:
            return False
        if any(a[k] != b[k] for k in ("next_turn_is_robot", "is_last_turn", "transfer_side")):
            return False
        if np.linalg.norm(np.subtract(a["center"], b["center"])) > PLAN_CUBE_TOL_CM:
            return False
        if abs(V.wrap90(a["yaw"] - b["yaw"])) > PLAN_YAW_TOL_DEG:      # (a cube repeats every 90)
            return False
        na, nb = a["next_cube_center"], b["next_cube_center"]
        if (na is None) != (nb is None):
            return False
        return na is None or np.linalg.norm(np.subtract(na, nb)) <= PLAN_CUBE_TOL_CM

    def submit(self, job, replace=False):
        """Queue job unless the same one is already queued / done (replace=True:
        queue it anyway -- a better start pose). True if queued."""
        j = job["turn"]
        with self._lock:
            old = self.pending.get(j) or (self.ready.get(j) or (None,))[0]
            if old is not None and self.same(old, job) and not replace:
                return False
            job = dict(job, id=next(self._ids))
            self.pending[j] = job
            self.ready.pop(j, None)
        self._jobs.put(job)
        return True

    def take(self, turn, job_now):
        """(result, None) if turn's plan made ahead fits job_now (the turn as it
        is now), else (None, why). The turn's entry is used up either way."""
        with self._lock:
            entry = self.ready.pop(turn, None)
            still = self.pending.pop(turn, None)
        if entry is None:
            return None, ("still being planned" if still is not None else "not planned ahead")
        job, result = entry
        if not self.same(job, job_now):
            return None, "the cube (or the next one) moved since it was planned"
        return result, None

    def status(self):
        with self._lock:
            return len(self.ready), len(self.pending)

    # -- results --------------------------------------------------------------------

    def _done(self, job_id, result, dt):
        with self._lock:
            job = next((jb for jb in self.pending.values() if jb["id"] == job_id), None)
            if job is None:
                return                                 # superseded / taken meanwhile
            del self.pending[job["turn"]]
            if result is not None:
                self.ready[job["turn"]] = (job, result)
        print(f"[plan*] turn {job['turn'] + 1} (cube {job['cid']}, {job['source']}): "
              + ("ready" if result is not None else "not plannable ahead") + f" in {dt:.1f} s")

    def _collect(self):
        while True:
            try:
                job_id, result, dt = self._results.get()
            except (EOFError, OSError):
                return
            self._done(job_id, result, dt)

    def _work_here(self):
        sh = _shadow(*self._shadow_args)
        while True:
            job = self._jobs.get()
            with self._lock:
                live = any(jb["id"] == job["id"] for jb in self.pending.values())
            if not live:
                continue
            t0 = time.monotonic()
            try:
                result = _plan_on(sh, job)
            except Exception as exc:                  # noqa: BLE001
                print(f"[plan*] turn {job['turn'] + 1}: planning ahead failed ({exc})")
                result = None
            self._done(job["id"], result, time.monotonic() - t0)

    def close(self):
        if self._proc is not None:
            try:
                self._jobs.put(None)
                self._proc.join(1.0)
            except (OSError, ValueError):
                pass
            if self._proc.is_alive():
                self._proc.terminate()


class Exchange:
    """Turn-taking state machine, ticked once per camera frame by the main loop.

    phase: IDLE -> WAIT (-> COUNTDOWN, participant turns) -> RUNNING -> WAIT ...
           -> FINISHED; PAUSED / FAILED until SPACE."""

    def __init__(self, runner: DemoRunner, on_hand: bool):
        self.runner = runner
        self.on_hand = on_hand
        self.turns = build_turns()
        self.i = 0
        self.done = set()
        self.phase = "IDLE"
        self.active = None               # cube of the current run / countdown
        self.countdown = None            # (cid, t0, center) on a participant turn
        self.rest_sent = False           # a rest move was started for this wait (tried once)
        self.slot_of = {}                # participant cube -> index into HUMAN_PUTAWAY_CM
        self.robot_cube_seen = {}        # robot cube -> last steady centre (cm), kept while hidden
        self.robot_cube_yaw = {}         # ... and its yaw
        self.plan_ahead = None           # PlanAhead (set by run_demo)
        self._seen_at_start = None       # robot cubes seen when the base was first locked
        self.info = "press SPACE to start the exchange"

    @property
    def turn(self):
        return self.turns[self.i] if self.i < len(self.turns) else None

    def turn_label(self):
        if self.turn is None:
            return f"all {len(self.turns)} turns done"
        side, cid = self.turn
        who = "ROBOT" if side == "robot" else "PARTICIPANT"
        return f"turn {self.i + 1}/{len(self.turns)}: {who}" + (f" (cube {cid})" if cid is not None
                                                                else "")

    def pending_human(self):
        return [c for c in HUMAN_CUBE_IDS if c not in self.done]

    def dest_for(self, side, cid):
        if side == "robot":
            return ("hand",) if self.on_hand else ("table",) + area_center()
        if cid not in self.slot_of:          # next free slot, in list order
            self.slot_of[cid] = len(self.slot_of)
        return ("table",) + tuple(HUMAN_PUTAWAY_CM[self.slot_of[cid]])

    # -- transitions ----------------------------------------------------------

    def start(self):
        self.phase = "WAIT" if self.turn is not None else "FINISHED"
        self.countdown = None
        self.rest_sent = False

    def pause(self):
        if self.runner.running:
            self.runner.stop()              # tick() turns RUNNING into PAUSED
        if self.phase in ("WAIT", "COUNTDOWN"):   # (incl. a rest move just stopped)
            self.phase, self.countdown = "PAUSED", None
            self.info = "paused -- SPACE to resume"

    def resume(self, scene):
        """Re-plan the current turn. Holding a cube -> carry it on at once."""
        if self.runner.holding and self.active is not None:
            side = "robot" if self.active in ROBOT_CUBE_IDS else "human"
            self._go(None, 0.0, self.dest_for(side, self.active), scene)
        else:
            self.start()

    def skip(self):
        if self.turn is None:
            return
        side, cid = self.turn
        print(f"[demo] turn {self.i + 1} skipped by hand")
        if cid is not None:
            self.done.add(cid)
        self._advance()

    def _advance(self):
        self.i += 1
        self.active, self.countdown = None, None
        self.rest_sent = False
        self.phase = "WAIT" if self.turn is not None else "FINISHED"
        if self.phase == "FINISHED":
            self.info = "exchange finished"
            print("[demo] FINISHED")

    # -- planning ahead (PlanAhead) ------------------------------------------------

    def _turn_job(self, j, q_arm, at_rest, table_z, source, center=None, yaw=None):
        """PlanAhead job for robot turn j (None if it isn't one / its cube is unseen)."""
        if j >= len(self.turns) or self.turns[j][0] != "robot":
            return None
        cid = self.turns[j][1]
        if center is None:
            center, yaw = self.robot_cube_seen.get(cid), self.robot_cube_yaw.get(cid, 0.0)
        if center is None or q_arm is None:
            return None
        nxt = self.turns[j + 1] if j + 1 < len(self.turns) else None
        nc = None
        if nxt is not None and nxt[0] == "robot":
            c = self.robot_cube_seen.get(nxt[1])
            nc = None if c is None else tuple(float(v) for v in c)
        return {"turn": j, "cid": cid, "center": tuple(float(v) for v in center),
                "yaw": float(yaw), "dest": self.dest_for("robot", cid), "table_z": table_z,
                "next_turn_is_robot": nxt is not None and nxt[0] == "robot",
                "is_last_turn": nxt is None, "transfer_side": "robot", "next_cube_center": nc,
                "q_arm": tuple(float(v) for v in q_arm), "at_rest": bool(at_rest),
                "source": source}

    def _plan_upcoming(self, scene):
        """PLAN_AT_START / PLAN_HIDDEN_CUBES: queue every robot turn still to come
        whose cube is seen and whose start pose is predictable."""
        pa = self.plan_ahead
        if pa is None or not PLAN_AT_START or scene.T_robot_cam is None:
            return
        if self._seen_at_start is None:
            self._seen_at_start = set(self.robot_cube_seen)
        busy_turn = self.i if self.phase == "RUNNING" else None
        for j in range(self.i, len(self.turns)):
            side, cid = self.turns[j]
            if side != "robot" or cid in self.done or j == busy_turn:
                continue
            if cid not in self._seen_at_start and not PLAN_HIDDEN_CUBES:
                continue
            if cid not in self.robot_cube_seen:
                continue
            prev = self.turns[j - 1][0] if j > 0 else None
            if self.runner.table_z is None:
                self.runner.table_z = scene.table_z       # (rest poses look at the table)
            start = self.runner.start_pose_for_turn(prev, self.robot_cube_seen[cid])
            if start is None:
                continue
            job = self._turn_job(j, start[0], start[1], scene.table_z, "at start")
            if job is not None and pa.submit(job):
                print(f"[plan*] turn {j + 1}: cube {cid} queued for planning ahead")

    def _plan_next(self, j, q_end, table_z):
        """PLAN_NEXT_IN_BACKGROUND: the transfer before robot turn j has been
        planned and will end at q_end -- plan turn j from there now."""
        if self.plan_ahead is None or not PLAN_NEXT_IN_BACKGROUND:
            return
        job = self._turn_job(j, q_end, True, table_z, "next, in the background")
        if job is not None:
            self.plan_ahead.submit(job, replace=True)

    def planning_label(self):
        if self.plan_ahead is None or not PLAN_AT_START and not PLAN_NEXT_IN_BACKGROUND:
            return None
        ready, pending = self.plan_ahead.status()
        if pending:
            return f"planning trajectories ... ({ready} ready, {pending} to go)"
        return f"trajectories ready ({ready})" if ready else None

    def _go(self, center, yaw, dest, scene):
        nxt = self.turns[self.i + 1] if self.i + 1 < len(self.turns) else None
        self.runner.next_turn_is_robot = nxt is not None and nxt[0] == "robot"
        self.runner.is_last_turn = nxt is None
        self.runner.transfer_side = "human" if self.active in HUMAN_CUBE_IDS else "robot"
        self.runner.next_cube_center = None
        if nxt is not None and nxt[0] == "robot":
            c = self.robot_cube_seen.get(nxt[1])
            self.runner.next_cube_center = None if c is None else tuple(float(v) for v in c)
        prepared = None
        pa = self.plan_ahead
        if pa is not None:
            if self.runner.transfer_side == "robot" and center is not None:
                now = self._turn_job(self.i, (0.0,) * 6, True, scene.table_z, "now", center, yaw)
                if now is not None:
                    prepared, why = pa.take(self.i, now)
                    if why:
                        print(f"[plan]  turn {self.i + 1}: {why} -- planning it now")
            self.runner.on_planned = (lambda q_end, j=self.i + 1, tz=scene.table_z:
                                      self._plan_next(j, q_end, tz))
        err = self.runner.start_transfer(center, yaw, dest, scene.table_z, prepared=prepared)
        if err:
            self.phase = "FAILED"
            self.runner.status, self.runner.message = "FAILED", f"refused: {err}"
            self.info = "fix it, then SPACE to retry (N skips this turn)"
            print(f"[demo] refused: {err}")
        else:
            self.phase = "RUNNING"
            self.info = (f"moving cube {self.active} -> "
                         + ("the hand" if dest[0] == "hand" else f"({dest[1]:.1f}, {dest[2]:.1f})"))

    # -- per frame --------------------------------------------------------------

    def tick(self, scene, now):
        r = self.runner
        for cid in ROBOT_CUBE_IDS:               # where the robot's cubes are, while they're seen
            if cid != self.active and cid not in self.done:
                s = scene.stable(cid)
                if s is not None:
                    self.robot_cube_seen[cid] = s[0].copy()
                    self.robot_cube_yaw[cid] = float(s[1])
        if self.plan_ahead is not None and scene.table_z is not None:
            self._plan_upcoming(scene)
        if self.phase == "RUNNING" and not r.running:
            if r.status == "DONE":
                print(f"[demo] {self.turn_label()} done (cube {self.active})")
                self.done.add(self.active)
                self._advance()
            elif r.status == "STOPPED":
                self.phase, self.info = "PAUSED", "stopped -- SPACE to resume"
            else:
                self.phase = "FAILED"
                self.info = "SPACE to retry this turn (N skips it)"
        if self.phase not in ("WAIT", "COUNTDOWN") or r.running:
            return
        if scene.T_robot_cam is None:
            self.info = "BASE marker not seen"
            return
        side, cid = self.turn
        if side == "robot":
            self._robot_wait(scene, cid)
        else:
            self._human_wait(scene, now)

    def _robot_wait(self, scene, cid):
        self.active = cid
        s = scene.stable(cid)
        if s is None:
            self.info = f"waiting to see robot cube {cid} steady"
            return
        if not self.on_hand:
            blocking = [c for c, e in scene.cubes.items() if c != cid and in_area(e["center"])]
            if blocking:
                self.info = ("waiting for the Exchange Area to be cleared (cube "
                             + ", ".join(map(str, sorted(blocking))) + ")")
                self._rest_if_needed(scene)
                return
        self._go(s[0], s[1], self.dest_for("robot", cid), scene)

    def _rest_if_needed(self, scene):
        """Waiting on the participant: go to the rest pose, if the profile has one
        and the arm isn't there yet (start, after a pause / H / a failed turn)."""
        r = self.runner
        if (r.REST_WHILE_WAITING and not self.rest_sent and not r.at_rest and not r.running
                and not r.holding):
            self.rest_sent = True
            self.info = "going to the rest pose"
            r.start_rest(scene.table_z)

    def _human_wait(self, scene, now):
        self._rest_if_needed(scene)
        if self.runner.running:
            return
        cd = self.countdown
        if cd is not None:
            cid, t0, c0 = cd
            s = scene.stable(cid)
            if (s is None or not in_area(s[0])
                    or np.linalg.norm(s[0] - c0) > STABLE_TOL_CM):
                self.countdown, self.phase = None, "WAIT"
                return
            left = PICKUP_DELAY_S - (now - t0)
            if left > 0.0:
                self.info = f"picking cube {cid} in {left:.1f} s"
                return
            self.active = cid
            self._go(s[0], s[1], self.dest_for("human", cid), scene)
            return
        for cid in self.pending_human():
            s = scene.stable(cid)
            if s is not None and in_area(s[0]):
                self.countdown = (cid, now, s[0].copy())
                self.phase = "COUNTDOWN"
                self.active = cid
                self.info = f"cube {cid} in the Exchange Area"
                return
        self.active = None
        self.info = ("waiting for a participant's cube ("
                     + ", ".join(map(str, self.pending_human())) + ") in the Exchange Area")


# =============================================================================
# HAND WATCHING (--on-hand)
# =============================================================================

class HandWatch:
    """--on-hand: per frame, is a hand held still under the cube at DROP_POS_CM?

    ready = the palm centre (_hands.palm_point, from depth) is within
    HAND_XY_TOL_CM of the cube's x/y and HAND_BELOW_CM below its bottom, and
    has stayed within HAND_STABLE_TOL_CM of where it first got there for
    HAND_STABLE_S."""

    WATCH_STEPS = ("drop pos", "wait for hand")    # MediaPipe only runs during these

    def __init__(self, tracker):
        self.tracker = tracker
        self.reset()

    def reset(self):
        self.landmarks, self.palm = None, None
        self.ready = False
        self.info = ""
        self._since = None               # (t, palm) when the palm got into the window

    def update(self, frame, scene, drop_cube, now):
        self.landmarks = self.tracker.detect(frame)
        self.palm = None
        if self.landmarks is not None and scene.T_robot_cam is not None:
            self.palm = H.palm_point(self.landmarks, scene.locate)
        inside = False
        if self.landmarks is None:
            self.info = "hand: not seen"
        elif self.palm is None:
            self.info = "hand: seen, but no depth at the palm"
        else:
            off = math.hypot(self.palm[0] - drop_cube[0], self.palm[1] - drop_cube[1])
            below = drop_cube[2] - self.palm[2]
            inside = off <= HAND_XY_TOL_CM and HAND_BELOW_CM[0] <= below <= HAND_BELOW_CM[1]
            self.info = f"hand {below:4.1f} cm below, {off:4.1f} cm off"
        if not inside:
            self._since = None
        elif (self._since is None
              or np.linalg.norm(self.palm - self._since[1]) > HAND_STABLE_TOL_CM):
            self._since = (now, self.palm.copy())
        held = 0.0 if self._since is None else now - self._since[0]
        self.ready = held >= HAND_STABLE_S
        if self.palm is not None:
            self.info += (f", steady {min(held, HAND_STABLE_S):.1f}/{HAND_STABLE_S:.1f} s"
                          + ("  READY" if self.ready else ""))
        return self.ready

    def draw(self, frame, scene, drop_cube):
        T = scene.T_robot_cam
        if T is not None and drop_cube is not None:
            V.draw_point(frame, drop_cube, T, scene.K, scene.dist, (255, 200, 0), "cube", radius=4)
        if self.landmarks is not None:
            col = (0, 220, 0) if self.ready else (0, 140, 255)
            H.draw_hand(frame, self.landmarks, col)
            if self.palm is not None and T is not None:
                V.draw_point(frame, self.palm, T, scene.K, scene.dist, col, "palm", radius=6)


# =============================================================================
# OVERLAY
# =============================================================================

STATUS_COLORS = {"IDLE": (255, 255, 255), "RUNNING": (0, 220, 255), "STOPPED": (0, 140, 255),
                 "DONE": (0, 220, 0), "HOLDING": (255, 200, 0), "FAILED": (0, 0, 255)}

PHASE_COLORS = {"IDLE": (255, 255, 255), "WAIT": (255, 255, 255), "COUNTDOWN": (255, 200, 0),
                "RUNNING": (0, 220, 255), "PAUSED": (0, 140, 255), "FAILED": (0, 0, 255),
                "FINISHED": (0, 220, 0)}


def draw_reach_circle(frame, T, K, dist, z, radius_cm, color):
    """Circle of radius_cm around the base axis at height z (the table)."""
    a = np.linspace(0.0, 2.0 * math.pi, 73)[:-1]
    ring = np.stack([radius_cm * np.cos(a), radius_cm * np.sin(a), np.full_like(a, z)], axis=1)
    px = V.project_robot_points(ring, T, K, dist)
    cv2.polylines(frame, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], True, color, 2,
                  cv2.LINE_AA)
    label = V.project_robot_points([[radius_cm, 0.0, z]], T, K, dist)[0]
    V.put_text(frame, f"reach {radius_cm:.0f} cm", V._pt(label + [6, -6]), color)


def draw_area(frame, T, K, dist, z, color):
    x0, x1, y0, y1 = area_bounds()
    rect = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
    px = V.project_robot_points(rect, T, K, dist)
    cv2.polylines(frame, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], True, color, 2,
                  cv2.LINE_AA)
    V.put_text(frame, "exchange area", V._pt(px[0] + [6, -6]), color)


def draw_overlay(frame, scene: DemoScene, ex: Exchange, runner: DemoRunner, tip, fps,
                 hands=None, minimal=False):
    if minimal:                                  # V: only the clock and the step (for filming)
        step = runner.step if runner.running else ex.phase
        V.put_text(frame, f"t={clock():6.1f} s  [{step}]", (10, frame.shape[0] - 12), scale=0.5)
        return
    K, dist = scene.K, scene.dist
    if scene.all_markers:
        sightings = [(i, c) for i, cs in scene.all_markers.items() for c in cs]
        ids = np.array([i for i, _ in sightings], dtype=np.int32).reshape(-1, 1)
        corners = [c.reshape(1, 4, 2).astype(np.float32) for _, c in sightings]
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)

    y = 25
    def line(text, color=(255, 255, 255)):
        nonlocal y
        V.put_text(frame, text, (10, y), color)
        y += 24

    T = scene.T_robot_cam
    if T is None:
        line(f"BASE marker (id {V.BASE_ID}) not seen -- no robot frame yet", (0, 0, 255))
    else:
        V.draw_robot_axes(frame, T, K, dist)
        z = scene.table_z
        if SHOW_REACH_CIRCLE:
            outside = any(math.hypot(c["center"][0], c["center"][1]) > MAX_DOWN_REACH_CM
                          for c in scene.cubes.values())
            draw_reach_circle(frame, T, K, dist, z, MAX_DOWN_REACH_CM,
                                 COL_OUT if outside else COL_IN)
        inside = any(cid in scene.cubes and in_area(scene.cubes[cid]["center"])
                     for cid in ex.pending_human())
        draw_area(frame, T, K, dist, z, COL_IN if inside else COL_OUT)
        for i, (x, yy) in enumerate(HUMAN_PUTAWAY_CM):
            V.draw_point(frame, [x, yy, z], T, K, dist, COL_HUMAN_CUBE, f"slot {i + 1}", radius=3)
        for cid, c in sorted(scene.cubes.items()):
            if cid == ex.active:
                col = COL_ACTIVE_CUBE
            elif cid in ex.done:
                col = COL_DONE_CUBE
            else:
                col = COL_ROBOT_CUBE if cid in ROBOT_CUBE_IDS else COL_HUMAN_CUBE
            V.draw_cube_box(frame, c["center"], c["yaw"], V.CUBE_SIDE_CM, T, K, dist, col)
            V.draw_point(frame, c["center"], T, K, dist, col, f"{cid} ({owner(cid)})", radius=2)
        if tip is not None:
            V.draw_point(frame, tip[:3], T, K, dist, (255, 0, 200), "tip (FK)", radius=5)

    col = PHASE_COLORS.get(ex.phase, (255, 255, 255))
    line(f"{ex.phase}   {ex.turn_label()}", col)
    line(ex.info, col)
    plan_txt = ex.planning_label()
    if plan_txt:
        line(plan_txt, (0, 200, 255) if plan_txt.startswith("planning") else (0, 220, 0))
    left_r = [c for c in sorted(ROBOT_CUBE_IDS) if c not in ex.done]
    line(f"exchanged {len(ex.done)}/{len(ALL_CUBE_IDS)}   robot left: {left_r or '-'}   "
         f"participant left: {ex.pending_human() or '-'}")
    rcol = STATUS_COLORS.get(runner.status, (255, 255, 255))
    step = f" [{runner.step}]" if runner.running and runner.step else ""
    line(f"arm: {runner.status}{step}   holding: {'YES' if runner.holding else 'no'}", rcol)
    if runner.status in ("FAILED", "STOPPED"):
        line(runner.message, rcol)
    if hands is not None and runner.running and runner.step in HandWatch.WATCH_STEPS:
        hands.draw(frame, scene, runner.drop_cube)
        line(hands.info, (0, 220, 0) if hands.ready else (0, 140, 255))
    V.put_text(frame, f"{fps:4.1f} fps   t={clock():6.1f} s", (10, frame.shape[0] - 12))


# =============================================================================
# MAIN
# =============================================================================

def run_demo(runner_cls=DemoRunner, name="demo", description="", setup_arm=None):
    """The demo's main(): camera loop, exchange, keys. runner_cls is the
    profile's DemoRunner subclass; setup_arm(arm), if given, runs once on the
    new Arm (e.g. to arm the deliberate jerk). Returns the exit code."""
    ap = argparse.ArgumentParser(
        description=f"Robot <-> participant cube exchange ({description or name}).")
    ap.add_argument("--port", default=config.DEFAULT_PORT)
    ap.add_argument("--mock", action="store_true", help="simulated arm (the camera is still real)")
    V.add_camera_args(ap)
    ap.add_argument("--calib", default=None,
                    help="camera .npz (calibrate_camera.py); default: RealSense factory intrinsics")
    ap.add_argument("--base-calib", default=V.BASE_CALIB_PATH,
                    help="teach-pairs correction from calibrate_base.py (skipped if missing)")
    ap.add_argument("--cube-marker-cm", type=float, default=V.CUBE_MARKER_CM,
                    help="measured black square of a cube-face marker")
    ap.add_argument("--big-marker-cm", type=float, default=V.BIG_MARKER_CM,
                    help="measured black square of the BASE marker")
    ap.add_argument("--on-hand", action="store_true",
                    help="robot turns: hand the cube over at DROP_POS_CM instead of the Exchange Area")
    ap.add_argument("--hand-model", default=None,
                    help="MediaPipe Tasks hand_landmarker.task (only if mp.solutions is missing)")
    args = ap.parse_args()
    if args.on_hand and args.source != "realsense":
        ap.error("--on-hand needs the RealSense depth (--source realsense)")

    calib = V.load_base_calib(args.base_calib)
    print(f"base correction: {calib}"
          + ("" if _os.path.exists(args.base_calib or "") else "  (none -- run calibrate_base.py)"))
    errors, warnings = check_config(V.table_z(calib), args.on_hand)
    for w in warnings:
        print(f"WARNING: {w}")
    if errors:
        for e in errors:
            print(f"CONFIG ERROR: {e}", file=_sys.stderr)
        return 2
    turns = build_turns()
    print("turns: " + "  ".join(f"R{cid}" if side == "robot" else "P" for side, cid in turns))
    print(f"profile: {name}")

    cam = V.open_camera(args.source, args.camera, args.width, args.height, depth=args.on_hand)
    conn = AbortableConnection(args.port, mock=args.mock)
    arm = Arm(connection=conn)
    arm.set_single_joint(0)                   # streamed moves only: those are what SPACE can stop
    if setup_arm is not None:
        setup_arm(arm)
    runner = runner_cls(arm, conn, on_hand=args.on_hand)
    if MOTION_LOG:
        runner.start_motion_log(name)
    window = f"{name}  {WINDOW_KEYS}"
    ex = Exchange(runner, args.on_hand)
    if PLAN_AT_START or PLAN_NEXT_IN_BACKGROUND:
        ex.plan_ahead = PlanAhead(runner)
    hands = (HandWatch(H.HandTracker(args.hand_model or H.HAND_MODEL_PATH))
             if args.on_hand else None)

    global _T0
    _T0 = time.monotonic()                    # the run clock starts here
    scene = None
    minimal = False                           # V: minimal overlay
    tip, t_tip = None, 0.0
    fps, t_prev = 0.0, time.monotonic()
    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                print("Camera frame grab failed", file=_sys.stderr)
                return 1
            if scene is None:
                h, w = frame.shape[:2]
                K, dist, how = V.camera_model(cam, w, h, args.calib)
                print(f"camera {cam.name}: {w}x{h}, {how}")
                scene = DemoScene(K, dist, calib, args, point_fn=cam.point_at,
                                  on_hand=args.on_hand)

            moving = runner.running
            scene.update(frame, frozen=moving)
            now = time.monotonic()
            ex.tick(scene, now)

            if runner.running:
                tip = None
            elif now - t_tip > TIP_POLL_S:
                try:
                    tip = arm.get_coords()
                except Exception as exc:            # a missed serial read: just skip the dot
                    print(f"tip read failed: {exc}")
                    tip = None
                t_tip = now

            if hands is not None:
                if runner.running and runner.step in HandWatch.WATCH_STEPS and runner.drop_cube:
                    ready = hands.update(frame, scene, runner.drop_cube, now)
                else:
                    hands.reset()
                    ready = False
                (runner.hand_ready.set if ready else runner.hand_ready.clear)()

            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now
            draw_overlay(frame, scene, ex, runner, tip, fps, hands, minimal=minimal)
            cv2.imshow(window, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("v"):
                minimal = not minimal
                print(f"[key] V -> {'minimal' if minimal else 'full'} overlay (t={clock():.1f} s)")
            elif key == ord(" "):
                if runner.running or ex.phase in ("WAIT", "COUNTDOWN"):
                    print("[key] SPACE -> pause")
                    ex.pause()
                elif ex.phase == "IDLE":
                    print("[key] SPACE -> start")
                    ex.start()
                elif ex.phase in ("PAUSED", "FAILED"):
                    print("[key] SPACE -> resume")
                    ex.resume(scene)
            elif runner.running:
                continue                              # the keys below only while the arm is still
            elif key == ord("n"):
                ex.skip()
            elif key == ord("g"):
                runner.holding = not runner.holding
                ex.info = f"holding set to {runner.holding} by hand"
            elif key == ord("o"):
                arm.send_gripper(GRIP_OPEN_DEG)
                runner.holding = False
                ex.info = "gripper opened"
            elif key == ord("h"):
                if ex.phase in ("WAIT", "COUNTDOWN", "FAILED"):
                    ex.phase, ex.countdown = "PAUSED", None
                runner.start_home()
                ex.info = "going home -- SPACE to resume" if ex.phase == "PAUSED" else "going home"
            elif key == ord("b"):
                scene.relock()
                ex.info = "re-acquiring the base"
    finally:
        runner.stop()
        runner.join(timeout=3.0)
        runner.close_motion_log()
        if ex.plan_ahead is not None:
            ex.plan_ahead.close()
        if hands is not None:
            hands.tracker.close()
        cam.release()
        cv2.destroyAllWindows()
        arm.close()
    return 0
