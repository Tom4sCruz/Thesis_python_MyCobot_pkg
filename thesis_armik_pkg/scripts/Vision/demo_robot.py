#!/usr/bin/env python3
"""
DEMO, ROBOTLIKE profile: the cube exchange with industrial-robot motion
=======================================================================

The study's exchange (_demo.py: turns, Exchange Area, keys, --on-hand), moved
like LowH-HighR_v2.py moves:

  * every move is a STRAIGHT LINE along one axis at a time: up -> along x
    and along y (at the current height; the order whose corner is
    reachable, the corner farther from the base first) -> straight down
    onto the cube / the spot, in ONE descent from the travel height (no stop
    above it, HOVER_STOP). PHASE_DELAY_S is held at each hand-over
    between legs. Each leg runs at a constant speed with short smooth ramps
    (LEG_PROFILE = "trapezoid", LEG_RAMP_S) -- armik's own min-jerk timing
    crawls for a long time at each end, where the servos step instead of
    glide (diag_robot_profile.py R10). If neither order can be followed: a U of legs (below),
    and as a last resort one diagonal line. A leg shorter than MIN_LEG_CM
    is folded into the other (one straight line) so it doesn't look like a
    correction, and the wrist turns to the cube's yaw during the longest
    leg (YAW_ON_LONGEST_LEG);
  * every transfer is rehearsed ahead (PREPLAN_ENABLED); a rehearsed leg is
    bent onto where the arm really is (_demo.REANCHOR_REPLAY) instead of
    jumping to its planned start;
  * the gripper stays straight down the whole time (yaw turned to meet the
    cube square-on, so the grasp works) -- it never looks at anything;
  * deliberate JERK (JERK_ENABLED): every streamed move -- the legs and the
    joint move HOME -- stops dead and continues at JERK_STREAM_STOPS random
    points (armik's stop-and-go stream stutter, config.STUTTER_TYPE = 0; each
    stop lasts config.JERK_SUBSTEP_DWELL_S). JERK_ENABLED = False -> clean;
  * between turns, and while the participant is due, the arm waits at HOME --
    except when the next turn is the robot's own (SKIP_HOME_BEFORE_ROBOT_TURN):
    after putting a cube away it stays at the transition height and goes on
    straight to its next cube (x / y legs, or the U: along x to
    U_TRANSIT_X_CM, along y, along x), clear of the base;
  * the return to HOME is straight legs too (HOME_LINEAR_PATH): along x to
    HOME's x, along y to HOME's y, then up to HOME -- on every return, or
    (False) only after the exchange's last turn.

    python3 scripts/Vision/demo_robot.py --mock                  # real camera, simulated arm
    python3 scripts/Vision/demo_robot.py --port /dev/ttyTHS1     # real arm (take_arm.sh first)
    python3 scripts/Vision/demo_robot.py --port /dev/ttyTHS1 --on-hand
    ./scripts/laptop_demo.sh robot [--on-hand]                   # laptop + Jetson bridge

Keys and the exchange: see _demo.py. Units: cm and degrees, robot frame.
"""

from __future__ import annotations

import sys as _sys

import copy
import math

import numpy as np

import _demo
from armik import config
from armik.arm import Execution
from armik.kinematics import pose_coords


# =============================================================================
# CONSTANTS
# =============================================================================

# -- jerk ---------------------------------------------------------------------------
JERK_ENABLED = False              # False = perfectly smooth (no stops at all)
JERK = 5.0                       # arms the stutter; with stop-and-go its size does nothing
JERK_STREAM_STOPS = 4            # stops per streamed move (each leg, the move HOME)
                                 # (stop length: config.JERK_SUBSTEP_DWELL_S)

# -- motion -------------------------------------------------------------------------
TRAVEL_SPEED_CM_S = 10.0          # cruise speed of the up / across / down legs
APPROACH_SPEED_CM_S = 8.0        # the descent onto a cube / lowering it onto the table
LEG_PROFILE = "trapezoid"        # "trapezoid": constant cruise speed with short smooth ramps;
                                 # "minjerk": armik's own timing (slow for a long time at each
                                 # end, where the servos jitter), as before
LEG_RAMP_S = 0.25                # trapezoid: speed-up / slow-down time at each end of a leg
LEG_RATE_HZ = 15.0               # trapezoid: setpoints per second along a leg
LEG_SPEED_LIMIT = "local"        # where a joint would need more than the servos' top speed (near
                                 # the edge of reach): "local" = slow down only there; "whole" =
                                 # the whole leg as slow as its worst point (the sudden slow legs)
LEG_MAX_JOINT_ACCEL_DPS2 = 150.0 # the ramps last long enough that no joint changes speed faster
                                 # than this -- a fast wrist braking in LEG_RAMP_S overshoots and
                                 # wiggles where it stops (the wiggle at HOME)
ROUTE_CHOICE = "fastest"         # of the x / y orders (and U transits) that can be followed:
                                 # "fastest" = the one the servos drive quickest; "far_corner" =
                                 # the corner farther from the base first (as before -- it often
                                 # sits at the edge of reach, where the arm must crawl)
HOVER_STOP = False               # True: stop HOVER_ABOVE_CM above the cube / spot, then the
                                 # approach (as before); False: ONE straight descent from the
                                 # travel height at APPROACH_SPEED_CM_S
PHASE_DELAY_S = 0.15             # hold at each hand-over between a vertical and a horizontal leg
SKIP_HOME_BEFORE_ROBOT_TURN = True   # True: when the next turn is the robot's, don't go HOME
                                 # after this transfer -- the next pick swings across from here,
                                 # at the transition (carry) height
U_TRANSIT_X_CM = 16.0            # when neither x-then-y nor y-then-x can be followed (a corner too
                                 # near the base or out of reach): along x to this x (then -/+ 2 cm),
                                 # along y, along x to the target. Too large and the corners (e.g.
                                 # y -20 at the low carry height) are out of reach
HOME_LINEAR_PATH = True          # True: every return to HOME is straight legs x -> y -> z;
                                 # False: only after the last turn (else one joint move)
MIN_LEG_CM = 2.0                 # an x / y leg shorter than this is not driven on its own (it looks
                                 # like the arm correcting itself): the small offset rides along
                                 # the other leg as one straight line, and a traverse within this
                                 # of its height is flown AT that height (no settling drop after
                                 # it). 0 = every leg on its own, as before
YAW_ON_LONGEST_LEG = True        # turn the wrist to the cube's yaw during the longest horizontal
                                 # leg (False: during the first one, however short). The pads sit
                                 # GRASP_OFFSET_MM off the tip, so a turn swings the gripper sideways
HOME_TOL_CM = 2.0                # "at HOME" = the tip within this of HOME's tip: legs shorter than
                                 # this are skipped and there is no final settling move

# -- planning ahead -------------------------------------------------------------------
PREPLAN_ENABLED = True           # rehearse every move of a transfer on a simulated arm before the
                                 # first one, so no leg is planned / read live in between
PREPLAN_TOL_DEG = 5.0            # a rehearsed step is used only if every joint is within this of
                                 # its planned start; otherwise it runs live from where the arm is.
                                 # The arm ends a leg ~1-2 deg short (more with a cube), and a live
                                 # re-plan adds stops and small correction hops -- so not too tight


# =============================================================================
# MOTION
# =============================================================================

def setup_arm(arm):
    """Arm the stop-and-go stutter on every streamed move (or not)."""
    if JERK_ENABLED:
        if config.STUTTER_TYPE != 0:
            print(f"WARNING: config.STUTTER_TYPE = {config.STUTTER_TYPE}: the streamed "
                  f"stop-and-go needs 0 -- the moves will tremble instead")
        config.JERK_STREAM_STOPS = int(JERK_STREAM_STOPS)
        arm.jerk = float(JERK)
    else:
        config.JERK_STREAM_STOPS = 0
        arm.jerk = 0.0
    print(f"jerk: {'ON (' + str(JERK_STREAM_STOPS) + ' stops per move)' if JERK_ENABLED else 'off'}")


def _min_jerk(u):
    u = np.clip(u, 0.0, 1.0)
    return 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5


def _hw_top_dps():
    """Fastest a streamed joint can be asked to go: the firmware's speed 100 over
    the stream's speed gain (Arm._execute asks STREAM_SPEED_GAIN x the need)."""
    return config.DEG_PER_S_AT_SPEED_100 / config.STREAM_SPEED_GAIN


def _speed_profile(length_cm, v_lim, v_cm_s, ramp_s):
    """(distance grid cm, speed cm/s) of a leg: as fast as v_lim (the allowed
    speed at each grid point) lets it, never above v_cm_s, starting and ending
    at rest. Speed changes take at least ramp_s for a change of v_cm_s
    (constant-acceleration passes forward and backward), then the corners
    are rounded so the acceleration changes smoothly too."""
    S = np.linspace(0.0, length_cm, len(v_lim))
    dS = float(S[1] - S[0])
    a = v_cm_s / max(ramp_s, 1e-3)
    v = np.minimum(v_lim, v_cm_s).astype(float)
    v[0] = v[-1] = 0.0
    for i in range(1, len(v)):                         # speeding up
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2.0 * a * dS))
    for i in range(len(v) - 2, -1, -1):                # slowing down
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2.0 * a * dS))
    w = max(1, int(round(0.25 * v_cm_s * ramp_s / dS)))
    if w > 1 and len(v) > 2 * w:                       # round the corners (smooth acceleration)
        k = np.ones(2 * w + 1) / (2 * w + 1)
        sm = np.convolve(np.pad(v, w, mode="edge"), k, mode="valid")
        v = np.minimum(sm, v_lim)
        v[0] = v[-1] = 0.0
    return S, v


def retime(plan, v_cm_s, ramp_s=None, rate_hz=None):
    """A copy of a straight-line plan (armik's plan_coords) at a constant
    v_cm_s with short ramps instead of armik's min-jerk timing. armik puts
    waypoint k at path fraction minjerk(k / (n-1)); every joint is
    interpolated over those fractions at the new ones (waypoints <= 3 mm
    apart, so the line stays straight).

    Where a joint would need more than the firmware's top speed (_hw_top_dps;
    near the edge of reach) the leg slows down there only (LEG_SPEED_LIMIT =
    "local"; "whole" = the whole leg as slow as its worst point). The ramps
    last at least LEG_RAMP_S and long enough that no joint changes speed by
    more than LEG_MAX_JOINT_ACCEL_DPS2 -- a fast joint braking hard overshoots
    and wiggles where it stops. A rotation-only plan is returned as is."""
    ramp_s = LEG_RAMP_S if ramp_s is None else ramp_s
    rate_hz = LEG_RATE_HZ if rate_hz is None else rate_hz
    q = np.asarray(plan.q_waypoints, dtype=float)
    length = float(plan.path_length_cm or 0.0)
    if len(q) < 2 or length < 0.05:
        return plan
    s_k = _min_jerk(np.linspace(0.0, 1.0, len(q)))
    top = _hw_top_dps() * 0.97
    v = float(v_cm_s)

    # joint deg per cm of path, on a fine distance grid
    n_grid = 400
    S = np.linspace(0.0, length, n_grid)
    qs = np.column_stack([np.interp(S / length, s_k, q[:, j]) for j in range(q.shape[1])])
    rate = np.max(np.abs(np.gradient(qs, S, axis=0)), axis=1)       # deg / cm
    v_lim = np.minimum(v, top / np.maximum(rate, 1e-9))
    if LEG_SPEED_LIMIT == "whole":
        v_lim[:] = float(v_lim.min())
    peak_dps = float(np.max(v_lim * rate))
    ramp = max(ramp_s, peak_dps / max(LEG_MAX_JOINT_ACCEL_DPS2, 1e-6))
    S, vel = _speed_profile(length, v_lim, v, ramp)
    # time along the leg (trapezoid rule on 1/v, using the mean speed of each step)
    vm = np.maximum((vel[1:] + vel[:-1]) / 2.0, 1e-3)
    T = np.concatenate([[0.0], np.cumsum(np.diff(S) / vm)])
    total = float(T[-1])
    for _ in range(3):
        n_t = max(3, int(math.ceil(total * rate_hz)) + 1)
        t = np.linspace(0.0, total, n_t)
        s = np.interp(t / total * T[-1], T, S) / length
        rows = np.column_stack([np.interp(s, s_k, q[:, j]) for j in range(q.shape[1])])
        rows[0], rows[-1] = q[0], q[-1]
        dps = np.max(np.abs(np.diff(rows, axis=0)), axis=1) / np.diff(t)
        peak = float(dps.max())
        if peak <= _hw_top_dps() * 1.001:
            break
        total *= peak / _hw_top_dps()                  # (sampling made a joint too fast)
    out = copy.copy(plan)
    out.q_waypoints, out.timestamps = rows, t
    out.duration_s, out.peak_joint_dps = float(t[-1]), peak
    return out


class RobotRunner(_demo.DemoRunner):
    """Vertical / horizontal straight legs, gripper always down, rest at HOME."""

    REST_WHILE_WAITING = True        # _rest() is the inherited HOME
    MOVE_STEPS = ("rise", "above cube", "descend", "lift", "above spot", "drop pos", "lower",
                  "retreat", "rest")             # rehearsed ahead (PREPLAN_ENABLED)

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._tape, self._tape_step = {}, None

    def _move(self, x, y, z, orient, speed=None):
        """One straight leg at `speed` (default TRAVEL_SPEED_CM_S), timed by
        LEG_PROFILE."""
        speed = TRAVEL_SPEED_CM_S if speed is None else speed
        if LEG_PROFILE != "trapezoid":
            return super()._move(x, y, z, orient, speed)
        arm = self.arm
        arm.last_error, arm.last_execution = None, None
        plan = arm.plan_coords(x, y, z, *orient, speed=speed)
        arm.last_plan = plan
        if not plan.ok:
            arm.last_error = plan.error
            return "already at the requested coordinates" in (plan.error or "")
        plan = retime(plan, speed)
        ex = arm._execute(plan)                 # (the rehearsal / motion log hook this)
        arm.last_plan, arm.last_execution = plan, ex
        if not ex.ok:
            arm.last_error = ex.error
            return False
        return True

    def _hold(self):
        return self._wait(PHASE_DELAY_S) if PHASE_DELAY_S > 0.0 else True

    def _up(self, z, orient):
        """Vertical leg up to z (skipped if already there)."""
        tip = self.arm.get_coords()
        if tip[2] >= z - 0.3:
            return True
        return self._move(tip[0], tip[1], z, orient) and self._hold()

    def _across(self, x, y, z_min, orient):
        """Horizontal leg to above (x, y), at the current height (never below
        z_min). If that line is out of reach (e.g. from HOME's high tip to a far
        cube), a straight line to (x, y, z_min) instead."""
        tip = self.arm.get_coords()
        z = max(float(tip[2]), z_min)
        if not self._move(x, y, z, orient):
            if self.conn.abort.is_set():
                return False
            self._say(f"level traverse at z {z:.1f} refused ({self.arm.last_error}) "
                      f"-- straight line to z {z_min:.1f}")
            if not self._move(x, y, z_min, orient):
                return False
        return self._hold()

    def _leg(self, x, y, z, orient, what, min_cm=0.3):
        """One straight leg (skipped if shorter than min_cm), then the hold."""
        tip = self.arm.get_coords()
        if math.dist(tip[:3], (x, y, z)) < min_cm:
            return True
        self._say(f"leg: {what}")
        return self._move(x, y, z, orient) and self._hold()

    def _say(self, text):
        if self._tape_step is not None:                   # rehearsing
            self._tape[self._tape_step].append(("say", text))
        else:
            print(f"[run]   {text}")

    @staticmethod
    def _home_tip():
        home = pose_coords(_demo.HOME)
        return [v / 10.0 for v in home[:3]] + list(home[3:6])

    def _leg_q(self, q, start_xyz, end, orient):
        """Joint pose at the end of a straight leg start_xyz -> end, planned
        from q (None = the live pose) without moving; None if it can't be
        followed. A leg shorter than 0.3 cm is free."""
        if math.dist(start_xyz, end) < 0.3:
            return q if q is not None else self.arm.get_angles()
        if q is None:
            pl = self.arm.plan_coords(*end, *orient)
        else:
            pl = self.plan_from(q, lambda a: a.plan_coords(*end, *orient))
        return pl.q_waypoints[-1] if pl.ok and pl.q_waypoints is not None else None

    def _leg_orients(self, points, cur_o, orient):
        """Orientation at the end of each leg through `points` (start first):
        with YAW_ON_LONGEST_LEG the legs before the longest keep cur_o, so the
        wrist turns during the longest one; else every leg ends at `orient`."""
        n = len(points) - 1
        if not YAW_ON_LONGEST_LEG or n < 2:
            return [orient] * n
        lens = [math.dist(points[i], points[i + 1]) for i in range(n)]
        k = lens.index(max(lens))
        return [cur_o if i < k else orient for i in range(n)]

    def _legs_cost(self, points, orients):
        """Seconds the straight legs through `points` take (as retimed), from the
        live pose; None if they can't be followed."""
        q, total = None, 0.0
        for i in range(len(points) - 1):
            end = points[i + 1]
            if math.dist(points[i], end) < 0.3:
                continue
            if q is None:
                pl = self.arm.plan_coords(*end, *orients[i], speed=TRAVEL_SPEED_CM_S)
            else:
                pl = self.plan_from(q, lambda a, e=end, o=orients[i]:
                                    a.plan_coords(*e, *o, speed=TRAVEL_SPEED_CM_S))
            if not pl.ok or pl.q_waypoints is None:
                return None
            total += (retime(pl, TRAVEL_SPEED_CM_S).duration_s if LEG_PROFILE == "trapezoid"
                      else float(pl.duration_s))
            q = pl.q_waypoints[-1]
        return total

    def _legs_ok(self, points, orients):
        """Can the straight legs through `points` be followed, from the live pose?"""
        return self._legs_cost(points, orients) is not None

    def _axis_to(self, x, y, z_min, orient):
        """To above (x, y) along x and y legs at the current height (never
        below z_min; within MIN_LEG_CM above it -> at z_min). Both orders are
        checked before anything moves -- the one whose corner is farther from
        the base first -- and the first that can be followed is driven. A leg
        shorter than MIN_LEG_CM is folded into the other (one straight line).
        Neither -> the U (_u_legs) -> one diagonal line (_across)."""
        tip = self.arm.get_coords()
        z = max(float(tip[2]), z_min)
        if z - z_min < MIN_LEG_CM:
            z = z_min                                  # no hair-thin settling drop afterwards
        if float(tip[2]) < z - 0.3 and not self._up(z, orient):
            return False
        tip = self.arm.get_coords() if float(tip[2]) < z - 0.3 else tip
        cur_o = tuple(float(v) for v in tip[3:6])
        start, end = tuple(float(v) for v in tip[:3]), (float(x), float(y), z)
        if MIN_LEG_CM > 0.0 and min(abs(x - tip[0]), abs(y - tip[1])) < MIN_LEG_CM:
            if self._legs_ok([start, end], [orient]):
                return self._leg(*end, orient, f"straight to ({x:.1f}, {y:.1f}) "
                                 f"(an x / y leg would be < {MIN_LEG_CM:.1f} cm)")
        corners = [((x, tip[1], z), "x"), ((tip[0], y, z), "y")]
        corners.sort(key=lambda c: -math.hypot(c[0][0], c[0][1]))
        options = []
        for corner, first in corners:
            pts = [start, corner, end]
            ors = self._leg_orients(pts, cur_o, orient)
            cost = self._legs_cost(pts, ors)
            if cost is None:
                continue
            options.append((cost, corner, first, ors))
            if ROUTE_CHOICE != "fastest":
                break
        if options:
            cost, corner, first, ors = min(options, key=lambda o: o[0])
            if len(options) > 1:
                self._say(f"route: {first} first ({cost:.1f} s; the other order "
                          f"{max(o[0] for o in options):.1f} s)")
            second = "y" if first == "x" else "x"
            return (self._leg(*corner, ors[0], f"along {first} to "
                              f"{corner[0] if first == 'x' else corner[1]:.1f}")
                    and self._leg(*end, ors[1], f"along {second} to "
                                  f"{x if second == 'x' else y:.1f}"))
        self._say("no x/y order can be followed -- U path")
        return self._u_legs(x, y, z_min, orient)

    def _u_legs(self, x, y, z_min, orient):
        """Three straight legs at the current height -- along x to a transit x
        (U_TRANSIT_X_CM, then U_TRANSIT_X_CM -/+ 2 cm), along y, along x to the
        target -- all checked before anything moves. None can be followed ->
        one diagonal line (_across)."""
        tip = self.arm.get_coords()
        z = max(float(tip[2]), z_min)
        if z - z_min < MIN_LEG_CM:
            z = z_min
        cur_o = tuple(float(v) for v in tip[3:6])
        start, end = (float(tip[0]), float(tip[1]), float(tip[2])), (float(x), float(y), z)
        options = []
        for xt in (U_TRANSIT_X_CM, U_TRANSIT_X_CM - 2.0, U_TRANSIT_X_CM + 2.0):
            c1, c2 = (xt, start[1], z), (xt, end[1], z)
            pts = [start, c1, c2, end]
            ors = self._leg_orients(pts, cur_o, orient)
            cost = self._legs_cost(pts, ors)
            if cost is None:
                continue
            options.append((cost, xt, c1, c2, ors))
            if ROUTE_CHOICE != "fastest":
                break
        for cost, xt, c1, c2, ors in sorted(options, key=lambda o: o[0])[:1]:
            return (self._leg(*c1, ors[0], f"along x to {xt:.1f}")
                    and self._leg(*c2, ors[1], f"along y to {y:.1f}")
                    and self._leg(*end, ors[2], f"along x to {x:.1f}"))
        self._say("no U path can be followed either -- one straight line")
        return self._across(x, y, z_min, orient)

    def _home_legs(self):
        """Near HOME along straight legs: along x to HOME's x, along y to
        HOME's y, up to HOME's height (turning to HOME's orientation). Legs
        shorter than HOME_TOL_CM are skipped and nothing settles onto the exact
        HOME angles afterwards -- close enough is the point. A refused leg ->
        plain _home()."""
        hx, hy, hz, *ho = self._home_tip()
        tip = self.arm.get_coords()
        o = tuple(tip[3:6])
        tol = HOME_TOL_CM
        ok = (self._leg(hx, tip[1], tip[2], o, f"HOME: along x to {hx:.1f}", tol)
              and self._leg(hx, hy, tip[2], o, f"HOME: along y to {hy:.1f}", tol)
              and self._leg(hx, hy, hz, tuple(ho), f"HOME: up to z {hz:.1f}", tol))
        if ok:
            return True
        if self.conn.abort.is_set():
            return False
        self._say(f"straight legs to HOME refused ({self.arm.last_error}) -- joint move instead")
        return self._home()

    def _near_home(self):
        return math.dist(self.arm.get_coords()[:3], self._home_tip()[:3]) < HOME_TOL_CM

    def _rest(self):
        if self._near_home():
            return True
        if HOME_LINEAR_PATH or self.is_last_turn:
            return self._home_legs()
        return self._home()

    def _down(self, x, y, z, orient, speed=None, hold=False):
        """Vertical leg down to z (skipped if already there); hold=True: the
        hold after it (only if it moved)."""
        tip = self.arm.get_coords()
        if abs(tip[2] - z) < 0.3:
            return True
        return self._move(x, y, z, orient, speed) and (not hold or self._hold())

    def _end(self):
        """The last step: HOME -- or none, when the robot's next pick follows."""
        if SKIP_HOME_BEFORE_ROBOT_TURN and self.next_turn_is_robot:
            return []
        return [self._end_step()]

    # -- planning ahead: rehearse, then replay -------------------------------------------

    def _steps(self, t):
        raw = self._live_steps(t)
        blob = self._prepared
        if blob is not None:
            ahead = ("plan ahead", lambda: self._use_prepared(blob))
        else:
            ahead = ("plan ahead", lambda: self._rehearse(raw) and self._planned())
        return ([ahead]
                + [(n, self._replayed(n, fn)) if n in self.MOVE_STEPS else (n, fn)
                   for n, fn in raw])

    def _rehearse(self, steps):
        """Run the transfer's movement steps on the planner arm (from where the
        real arm is now), recording each step's plans and holds -- the same leg
        choices the live code would make, with nothing moving."""
        self._tape = {}
        if not PREPLAN_ENABLED:
            return True
        a = self.planner()
        a.conn.raw.set_angles_directly([float(v) for v in self.arm.get_angles()])

        def record(plan):
            self._tape[self._tape_step].append(("plan", plan))
            a.conn.raw.set_angles_directly([float(v) for v in plan.q_waypoints[-1]])
            return Execution(ok=True)

        def hold():
            self._tape[self._tape_step].append(("hold",))
            return True

        real, saved_exec, at_rest = self.arm, a._execute, self.at_rest
        self.arm, a._execute, self._hold = a, record, hold
        done = []
        try:
            for name, fn in steps:
                if name not in self.MOVE_STEPS:
                    continue
                self._tape_step = name
                self._tape[name] = []
                if not fn():
                    del self._tape[name]
                    print(f"[plan]  {name}: could not be planned ahead -- it runs live")
                    break
                done.append(name)
        finally:
            self.arm, a._execute, self._tape_step, self.at_rest = real, saved_exec, None, at_rest
            del self._hold                                 # back to the class's _hold
        print(f"[plan]  planned ahead: {', '.join(done) or 'nothing'}")
        return True

    def _tape_end(self):
        """Final joint pose of the rehearsed transfer (None if nothing was)."""
        end = None
        for entries in self._tape.values():
            for e in entries:
                if e[0] == "plan":
                    end = e[1].q_waypoints[-1]
        return end

    def _planned(self):
        self.notify_planned(self._tape_end())
        return True

    def _use_prepared(self, blob):
        self._tape = {k: list(v) for k, v in blob["tape"].items()}
        print(f"[plan]  planned ahead (before the turn): {', '.join(self._tape) or 'nothing'}")
        return self._planned()

    # -- PlanAhead hooks ------------------------------------------------------------

    def prepare(self, t, q_arm):
        """(Shadow runner) rehearse transfer t from q_arm."""
        if t["holding"] or not PREPLAN_ENABLED:
            return None
        self._rehearse(self._live_steps(t))
        if not self._tape:
            return None
        return {"tape": {k: list(v) for k, v in self._tape.items()}, "q_end": self._tape_end()}

    def planned_start(self, t):
        """The rehearsal starts at HOME when the transfer goes HOME first."""
        if t.get("start_home"):
            return np.asarray(_demo.HOME, dtype=float)
        return np.asarray(t["q0"], dtype=float)

    def start_pose_for_turn(self, prev_side, cube_center):
        """A robot turn starts at HOME -- except right after a put-away when
        SKIP_HOME_BEFORE_ROBOT_TURN (then it is planned from that transfer's end,
        _demo.PLAN_NEXT_IN_BACKGROUND)."""
        if prev_side == "human" and SKIP_HOME_BEFORE_ROBOT_TURN:
            return None
        return np.asarray(_demo.HOME, dtype=float), True

    def _replayed(self, name, live):
        """The step `name`: its rehearsed plans if the arm is where they start
        (one read each), else the live code from where the arm is."""
        def run():
            entries = self._tape.get(name) if PREPLAN_ENABLED else None
            if entries is None:
                return live()
            for e in entries:
                if e[0] == "say":
                    print(f"[run]   {e[1]}")
                elif e[0] == "hold":
                    if not self._hold():
                        return False
                else:
                    plan, dev = self.replay(e[1], name)     # bent onto the measured pose
                    if dev > PREPLAN_TOL_DEG:
                        self._mlog_note = None
                        print(f"[run]   {name}: the arm is {dev:.1f} deg from the planned start "
                              f"-- running it live from here")
                        return live()
                    ex = self.arm._execute(plan)
                    self.arm.last_plan, self.arm.last_execution = plan, ex
                    if not ex.ok:
                        self.arm.last_error = ex.error
                        return False
            if name == "rest":
                self.at_rest = not self.conn.abort.is_set()
            return True
        return run

    def _live_steps(self, t):
        steps = []
        carry_z, place_z, po = t["carry_z"], t["place_z"], t["po"]
        if not t["holding"]:
            o, gx, gy = t["o"], t["gx"], t["gy"]
            hover_z, grasp_z = t["hover_z"], t["grasp_z"]
            steps += [("rise", lambda: self._up(hover_z, o)),
                      ("open gripper", lambda: self._grip(_demo.GRIP_OPEN_DEG)),
                      ("above cube", lambda: self._axis_to(gx, gy, hover_z, o)
                       and (not HOVER_STOP or self._down(gx, gy, hover_z, o, hold=True))),
                      ("descend", lambda: self._down(gx, gy, grasp_z, o, APPROACH_SPEED_CM_S)),
                      ("grasp", self._grasp),
                      ("lift", lambda: self._up(carry_z, o))]
        else:
            steps.append(("rise", lambda: self._up(carry_z, po)))
        if t["dest"][0] == "hand":
            dpx, dpy, dpz = t["dpx"], t["dpy"], t["dpz"]
            # step names match _demo.HandWatch.WATCH_STEPS
            steps += [("drop pos", lambda: self._axis_to(dpx, dpy, dpz, po)
                       and self._down(dpx, dpy, dpz, po)),
                      ("wait for hand", self._wait_hand),
                      ("release", self._release)] + self._end()
        else:
            px, py = t["px"], t["py"]
            steps += [("above spot", lambda: self._axis_to(px, py, carry_z, po)
                       and (not HOVER_STOP or self._down(px, py, carry_z, po, hold=True))),
                      ("lower", lambda: self._down(px, py, place_z, po, APPROACH_SPEED_CM_S)),
                      ("release", self._release),
                      ("retreat", lambda: self._up(carry_z, po))] + self._end()
        return steps


if __name__ == "__main__":
    _sys.exit(_demo.run_demo(RobotRunner, "demo_robot", "Robotlike: straight legs, jerk",
                             setup_arm=setup_arm))
