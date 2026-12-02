#!/usr/bin/env python3
"""
ROBOT-PROFILE DIAGNOSTIC -- why does demo_robot.py stutter, stop and wiggle?
===========================================================================

Tests twelve possible reasons (R1..R12, each explained in plain words when it
runs) and ends with a summary table. Nothing in demo_robot.py is changed:
every experiment is a temporary override made here and undone afterwards.
No camera, no cubes: the transfers use made-up cube positions, raised
--air-cm above the table, and the gripper is not used unless --gripper.

    # offline: read the motion logs the demo already wrote (no arm at all)
    python3 scripts/Vision/diag_robot_profile.py --analyze            # newest demo_robot log
    python3 scripts/Vision/diag_robot_profile.py --analyze logs/demo_robot_*.jsonl

    # on the arm (take_arm.sh first, or through the Jetson bridge)
    python3 scripts/Vision/diag_robot_profile.py --mock --yes          # flow check
    python3 scripts/Vision/diag_robot_profile.py --port /dev/ttyTHS1
    python3 scripts/Vision/diag_robot_profile.py --port socket://192.168.50.2:9000
    python3 scripts/Vision/diag_robot_profile.py --port ... --only R1,R4 --route xy

On the real arm it asks "did that look smooth? [y/n]" after each run -- watch
the arm, your eyes are part of the test. --yes skips those questions.

Paste the SUMMARY (and anything that looks odd above it) back.
"""

from __future__ import annotations

import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
if _HERE not in _sys.path:
    _sys.path.insert(0, _HERE)

import argparse
import contextlib
import glob
import json
import math
import time

import numpy as np

import _demo                                  # (puts the package root on sys.path)
import _vision as V
import demo_robot as R
from armik import Arm, ArmError, config
from armik.kinematics import pose_coords


# =============================================================================
# CONSTANTS
# =============================================================================

AIR_CM = 4.0                     # every cube / place height raised this much (nothing touches)
ROBOT_CUBE_CM = [(10.4, 22.9), (3.4, 22.4)]    # made-up spots of the robot's own cubes (where
                                               # the 26 Nov demo had its slowest legs)
PUTAWAY_SLOT = 2                               # HUMAN_PUTAWAY_CM index of the put-away (slot 3,
                                               # (15, -16): the other slow leg)
SETTLE_READ_TIMES_S = (0.0, 0.25, 0.5, 1.0, 2.0, 3.0)
RATE_TEST_HZ = (10.0, 25.0, 50.0)
RATE_LEG_CM = 12.0               # length of the R2 test leg (along y)
LATENCY_CALLS = 40
SLOW_READ_S = 0.2                # a read slower than this = a lost reply / re-send
MICRO_MOVE_CM = 2.0              # a streamed move shorter than this "looks like a correction"
BACKTRACK_COS = -0.5             # ... and pointing back along the start jump below this cosine
IDLE_GAP_S = 5.0                 # a gap longer than this = waiting between turns, ignored
SLOW_FIELD = 3                   # a setpoint sent with firmware speed field <= this = "crawling"
SLOW_TEST_SPEEDS_CM_S = (1.5, 3.0, 5.0, 8.0)   # R10's descent speeds
SLOW_TEST_DROP_CM = 6.0          # R10's descent length
OLD_DIALS = (("LEG_PROFILE", "minjerk"), ("TRAVEL_SPEED_CM_S", 6.0),
             ("APPROACH_SPEED_CM_S", 3.0), ("HOVER_STOP", True), ("PHASE_DELAY_S", 0.3),
             ("PREPLAN_TOL_DEG", 2.0))  # demo_robot.py before the constant-speed legs

EXPLAIN = {
    "R1": ("The arm falls a little short, so the code 'corrects' it",
           "You tell the robot 'put your hand exactly here'. It stops a finger's width\n"
           "short, because its arm is a bit heavy and droops. The program looks, sees\n"
           "'you are not there!', and makes the hand hop back a tiny bit to fix it.\n"
           "That hop is the wrong-way wiggle; the thinking before it is a stop.",
           "Measure, for every move, how far it starts from where the last one was told\n"
           "to end, and whether a tiny move then points back. Then drive one leg and\n"
           "read the joints for 3 s (does the error shrink = slow, or stay = droop?).\n"
           "Then the same transfer with 'trust the plan': the next leg starts where the\n"
           "last one was TOLD to end, not where the arm was measured."),
    "R2": ("Too many instructions",
           "We whisper about 25 tiny instructions a second to the robot. If it can't\n"
           "hear them all, it misses some and then rushes to catch up -- a stutter.",
           "Drive the same straight leg with 10, 25 and 50 instructions a second. If\n"
           "more instructions make it worse and fewer make it better, this is it."),
    "R3": ("It tries one path, gives up, and tries another",
           "The robot plans 'left then forward', changes its mind to 'forward then\n"
           "left' or a U-turn. If it had already started moving, you'd see a\n"
           "wrong-way start.",
           "Write down every route the robot thinks about (refused or chosen), whether\n"
           "it was decided ahead of time or on the spot, and any move cut off halfway."),
    "R4": ("A fixed rule for the route",
           "Don't let the robot choose: one rule, e.g. 'always sideways (y) first,\n"
           "then forward (x)', or 'always a U'. Then it never has to choose.",
           "Run the same transfers with that one rule (--route) and compare the\n"
           "number of moves, the wiggles, the stops -- and how it looked to you."),
    "R5": ("Asking 'where are you?' is slow, or the answer gets lost",
           "Before each move the program asks the robot where it is. Usually it\n"
           "answers fast. Sometimes the answer gets lost and the program waits half\n"
           "a second before asking again -- a stop.",
           "Ask 40 times with the arm still and time every answer."),
    "R6": ("Thinking (planning) between legs",
           "Each stop between legs, the robot has to think 'how do I get there?'.\n"
           "Long thinking = long stop.",
           "Compare the stops when every leg is thought out beforehand (the default)\n"
           "with every leg thought out on the spot."),
    "R7": ("Some stops are on purpose",
           "We told the robot to take a short breath (PHASE_DELAY_S) at every corner,\n"
           "and to wait for the gripper. Those stops aren't bugs.",
           "Label every stop: planned breath, gripper, or unexplained. Then run once\n"
           "with no breaths and see which stops are left."),
    "R8": ("The wrist twist looks like the hand moving sideways",
           "The fingers sit a bit off-centre. When the wrist twists to line up with\n"
           "the cube, the fingers swing to the side even though the hand goes straight.",
           "Run once with no wrist twist (ALIGN_YAW off) and see if the odd sideways\n"
           "look goes away."),
    "R10": ("Moving very slowly makes the motors jitter",
            "When the robot has to move very, very slowly, its motors move in little\n"
            "jumps instead of gliding -- like trying to walk in slow motion. The old\n"
            "timing slows down for a long time at the end of every move.",
            "Drive the same 6 cm descent at 1.5, 3, 5 and 8 cm/s, each once with the old\n"
            "timing (long slow ends) and once with constant speed and short ramps, and\n"
            "count the instructions sent at a crawl. Then the whole transfers with the\n"
            "old settings vs the new ones."),
    "R11": ("One hard spot slows the whole move",
            "Near the edge of its reach the robot's elbow has to spin very fast to keep\n"
            "the hand on a straight line. The old timing then slowed the WHOLE move down\n"
            "to that speed, so some moves suddenly crawled for no visible reason. It also\n"
            "liked to turn the corner that is far from the base -- right at that edge.",
            "Run the transfers with the old 'whole move slow' rule and the old corner\n"
            "rule, and compare the time and how it looked with the new ones (slow down\n"
            "only at the hard spot; take the route the motors can drive fastest)."),
    "R12": ("Planning ahead while moving makes it stutter",
            "Planning the next move while the arm is still moving is like doing\n"
            "homework while talking: if both use the same brain, the talking gets\n"
            "choppy. We check whether the instructions still go out on time.",
            "Drive the same long move three times: with nothing planning, with the\n"
            "planner in the same program (a thread), and in its own program (a\n"
            "process, the default), and compare the gaps between instructions."),
    "R9": ("Shaking switched on, or someone else on the cable",
           "Check the 'make it shaky' switch is really off, and that no other program\n"
           "is talking to the robot at the same time.",
           "Print the jerk / stream settings; the port only opens if nobody else\n"
           "holds it."),
}


def banner(rid):
    title, simple, how = EXPLAIN[rid]
    print("\n" + "=" * 78)
    print(f"{rid}. {title}")
    print("-" * 78)
    print("In simple words:\n  " + simple.replace("\n", "\n  "))
    print("How we test it:\n  " + how.replace("\n", "\n  "))
    print("=" * 78)


# =============================================================================
# LOG ANALYSIS (R1, R3, R6, R7 -- also used on every experiment's own log)
# =============================================================================

def load_log(path):
    recs = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    recs.append(json.loads(line))
                except ValueError:
                    pass
    return recs


def _tip_cm(q):
    return np.asarray(pose_coords(q)[:3], dtype=float) / 10.0


def _gap_kind(gap, hold=None):
    hold = R.PHASE_DELAY_S if hold is None else hold
    grip = _demo.GRIP_SETTLE_S + _demo.GRIP_WAIT_S
    if gap > IDLE_GAP_S:
        return "idle"
    if hold > 0.0 and abs(gap - hold) < 0.05:
        return "hold"
    if grip - 0.05 <= gap <= grip + 0.2:
        return "gripper"
    if gap < 0.05:
        return "none"
    return "extra"


def speed_fields(q, t):
    """Firmware speed field (1-100) of every streamed setpoint, as Arm._execute
    and connection.dps_to_firmware_speed compute it."""
    dps = np.max(np.abs(np.diff(q, axis=0)), axis=1) / np.maximum(np.diff(t), 1e-6)
    raw = 100.0 * np.maximum(dps * config.STREAM_SPEED_GAIN, 1.0) / config.DEG_PER_S_AT_SPEED_100
    return np.clip(np.round(raw), config.FIRMWARE_SPEED_MIN, config.FIRMWARE_SPEED_MAX)


def analyze(recs, hold=None):
    """Per-move rows + summary of a motion log (list of records)."""
    rows = []
    prev = None
    for d in recs:
        q = np.asarray(d.get("q_cmd") or [d["q_start"]], dtype=float)
        qs = np.vstack([np.asarray(d["q_start"], dtype=float)[None, :], q])
        tc = np.concatenate([[0.0], np.asarray(d.get("t_cmd") or [], dtype=float)])
        slow = sat = 0
        if len(tc) == len(qs) and len(tc) > 1:
            f = speed_fields(qs, tc)
            slow, sat = int(np.sum(f <= SLOW_FIELD)), int(np.sum(f >= config.FIRMWARE_SPEED_MAX))
        row = {"step": d["step"], "source": d["source"], "ok": d["ok"],
               "n": d["n"], "dur": d["duration_s"], "peak_dps": d["peak_joint_dps"],
               "late": d.get("late_deadlines", 0), "blocked": d.get("blocked_sends", 0),
               "slow": slow, "sat": sat, "sent": max(len(qs) - 1, 0)}
        tip_s, tip_e = _tip_cm(q[0]), _tip_cm(q[-1])
        move = tip_e - tip_s
        row["move_cm"] = float(np.linalg.norm(move))
        if prev is not None and prev.get("q_cmd"):
            pe = np.asarray(prev["q_cmd"][-1], dtype=float)
            dq = q[0] - pe
            j = int(np.argmax(np.abs(dq)))
            jump = tip_s - _tip_cm(pe)
            jn = float(np.linalg.norm(jump))
            cos = (float(np.dot(jump, move) / (jn * row["move_cm"]))
                   if jn > 1e-6 and row["move_cm"] > 1e-6 else 0.0)
            gap = float(d["t"] - (prev["t"] + prev["duration_s"]))
            row.update(jump_deg=float(np.max(np.abs(dq))), jump_joint=j + 1,
                       jump_signed=float(dq[j]), jump_cm=jn, cos=cos, gap=gap,
                       gap_kind=_gap_kind(gap, hold))
            row["backtrack"] = (row["move_cm"] < MICRO_MOVE_CM and jn > 0.3
                                and cos < BACKTRACK_COS)
        rows.append(row)
        prev = d

    linked = [r for r in rows if "jump_deg" in r]
    jumps = np.array([r["jump_deg"] for r in linked]) if linked else np.zeros(0)
    gaps = [r for r in linked if r["gap_kind"] != "idle"]
    tol = R.PREPLAN_TOL_DEG
    s = {"moves": len(rows),
         "failed": sum(1 for r in rows if not r["ok"]),
         "live": sum(1 for r in rows if r["source"] == "live"),
         "rehearsed": sum(1 for r in rows if r["source"] in ("replayed", "reanchored")),
         "jump_med_deg": float(np.median(jumps)) if jumps.size else 0.0,
         "jump_max_deg": float(jumps.max()) if jumps.size else 0.0,
         "jump_med_cm": float(np.median([r["jump_cm"] for r in linked])) if linked else 0.0,
         "over_tol": sum(1 for r in linked if r["jump_deg"] > tol),
         "neg_share": (sum(1 for r in linked if r["jump_signed"] < 0) / len(linked)
                       if linked else 0.0),
         "joints": {},
         "micro": sum(1 for r in rows if r["move_cm"] < MICRO_MOVE_CM),
         "backtracks": sum(1 for r in linked if r["backtrack"]),
         "late": sum(r["late"] for r in rows), "blocked": sum(r["blocked"] for r in rows),
         "slow": sum(r["slow"] for r in rows), "sat": sum(r["sat"] for r in rows),
         "sent": sum(r["sent"] for r in rows),
         "gap_hold_s": sum(r["gap"] for r in gaps if r["gap_kind"] == "hold"),
         "gap_grip_s": sum(r["gap"] for r in gaps if r["gap_kind"] == "gripper"),
         "gap_extra_s": sum(r["gap"] for r in gaps if r["gap_kind"] == "extra"),
         "gap_extra_n": sum(1 for r in gaps if r["gap_kind"] == "extra"),
         "gap_extra_max": max([r["gap"] for r in gaps if r["gap_kind"] == "extra"] or [0.0])}
    for r in linked:
        if r["jump_deg"] > 0.5:
            s["joints"][r["jump_joint"]] = s["joints"].get(r["jump_joint"], 0) + 1
    return rows, s


def print_rows(rows):
    print(f"  {'step':12s} {'source':10s} {'gap s':>6s} {'kind':8s} {'start jump':>17s} "
          f"{'move':>8s} {'dur':>5s}  {'cos':>5s}  flag")
    for r in rows:
        if "jump_deg" not in r:
            print(f"  {r['step']:12s} {r['source']:10s} {'':>6s} {'':8s} {'':>17s} "
                  f"{r['move_cm']:6.2f}cm {r['dur']:5.2f}")
            continue
        flag = []
        if r["backtrack"]:
            flag.append("<-- WIGGLE BACK")
        elif r["move_cm"] < MICRO_MOVE_CM:
            flag.append("tiny move")
        if r["jump_deg"] > R.PREPLAN_TOL_DEG:
            flag.append(f"start off > {R.PREPLAN_TOL_DEG:g} deg")
        if r["gap_kind"] == "extra" and r["gap"] > 0.6:
            flag.append("long stop")
        if not r["ok"]:
            flag.append("FAILED")
        print(f"  {r['step']:12s} {r['source']:10s} {r['gap']:6.2f} {r['gap_kind']:8s} "
              f"{r['jump_cm']:4.2f}cm J{r['jump_joint']} {r['jump_signed']:+5.2f}d "
              f"{r['move_cm']:6.2f}cm {r['dur']:5.2f}  {r['cos']:+5.2f}  {' '.join(flag)}")


def print_summary(s, label=""):
    j = ", ".join(f"J{k} x{v}" for k, v in sorted(s["joints"].items(), key=lambda kv: -kv[1]))
    print(f"  {label}{s['moves']} moves ({s['rehearsed']} planned ahead, {s['live']} decided "
          f"live, {s['failed']} failed)")
    print(f"  start jump vs the last commanded end: median {s['jump_med_deg']:.2f} deg / "
          f"{s['jump_med_cm']:.2f} cm, max {s['jump_max_deg']:.2f} deg; "
          f"{s['neg_share']:.0%} negative; mostly {j or '-'}; "
          f"{s['over_tol']} over PREPLAN_TOL_DEG ({R.PREPLAN_TOL_DEG:g})")
    print(f"  tiny moves (< {MICRO_MOVE_CM:g} cm): {s['micro']}, of which wiggle back: "
          f"{s['backtracks']}")
    print(f"  stops: planned breaths {s['gap_hold_s']:.1f} s, gripper {s['gap_grip_s']:.1f} s, "
          f"UNEXPLAINED {s['gap_extra_s']:.1f} s in {s['gap_extra_n']} stops "
          f"(longest {s['gap_extra_max']:.2f} s)")
    share = s["slow"] / s["sent"] if s["sent"] else 0.0
    print(f"  stream: late ticks {s['late']}, blocked sends {s['blocked']}; crawling setpoints "
          f"(speed field <= {SLOW_FIELD}): {s['slow']}/{s['sent']} ({share:.0%}); saturated "
          f"(speed field 100 -- the servo can't keep up): {s['sat']}")


def run_analyze(paths):
    if not paths:
        found = sorted(glob.glob(_os.path.join(_demo.LOG_DIR, "demo_robot_*.jsonl")),
                       key=_os.path.getmtime)
        found = [p for p in found if _os.path.getsize(p) > 0]
        if not found:
            print(f"no demo_robot_*.jsonl logs in {_demo.LOG_DIR}")
            return 1
        paths = [found[-1]]
    total = []
    for p in paths:
        recs = load_log(p)
        print(f"\n### {p}  ({len(recs)} moves)")
        if not recs:
            continue
        rows, s = analyze(recs)
        print_rows(rows)
        print_summary(s)
        total.extend(recs)
    if len(paths) > 1 and total:
        print("\n### all logs together")
        print_summary(analyze(total)[1])
    s = analyze(total)[1] if total else None
    if s:
        print("\nREADING IT")
        verdict_r1_from_log(s)
        verdict_r3_from_log(s)
        verdict_r7_from_log(s)
    return 0


def verdict_r1_from_log(s):
    if s["jump_med_deg"] > 1.0 and (s["backtracks"] > 0 or s["over_tol"] > 0):
        v = (f"R1 LIKELY: moves start {s['jump_med_deg']:.1f} deg ({s['jump_med_cm']:.1f} cm) "
             f"off the last commanded end ({s['neg_share']:.0%} the same sign -> droop / "
             f"stopping short); {s['over_tol']} over the rehearsal tolerance -> re-decided "
             f"live; {s['backtracks']} tiny moves hop straight back")
    elif s["jump_med_deg"] > 1.0:
        v = f"R1 POSSIBLE: moves start {s['jump_med_deg']:.1f} deg off, but no wiggle-backs seen"
    else:
        v = "R1 UNLIKELY: the arm arrives where it is told (start jumps < 1 deg)"
    print("  " + v)
    return v


def verdict_r3_from_log(s):
    if s["failed"]:
        v = f"R3 POSSIBLE: {s['failed']} streamed moves were cut off halfway"
    else:
        v = (f"R3 not as a mid-move change: no move was cut off halfway; {s['live']} moves "
             f"were decided live (that is where route changes can happen -- see R1)")
    print("  " + v)
    return v


def verdict_r7_from_log(s):
    tot = s["gap_hold_s"] + s["gap_grip_s"] + s["gap_extra_s"]
    share = (s["gap_hold_s"] + s["gap_grip_s"]) / tot if tot > 0 else 0.0
    v = (f"R7: {share:.0%} of the stop time is on purpose (breaths + gripper); "
         f"{s['gap_extra_s']:.1f} s in {s['gap_extra_n']} stops is not")
    print("  " + v)
    return v


# =============================================================================
# ON THE ARM
# =============================================================================

class Ctx:
    def __init__(self, args):
        self.args = args
        self.conn = None
        self.arm = None
        self.table_z = None
        self.results = {}        # rid -> verdict line
        self.variants = {}       # name -> (summary, rating, wall_s, trace)

    def ask(self, question):
        if self.args.yes or self.args.mock:
            return None
        try:
            a = input(f"  >> {question} [y/n, Enter = skip]: ").strip().lower()
        except EOFError:
            return None
        return True if a.startswith("y") else False if a.startswith("n") else None


def _patched_instance_attrs(*objs_names):
    """Remove instance-level wrappers (motion / timing log) so the class methods return."""
    for obj, name in objs_names:
        obj.__dict__.pop(name, None)


@contextlib.contextmanager
def overrides(pairs):
    """Temporarily set (module_or_class, attr, value) triples."""
    saved = [(o, a, getattr(o, a)) for o, a, _ in pairs]
    try:
        for o, a, v in pairs:
            setattr(o, a, v)
        yield
    finally:
        for o, a, v in saved:
            setattr(o, a, v)


def go_home(ctx):
    q0 = ctx.arm.get_angles()
    if max(abs(a - b) for a, b in zip(q0, _demo.HOME)) < 1.0:
        return True
    ok = ctx.arm.move_joints(_demo.HOME, _demo.joint_move_duration(q0, _demo.HOME))
    time.sleep(0.5)
    return bool(ok)


# -- R9 --------------------------------------------------------------------------

def test_r9(ctx):
    banner("R9")
    jerk_on = bool(R.JERK_ENABLED) or float(getattr(ctx.arm, "jerk", 0.0)) > 0.0
    print(f"  demo_robot.JERK_ENABLED = {R.JERK_ENABLED}, arm.jerk = {ctx.arm.jerk}, "
          f"config.JERK_STREAM_STOPS = {config.JERK_STREAM_STOPS}, "
          f"STUTTER_TYPE = {config.STUTTER_TYPE}")
    print(f"  CONTROL_RATE_HZ = {config.CONTROL_RATE_HZ}, ASYNC_SEND = {config.ASYNC_SEND}, "
          f"MIN_COMMAND_GAP_S = {config.MIN_COMMAND_GAP_S}, "
          f"STREAM_SPEED_GAIN = {config.STREAM_SPEED_GAIN}")
    print(f"  port {ctx.args.port if not ctx.args.mock else 'mock'}: opened (armik refuses a "
          f"port another process holds; sudo python3 scripts/diag_port.py tells who)")
    v = ("R9 LIKELY: the deliberate jerk is ON" if jerk_on else
         "R9 UNLIKELY: jerk off, the port is ours")
    print("  " + v)
    ctx.results["R9"] = v


# -- R5 --------------------------------------------------------------------------

def _stats(xs):
    a = np.asarray(xs) * 1000.0
    return (f"median {np.median(a):5.1f}  p95 {np.percentile(a, 95):6.1f}  max {a.max():6.1f} ms"
            if a.size else "n/a")


def test_r5(ctx):
    banner("R5")
    res = {}
    for name, fn in (("get_angles", ctx.arm.get_angles), ("get_coords", ctx.arm.get_coords)):
        ts = []
        for _ in range(LATENCY_CALLS):
            t = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t)
            time.sleep(0.02)
        slow = sum(1 for x in ts if x > SLOW_READ_S)
        res[name] = (ts, slow)
        print(f"  {name:10s} {_stats(ts)}   slower than {SLOW_READ_S:g} s: {slow}/{len(ts)}")
    slow = sum(s for _, s in res.values())
    p95 = max(float(np.percentile(ts, 95)) for ts, _ in res.values())
    if slow:
        v = f"R5 LIKELY: {slow} of {2 * LATENCY_CALLS} reads took > {SLOW_READ_S:g} s (lost replies)"
    elif p95 > 0.08:
        v = f"R5 POSSIBLE: reads are slow (p95 {p95 * 1000:.0f} ms) -- each leg reads a few times"
    else:
        v = f"R5 UNLIKELY: reads are quick and none got lost (p95 {p95 * 1000:.0f} ms)"
    print("  " + v)
    ctx.results["R5"] = v


# -- R1 settle test ------------------------------------------------------------------

def _settle(ctx, label):
    """Read the joints at SETTLE_READ_TIMES_S after the last streamed move; per-read
    error (max over joints) vs its last commanded setpoint."""
    ex = ctx.arm.last_execution
    if ex is None or not ex.q_cmd:
        return None
    target = np.asarray(ex.q_cmd[-1], dtype=float)
    t0 = time.monotonic()
    errs = []
    for ts in SETTLE_READ_TIMES_S:
        dt = t0 + ts - time.monotonic()
        if dt > 0:
            time.sleep(dt)
        q = np.asarray(ctx.arm.get_angles(), dtype=float)
        errs.append(q - target)
    errs = np.asarray(errs)
    cm = float(np.linalg.norm(_tip_cm(target + errs[-1]) - _tip_cm(target)))
    line = "  ".join(f"{t:4.2f}s {np.max(np.abs(e)):4.2f}" for t, e in zip(SETTLE_READ_TIMES_S, errs))
    worst = int(np.argmax(np.abs(errs[-1])))
    print(f"  {label:24s} max joint error (deg): {line}   -> after "
          f"{SETTLE_READ_TIMES_S[-1]:g} s J{worst + 1} {errs[-1][worst]:+.2f} deg = {cm:.2f} cm")
    return errs


def test_r1_settle(ctx):
    banner("R1")
    o = tuple(_demo.PICK_ORIENTATION_DEG)
    ax, ay = _demo.area_center()
    z = ctx.table_z + 12.0
    out = []
    go_home(ctx)
    # same point, reached from above and from below (backlash shows as a difference)
    for label, z0 in (("reached from above", z + 5.0), ("reached from below", z - 5.0)):
        if not ctx.arm.send_coords(ax, ay, z0, *o, speed=R.TRAVEL_SPEED_CM_S):
            print(f"  {label}: start refused ({ctx.arm.last_error})")
            continue
        time.sleep(0.5)
        if not ctx.arm.send_coords(ax, ay, z, *o, speed=R.TRAVEL_SPEED_CM_S):
            print(f"  {label}: leg refused ({ctx.arm.last_error})")
            continue
        e = _settle(ctx, label)
        if e is not None:
            out.append(e)
    # a sideways leg, like the demo's x / y legs
    if ctx.arm.send_coords(ax, ay - 8.0, z, *o, speed=R.TRAVEL_SPEED_CM_S):
        e = _settle(ctx, "after a sideways leg")
        if e is not None:
            out.append(e)
    go_home(ctx)
    if not out:
        ctx.results["R1-settle"] = "R1 settle test: nothing could be driven"
        return
    first = np.array([np.max(np.abs(e[0])) for e in out])
    last = np.array([np.max(np.abs(e[-1])) for e in out])
    if last.max() < 0.7:
        v = f"arrives (error after 3 s <= {last.max():.2f} deg)"
    elif np.all(last < 0.5 * first):
        v = (f"SLOW: {first.mean():.1f} deg behind when the stream ends, catches up to "
             f"{last.mean():.1f} deg -- the next leg starts before it has arrived")
    else:
        v = (f"STOPS SHORT / DROOPS: still {last.mean():.1f} deg off after 3 s "
             f"(at the end of the stream {first.mean():.1f})")
    if len(out) >= 2:
        diff = float(np.max(np.abs(out[0][-1] - out[1][-1])))
        v += f"; above vs below differ by {diff:.1f} deg" + (" (backlash)" if diff > 0.7 else "")
    print("  settle: " + v)
    ctx.results["R1-settle"] = "R1 settle: " + v


# -- R2 ------------------------------------------------------------------------------

def test_r2(ctx):
    banner("R2")
    o = tuple(_demo.PICK_ORIENTATION_DEG)
    ax, ay = _demo.area_center()
    z = ctx.table_z + 12.0
    go_home(ctx)
    if not ctx.arm.send_coords(ax, ay + RATE_LEG_CM / 2, z, *o, speed=R.TRAVEL_SPEED_CM_S):
        ctx.results["R2"] = f"R2: test leg refused ({ctx.arm.last_error})"
        print("  " + ctx.results["R2"])
        return
    time.sleep(1.0)
    rated = {}
    saved, saved_step = ctx.arm.control_rate_hz, config.MAX_STEP_MM
    demo_rate = R.TRAVEL_SPEED_CM_S * 10.0 / config.MAX_STEP_MM
    print(f"  (the demo itself: a straight leg sends one setpoint per MAX_STEP_MM = "
          f"{config.MAX_STEP_MM:g} mm, so at {R.TRAVEL_SPEED_CM_S:g} cm/s about "
          f"{min(demo_rate, config.CONTROL_RATE_HZ):.0f} a second)")
    try:
        config.MAX_STEP_MM = 0.5             # so the rate, not the step size, sets the count
        for hz in RATE_TEST_HZ:
            ctx.arm.control_rate_hz = float(hz)
            print(f"\n  -- {hz:g} instructions a second: along y and back --")
            for sign in (-1, 1):
                ok = ctx.arm.send_coords(ax, ay + sign * RATE_LEG_CM / 2, z, *o,
                                         speed=R.TRAVEL_SPEED_CM_S)
                ex = ctx.arm.last_execution
                if not ok or ex is None:
                    print(f"     refused: {ctx.arm.last_error}")
                    continue
                t = np.asarray(ex.t_cmd)
                g = np.diff(t) if t.size > 1 else np.zeros(1)
                print(f"     {ex.setpoints:3d} sends in {ex.duration_s:4.2f} s; gap between "
                      f"sends median {np.median(g) * 1000:5.1f} ms, max {g.max() * 1000:6.1f} "
                      f"ms; late ticks {ex.late_deadlines}, blocked sends {ex.blocked_sends}")
                time.sleep(0.6)
            rated[hz] = ctx.ask(f"{hz:g}/s: did that look smooth?")
    finally:
        ctx.arm.control_rate_hz, config.MAX_STEP_MM = saved, saved_step
    go_home(ctx)
    yes = [hz for hz, r in rated.items() if r is True]
    no = [hz for hz, r in rated.items() if r is False]
    if not yes and not no:
        v = "R2 WATCH THE ARM: no rating given -- the numbers above show the send timing"
    elif no and yes and max(yes) < min(no):
        v = f"R2 LIKELY: smooth at {yes}/s, stutters at {no}/s -- too many instructions"
    elif no and not yes:
        v = "R2 UNLIKELY: it stuttered at every rate -- the count of instructions isn't it"
    elif yes and not no:
        v = "R2 UNLIKELY: a single leg is smooth at every rate"
    else:
        v = f"R2 UNCLEAR: smooth at {yes}/s, not at {no}/s"
    print("  " + v)
    ctx.results["R2"] = v


# -- R10 ------------------------------------------------------------------------------

def _descend(ctx, x, y, z, o, v, profile):
    """One descent at v cm/s, timed by armik (minjerk) or demo_robot.retime."""
    if profile == "minjerk":
        return ctx.arm.send_coords(x, y, z, *o, speed=v)
    plan = ctx.arm.plan_coords(x, y, z, *o, speed=v)
    if not plan.ok:
        ctx.arm.last_error = plan.error
        return False
    ex = ctx.arm._execute(R.retime(plan, v))
    ctx.arm.last_execution = ex
    return ex.ok


def test_r10(ctx):
    banner("R10")
    o = tuple(_demo.PICK_ORIENTATION_DEG)
    ax, ay = _demo.area_center()
    z_low = ctx.table_z + ctx.args.air_cm + 4.0
    z_high = z_low + SLOW_TEST_DROP_CM
    go_home(ctx)
    rated = {}
    for v in SLOW_TEST_SPEEDS_CM_S:
        for profile in ("minjerk", "trapezoid"):
            if not ctx.arm.send_coords(ax, ay, z_high, *o, speed=R.TRAVEL_SPEED_CM_S):
                print(f"  start refused: {ctx.arm.last_error}")
                return
            time.sleep(0.6)
            q0 = np.asarray(ctx.arm.get_angles(), dtype=float)
            ok = _descend(ctx, ax, ay, z_low, o, v, profile)
            ex = ctx.arm.last_execution
            if not ok or ex is None or not ex.q_cmd:
                print(f"  {v:g} cm/s {profile}: refused ({ctx.arm.last_error})")
                continue
            q = np.vstack([q0[None, :], np.asarray(ex.q_cmd, dtype=float)])
            t = np.concatenate([[0.0], np.asarray(ex.t_cmd, dtype=float)])
            f = speed_fields(q, t)
            slow = int(np.sum(f <= SLOW_FIELD))
            print(f"  {v:4.1f} cm/s {profile:9s}: {ex.duration_s:4.2f} s, {len(f):3d} sends, speed "
                  f"field median {np.median(f):4.0f} max {f.max():4.0f}, crawling "
                  f"{slow}/{len(f)} ({slow / len(f):.0%})")
            rated[(v, profile)] = ctx.ask(f"{v:g} cm/s, {profile}: smooth?")
            time.sleep(0.4)
    go_home(ctx)
    lines = []
    for profile in ("minjerk", "trapezoid"):
        good = [v for (v, p), r in rated.items() if p == profile and r is True]
        bad = [v for (v, p), r in rated.items() if p == profile and r is False]
        if good or bad:
            lines.append(f"{profile}: smooth at {good or '-'} cm/s, jittery at {bad or '-'}")
    if not lines:
        v = "R10 WATCH THE ARM: no rating given -- compare the crawling counts above"
    else:
        tg = sum(1 for (v_, p), r in rated.items() if p == "trapezoid" and r)
        mg = sum(1 for (v_, p), r in rated.items() if p == "minjerk" and r)
        v = ("R10 " + ("LIKELY (constant speed helps): " if tg > mg else "") + "; ".join(lines))
    print("  " + v)
    ctx.results["R10"] = v


# -- transfer runs (R1 trust-the-plan, R3, R4, R6, R7, R8) ---------------------------------

def _route_axis_to(rule):
    """A replacement for RobotRunner._axis_to that never chooses: always the
    same order of legs. rule: 'yx', 'xy' or 'u' (x out to U_TRANSIT_X_CM, y, x)."""
    original = R.RobotRunner._axis_to

    def axis_to(self, x, y, z_min, orient):
        tip = self.arm.get_coords()
        z = max(float(tip[2]), z_min)
        if z - z_min < R.MIN_LEG_CM:
            z = z_min
        if float(tip[2]) < z - 0.3:
            if not self._up(z, orient):
                return False
            tip = self.arm.get_coords()
        if rule == "yx":
            pts = [(tip[0], y, z), (x, y, z)]
        elif rule == "xy":
            pts = [(x, tip[1], z), (x, y, z)]
        else:
            xt = R.U_TRANSIT_X_CM
            pts = [(xt, tip[1], z), (xt, y, z), (x, y, z)]
        start = tuple(float(v) for v in tip[:3])
        ors = self._leg_orients([start] + pts, tuple(float(v) for v in tip[3:6]), orient)
        if not self._legs_ok([start] + pts, ors):
            self._say(f"route rule '{rule}' cannot be followed here -- the normal choice")
            return original(self, x, y, z_min, orient)
        self._say(f"route rule '{rule}'")
        for p, o in zip(pts, ors):
            if not self._leg(*p, o, f"rule {rule} to ({p[0]:.1f}, {p[1]:.1f})"):
                return False
        return True
    return axis_to


class Trace:
    """Counts the route decisions of RobotRunner (R3)."""

    def __init__(self):
        self.checked = self.refused = self.refused_live = 0
        self.u_paths = self.diagonals = 0
        self.notes = []

    def install(self, runner):
        tr = self
        legs_cost, u_legs, across, say = (runner._legs_cost, runner._u_legs, runner._across,
                                          runner._say)

        def _legs_cost(points, orients):
            cost = legs_cost(points, orients)
            tr.checked += 1
            if cost is None:
                tr.refused += 1
                if runner._tape_step is None:
                    tr.refused_live += 1
            return cost

        def _u(*a, **k):
            tr.u_paths += 1
            return u_legs(*a, **k)

        def _across(*a, **k):
            tr.diagonals += 1
            return across(*a, **k)

        def _say(text):
            tr.notes.append(("rehearsal" if runner._tape_step is not None else "live") + ": " + text)
            return say(text)
        runner._legs_cost, runner._u_legs, runner._across, runner._say = (_legs_cost, _u, _across,
                                                                          _say)


def _transfers(ctx):
    """The made-up exchange: robot cube -> Exchange Area; participant cube from
    the area -> put-away slot 1 (next turn the robot's: no HOME); robot cube 2 ->
    area, the last turn (HOME after)."""
    tz = ctx.table_z + ctx.args.air_cm
    cz = tz + V.CUBE_SIDE_CM / 2.0
    ax, ay = _demo.area_center()
    sx, sy = _demo.HUMAN_PUTAWAY_CM[min(PUTAWAY_SLOT, len(_demo.HUMAN_PUTAWAY_CM) - 1)]
    (r1x, r1y), (r2x, r2y) = ROBOT_CUBE_CM[0], ROBOT_CUBE_CM[1]
    out = [dict(name="robot cube -> area", center=(r1x, r1y, cz), dest=("table", ax, ay),
                side="robot", next_robot=False, last=False, next_center=None),
           dict(name="participant cube -> put-away", center=(ax, ay, cz), dest=("table", sx, sy),
                side="human", next_robot=True, last=False, next_center=(r2x, r2y, cz)),
           dict(name="robot cube 2 -> area", center=(r2x, r2y, cz), dest=("table", ax, ay),
                side="robot", next_robot=False, last=True, next_center=None)]
    return out[:ctx.args.transfers], tz


def run_variant(ctx, name, desc, pairs=(), trust_plan=False, runner_cls=None, transfers=None,
                hold_of=lambda: R.PHASE_DELAY_S, before=None):
    """One run of the made-up transfers with `pairs` overridden; returns the
    summary. runner_cls / transfers (list, table z) / before(runner): another
    profile's runner (default RobotRunner and _transfers)."""
    print(f"\n  ---- variant '{name}': {desc} ----")
    go_home(ctx)
    transfers, tz = transfers if transfers is not None else _transfers(ctx)
    runner_cls = runner_cls or (lambda arm, conn: R.RobotRunner(arm, conn))
    conn, arm = ctx.conn, ctx.arm
    trace = Trace()
    t_wall = time.monotonic()
    runner = None
    log_path = None
    with overrides(list(pairs)):
        hold = hold_of()                          # (the variant's own breath, for the analysis)
        try:
            runner = runner_cls(arm, conn)
            runner.start_motion_log(f"diag_{name}")
            log_path = runner._mlog.name
            if hasattr(runner, "_u_legs"):
                trace.install(runner)
            if before is not None:
                before(runner)
            if not ctx.args.gripper:
                def grasp():
                    runner.holding = True
                    return True

                def release():
                    runner.holding = False
                    return True
                runner._grasp, runner._release = grasp, release
                runner._grip = lambda deg: True
                runner._grip_check = lambda deg: True
            if trust_plan:
                _install_trust_plan(runner, arm, conn)
            for tr in transfers:
                runner.next_turn_is_robot, runner.is_last_turn = tr["next_robot"], tr["last"]
                runner.transfer_side, runner.next_cube_center = tr["side"], tr["next_center"]
                print(f"  [{name}] {tr['name']}")
                if tr.get("rest_first") and not runner.at_rest:
                    runner.start_rest(tz)
                    runner.join()
                err = runner.start_transfer(tr["center"], 0.0, tr["dest"], tz)
                if err:
                    print(f"  [{name}] refused: {err}")
                    break
                runner.join()
                if runner.status not in ("DONE", "HOLDING"):
                    print(f"  [{name}] stopped: {runner.status} {runner.message}")
                    break
        finally:
            if runner is not None:
                runner.close_motion_log()
            _patched_instance_attrs((arm, "_execute"), (arm, "_plan"), (arm, "_plan_path"),
                                    (conn, "get_angles"), (conn, "get_gripper_value"))
    wall = time.monotonic() - t_wall
    recs = load_log(log_path) if log_path else []
    rows, s = analyze(recs, hold) if recs else ([], None)
    if s is None:
        print("  nothing was streamed")
        return None
    if ctx.args.verbose:
        print_rows(rows)
    print_summary(s, label=f"[{name}] ")
    print(f"  routes checked {trace.checked}, refused {trace.refused} "
          f"({trace.refused_live} of them live), U paths {trace.u_paths}, "
          f"one-diagonal fallbacks {trace.diagonals}; total time {wall:.1f} s")
    rating = ctx.ask(f"'{name}': did that look smooth, without wiggles?")
    ctx.variants[name] = (s, rating, wall, trace)
    go_home(ctx)
    return s


def _install_trust_plan(runner, arm, conn):
    """Between legs, 'where is the arm?' answers with the last COMMANDED pose
    instead of reading the arm, so nothing ever sees the droop and corrects it."""
    state = {"q": None, "inside": 0}
    execute, read = arm._execute, conn.get_angles

    def _execute(plan):
        state["inside"] += 1
        try:
            ex = execute(plan)
        finally:
            state["inside"] -= 1
        state["q"] = list(ex.q_cmd[-1]) if ex.ok and ex.q_cmd else None
        return ex

    def get_angles(*a, **k):
        if state["q"] is not None and state["inside"] == 0:
            return [float(v) for v in state["q"]]
        return read(*a, **k)

    arm._execute, conn.get_angles = _execute, get_angles


def _cmp(base, other):
    return (f"wiggles {base['backtracks']} -> {other['backtracks']}, tiny moves "
            f"{base['micro']} -> {other['micro']}, unexplained stops {base['gap_extra_s']:.1f} -> "
            f"{other['gap_extra_s']:.1f} s, live moves {base['live']} -> {other['live']}")


def _better(base, other):
    return (other["backtracks"] < base["backtracks"]
            or other["gap_extra_s"] < 0.7 * base["gap_extra_s"])


def _rating_note(ctx, name):
    r = ctx.variants.get(name, (None, None))[1]
    return "" if r is None else f" (you: {'smooth' if r else 'NOT smooth'})"


def test_transfers(ctx, only):
    base = run_variant(ctx, "baseline", "demo_robot.py as it is")
    if base is None:
        return
    if "R10" in only:
        s = run_variant(ctx, "old", "the old timing: min-jerk legs, 6 / 3 cm/s, hover stop, "
                        "0.3 s breaths, tolerance 2", [(R, a, v) for a, v in OLD_DIALS])
        if s:
            v = (f"old -> new: crawling setpoints {s['slow']}/{s['sent']} -> "
                 f"{base['slow']}/{base['sent']}, " + _cmp(s, base)
                 + f", time {ctx.variants['old'][2]:.0f} -> {ctx.variants['baseline'][2]:.0f} s"
                 + _rating_note(ctx, "old") + " vs" + (_rating_note(ctx, "baseline") or " -"))
            ctx.results["R10-transfers"] = "R10 transfers: " + v
            print("  " + v)
    banner("R7")
    verdict_r7_from_log(base)
    banner("R3")
    tr = ctx.variants["baseline"][3]
    for n in tr.notes:
        print(f"    {n}")
    v = verdict_r3_from_log(base)
    if tr.refused_live:
        v += f"; {tr.refused_live} routes were refused live (decided mid-transfer)"
    ctx.results["R3"] = v

    if "R1" in only:
        banner("R1")
        s = run_variant(ctx, "trust_plan", "next leg starts at the last COMMANDED pose",
                        trust_plan=True)
        s2 = run_variant(ctx, "tol2", "PREPLAN_TOL_DEG 2 (the old, strict tolerance)",
                         [(R, "PREPLAN_TOL_DEG", 2.0)])
        lines = [verdict_r1_from_log(base)]
        if s:
            lines.append(("CONFIRMED by 'trust the plan': " if _better(base, s) else
                          "'trust the plan' did not help: ") + _cmp(base, s)
                         + _rating_note(ctx, "trust_plan"))
        if s2:
            lines.append(f"tolerance {R.PREPLAN_TOL_DEG:g} -> 2 deg: " + _cmp(base, s2)
                         + _rating_note(ctx, "tol2"))
        ctx.results["R1"] = " | ".join(lines)
        print("  " + ctx.results["R1"])
    if "R6" in only:
        banner("R6")
        s = run_variant(ctx, "all_live", "PREPLAN_ENABLED False: every leg decided on the spot",
                        [(R, "PREPLAN_ENABLED", False)])
        if s:
            v = (f"R6: unexplained stop time {base['gap_extra_s']:.1f} s planned ahead vs "
                 f"{s['gap_extra_s']:.1f} s all live (longest {s['gap_extra_max']:.2f} s)")
            v += (" -- thinking costs real time" if s["gap_extra_s"] > base["gap_extra_s"] + 1.0
                  else " -- thinking is not the big cost")
            ctx.results["R6"] = v
            print("  " + v)
    if "R7" in only:
        s = run_variant(ctx, "no_breaths", "PHASE_DELAY_S 0: no breath at the corners",
                        [(R, "PHASE_DELAY_S", 0.0)])
        v = verdict_r7_from_log(base)
        if s:
            v += (f"; with no breaths: unexplained {s['gap_extra_s']:.1f} s in "
                  f"{s['gap_extra_n']} stops" + _rating_note(ctx, "no_breaths"))
        ctx.results["R7"] = v
    if "R8" in only:
        banner("R8")
        s = run_variant(ctx, "no_twist", "ALIGN_YAW False: the wrist never twists",
                        [(_demo, "ALIGN_YAW", False)])
        rb, rn = ctx.variants["baseline"][1], ctx.variants.get("no_twist", (0, None))[1]
        if rb is False and rn is True:
            v = "R8 LIKELY: without the wrist twist it looked fine"
        elif rb is None or rn is None:
            v = "R8 WATCH THE ARM: did the sideways look go away without the twist?"
        else:
            v = "R8 UNLIKELY: the wrist twist makes no visible difference"
        if s:
            v += " (" + _cmp(base, s) + ")"
        ctx.results["R8"] = v
        print("  " + v)
    if "R11" in only:
        banner("R11")
        s1 = run_variant(ctx, "whole_limit", "LEG_SPEED_LIMIT 'whole' (the old: the whole leg slow)",
                         [(R, "LEG_SPEED_LIMIT", "whole")])
        s2 = run_variant(ctx, "far_corner", "ROUTE_CHOICE 'far_corner' (the old corner rule)",
                         [(R, "ROUTE_CHOICE", "far_corner")])
        bw = ctx.variants["baseline"][2]
        parts = []
        for nm, sv in (("whole_limit", s1), ("far_corner", s2)):
            if sv:
                parts.append(f"{nm}: {ctx.variants[nm][2]:.0f} s vs {bw:.0f} s now"
                             + _rating_note(ctx, nm))
        ctx.results["R11"] = "R11 " + "; ".join(parts) + _rating_note(ctx, "baseline")
        print("  " + ctx.results["R11"])
    if "R4" in only:
        banner("R4")
        rule = ctx.args.route
        s = run_variant(ctx, f"route_{rule}", f"fixed route rule '{rule}' for every traverse",
                        [(R.RobotRunner, "_axis_to", _route_axis_to(rule))])
        if s:
            v = (f"R4 rule '{rule}': " + ("HELPS -- " if _better(base, s) else "no clear gain -- ")
                 + _cmp(base, s) + f", moves {base['moves']} -> {s['moves']}"
                 + _rating_note(ctx, f"route_{rule}"))
            ctx.results["R4"] = v
            print("  " + v)


# =============================================================================
# MAIN
# =============================================================================

ALL = ("R9", "R5", "R1", "R2", "R10", "R12", "R3", "R4", "R6", "R7", "R8", "R11")


# -- R12 ------------------------------------------------------------------------------

def _gap_stats(ex):
    t = np.asarray(ex.t_cmd, dtype=float)
    g = np.diff(t)
    if g.size == 0:
        return 0.0, 0
    nominal = float(np.median(g))
    bursts = int(np.sum(g < 0.4 * nominal))          # setpoints sent right behind another
    return float(g.max() - nominal), bursts


def background_planning_test(ctx, runner, results_key="R12", move_s=4.0):
    """The same joint move with no planner, a planning thread and a planning
    process busy at the same time; send-gap statistics of each."""
    banner(results_key)
    q_a = np.asarray(_demo.HOME, dtype=float)
    q_b = q_a + np.array([25.0, -15.0, 15.0, 20.0, 0.0, 25.0])
    job = {"turn": 0, "cid": _demo.ROBOT_CUBE_IDS[0], "center": (ROBOT_CUBE_CM[0][0],
           ROBOT_CUBE_CM[0][1], ctx.table_z + ctx.args.air_cm + V.CUBE_SIDE_CM / 2.0),
           "yaw": 0.0, "dest": ("table",) + _demo.area_center(),
           "table_z": ctx.table_z + ctx.args.air_cm, "next_turn_is_robot": False,
           "is_last_turn": False, "transfer_side": "robot", "next_cube_center": None,
           "q_arm": tuple(_demo.HOME), "at_rest": True, "source": "diag"}
    rows = []
    for mode in ("none", "thread", "process"):
        go_home(ctx)
        pa = None
        if mode != "none":
            with overrides([(_demo, "PLAN_IN_PROCESS", mode == "process")]):
                pa = _demo.PlanAhead(runner)
            time.sleep(4.0 if mode == "process" else 0.5)      # (the process imports first)
            for _ in range(4):
                pa.submit(dict(job), replace=True)
            time.sleep(0.2)
        ok = ctx.arm.move_joints(q_b, move_s)
        ex = ctx.arm.last_execution
        extra, bursts = _gap_stats(ex) if ok and ex is not None else (float("nan"), -1)
        rows.append((mode, extra, bursts, ex.late_deadlines if ex else -1))
        print(f"  planner {mode:8s}: longest extra gap {extra * 1000:6.1f} ms, back-to-back "
              f"sends {bursts}, late ticks {rows[-1][3]}")
        if pa is not None:
            pa.close()
        ctx.arm.move_joints(q_a, move_s)
    base = rows[0][1]
    worst = {m: e for m, e, _, _ in rows}
    v = (f"{results_key}: extra send gap none {base * 1000:.0f} ms, thread "
         f"{worst['thread'] * 1000:.0f} ms, process {worst['process'] * 1000:.0f} ms")
    v += (" -- the process keeps the stream on time" if worst["process"] < 0.5 * max(worst["thread"], 1e-3)
          or worst["process"] < base + 0.02 else " -- the process also disturbs the stream: "
          "consider _demo.PLAN_NEXT_IN_BACKGROUND = False")
    print("  " + v)
    ctx.results[results_key] = v


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analyze", nargs="*", metavar="LOG", default=None,
                    help="only read motion logs (default: the newest demo_robot log)")
    ap.add_argument("--port", default=config.DEFAULT_PORT)
    ap.add_argument("--mock", action="store_true", help="simulated arm")
    ap.add_argument("--yes", action="store_true", help="no safety prompt, no smooth? questions")
    ap.add_argument("--only", default=",".join(ALL),
                    help=f"comma list of reasons to test (default all: {','.join(ALL)})")
    ap.add_argument("--route", choices=("yx", "xy", "u"), default="yx",
                    help="R4's fixed route rule (default yx: along y first, then x)")
    ap.add_argument("--air-cm", type=float, default=AIR_CM,
                    help="raise every cube / place height this much (default %(default)s)")
    ap.add_argument("--transfers", type=int, default=3, choices=(1, 2, 3),
                    help="made-up transfers per variant (default 3)")
    ap.add_argument("--gripper", action="store_true", help="really open / close the gripper")
    ap.add_argument("--verbose", action="store_true", help="print every move of every variant")
    args = ap.parse_args()

    if args.analyze is not None:
        return run_analyze(args.analyze)

    only = {s.strip().upper() for s in args.only.split(",") if s.strip()}
    calib = V.load_base_calib()
    ctx = Ctx(args)
    ctx.table_z = V.table_z(calib)
    print(f"table z {ctx.table_z:.1f} cm; everything raised {args.air_cm:g} cm; "
          f"gripper {'used' if args.gripper else 'not used'}; testing {', '.join(sorted(only))}")
    if not args.yes and not args.mock:
        print("\nThe arm will move: HOME, short test legs over the Exchange Area, and up to\n"
              f"ten runs of the robot profile's transfers in the air. Keep the area clear.")
        try:
            input("Press Enter to start (Ctrl-C to abort) ")
        except (EOFError, KeyboardInterrupt):
            return 1

    try:
        ctx.conn = _demo.AbortableConnection("mock" if args.mock else args.port, mock=args.mock)
    except ArmError as exc:
        print(f"could not open the port: {exc}\n  -> R9: something else holds it? "
              f"run scripts/take_arm.sh / sudo python3 scripts/diag_port.py")
        return 1
    ctx.arm = Arm(connection=ctx.conn)
    ctx.arm.set_single_joint(0)
    R.setup_arm(ctx.arm)
    try:
        if "R9" in only:
            test_r9(ctx)
        if "R5" in only:
            test_r5(ctx)
        if "R1" in only:
            test_r1_settle(ctx)
        if "R2" in only:
            test_r2(ctx)
        if "R10" in only:
            test_r10(ctx)
        if "R12" in only:
            background_planning_test(ctx, R.RobotRunner(ctx.arm, ctx.conn))
        if only & {"R1", "R3", "R4", "R6", "R7", "R8", "R10", "R11"}:
            test_transfers(ctx, only)
    except KeyboardInterrupt:
        print("\ninterrupted")
        ctx.conn.abort.set()
    finally:
        try:
            ctx.conn.abort.clear()
            go_home(ctx)
        except Exception as exc:                       # noqa: BLE001 -- best effort
            print(f"(going HOME failed: {exc})")
        ctx.arm.close()

    print("\n" + "#" * 78 + "\nSUMMARY\n" + "#" * 78)
    for rid in ("R9", "R5", "R1-settle", "R1", "R2", "R10", "R10-transfers", "R12", "R3", "R4",
                "R6", "R7", "R8", "R11"):
        if rid in ctx.results:
            print(f"- {ctx.results[rid]}")
    if ctx.variants:
        print("\n  variant          moves  live  wiggles  tiny  unexplained stops   time  crawl  sat  looked")
        for name, (s, rating, wall, _) in ctx.variants.items():
            look = "-" if rating is None else ("smooth" if rating else "NOT smooth")
            print(f"  {name:16s} {s['moves']:5d} {s['live']:5d} {s['backtracks']:8d} "
                  f"{s['micro']:5d} {s['gap_extra_s']:8.1f} s ({s['gap_extra_n']:2d})  "
                  f"{wall:5.1f}s {s['slow'] / max(s['sent'], 1):5.0%} {s['sat']:4d}  {look}")
    if args.mock:
        print("\n(mock: the simulated arm tracks perfectly, so R1 / R2 / R5 show nothing here)")
    return 0


if __name__ == "__main__":
    _sys.exit(main())
