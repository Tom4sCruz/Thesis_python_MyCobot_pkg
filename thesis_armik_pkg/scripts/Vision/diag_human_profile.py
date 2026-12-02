#!/usr/bin/env python3
"""
HUMAN-PROFILE DIAGNOSTIC -- is demo_human.py smooth, and how fast can it go?
===========================================================================

The human profile's twin of diag_robot_profile.py (whose helpers it uses).
Five tests, each explained in plain words when it runs, then a summary:

  H1  how fast the motors really go (sets the speed cap of BOTH profiles)
  H2  crawling / saturated instructions in a demo_human motion log (offline)
  H3  the made-up transfers (no camera, in the air) with the old dials and
      the new ones, the speed cap off, coarser waypoints, the slow put-away
  H4  planning ahead while moving: does the stream stay on time?
  H5  a cube behind and to the left (-x, +y): does the body turn reach it?

    python3 scripts/Vision/diag_human_profile.py --analyze              # newest demo_human log
    python3 scripts/Vision/diag_human_profile.py --mock --yes           # flow check
    python3 scripts/Vision/diag_human_profile.py --port socket://192.168.50.2:9000
    python3 scripts/Vision/diag_human_profile.py --port ... --only H1   # just the motor speed

On the real arm it asks "did that look smooth? [y/n]" after each run. Paste the
SUMMARY back.
"""

from __future__ import annotations

import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
if _HERE not in _sys.path:
    _sys.path.insert(0, _HERE)

import argparse
import glob
import time

import numpy as np

import diag_robot_profile as D               # (imports _demo, demo_robot, _vision)
import demo_human as H
from diag_robot_profile import _demo, V, config, ArmError, Arm


# =============================================================================
# CONSTANTS
# =============================================================================

ROBOT_CUBES_CM = [(12.0, 18.0), (-4.0, 20.0)]   # the 2nd sits at -x, +y (H5)
SPEED_TEST_JOINTS = (0, 3, 5)                  # J1, J4, J6 (light, safe swings)
SPEED_TEST_FIELDS = (100, 50, 25)
SPEED_TEST_SWING_DEG = 40.0
OLD_DIALS = (("CRUISE_SPEED_CM_S", 12.0), ("RETURN_SPEED_DPS", 40.0),
             ("PUTAWAY_RETURN_SPEED_DPS", 25.0), ("PUTAWAY_RETURN_EASE_OUT", 5.0),
             ("PUTAWAY_HEAD_SWING_SPEED_DPS", 30.0), ("HEAD_SWING_SPEED_DPS", 50.0),
             ("APPROACH_SPEED_CM_S", 2.0), ("LINE_SPEED_CM_S", 4.0), ("LOOK_MIN_S", 1.0),
             ("LOOK_SKIP_DEG", 0.5), ("REST_MIN_S", 2.0), ("HW_SPEED_CAP", False),
             ("CRAWL_FIELD", 0), ("LOOK_WRIST_MAX_BEARING_DEG", 360.0))   # demo_human before

D.EXPLAIN.update({
    "H1": ("How fast can the motors really go?",
           "We tell the robot a number from 1 to 100 for 'how fast'. We guessed that 100\n"
           "means 120 degrees a second, but never measured it. If we guessed too low,\n"
           "the robot moves slower than it could; too high, and we ask for speeds it\n"
           "can't do, so it falls behind and catches up -- a stutter.",
           "Swing one light joint at a time (base, wrist, hand) at 100, 50 and 25 and\n"
           "time it by asking where it is many times a second."),
    "H2": ("Too slow and too fast instructions",
           "Instructions that are too slow make the motors move in little jumps;\n"
           "instructions faster than the motors can go make them fall behind.",
           "Count both kinds in every move of a demo_human run."),
    "H3": ("The old settings vs the new ones",
           "We changed the speeds, made very small moves quicker, and stopped asking\n"
           "for more speed than the motors have. Does it look better -- and is it\n"
           "faster?",
           "Run the same made-up transfers (in the air, no camera) with the old and\n"
           "the new settings, with the speed limit off, with fewer waypoints, and with\n"
           "the old slow return from the put-away slot. You say which looked smooth."),
    "H4": ("Planning ahead while moving makes it stutter",
           "Planning the next move while still moving is like doing homework while\n"
           "talking: if both use the same brain, the talking gets choppy.",
           "Drive the same long move with nothing planning, with the planner in the\n"
           "same program, and in its own program (the default); compare the gaps\n"
           "between instructions."),
    "H5": ("A cube behind and to the left",
           "To look at something behind you, you turn your body, not only your head.\n"
           "The robot used to twist only its wrist, and then it couldn't reach the cube.",
           "Plan the look and the reach for a cube at (-4, 20) the old way (wrist only)\n"
           "and the new way (the base turns too)."),
})


# =============================================================================
# H1 -- motor speed
# =============================================================================

def _time_swing(ctx, j, q_start, field):
    """deg/s of joint j swinging SPEED_TEST_SWING_DEG at speed field `field`
    (one firmware command; the arm is polled), from the 10% to the 90% point."""
    target = np.array(q_start, dtype=float)
    target[j] += SPEED_TEST_SWING_DEG
    ctx.arm.move_joints(q_start, 1.5)
    time.sleep(0.6)
    a0 = float(ctx.arm.get_angles()[j])
    dps_cmd = field / 100.0 * config.DEG_PER_S_AT_SPEED_100
    t0 = time.monotonic()
    ctx.conn.send_angles(list(target), dps_cmd)
    samples = []
    while time.monotonic() - t0 < 6.0:
        a = float(ctx.arm.get_angles()[j])
        samples.append((time.monotonic() - t0, a))
        if abs(a - target[j]) < 1.0:
            break
    ts = np.array([s[0] for s in samples])
    frac = (np.array([s[1] for s in samples]) - a0) / max(target[j] - a0, 1e-6)
    if len(ts) < 3 or frac.max() < 0.9:
        return None, len(samples)
    t10, t90 = np.interp(0.1, frac, ts), np.interp(0.9, frac, ts)
    if t90 - t10 < 1e-3:
        return float("inf"), len(samples)
    return 0.8 * (target[j] - a0) / (t90 - t10), len(samples)


def test_h1(ctx):
    D.banner("H1")
    q0 = np.asarray(_demo.HOME, dtype=float)
    meas = {}
    for j in SPEED_TEST_JOINTS:
        q_start = q0.copy()
        q_start[j] -= SPEED_TEST_SWING_DEG / 2.0
        for field in SPEED_TEST_FIELDS:
            v, n = _time_swing(ctx, j, q_start, field)
            meas[(j, field)] = v
            asked = field / 100.0 * config.DEG_PER_S_AT_SPEED_100
            print(f"  J{j + 1} at speed {field:3d} (armik thinks {asked:5.1f} deg/s): "
                  + ("did not arrive" if v is None else f"{v:6.1f} deg/s") + f"   ({n} reads)")
    D.go_home(ctx)
    at100 = [v for (j, f), v in meas.items() if f == 100 and v is not None and np.isfinite(v)]
    if not at100:
        v = "H1: no usable measurement (mock: the simulated arm moves instantly)"
    else:
        best = float(np.median(at100))
        ratio = best / config.DEG_PER_S_AT_SPEED_100
        v = (f"H1: at speed 100 the joints do about {best:.0f} deg/s (armik assumes "
             f"{config.DEG_PER_S_AT_SPEED_100:g}). ")
        if abs(ratio - 1.0) > 0.15:
            v += (f"Setting config.DEG_PER_S_AT_SPEED_100 = {best:.0f} would make the speed cap "
                  f"{best / config.STREAM_SPEED_GAIN:.0f} deg/s instead of "
                  f"{config.DEG_PER_S_AT_SPEED_100 / config.STREAM_SPEED_GAIN:.0f} -- both "
                  f"profiles " + ("faster" if ratio > 1 else "slower, but no longer asking too much"))
        else:
            v += "That matches -- the cap is right."
    print("  " + v)
    ctx.results["H1"] = v


# =============================================================================
# H2 -- offline log analysis
# =============================================================================

def run_analyze(paths):
    if not paths:
        found = sorted(glob.glob(_os.path.join(_demo.LOG_DIR, "demo_human_*.jsonl")),
                       key=_os.path.getmtime)
        found = [p for p in found if _os.path.getsize(p) > 0]
        if not found:
            print(f"no demo_human_*.jsonl logs in {_demo.LOG_DIR}")
            return 1
        paths = [found[-1]]
    D.banner("H2")
    for p in paths:
        recs = D.load_log(p)
        print(f"\n### {p}  ({len(recs)} moves)")
        if not recs:
            continue
        rows, s = D.analyze(recs, hold=0.0)
        print(f"  {'step':14s} {'source':10s} {'dur':>6s} {'sent':>5s} {'crawl':>6s} {'sat':>4s}")
        for r in rows:
            flag = "  <-- falls behind" if r["sat"] else ("  <-- crawls" if r["slow"] > r["sent"] / 3
                                                         else "")
            print(f"  {r['step']:14s} {r['source']:10s} {r['dur']:6.2f} {r['sent']:5d} "
                  f"{r['slow']:6d} {r['sat']:4d}{flag}")
        D.print_summary(s)
    return 0


# =============================================================================
# H3 -- variants on the made-up transfers
# =============================================================================

def _transfers(ctx):
    tz = ctx.table_z + ctx.args.air_cm
    cz = tz + V.CUBE_SIDE_CM / 2.0
    ax, ay = _demo.area_center()
    sx, sy = _demo.HUMAN_PUTAWAY_CM[0]
    (r1x, r1y), (r2x, r2y) = ROBOT_CUBES_CM
    out = [dict(name="robot cube -> area", center=(r1x, r1y, cz), dest=("table", ax, ay),
                side="robot", next_robot=False, last=False, next_center=None, rest_first=True),
           dict(name="participant cube -> slot 1", center=(ax, ay, cz), dest=("table", sx, sy),
                side="human", next_robot=True, last=False, next_center=(r2x, r2y, cz)),
           dict(name="robot cube at -x, +y -> area (last: nod)", center=(r2x, r2y, cz),
                dest=("table", ax, ay), side="robot", next_robot=False, last=True,
                next_center=None)]
    return out[:ctx.args.transfers], tz


def _human(arm, conn):
    return H.HumanRunner(arm, conn)


def test_h3(ctx):
    D.banner("H3")
    tr = _transfers(ctx)
    kw = dict(runner_cls=_human, transfers=tr, hold_of=lambda: 0.0)
    variants = [("baseline", "demo_human.py as it is", []),
                ("old", "the old dials (slower, no speed cap, 1 s looks, wrist-only look)",
                 [(H, a, v) for a, v in OLD_DIALS]),
                ("no_cap", "HW_SPEED_CAP False: may ask for more speed than the motors have",
                 [(H, "HW_SPEED_CAP", False)]),
                ("step_1cm", "PATH_STEP_CM 1.0: about half the waypoints on an arc",
                 [(H, "PATH_STEP_CM", 1.0), (H, "PATH_MIN_WAYPOINTS", 50)]),
                ("slow_putaway", "the old slow return from the put-away slot (25 deg/s)",
                 [(H, "PUTAWAY_RETURN_SPEED_DPS", 25.0), (H, "PUTAWAY_RETURN_EASE_OUT", 5.0),
                  (H, "PUTAWAY_HEAD_SWING_SPEED_DPS", 30.0)])]
    for name, desc, pairs in variants:
        if ctx.args.variants and name not in ctx.args.variants and name != "baseline":
            continue
        D.run_variant(ctx, name, desc, pairs, **kw)
    base = ctx.variants.get("baseline")
    lines = []
    for name, (s, rating, wall, _) in ctx.variants.items():
        if name == "baseline" or base is None:
            continue
        lines.append(f"{name}: {wall:.0f} s, saturated {s['sat']}, crawling {s['slow']}"
                     + D._rating_note(ctx, name))
    if base is not None:
        b = base[0]
        ctx.results["H3"] = (f"H3 baseline: {base[2]:.0f} s, saturated {b['sat']}, crawling "
                             f"{b['slow']}" + D._rating_note(ctx, "baseline") + " | "
                             + " | ".join(lines))
        print("  " + ctx.results["H3"])


# =============================================================================
# H5 -- the cube behind and to the left
# =============================================================================

def test_h5(ctx):
    D.banner("H5")
    conn = _demo.AbortableConnection("mock", mock=True, quiet_mock=True)
    arm = Arm(connection=conn)
    r = H.HumanRunner(arm, conn)
    tz = ctx.table_z
    r.table_z = tz
    cube = (ROBOT_CUBES_CM[1][0], ROBOT_CUBES_CM[1][1], tz + V.CUBE_SIDE_CM / 2.0)
    out = {}
    for name, lim in (("wrist only (old)", 360.0), ("body turns (new)", H.LOOK_WRIST_MAX_BEARING_DEG)):
        with D.overrides([(H, "LOOK_WRIST_MAX_BEARING_DEG", lim)]):
            q_rest = np.asarray(r.rest_pose(_demo.HOME)[0], dtype=float)
            conn.raw.set_angles_directly(list(q_rest))
            r.at_rest, r.transfer_side, r.is_last_turn, r.next_turn_is_robot = True, "robot", False, False
            t, why = r._plan_transfer(cube, 0.0, ("table",) + _demo.area_center(), tz)
            if why:
                out[name] = f"refused ({why})"
                continue
            q_look, err = r.rest_pose(q_rest, cube)
            seg = r._move_fns(t)["reach"](q_look)
            ok = seg is not None and seg.plan is not None
            out[name] = (f"look J1 {q_look[0]:.0f} deg -> reach "
                         + (f"planned ({seg.plan.duration_s:.1f} s)" if ok else
                            "NOT plannable (straight-line fallback)"))
        print(f"  {name:18s}: {out[name]}")
    ctx.results["H5"] = "H5 cube at (-4, 20): " + "; ".join(f"{k}: {v}" for k, v in out.items())


# =============================================================================
# MAIN
# =============================================================================

ALL = ("H1", "H5", "H4", "H3")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analyze", nargs="*", metavar="LOG", default=None,
                    help="only read demo_human motion logs (H2; default: the newest)")
    ap.add_argument("--port", default=config.DEFAULT_PORT)
    ap.add_argument("--mock", action="store_true", help="simulated arm")
    ap.add_argument("--yes", action="store_true", help="no safety prompt, no smooth? questions")
    ap.add_argument("--only", default=",".join(ALL), help=f"comma list (default {','.join(ALL)})")
    ap.add_argument("--variants", default="",
                    help="H3: comma list of variants besides the baseline (default all: old, "
                         "no_cap, step_1cm, slow_putaway)")
    ap.add_argument("--air-cm", type=float, default=D.AIR_CM)
    ap.add_argument("--transfers", type=int, default=3, choices=(1, 2, 3))
    ap.add_argument("--gripper", action="store_true", help="check the gripper readings too")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    args.variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    if args.analyze is not None:
        return run_analyze(args.analyze)

    only = {s.strip().upper() for s in args.only.split(",") if s.strip()}
    ctx = D.Ctx(args)
    ctx.table_z = V.table_z(V.load_base_calib())
    print(f"table z {ctx.table_z:.1f} cm; everything raised {args.air_cm:g} cm; "
          f"testing {', '.join(sorted(only))}")
    if not args.yes and not args.mock:
        print("\nThe arm will move: single-joint swings at HOME (H1), and up to five runs of\n"
              "the human profile's transfers in the air over the table. Keep it clear.")
        try:
            input("Press Enter to start (Ctrl-C to abort) ")
        except (EOFError, KeyboardInterrupt):
            return 1
    try:
        ctx.conn = _demo.AbortableConnection("mock" if args.mock else args.port, mock=args.mock)
    except ArmError as exc:
        print(f"could not open the port: {exc}  (scripts/take_arm.sh / diag_port.py)")
        return 1
    ctx.arm = Arm(connection=ctx.conn)
    ctx.arm.set_single_joint(0)
    try:
        if "H5" in only:
            test_h5(ctx)
        if "H1" in only:
            test_h1(ctx)
        if "H4" in only:
            D.background_planning_test(ctx, H.HumanRunner(ctx.arm, ctx.conn), "H4")
        if "H3" in only:
            test_h3(ctx)
    except KeyboardInterrupt:
        print("\ninterrupted")
        ctx.conn.abort.set()
    finally:
        try:
            ctx.conn.abort.clear()
            D.go_home(ctx)
        except Exception as exc:                       # noqa: BLE001 -- best effort
            print(f"(going HOME failed: {exc})")
        ctx.arm.close()

    print("\n" + "#" * 78 + "\nSUMMARY\n" + "#" * 78)
    for rid in ("H1", "H5", "H4", "H3"):
        if rid in ctx.results:
            print(f"- {ctx.results[rid]}")
    if ctx.variants:
        print("\n  variant          moves  saturated  crawling   time   looked")
        for name, (s, rating, wall, _) in ctx.variants.items():
            look = "-" if rating is None else ("smooth" if rating else "NOT smooth")
            print(f"  {name:16s} {s['moves']:5d} {s['sat']:10d} {s['slow']:9d} {wall:6.1f}s  {look}")
    if args.mock:
        print("\n(mock: the simulated arm moves instantly, so H1 measures nothing here)")
    return 0


if __name__ == "__main__":
    _sys.exit(main())
