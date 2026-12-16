#!/usr/bin/env python3
"""V0: our code controls a real ArduPilot drone. Takeoff by the pilot, then 1 m right, 1 m left, land.

Safety model: the PILOT owns the drone. This script never arms and never takes off on a real
drone. Gal flies it up in LOITER and flips the mode switch to GUIDED: only then do we send
anything. Flipping back to LOITER (or any mode) = we stop at once and print "pilot took over".

    python3 v0.py check                                   # read-only: link, versions, sensors, params. Motors never move.
    python3 v0.py fly                                     # wait for GUIDED from the pilot, then right 1 m, left 1 m, LAND
    python3 v0.py fly --dist 0.5 --speed 0.2              # smaller / slower
    python3 v0.py fly --sitl                              # SIM ONLY: arm + take off by itself (no pilot in SITL)

Connection: --url (default /dev/serial0 at 921600 = Raspberry Pi UART to the flight controller;
SITL: udpin:0.0.0.0:14550 or tcp:127.0.0.1:5760).

Limits that hold whatever the plan says: speed <= --speed (max 0.5 m/s), every move <= 1.5 m,
abort and LAND if the EKF is unhappy, if the flow/rangefinder stops, or if we drift > 0.5 m
sideways from the line. ArduCopter itself stops a velocity command after GUID_TIMEOUT (3 s)
if this script dies, so a crash of the Pi = the drone stops and holds.

Writes v0_<time>.csv (every 0.1 s: mode, position, velocity, target, rangefinder, flow quality)
and prints which file / git version ran, so a flight can be traced back.
"""
import argparse
import csv
import hashlib
import math
import subprocess
import sys
import time
from pathlib import Path

from pymavlink import mavutil

HERE = Path(__file__).resolve().parent
MAX_SPEED = 0.5          # m/s, hard cap whatever --speed says
MAX_DIST = 1.5           # m, hard cap per move
MAX_SIDE_DRIFT = 0.5     # m off the line -> abort
COPTER_MODES = {0: "STABILIZE", 2: "ALT_HOLD", 3: "AUTO", 4: "GUIDED", 5: "LOITER", 6: "RTL",
                9: "LAND", 16: "POSHOLD", 17: "BRAKE"}
GUIDED, LAND = 4, 9


def banner(url):
    src = Path(__file__).read_bytes().replace(bytes([13, 10]), bytes([10]))
    sha = hashlib.sha256(src).hexdigest()[:12]
    try:
        commit = subprocess.run(["git", "-C", str(HERE), "log", "-1", "--format=%h %ad", "--date=short", "--", __file__],
                                capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    print("=" * 64)
    print(f"V0  {Path(__file__).name}  sha256 {sha}  {commit or '(no git)'}")
    print(f"link {url}")
    print("=" * 64, flush=True)


class Drone:
    def __init__(self, url, baud):
        self.m = mavutil.mavlink_connection(url, baud=baud, source_system=255, source_component=191)
        self.s = {}                        # latest message of each type
        hb = self.m.wait_heartbeat(timeout=20)
        if hb is None:
            sys.exit(f"no heartbeat on {url}")
        self.tsys, self.tcomp = self.m.target_system, self.m.target_component
        print(f"heartbeat: system {self.tsys}, autopilot {hb.autopilot}, type {hb.type}")
        for mid, hz in ((mavutil.mavlink.MAVLINK_MSG_ID_LOCAL_POSITION_NED, 20),
                        (mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE, 20),
                        (mavutil.mavlink.MAVLINK_MSG_ID_DISTANCE_SENSOR, 10),
                        (mavutil.mavlink.MAVLINK_MSG_ID_OPTICAL_FLOW, 10),
                        (mavutil.mavlink.MAVLINK_MSG_ID_EKF_STATUS_REPORT, 5),
                        (mavutil.mavlink.MAVLINK_MSG_ID_SYS_STATUS, 2)):
            self.m.mav.command_long_send(self.tsys, self.tcomp, mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
                                         0, mid, int(1e6 / hz), 0, 0, 0, 0, 0)

    def pump(self, t=0.0):
        """Read everything waiting (for up to t seconds)."""
        end = time.time() + t
        while True:
            msg = self.m.recv_match(blocking=t > 0, timeout=max(0.0, end - time.time()))
            if msg is None:
                if time.time() >= end:
                    return
                continue
            ty = msg.get_type()
            if ty == "HEARTBEAT" and msg.get_srcSystem() != self.tsys:
                continue
            self.s[ty] = msg
            if ty == "STATUSTEXT":
                print("  FC:", msg.text)

    # --- state
    @property
    def mode(self):
        hb = self.s.get("HEARTBEAT")
        return hb.custom_mode if hb else None

    @property
    def armed(self):
        hb = self.s.get("HEARTBEAT")
        return bool(hb and hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)

    def pos(self):
        p = self.s.get("LOCAL_POSITION_NED")
        return (p.x, p.y, p.z) if p else None

    def yaw(self):
        a = self.s.get("ATTITUDE")
        return a.yaw if a else None

    def range_m(self):
        d = self.s.get("DISTANCE_SENSOR")
        return d.current_distance / 100.0 if d else None

    def flow_quality(self):
        f = self.s.get("OPTICAL_FLOW")
        return f.quality if f else None

    def ekf_ok(self):
        e = self.s.get("EKF_STATUS_REPORT")
        if not e:
            return False
        need = (mavutil.mavlink.EKF_ATTITUDE | mavutil.mavlink.EKF_VELOCITY_HORIZ |
                mavutil.mavlink.EKF_POS_HORIZ_REL)
        return (e.flags & need) == need

    # --- commands
    def set_mode(self, mode):
        self.m.mav.command_long_send(self.tsys, self.tcomp, mavutil.mavlink.MAV_CMD_DO_SET_MODE, 0,
                                     mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, mode, 0, 0, 0, 0, 0)

    def velocity_body(self, fwd, right, down=0.0):
        """Body-frame velocity (m/s); ArduCopter drops it after GUID_TIMEOUT if not repeated."""
        mask = 0b0000_1111_1100_0111   # use vx vy vz only
        self.m.mav.set_position_target_local_ned_send(
            0, self.tsys, self.tcomp, mavutil.mavlink.MAV_FRAME_BODY_NED, mask,
            0, 0, 0, fwd, right, down, 0, 0, 0, 0, 0)

    def ensure_origin(self):
        """No GPS: GUIDED needs an EKF origin. Any fixed point works indoors (only relative moves)."""
        self.pump(1.0)
        if "GPS_GLOBAL_ORIGIN" in self.s:
            return
        self.m.mav.set_gps_global_origin_send(self.tsys, int(32.0853e7), int(34.7818e7), 0)
        self.pump(1.0)
        print("EKF origin set (no GPS)" if "GPS_GLOBAL_ORIGIN" in self.s else "WARNING: EKF origin not confirmed yet")

    def param(self, name, timeout=3.0):
        self.m.mav.param_request_read_send(self.tsys, self.tcomp, name.encode(), -1)
        end = time.time() + timeout
        while time.time() < end:
            msg = self.m.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.5)
            if msg and msg.param_id.rstrip("\x00") == name:
                return msg.param_value
        return None


# Expected values for V0 (no GPS, MTF-01 over MAVLink "mav-apm", Pi on a UART). See params_v0.parm.
EXPECTED = {
    "FLOW_TYPE": 5, "RNGFND1_TYPE": 10, "EK3_SRC1_POSXY": 0, "EK3_SRC1_VELXY": 5,
    "EK3_SRC1_POSZ": 1, "EK3_SRC1_VELZ": 0, "GUID_TIMEOUT": 3, "FS_EKF_ACTION": 1,
}


def check(d):
    """Read-only. Safe on a bench or on the test rig: nothing is commanded."""
    d.pump(3.0)
    print(f"mode {COPTER_MODES.get(d.mode, d.mode)}  armed {d.armed}")
    print("\nparameters (expected for V0):")
    bad = 0
    for k, want in EXPECTED.items():
        v = d.param(k)
        ok = v is not None and abs(v - want) < 1e-3
        bad += not ok
        print(f"  {'OK ' if ok else 'XX '} {k:16s} = {v}   (want {want})")
    print("\nsensors for 5 s (move the drone by hand over a textured floor: flow quality should rise):")
    for _ in range(10):
        d.pump(0.5)
        p = d.pos()
        print(f"  range {d.range_m()} m  flow quality {d.flow_quality()}  EKF ok {d.ekf_ok()}  "
              f"pos {tuple(round(v, 2) for v in p) if p else None}")
    print("\nRESULT:", "params OK" if not bad else f"{bad} params differ (see XX above)")


def fly(d, args, log):
    speed = min(args.speed, MAX_SPEED)
    dist = min(args.dist, MAX_DIST)
    d.ensure_origin()
    if args.sitl:
        print("SITL: arming and taking off by itself (never on the real drone)")
        t0 = time.time()
        while not d.ekf_ok() and time.time() - t0 < 60:     # flow EKF needs a few s after the origin
            d.pump(0.5)
        print(f"  EKF {'ready' if d.ekf_ok() else 'NOT ready'} after {time.time() - t0:.0f} s")
        d.set_mode(GUIDED)
        t0 = time.time()
        while not d.armed and time.time() - t0 < 30:
            d.m.mav.command_long_send(d.tsys, d.tcomp, mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0, 0, 0, 0, 0, 0)
            d.pump(2.0)
        if not d.armed:
            print("ABORT: could not arm in SITL")
            return
        d.m.mav.command_long_send(d.tsys, d.tcomp, mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, args.alt)
        t0 = time.time()
        while time.time() - t0 < 30:
            d.pump(0.2)
            p = d.pos()
            if p and -p[2] >= args.alt - 0.1:
                break
    else:
        print("waiting for the PILOT: take off in LOITER, then switch to GUIDED ...")
        while not (d.armed and d.mode == GUIDED):
            d.pump(0.2)
    print("GUIDED: we have control. Flip the switch back any time to take over.")

    def guard(phase, start, axis_right):
        """Abort conditions. Returns a reason string or None."""
        if d.mode != GUIDED:
            return f"pilot took over (mode {COPTER_MODES.get(d.mode, d.mode)})"
        if not d.ekf_ok():
            return "EKF not healthy"
        r = d.range_m()
        if r is None or r <= 0.05:
            return "no rangefinder"
        p = d.pos()
        if p and start:
            # sideways drift from the line (the line is the drone's right axis at the start)
            dx, dy = p[0] - start[0], p[1] - start[1]
            along = dx * axis_right[0] + dy * axis_right[1]
            side = math.hypot(dx - along * axis_right[0], dy - along * axis_right[1])
            if side > MAX_SIDE_DRIFT:
                return f"drifted {side:.2f} m off the line"
        return None

    def hold(secs, phase):
        t = time.time()
        while time.time() - t < secs:
            d.velocity_body(0, 0, 0)
            d.pump(0.1)
            log(phase, 0.0)
            why = guard(phase, None, None)
            if why:
                return why
        return None

    def move(right_m, phase):
        """Fly right_m to the right (negative = left) along the start heading, at <= speed."""
        start, yaw = d.pos(), d.yaw()
        axis = (-math.sin(yaw), math.cos(yaw))            # body right in NED (north, east)
        sign = 1.0 if right_m > 0 else -1.0
        t0 = time.time()
        while True:
            p = d.pos()
            done = ((p[0] - start[0]) * axis[0] + (p[1] - start[1]) * axis[1]) * sign
            left = abs(right_m) - done
            if left <= 0.03:
                break
            v = sign * min(speed, max(0.08, 0.8 * left))  # slow down for the last ~30 cm
            d.velocity_body(0, v, 0)
            d.pump(0.1)
            log(phase, v)
            why = guard(phase, start, axis)
            if why:
                return why
            if time.time() - t0 > abs(right_m) / 0.05 + 10:
                return "move took too long"
        return None

    for step, arg in (("hold", 3), ("right", dist), ("hold", 3), ("left", -dist), ("hold", 3)):
        why = hold(arg, step) if step == "hold" else move(arg, step)
        if why:
            print("ABORT:", why)
            if d.mode == GUIDED:      # we still own it: land in place. Pilot owns it otherwise.
                d.set_mode(LAND)
            return
        print(f"  {step} done")
    print("landing")
    d.set_mode(LAND)
    t = time.time()
    while d.armed and time.time() - t < 60:
        d.pump(0.2)
        log("land", 0.0)
    print("landed and disarmed" if not d.armed else "still armed after 60 s (pilot: check)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["check", "fly"])
    ap.add_argument("--url", default="/dev/serial0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--dist", type=float, default=1.0, help="metres right, then back left (max 1.5)")
    ap.add_argument("--speed", type=float, default=0.3, help="m/s (max 0.5)")
    ap.add_argument("--alt", type=float, default=0.5, help="SITL takeoff height (m)")
    ap.add_argument("--sitl", action="store_true", help="SIM ONLY: arm + take off by this script")
    args = ap.parse_args()
    banner(args.url)
    d = Drone(args.url, args.baud)

    out = HERE / time.strftime("v0_%Y%m%d-%H%M%S.csv")
    f = open(out, "w", newline="")
    w = csv.writer(f)
    w.writerow(["t", "phase", "mode", "armed", "n", "e", "d", "cmd_right", "range_m", "flow_q", "ekf_ok"])
    t0 = time.time()

    def log(phase, cmd):
        p = d.pos() or (float("nan"),) * 3
        w.writerow([round(time.time() - t0, 2), phase, COPTER_MODES.get(d.mode, d.mode), int(d.armed),
                    *(round(v, 3) for v in p), round(cmd, 3), d.range_m(), d.flow_quality(), int(d.ekf_ok())])

    try:
        check(d) if args.what == "check" else fly(d, args, log)
    finally:
        f.close()
        print("log:", out)


if __name__ == "__main__":
    main()
