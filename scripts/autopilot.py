#!/usr/bin/env python3
"""autopilot.py: fly through the tunnel on range sensors only (no map, no known geometry).

    python3 scripts/autopilot.py               # take off, fly the tunnel, land at the far end
    python3 scripts/autopilot.py --vmax 1.5    # faster
    python3 scripts/autopilot.py --reset       # first teleport back to the start (+ new props)

What it sees (CaveAero topics, like a real 4-way ToF/lidar + up/down rangefinders):
    dist_front / dist_left / dist_right   horizontal ranges from the body centre
    floor_dist / ceil_dist                rotor-to-floor / rotor-to-ceiling
What it commands: PX4 offboard body-frame velocity (forward, right, down) + yaw rate 0,
so PX4's own controllers fly the drone, exactly as an onboard computer would.

Control law (20 Hz):
    lateral   : steer toward the middle, vy = -k_lat * (left - right) / 2
    vertical  : hold the rotors at min(mid-height, cruise) above the floor
    forward   : cruise speed, slower when the tunnel is narrow, ramps down near an obstacle ahead
    finish    : something within --stop m ahead after --min-dist m flown -> land

Writes logs/latest/autopilot.csv (+ .png) and prints a summary: time, closest prop-to-wall
clearance, prop strikes. It talks to PX4 on the MAVLink port launch_headless.sh opens for scripts (14591),
so the keyboard window can stay open and show the flight.
"""
import argparse
import csv
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from pymavlink import mavutil
from gz.transport13 import Node
from gz.msgs10.double_pb2 import Double

REPO = Path(__file__).resolve().parent.parent
PROP_TIP = 0.386          # x500: prop tip distance from the body centre (0.246 arm + 0.14 prop)
TOPICS = ["dist_front", "dist_left", "dist_right", "dist_back", "floor_dist", "ceil_dist",
          "wall_force", "turb_force", "ground_ratio", "ceiling_ratio", "props_broken", "thrust"]
MASK_VEL_YAWRATE = 0b0000_0101_1100_0111      # use vx vy vz + yaw rate; ignore pos, acc, yaw


def clip(v, lo, hi):
    return max(lo, min(hi, v))


def ok(v):
    return v is not None and v == v and v >= 0      # topics publish -1 for "nothing in range"


class Sensors:
    def __init__(self):
        self.v = {t: float("nan") for t in TOPICS}
        self.node = Node()
        # publish our commands as "virtual sticks" so keyboard_fly can show them (-1..1)
        self.stick_pub = {a: self.node.advertise(f"/autopilot/stick_{a}", Double) for a in ("x", "y", "z", "r")}
        for t in TOPICS:
            self.node.subscribe(Double, f"/cave_aero/{t}", self._cb(t))

    def _cb(self, t):
        def f(msg):
            self.v[t] = msg.data
        return f


class PX4:
    def __init__(self, url):
        self.m = mavutil.mavlink_connection(url, source_system=255, source_component=191)
        self.armed = False
        self.mode = None
        self.pos = (float("nan"),) * 3     # NED
        self.status = []
        self.cmd = (0.0, 0.0, 0.0, 0.0)    # body vx, vy, vz(down), yaw rate
        self.stop = threading.Event()
        threading.Thread(target=self._rx, daemon=True).start()
        threading.Thread(target=self._tx, daemon=True).start()

    def _rx(self):
        while not self.stop.is_set():
            msg = self.m.recv_match(blocking=True, timeout=0.5)
            if msg is None:
                continue
            t = msg.get_type()
            if t == "HEARTBEAT" and msg.get_srcComponent() == 1 and msg.type != mavutil.mavlink.MAV_TYPE_GCS:
                self.armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
                self.mode = ((msg.custom_mode >> 16) & 0xFF, (msg.custom_mode >> 24) & 0xFF)
            elif t == "LOCAL_POSITION_NED":
                self.pos = (msg.x, msg.y, msg.z)
            elif t == "STATUSTEXT":
                self.status.append(msg.text)

    def _tx(self):
        last_hb = 0
        while not self.stop.is_set():
            if time.time() - last_hb > 1:
                self.m.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_GCS, mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
                last_hb = time.time()
            vx, vy, vz, yr = self.cmd
            self.m.mav.set_position_target_local_ned_send(
                0, 1, 1, mavutil.mavlink.MAV_FRAME_BODY_NED, MASK_VEL_YAWRATE,
                0, 0, 0, vx, vy, vz, 0, 0, 0, 0, yr)
            time.sleep(0.05)

    def command(self, c, *p):
        p = list(p) + [0] * (7 - len(p))
        self.m.mav.command_long_send(1, 1, c, 0, *p)

    def set_mode(self, main, sub=0):
        self.command(mavutil.mavlink.MAV_CMD_DO_SET_MODE, mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, main, sub)

    def arm(self, on, force=False):
        self.command(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1 if on else 0, 21196 if force else 0)


def gz(*args):
    return subprocess.run(["gz", *args], capture_output=True, text=True)


def reset_to_start(world, spawn=(0, 0, 0.25)):
    gz("topic", "-t", "/cave_aero/repair", "-m", "gz.msgs.Empty", "-p", "")
    req = f'name: "x500_0", position: {{x: {spawn[0]}, y: {spawn[1]}, z: {spawn[2]}}}, orientation: {{w: 1}}'
    gz("service", "-s", f"/world/{world}/set_pose", "--reqtype", "gz.msgs.Pose", "--reptype", "gz.msgs.Boolean",
       "--timeout", "2000", "--req", req)
    time.sleep(0.5)
    ekf = Path(os.environ.get("PX4_DIR", str(Path.home() / "PX4-Autopilot"))) / "build/px4_sitl_default/bin/px4-ekf2"
    subprocess.run([str(ekf), "--instance", "0", "stop"], capture_output=True)
    time.sleep(0.3)
    subprocess.run([str(ekf), "--instance", "0", "start"], capture_output=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="udpin:127.0.0.1:14591")
    ap.add_argument("--vmax", type=float, default=1.0, help="cruise speed (m/s)")
    ap.add_argument("--vnarrow", type=float, default=0.35, help="speed where the tunnel is narrow (m/s)")
    ap.add_argument("--cruise", type=float, default=0.6, help="max rotor height above the floor (m)")
    ap.add_argument("--stop", type=float, default=1.2, help="stop when this close to something ahead (m)")
    ap.add_argument("--min-dist", type=float, default=20.0, help="only finish after flying this far (m)")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--world", default=None)
    ap.add_argument("--timeout", type=float, default=180)
    args = ap.parse_args()

    latest = Path(os.path.realpath(REPO / "logs" / "latest"))
    world = args.world or latest.name.split("-", 2)[-1]
    if args.reset:
        print("reset to the start (new props, fresh estimator)")
        reset_to_start(world)

    s = Sensors()
    px = PX4(args.url)
    t0 = time.time()
    while (math.isnan(px.pos[0]) or not ok(s.v["floor_dist"])) and time.time() - t0 < 20:
        time.sleep(0.2)
    if math.isnan(px.pos[0]):
        print("no MAVLink from PX4 on", args.url)
        return 1
    gz("topic", "-t", "/cave_aero/repair", "-m", "gz.msgs.Empty", "-p", "")
    print(f"world {world}: PX4 connected, floor {s.v['floor_dist']:.2f} m, ahead {s.v['dist_front']:.2f} m")

    # arm + offboard (setpoints are already streaming: zero velocity)
    t0 = time.time()
    while not (px.armed and px.mode == (6, 0)) and time.time() - t0 < 90:
        px.set_mode(6)
        px.arm(True)
        time.sleep(2)
    if not px.armed:
        print("could not arm / enter offboard:", px.status[-3:])
        return 1
    print("armed, offboard: climbing")

    start_n, start_e = px.pos[0], px.pos[1]
    rows, phase, t_start = [], "climb", time.time()
    finished_at = None
    min_clear, strikes_seen = float("inf"), 0
    while time.time() - t_start < args.timeout:
        v = s.v
        dl, dr, df = v["dist_left"], v["dist_right"], v["dist_front"]
        fl, ce = v["floor_dist"], v["ceil_dist"]
        flown = math.hypot(px.pos[0] - start_n, px.pos[1] - start_e)
        width = dl + dr if ok(dl) and ok(dr) else float("nan")

        # vertical: rotors at min(mid-height, cruise) above the floor
        target_h = args.cruise
        if ok(fl) and ok(ce):
            target_h = min(args.cruise, (fl + ce) / 2)
        vz = -clip(1.5 * (target_h - fl), -0.4, 0.5) if ok(fl) else -0.3

        # lateral: toward the middle (body y is right-positive in BODY_NED)
        e = (dl - dr) / 2 if ok(dl) and ok(dr) else 0.0
        narrow = ok(width) and width < 1.4
        vy = -clip(1.4 * e, -(0.25 if narrow else 0.5), (0.25 if narrow else 0.5))

        # forward
        vx = 0.0
        if phase == "climb":
            if ok(fl) and fl > target_h - 0.08:
                phase = "cruise"
                print(f"t {time.time() - t_start:5.1f}  cruise (rotor height {fl:.2f} m)")
        elif phase == "cruise":
            vx = args.vnarrow if narrow else args.vmax
            if ok(df):
                vx = min(vx, max(0.0, 0.6 * (df - args.stop)))          # ramp down near obstacles
            vx *= clip(1 - abs(e) / 0.35, 0.3, 1.0)                     # slow while off-centre
            if ok(df) and df < args.stop + 0.1 and flown > args.min_dist:
                phase, finished_at = "land", time.time()
                print(f"t {time.time() - t_start:5.1f}  end of tunnel after {flown:.1f} m: landing")
                px.set_mode(4, 6)
        elif phase == "land":
            if not px.armed:
                print(f"t {time.time() - t_start:5.1f}  landed")
                break

        if ok(v["props_broken"]) and v["props_broken"] > 0:
            strikes_seen = int(v["props_broken"])
            px.arm(False, force=True)
            print(f"t {time.time() - t_start:5.1f}  PROP STRIKE after {flown:.1f} m: motors killed")
            phase = "crashed"
            px.cmd = (0, 0, 0, 0)
            time.sleep(1)
            break
        if phase != "land":
            px.cmd = (vx, vy, vz, 0.0)
        # virtual sticks for the window: pitch fwd, roll right, throttle 0..1 (0.5 = hold), yaw
        for a, val in (("x", vx / max(args.vmax, 0.1)), ("y", vy / 0.5), ("z", 0.5 - vz / 1.0), ("r", 0.0)):
            msg = Double()
            msg.data = clip(val, -1.0, 1.0) if a != "z" else clip(val, 0.0, 1.0)
            s.stick_pub[a].publish(msg)
        if ok(dl) and ok(dr):
            min_clear = min(min_clear, min(dl, dr) - PROP_TIP)

        rows.append({"t": round(time.time() - t_start, 3), "phase": phase, "flown": round(flown, 3),
                     "x": px.pos[1], "y": px.pos[0], "z": -px.pos[2],
                     "cmd_vx": vx, "cmd_vy": vy, "cmd_vz": vz, **{k: v[k] for k in TOPICS}})
        time.sleep(0.05)
    px.stop.set()

    out = latest / "autopilot.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    t_end = (finished_at or time.time()) - t_start
    narrow_rows = [r for r in rows if ok(r["dist_left"]) and ok(r["dist_right"]) and r["dist_left"] + r["dist_right"] < 1.4]
    lat = [abs(r["dist_left"] - r["dist_right"]) / 2 for r in narrow_rows]
    print("\n=== autopilot summary ===")
    print(f"world            {world}")
    print(f"result           {'CRASHED (prop strike)' if strikes_seen else ('finished' if finished_at else 'timeout')}")
    print(f"time             {t_end:.1f} s, flown {rows[-1]['flown']:.1f} m")
    print(f"closest prop tip to a wall: {min_clear * 100:.1f} cm")
    if lat:
        print(f"narrow section: off-centre mean {sum(lat) / len(lat) * 100:.1f} cm, max {max(lat) * 100:.1f} cm"
              f" (free space each side when centred: {(1.0 - 2 * PROP_TIP) / 2 * 100:.1f} cm)")
    print("wrote", out)
    plot(rows, latest / "autopilot.png", world)
    return 0 if finished_at and not strikes_seen else 2


def plot(rows, path, world):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    x = [r["flown"] for r in rows]
    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    ax[0].plot(x, [r["dist_left"] - PROP_TIP for r in rows], label="left clearance (prop tip)")
    ax[0].plot(x, [r["dist_right"] - PROP_TIP for r in rows], label="right clearance (prop tip)")
    ax[0].axhline(0, color="r", lw=0.8)
    ax[0].set_ylabel("m")
    ax[0].legend(loc="upper right")
    ax[1].plot(x, [r["floor_dist"] for r in rows], label="rotor-floor")
    ax[1].plot(x, [r["ceil_dist"] for r in rows], label="rotor-ceiling")
    ax[1].set_ylabel("m")
    ax[1].legend(loc="upper right")
    ax[2].plot(x, [r["wall_force"] for r in rows], label="wall pull (N)")
    ax[2].plot(x, [r["turb_force"] for r in rows], label="turbulence (N)")
    ax[2].plot(x, [r["cmd_vx"] for r in rows], label="forward cmd (m/s)")
    ax[2].set_xlabel("distance flown (m)")
    ax[2].legend(loc="upper right")
    fig.suptitle(f"autopilot through {world}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print("wrote", path)


if __name__ == "__main__":
    sys.exit(main())
