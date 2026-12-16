#!/usr/bin/env python3
"""fly_test.py: fly scripted offboard tests in tunnel_box and record what CaveAero does.

Run while launch_headless.sh is up (any tunnel_box* world):
    python3 scripts/fly_test.py ground     # hover at 1.5 / 0.6 / 0.4 / 0.3 m: ground effect
    python3 scripts/fly_test.py wall       # slide toward the left wall at 1 m height: wall suction
    python3 scripts/fly_test.py narrow     # fly into the 1.0 x 1.2 m section: ceiling + both walls + turbulence
    python3 scripts/fly_test.py all

Writes <log_dir>/<test>.csv and <test>.png and prints a per-segment summary:
position error (setpoint vs actual), mean thrust, and the plugin's topics.

Heights (z) are relative to where the drone sat on the floor before takeoff (PX4's EKF origin);
the true rotor-to-floor distance is the floor_dist column (from the plugin's rays).

PX4's offboard MAVLink port in SITL sends to 127.0.0.1:14540, which is what we listen on.
Frames: tunnel x forward = PX4 local NED north (the model spawns facing +x, i.e. east in gz ENU;
we convert: gz (x, y, z) = ENU -> NED (y, x, -z)).
"""
import argparse
import csv
import math
import os
import sys
import threading
import time
from pathlib import Path

from pymavlink import mavutil

REPO = Path(__file__).resolve().parent.parent

try:
    from gz.transport13 import Node
    from gz.msgs10.double_pb2 import Double
except ImportError:  # still fly, just without the plugin topics
    Node = None

TOPICS = ["floor_dist", "ceil_dist", "wall_dist", "ground_ratio", "ceiling_ratio",
          "wall_force", "turb_force", "confinement", "dust", "thrust", "props_broken"]

# Segments: (name, gz_x, gz_y, gz_z, hold_seconds). gz world frame (ENU), metres.
TESTS = {
    "ground": [("climb 1.5", 0, 0, 1.5, 8), ("h 0.6", 0, 0, 0.6, 8), ("h 0.4", 0, 0, 0.4, 8),
               ("h 0.3", 0, 0, 0.3, 8), ("back 1.5", 0, 0, 1.5, 6)],
    "wall": [("centre", 5, 0, 1.0, 8), ("y 0.3", 5, 0.3, 1.0, 8), ("y 0.45", 5, 0.45, 1.0, 8),
             ("y 0.55", 5, 0.55, 1.0, 8), ("centre again", 5, 0, 1.0, 6)],
    "narrow": [("wide x5", 5, 0, 0.6, 6), ("enter x13", 13, 0, 0.6, 6), ("narrow x16", 16, 0, 0.6, 10),
               ("narrow low", 16, 0, 0.35, 8), ("out x23", 23, 0, 1.0, 6)],
}


class AeroTopics:
    def __init__(self):
        self.v = {t: float("nan") for t in TOPICS}
        if Node is None:
            print("note: gz python bindings missing, plugin topics not recorded")
            return
        self.node = Node()
        for t in TOPICS:
            self.node.subscribe(Double, f"/cave_aero/{t}", self._cb(t))

    def _cb(self, t):
        def f(msg):
            self.v[t] = msg.data
        return f


def enu_to_ned(x, y, z):
    return y, x, -z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=list(TESTS) + ["all"])
    ap.add_argument("--url", default="udpin:127.0.0.1:14540")
    ap.add_argument("--log-dir", default=str(REPO / "logs" / "latest"))
    args = ap.parse_args()
    log_dir = Path(os.path.realpath(args.log_dir))
    log_dir.mkdir(parents=True, exist_ok=True)

    aero = AeroTopics()
    # new props before the flight (a previous crash may have broken them)
    import subprocess
    subprocess.run(["gz", "topic", "-t", "/cave_aero/repair", "-m", "gz.msgs.Empty", "-p", ""], capture_output=True)
    m = mavutil.mavlink_connection(args.url, source_system=255, source_component=190)
    print("waiting for PX4 heartbeat on", args.url)
    m.wait_heartbeat(timeout=30)
    print("connected: sys", m.target_system)
    m.mav.request_data_stream_send(m.target_system, m.target_component, mavutil.mavlink.MAV_DATA_STREAM_ALL, 50, 1)

    state = {"pos": (float("nan"),) * 3, "thrust_sp": float("nan"), "armed": False, "sp": (0, 0, 0)}
    stop = threading.Event()

    def rx():
        while not stop.is_set():
            msg = m.recv_match(blocking=True, timeout=0.5)
            if msg is None:
                continue
            t = msg.get_type()
            if t == "LOCAL_POSITION_NED":
                state["pos"] = (msg.x, msg.y, msg.z)
            elif t == "HEARTBEAT" and msg.get_srcSystem() == m.target_system:
                state["armed"] = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
            elif t == "ATTITUDE_TARGET":
                state["thrust_sp"] = msg.thrust

    def tx():
        mask = 0b0000_1111_1111_1000  # position only
        last_hb = 0
        while not stop.is_set():
            if time.time() - last_hb > 1:  # PX4 wants a ground station before it arms
                m.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_GCS, mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
                last_hb = time.time()
            n, e, d = state["sp"]
            m.mav.set_position_target_local_ned_send(0, m.target_system, m.target_component,
                                                     mavutil.mavlink.MAV_FRAME_LOCAL_NED, mask,
                                                     n, e, d, 0, 0, 0, 0, 0, 0, 0, 0)
            time.sleep(0.05)

    threading.Thread(target=rx, daemon=True).start()
    # wait for a position fix
    t0 = time.time()
    while math.isnan(state["pos"][0]) and time.time() - t0 < 30:
        time.sleep(0.2)
    n0, e0, d0 = state["pos"]
    print(f"start pos NED {n0:.2f} {e0:.2f} {d0:.2f}")
    state["sp"] = (n0, e0, d0)
    threading.Thread(target=tx, daemon=True).start()
    time.sleep(1.0)

    # offboard + arm
    m.mav.command_long_send(m.target_system, m.target_component, mavutil.mavlink.MAV_CMD_DO_SET_MODE, 0,
                            mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 6, 0, 0, 0, 0, 0)
    time.sleep(0.5)
    m.mav.command_long_send(m.target_system, m.target_component,
                            mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0, 0, 0, 0, 0, 0)
    t0 = time.time()
    while not state["armed"] and time.time() - t0 < 10:
        time.sleep(0.1)
    if not state["armed"]:
        print("could not arm (check px4.log)")
        stop.set()
        return 1
    print("armed, offboard")

    tests = list(TESTS) if args.test == "all" else [args.test]
    for name in tests:
        rows = []
        print(f"\n=== {name} ===")
        for seg, gx, gy, gz, hold in TESTS[name]:
            sp = enu_to_ned(gx, gy, gz)
            state["sp"] = (sp[0], sp[1], sp[2])
            # move, then settle, then measure the second half of the hold
            t_seg = time.time()
            while time.time() - t_seg < hold + 4:
                el = time.time() - t_seg
                n, e, d = state["pos"]
                row = {"t": time.time(), "segment": seg, "measuring": int(el > 4 + hold / 2),
                       "sp_x": gx, "sp_y": gy, "sp_z": gz,
                       "x": e, "y": n, "z": -d, "thrust_sp": state["thrust_sp"]}
                row.update({t: aero.v[t] for t in TOPICS})
                if aero.v.get("props_broken", 0) and aero.v["props_broken"] > 0 and state["armed"]:
                    m.mav.command_long_send(m.target_system, m.target_component,   # crash: kill motors
                                            mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 0, 21196, 0, 0, 0, 0, 0)
                rows.append(row)
                time.sleep(0.05)
            meas = [r for r in rows if r["segment"] == seg and r["measuring"]]
            summarize(seg, meas)
        out = log_dir / f"{name}.csv"
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("wrote", out)
        plot(rows, log_dir / f"{name}.png", name)

    # land with PX4's land mode and wait for touchdown + auto-disarm
    # (never kill the motors in the air: the drone flips and CaveAero breaks the props)
    m.mav.command_long_send(m.target_system, m.target_component, mavutil.mavlink.MAV_CMD_DO_SET_MODE, 0,
                            mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 4, 6, 0, 0, 0, 0)
    t0 = time.time()
    while state["armed"] and time.time() - t0 < 40:
        time.sleep(0.2)
    print("landed" if not state["armed"] else "still armed after 40 s (check px4.log)")
    stop.set()
    return 0


def mean(xs):
    xs = [x for x in xs if x is not None and not math.isnan(x) and x >= 0]
    return sum(xs) / len(xs) if xs else float("nan")


def std(xs):
    xs = [x for x in xs if not math.isnan(x)]
    if len(xs) < 2:
        return float("nan")
    mu = sum(xs) / len(xs)
    return math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1))


def summarize(seg, rows):
    if not rows:
        print(f"  {seg:14s} (no samples)")
        return
    ex = mean([r["x"] - r["sp_x"] + 1000 for r in rows]) - 1000
    ey = mean([r["y"] - r["sp_y"] + 1000 for r in rows]) - 1000
    ez = mean([r["z"] - r["sp_z"] + 1000 for r in rows]) - 1000
    print(f"  {seg:14s} err x {ex:+.3f} y {ey:+.3f} z {ez:+.3f} m | z sd {std([r['z'] for r in rows]):.3f}"
          f" | thrust_sp {mean([r['thrust_sp'] for r in rows]):.3f}"
          f" | floor {mean([r['floor_dist'] for r in rows]):.2f} ceil {mean([r['ceil_dist'] for r in rows]):.2f}"
          f" wall {mean([r['wall_dist'] for r in rows]):.2f}"
          f" | GE {mean([r['ground_ratio'] for r in rows]):.3f} CE {mean([r['ceiling_ratio'] for r in rows]):.3f}"
          f" wallF {mean([r['wall_force'] for r in rows]):.2f}N turbF {mean([r['turb_force'] for r in rows]):.2f}N"
          f" dust {mean([r['dust'] for r in rows]):.2f}")


def plot(rows, path, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    t0 = rows[0]["t"]
    t = [r["t"] - t0 for r in rows]
    fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    for k, c in (("x", "C0"), ("y", "C1"), ("z", "C2")):
        ax[0].plot(t, [r[k] for r in rows], c, label=k)
        ax[0].plot(t, [r["sp_" + k] for r in rows], c + "--", lw=0.8)
    ax[0].set_ylabel("position (m)\n-- setpoint")
    ax[0].legend(loc="upper right")
    for k in ("floor_dist", "ceil_dist", "wall_dist"):
        ax[1].plot(t, [r[k] if r[k] >= 0 else float("nan") for r in rows], label=k)
    ax[1].set_ylabel("ray distance (m)")
    ax[1].legend(loc="upper right")
    for k in ("ground_ratio", "ceiling_ratio", "confinement", "dust"):
        ax[2].plot(t, [r[k] for r in rows], label=k)
    ax[2].set_ylabel("ratio / level")
    ax[2].legend(loc="upper right")
    for k in ("wall_force", "turb_force"):
        ax[3].plot(t, [r[k] for r in rows], label=k)
    ax[3].plot(t, [r["thrust_sp"] * 10 for r in rows], label="thrust_sp x10")
    ax[3].set_ylabel("N")
    ax[3].legend(loc="upper right")
    ax[3].set_xlabel("time (s)")
    # segment labels
    last = None
    for ti, r in zip(t, rows):
        if r["segment"] != last:
            for a in ax:
                a.axvline(ti, color="0.7", lw=0.6)
            ax[0].text(ti, ax[0].get_ylim()[1], " " + r["segment"], fontsize=8, va="top")
            last = r["segment"]
    fig.suptitle(f"CaveAero test: {title}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print("wrote", path)


if __name__ == "__main__":
    sys.exit(main())
