#!/usr/bin/env python3
"""Stage-1 check in yaron_flat: does the x500_flow (no GPS) take off, hover, move and land
inside Yaron's flat? Prints where PX4 THINKS it is vs where Gazebo says it REALLY is.

    python3 tools/apartment/flat_check.py              # climb 1.1 m, hover, 1 m forward, back, land

Same MAVLink path as scripts/autopilot.py (offboard body velocity on 14591), so the keyboard
window can stay open and show the flight. Writes logs/latest/flat_check.csv.
"""
import csv
import math
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
from autopilot import PX4, Sensors  # noqa: E402
from gz.transport13 import Node  # noqa: E402
from gz.msgs10.pose_v_pb2 import Pose_V  # noqa: E402
from gz.msgs10.clock_pb2 import Clock  # noqa: E402

WORLD = sys.argv[1] if len(sys.argv) > 1 else "yaron_flat"


class TruePose:
    def __init__(self):
        self.p = None
        self.node = Node()
        self.t = 0.0          # SIM time (s): the sim runs slower than real time in WSL
        self.node.subscribe(Pose_V, f"/world/{WORLD}/dynamic_pose/info", self._cb)
        self.node.subscribe(Clock, f"/world/{WORLD}/clock", self._clk)

    def _clk(self, msg):
        self.t = msg.sim.sec + msg.sim.nsec * 1e-9

    def _cb(self, msg):
        for q in msg.pose:
            if q.name == "x500_0":
                o = q.orientation
                yaw = math.atan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y * o.y + o.z * o.z))
                self.p = (q.position.x, q.position.y, q.position.z, yaw)
                return


def main():
    px = PX4("udpin:127.0.0.1:14591")
    se = Sensors()
    tp = TruePose()
    rows, t0 = [], time.time()
    phase = ["wait"]
    stop = threading.Event()

    def log():
        while not stop.is_set():
            if tp.p and px.pos[0] == px.pos[0]:
                rows.append([round(tp.t, 2), phase[0], *[round(v, 3) for v in tp.p],
                             *[round(v, 3) for v in px.pos], round(se.v["floor_dist"], 3),
                             se.v["props_broken"]])
            time.sleep(0.1)
    threading.Thread(target=log, daemon=True).start()

    while tp.p is None and time.time() - t0 < 20:
        time.sleep(0.2)
    if tp.p is None:
        print("no true pose from gz: is the sim running in yaron_flat?")
        return 1
    # fresh props (CaveAero keeps a prop strike until repaired), as scripts/autopilot.py does
    subprocess.run(["gz", "topic", "-t", "/cave_aero/repair", "-m", "gz.msgs.Empty", "-p", ""],
                   capture_output=True)
    start = tp.p
    print(f"start (true, m): x={start[0]:.2f} y={start[1]:.2f} z={start[2]:.2f}")

    phase[0] = "arm"
    px.cmd = (0, 0, 0, 0)
    t1 = time.time()
    while not (px.armed and px.mode == (6, 0)) and time.time() - t1 < 60:
        px.set_mode(6)
        px.arm(True)
        time.sleep(0.5)
    if not px.armed:
        print("could not arm / offboard:", px.status[-4:])
        return 1

    def run(name, cmd, secs, until=None):
        phase[0] = name
        px.cmd = cmd
        t = tp.t
        while tp.t - t < secs:
            if until and until():
                break
            if se.v["props_broken"] == se.v["props_broken"] and se.v["props_broken"] > 0:
                print("PROP STRIKE")
                break
            time.sleep(0.05)

    run("climb", (0, 0, -0.4, 0), 8, until=lambda: tp.p[2] > 1.1)
    run("hover", (0, 0, 0, 0), 6)
    a = tp.p
    run("forward", (0.3, 0, 0, 0), 1.0 / 0.3)
    run("stop", (0, 0, 0, 0), 4)
    b = tp.p
    run("back", (-0.3, 0, 0, 0), 1.0 / 0.3)
    run("stop2", (0, 0, 0, 0), 4)
    c = tp.p
    phase[0] = "land"
    px.set_mode(4, 6)          # AUTO.LAND
    t = tp.t
    while px.armed and tp.t - t < 30:
        time.sleep(0.2)
    stop.set()
    time.sleep(0.2)

    out = REPO / "logs" / "latest" / "flat_check.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "phase", "x", "y", "z", "yaw", "ned_n", "ned_e", "ned_d", "floor_dist", "props_broken"])
        w.writerows(rows)

    def d(p, q):
        return math.hypot(q[0] - p[0], q[1] - p[1])
    print(f"hover at 1.1 m: drift from takeoff spot {d(start, a)*100:.1f} cm (true)")
    print(f"'1 m forward' at 0.3 m/s: really moved {d(a, b)*100:.1f} cm")
    print(f"back to the same spot: missed by {d(a, c)*100:.1f} cm")
    print(f"landed: {'yes' if not px.armed else 'NO'}  props_broken={se.v['props_broken']}")
    print("log:", out)
    px.stop.set()
    return 0


if __name__ == "__main__":
    sys.exit(main())
