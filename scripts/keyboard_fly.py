#!/usr/bin/env python3
"""keyboard_fly.py: fly the simulated drone with the keyboard, see it from above and from the side.

Run while launch_headless.sh is up (any world):
    python3 scripts/keyboard_fly.py            # world name read from logs/latest
    python3 scripts/keyboard_fly.py --world tunnel_box

The keys act like the two sticks of an RC transmitter (MAVLink MANUAL_CONTROL to PX4),
so PX4 flies exactly as with a real radio; the physics (Gazebo + CaveAero) is unchanged.
Keys are on/off, so each axis ramps up/down smoothly to feel more like a stick.

    W/S  forward/back (pitch)      A/D  left/right (roll)
    <-/-> yaw                      Up/Down  climb/descend (throttle)
    Shift  gentle (half)           Space  arm + take off
    L  land     K  kill motors     1/2/3  Position / Altitude / Stabilized
    R  reset to start (after a crash)       Esc  quit

The view is drawn from Gazebo's true pose. Walls are read from the world SDF (static boxes),
so tunnel_box and any generated world are drawn; Fuel meshes (subt_cave) only show the rays.
Score: time from x=0 to the far end, wall touches (wall_dist < prop tip), closest wall, crash.
A prop that touches anything breaks (CaveAero): no thrust on that motor, the drone falls = crash.
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pygame
from pymavlink import mavutil

import importlib
TunnelPilot = importlib.import_module(os.environ.get("ROB1", "rob1")).Rob1   # ROB1=rob1_v0: an older Rob1

REPO = Path(__file__).resolve().parent.parent

try:
    from gz.transport13 import Node
    from gz.msgs10.double_pb2 import Double
    from gz.msgs10.pose_v_pb2 import Pose_V
except ImportError:
    Node = None

MODEL = "x500_0"
PROP_TIP = 0.386          # m from body centre to the prop tip (x500: 0.246 arm + 0.14 prop)
AERO = ["floor_dist", "ceil_dist", "wall_dist", "ground_ratio", "ceiling_ratio",
        "wall_force", "turb_force", "dust", "thrust", "props_broken",
        "dist_front", "dist_left", "dist_right", "dist_back",
        "dist_front_left", "dist_back_left", "dist_back_right", "dist_front_right", "wall_dist_true", "ceil_dist_true",
        "wake", "flow_dust_drift", "confinement", "wall_fx", "wall_fy", "turb_fx", "turb_fy", "prop_gap",
        "dist_front_l15", "dist_front_r15", "dist_front_l30", "dist_front_r30"]
# PX4 custom main modes
MODES = {"POSITION": 3, "ALTITUDE": 2, "STABILIZED": 7}


# ------------------------------------------------------------------ world geometry
def load_boxes(sdf_path):
    """Static boxes from a world SDF: (x0,x1,y0,y1,z0,z1, corners) with the axis-aligned bounds
    and the 4 floor-plan corners (boxes may be rotated about z)."""
    boxes = []
    try:
        root = ET.parse(sdf_path).getroot()
    except Exception:
        return boxes
    for m in root.iter("model"):
        if m.get("name") == "ground_plane":
            continue
        pose = [float(v) for v in (m.findtext("pose") or "0 0 0 0 0 0").split()]
        size = m.find(".//collision/geometry/box/size")
        if size is None:
            continue
        sx, sy, sz = (float(v) for v in size.text.split())
        x, y, z = pose[:3]
        yaw = pose[5] if len(pose) > 5 else 0.0
        c, s_ = math.cos(yaw), math.sin(yaw)
        corners = [(x + c * dx - s_ * dy, y + s_ * dx + c * dy)
                   for dx, dy in ((-sx / 2, -sy / 2), (sx / 2, -sy / 2), (sx / 2, sy / 2), (-sx / 2, sy / 2))]
        xs_, ys_ = [q[0] for q in corners], [q[1] for q in corners]
        boxes.append((min(xs_), max(xs_), min(ys_), max(ys_), z - sz / 2, z + sz / 2, corners))
    return boxes


class Track:
    """Progress along the tunnel. Straight worlds: x. Winding worlds (worlds/<name>.json):
    distance along the centre line of the nearest point."""

    def __init__(self, meta):
        self.meta = meta or {}
        self.winding = bool(self.meta.get("winding"))
        self.pts = [tuple(p) for p in self.meta.get("centerline", [])]
        self.length = self.meta.get("length", 29.5)

    def progress(self, x, y):
        if not self.winding or not self.pts:
            return x
        best, s0, sbest = float("inf"), 0.0, 0.0
        for (ax, ay), (bx, by) in zip(self.pts[:-1], self.pts[1:]):
            L = math.hypot(bx - ax, by - ay)
            u = max(0.0, min(1.0, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / (L * L)))
            d = math.hypot(ax + u * (bx - ax) - x, ay + u * (by - ay) - y)
            if d < best:
                best, sbest = d, s0 + u * L
            s0 += L
        return sbest


# ------------------------------------------------------------------ state from gz + MAVLink
class Sim:
    def __init__(self, world, url):
        self.world = world
        self.pose = None            # (x, y, z, yaw) true, gz world frame
        self.aero = {k: float("nan") for k in AERO}
        self.armed = False
        self.mode = "?"
        self.alt = float("nan")
        self.status = []            # recent STATUSTEXT
        self.ap_stick = {"x": 0.0, "y": 0.0, "z": 0.5, "r": 0.0}
        self.ned = (float("nan"),) * 3
        self.imu = {}               # HIGHRES_IMU: the raw IMU / mag / baro PX4 receives
        self.gps = {}               # GPS_RAW_INT
        self.t_req = 0.0
        self.ap_time = 0.0
        self.att = (float("nan"),) * 3   # roll, pitch, yaw (deg) from PX4
        if Node:
            self.node = Node()
            self.node.subscribe(Pose_V, f"/world/{world}/dynamic_pose/info", self._pose)
            for k in AERO:
                self.node.subscribe(Double, f"/cave_aero/{k}", self._aero(k))
            # autopilot.py publishes its commands as virtual sticks
            for a in ("x", "y", "z", "r"):
                self.node.subscribe(Double, f"/autopilot/stick_{a}", self._ap(a))
        self.m = mavutil.mavlink_connection(url, source_system=255, source_component=190)
        threading.Thread(target=self._rx, daemon=True).start()

    def _pose(self, msg):
        for p in msg.pose:
            if p.name == MODEL:
                q = p.orientation
                yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                self.pose = (p.position.x, p.position.y, p.position.z, yaw)

    def _ap(self, a):
        def f(msg):
            self.ap_stick[a] = msg.data
            self.ap_time = time.time()
        return f

    def autopilot_active(self):
        return time.time() - self.ap_time < 0.5

    def _aero(self, k):
        def f(msg):
            self.aero[k] = msg.data
        return f

    def _rx(self):
        while True:
            msg = self.m.recv_match(blocking=True, timeout=1)
            if msg is None:
                continue
            t = msg.get_type()
            if t == "HEARTBEAT" and msg.get_srcComponent() == 1 and msg.type != mavutil.mavlink.MAV_TYPE_GCS:
                self.armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
                main = (msg.custom_mode >> 16) & 0xFF
                sub = (msg.custom_mode >> 24) & 0xFF
                names = {1: "MANUAL", 2: "ALTITUDE", 3: "POSITION", 5: "ACRO", 6: "OFFBOARD", 7: "STABILIZED"}
                if main == 4:
                    self.mode = {2: "TAKEOFF", 3: "LOITER", 6: "LAND"}.get(sub, f"AUTO.{sub}")
                else:
                    self.mode = names.get(main, str(main))
            elif t == "STATUSTEXT":
                self.status = (self.status + [msg.text])[-4:]
            elif t == "LOCAL_POSITION_NED":
                self.alt = -msg.z
                self.ned = (msg.x, msg.y, msg.z)
                self.vel_est = (msg.vx, msg.vy)          # north, east (m/s): PX4's estimate
            elif t == "HIGHRES_IMU":
                self.imu = {"ax": msg.xacc, "ay": msg.yacc, "az": msg.zacc,
                            "gx": msg.xgyro, "gy": msg.ygyro, "gz": msg.zgyro,
                            "mx": msg.xmag, "my": msg.ymag, "mz": msg.zmag,
                            "p": msg.abs_pressure / 100.0 if msg.abs_pressure > 2000 else msg.abs_pressure,  # PX4 sends Pa
                            "palt": msg.pressure_alt, "temp": msg.temperature}
            elif t == "GPS_RAW_INT":
                self.gps = {"fix": msg.fix_type, "sats": msg.satellites_visible,
                            "eph": msg.eph / 100.0 if msg.eph != 65535 else float("nan")}
            elif t == "ATTITUDE":
                self.att = (math.degrees(msg.roll), math.degrees(msg.pitch), math.degrees(msg.yaw))

    # commands
    def cmd(self, command, *p):
        p = list(p) + [0] * (7 - len(p))
        self.m.mav.command_long_send(self.m.target_system or 1, 1, command, 0, *p)

    def set_mode(self, main, sub=0):
        self.cmd(mavutil.mavlink.MAV_CMD_DO_SET_MODE,
                 mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, main, sub)

    def arm(self, on, force=False):
        self.cmd(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1 if on else 0, 21196 if force else 0)

    def repair(self):
        """New props (CaveAero marks props broken after a strike)."""
        subprocess.run(["gz", "topic", "-t", "/cave_aero/repair", "-m", "gz.msgs.Empty", "-p", ""],
                       capture_output=True)

    def takeoff(self):
        if not self.armed and self.aero.get("props_broken", 0) > 0:
            self.repair()        # on the ground: fit new props before the flight
        self.set_mode(MODES["POSITION"])
        self.arm(True)
        self.set_mode(4, 2)   # AUTO.TAKEOFF to MIS_TAKEOFF_ALT

    def manual(self, x, y, z, r):
        """sticks: x pitch fwd, y roll right, r yaw right in -1..1; z throttle 0..1."""
        c = lambda v: int(max(-1000, min(1000, v * 1000)))
        self.m.mav.manual_control_send(self.m.target_system or 1, c(x), c(y), int(max(0, min(1000, z * 1000))), c(r), 0)

    def offboard_vel(self, vx, vy, vz, yaw_rate=0.0):
        """Body-frame velocity setpoint (forward, right, down) for PX4 offboard."""
        self.m.mav.set_position_target_local_ned_send(
            0, self.m.target_system or 1, 1, mavutil.mavlink.MAV_FRAME_BODY_NED,
            0b0000_0101_1100_0111, 0, 0, 0, vx, vy, vz, 0, 0, 0, 0, yaw_rate)

    def request_sensor_streams(self):
        """Ask PX4 for the raw sensor messages: HIGHRES_IMU 50 Hz, GPS_RAW_INT 5 Hz."""
        for msg_id, us in ((105, 20000), (24, 200000)):
            self.cmd(mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, msg_id, us)

    def heartbeat(self):
        self.m.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_GCS, mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)

    def reset(self, spawn):
        """Teleport the model back to the start (Gazebo set_pose service)."""
        self.repair()
        x, y, z = spawn[:3]
        yaw_ = math.radians(spawn[3]) if len(spawn) > 3 else 0.0     # optional 4th value: heading, deg (0 = +x)
        req = (f'name: "{MODEL}", position: {{x: {x}, y: {y}, z: {z}}}, '
               f'orientation: {{w: {math.cos(yaw_ / 2)}, z: {math.sin(yaw_ / 2)}}}')
        subprocess.run(["gz", "service", "-s", f"/world/{self.world}/set_pose", "--reqtype", "gz.msgs.Pose",
                        "--reptype", "gz.msgs.Boolean", "--timeout", "2000", "--req", req],
                       capture_output=True)
        # A teleport is a position jump the estimator would fight (offsets, "position unstable",
        # drift into walls). Restart PX4's EKF so it starts fresh at the new spot, like power-on.
        time.sleep(0.5)
        ekf = Path(os.environ.get("PX4_DIR", str(Path.home() / "PX4-Autopilot"))) / "build/px4_sitl_default/bin/px4-ekf2"
        if ekf.exists():
            inst = os.environ.get("PX4_INSTANCE", "0")
            subprocess.run([str(ekf), "--instance", inst, "stop"], capture_output=True)
            time.sleep(0.3)
            subprocess.run([str(ekf), "--instance", inst, "start"], capture_output=True)


# ------------------------------------------------------------------ score
class Score:
    def __init__(self, x_start=0.5, x_end=29.0, track=None):
        self.track = track or Track(None)
        self.x_start, self.x_end = x_start, x_end
        if self.track.winding:                   # along the centre line, from the spawn point
            self.x_start, self.x_end = 2.0, self.track.length - 1.6
        self.reset()

    def reset(self):
        self.t0 = None
        self.t_end = None
        self.touches = 0
        self.touching = False
        self.min_wall = float("inf")
        self.crashed = False
        self.best = getattr(self, "best", None)

    def update(self, sim):
        if not sim.pose:
            return
        x, y, z, _ = sim.pose
        x = self.track.progress(x, y)            # progress along the tunnel (= x when straight)
        now = time.time()
        if self.t0 is None and x > self.x_start and sim.armed:
            self.t0 = now
        if self.t0 and self.t_end is None and sim.aero["props_broken"] > 0:
            self.crashed = True      # prop strike = crash, like in reality
            self.t_end = now
        if self.t0 and self.t_end is None:
            # the judge: gap between the prop tips and the nearest obstacle, measured from each prop
            # hub (CaveAero, true distances). A touch = less than 2 cm. (A circle of the prop-tip
            # radius around the centre called 6 cm of real clearance on a side a "touch".)
            w = sim.aero.get("prop_gap", -1)
            if w == w and w >= 0:
                self.min_wall = min(self.min_wall, w)
                t = w < 0.02
                if t and not self.touching:
                    self.touches += 1
                self.touching = t
            else:
                self.touching = False
            if x >= self.x_end:
                self.t_end = now
                if not self.crashed and (self.best is None or self.t_end - self.t0 < self.best):
                    self.best = self.t_end - self.t0
            # crash: disarmed (or flipped) away from the start while timing
            if not sim.armed and z > 0.0 and x > self.x_start + 0.5:
                self.crashed = True
                self.t_end = now

    def text(self):
        if self.t0 is None:
            return f"fly {self.x_start:g} m into the tunnel to start the clock"
        t = (self.t_end or time.time()) - self.t0
        s = f"time {t:5.1f}s  touches {self.touches}  closest prop gap " + (f"{100 * self.min_wall:.0f} cm" if self.min_wall < 99 else "> 15 cm")
        if self.crashed:
            s += "  CRASHED"
        elif self.t_end:
            s += "  FINISHED"
        if self.best:
            s += f"  best {self.best:.1f}s"
        return s


def clip1(v):
    return max(-1.0, min(1.0, v))


def a_broken(sim):
    v = sim.aero.get("props_broken", 0)
    return v == v and v > 0


class _Scan:
    """Pressed state by physical key (scancode), independent of the keyboard layout.
    pygame's get_pressed() maps K_* letter codes through the current layout, so with a
    Hebrew layout W/A/S/D read as never pressed; the raw tuple is indexed by scancode."""
    def __init__(self, pressed):
        self.p = pressed

    def __getitem__(self, scancode):
        return tuple.__getitem__(self.p, scancode)


class _Keys(dict):
    def __getitem__(self, k):
        return self.get(k, 0)


def selftest_keys(t, sim, test):
    """Scripted 'keyboard' for --selftest (a small state machine). Returns (keys, finished)."""
    keys = _Keys()
    st = test.setdefault("state", {"step": "reset", "t0": 0.0, "tries": 0})

    def note(msg):
        p = sim.pose
        pos = f"x {p[0]:5.2f} y {p[1]:5.2f} z {p[2]:4.2f}" if p else "no pose"
        test["log"].append(f"t={t:5.1f}s  {msg:34s} {pos}  {sim.mode:10s} {'ARMED' if sim.armed else 'disarmed'}")

    def go(step):
        st["step"], st["t0"] = step, t

    el = t - st["t0"]
    if st["step"] == "reset" and t > 0.5:
        note("R: back to start + new props")
        sim.reset(test["spawn"])
        go("takeoff")
    elif st["step"] == "takeoff":
        if sim.armed:
            note(f"armed after {st['tries']} tries")
            go("climb")
        elif el > 3 * st["tries"]:          # Space every 3 s until PX4 accepts
            st["tries"] += 1
            sim.takeoff()
        if el > 120:
            note("FAILED: PX4 never armed")
            return keys, True
    elif st["step"] == "climb" and el > 10:
        note("hovering after takeoff -> mode 1")
        sim.set_mode(MODES["POSITION"])
        go("fwd")
    elif st["step"] == "fwd":
        keys[pygame.KSCAN_W] = 1 if el < 3 else 0
        if el > 3 and "fwd" not in test["done"]:
            test["done"].add("fwd")
            note("W held 3 s")
        if el > 7:
            note("released 4 s")
            go("up")
    elif st["step"] == "up":
        keys[pygame.KSCAN_UP] = 1 if el < 1.0 else 0
        keys[pygame.KSCAN_A] = 1 if el < 0.25 else 0     # a short tap sideways
        if el > 5:
            note("Up 1 s + A tap 0.25 s, 4 s later")
            sim.set_mode(4, 6)
            go("land")
    elif st["step"] == "land":
        if not sim.armed and el > 3:
            note("landed + disarmed")
            return keys, True
        if el > 30:
            note("FAILED: still armed 30 s after L")
            return keys, True
    return keys, False


def ui_scale():
    """Window size factor. WSLg doubles X11 windows on a 200 % Windows display, so shrink by
    96/DPI there. Override with CAVE_UI_SCALE=1 (or any factor)."""
    if os.environ.get("CAVE_UI_SCALE"):
        return float(os.environ["CAVE_UI_SCALE"])
    try:
        if "microsoft" in open("/proc/version").read().lower():
            cmd = r"(Get-ItemProperty 'HKCU:\Control Panel\Desktop\WindowMetrics').AppliedDPI"
            out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", cmd],
                                 capture_output=True, text=True, timeout=10).stdout.strip()
            dpi = int(out.splitlines()[-1]) if out else 96
            return 96.0 / dpi if dpi > 96 else 1.0
    except Exception:
        pass
    return 1.0


# ------------------------------------------------------------------ main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default=None)
    ap.add_argument("--url", default=None, help="default udpin:127.0.0.1:14540+instance")
    ap.add_argument("--instance", type=int, default=0, help="PX4 instance (parallel sims: 0, 1, 2 ...)")
    ap.add_argument("--quit-after-crash", action="store_true", help="close 4 s after a crash (tests)")
    ap.add_argument("--result", default=None, help="write the run's result (JSON) here at exit")
    ap.add_argument("--win-scale", type=float, default=1.0, help="window size factor (tile several windows)")
    ap.add_argument("--win-pos", default=None, help="window position x,y (pixels)")
    ap.add_argument("--spawn", default=os.environ.get("SPAWN", "0,0,0.25"))
    ap.add_argument("--snapshot", default=None, help="save the window image to this PNG every 2 s")
    ap.add_argument("--take-control", action="store_true", help="press TAKE CONTROL 3 s after start")
    ap.add_argument("--hidden", action="store_true", help="no window (SDL dummy), for tests")
    ap.add_argument("--reset", action="store_true", help="back to the start (R) right after connecting")
    ap.add_argument("--record", default=None, help="save the window as JPEG frames into this folder (10 fps)")
    ap.add_argument("--quit-after-land", action="store_true", help="close 3 s after the autopilot has landed")
    ap.add_argument("--pilot-log", action="store_true", help="print the autopilot's inputs and decisions every 0.5 s")
    ap.add_argument("--selftest", action="store_true",
                    help="no keyboard: scripted take off / forward / stop / land, prints the result")
    args = ap.parse_args()
    if args.selftest or args.hidden:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["PX4_INSTANCE"] = str(args.instance)
    if args.url is None:
        args.url = f"udpin:127.0.0.1:{14540 + args.instance}"
    os.environ["SDL_VIDEO_WINDOW_POS"] = args.win_pos or os.environ.get("SDL_VIDEO_WINDOW_POS", "20,20")

    world = args.world
    if world is None:
        latest = os.path.realpath(REPO / "logs" / "latest")
        mm = re.search(r"-(\w+)$", latest)
        world = mm.group(1) if mm else "tunnel_box"
    boxes = load_boxes(REPO / "worlds" / f"{world}.sdf")
    meta_p = REPO / "worlds" / f"{world}.json"
    track = Track(json.loads(meta_p.read_text()) if meta_p.exists() else None)
    WIND = track.winding
    spawn = tuple(float(v) for v in args.spawn.split(","))
    if args.spawn == "0,0,0.25" and track.meta.get("start_m"):   # the world's own start (yaron_flat)
        spawn = (*track.meta["start_m"][:2], 0.25)

    sim = Sim(world, args.url)
    score = Score(track=track)

    pygame.init()
    info = pygame.display.Info()
    # fit the screen (WSLg + Windows display scaling can make a fixed size spill off-screen)
    W = max(800, min(1200, int(info.current_w * 0.8))) if info.current_w > 0 else 1000
    H = max(520, min(700, int(info.current_h * 0.8))) if info.current_h > 0 else 620
    ui_k = ui_scale() * args.win_scale
    win = pygame.display.set_mode((int(W * ui_k), int(H * ui_k)), pygame.RESIZABLE)
    scr = pygame.Surface((W, H))         # draw at design size, scale to the window
    pygame.display.set_caption(f"cave drone: {world}  (keyboard)")
    font = pygame.font.SysFont("dejavusansmono", 15)
    big = pygame.font.SysFont("dejavusansmono", 20, bold=True)
    clock = pygame.time.Clock()

    # world -> screen: top view (upper) and side view (lower), x along the tunnel
    xs = [b[0] for b in boxes] + [b[1] for b in boxes] or [-3, 30]
    x_min, x_max = min(xs) - 1, max(xs) + 1
    geo = {}

    PANEL_W = 360                          # sensor panel on the right
    VIEW_W = W - PANEL_W                   # top / side views on the left
    ZOOM_SPAN = 9.0                       # metres of tunnel shown in zoom (follows the drone)
    geo["zoom"] = True

    def layout(w, h, drone_x=0.0):
        if geo["zoom"]:
            span = ZOOM_SPAN
            geo["x0"] = drone_x - span * 0.35   # see more ahead than behind
        else:
            span = x_max - x_min
            geo["x0"] = x_min
        geo["scale"] = (w - PANEL_W - 40) / span
        geo["top_y"] = int(h * 0.235)      # screen y of world y=0 in the top view
        geo["side_y"] = int(h * 0.82)      # screen y of world z=0 in the side view
        geo["mid"] = int(h * 0.47)         # divider between the two views
    layout(W, H)
    sx = lambda x: 20 + (x - geo["x0"]) * geo["scale"]
    geo["y0"] = 0.0                        # world y at top_y (winding worlds: follows the drone)
    sy_top = lambda y: geo["top_y"] - (y - geo["y0"]) * geo["scale"]
    sy_side = lambda z: geo["side_y"] - z * geo["scale"]

    stick = {"x": 0.0, "y": 0.0, "z": 0.5, "r": 0.0}
    auto = {"phase": None, "t": 0.0, "tries": 0, "msg": ""}   # auto restart after a crash
    # finish (land at the end wall) only after most of the cave: short test caves are ~17 m
    pilot = TunnelPilot(min_dist=min(15.0, 0.6 * track.length) if track.winding else 15.0)
    ctl = {"ap": False, "start": (0.0, 0.0), "t_cmd": 0.0, "cmd": (0.0, 0.0, 0.0), "phase": ""}
    BUTTON = pygame.Rect(VIEW_W + 15, 10, PANEL_W - 30, 40)
    SENSORS = [   # name, unit, series labels, getter -> list of values
        ("IMU accel", "m/s2", ["x", "y", "z"], lambda: [sim.imu.get(k) for k in ("ax", "ay", "az")]),
        ("IMU gyro", "deg/s", ["x", "y", "z"],
         lambda: [math.degrees(sim.imu[k]) if k in sim.imu else None for k in ("gx", "gy", "gz")]),
        ("Magnetometer", "gauss", ["x", "y", "z"], lambda: [sim.imu.get(k) for k in ("mx", "my", "mz")]),
        ("Barometer", "hPa", ["pressure"], lambda: [sim.imu.get("p")]),
        ("GPS", "m, sats", ["accuracy", "sats"], lambda: [sim.gps.get("eph"), sim.gps.get("sats")]),
        ("Range front/back", "m", ["front", "back"], lambda: [sim.aero["dist_front"], sim.aero["dist_back"]]),
        ("Range left/right", "m", ["left", "right"], lambda: [sim.aero["dist_left"], sim.aero["dist_right"]]),
        ("Range floor/ceil", "m", ["floor", "ceiling"], lambda: [sim.aero["floor_dist"], sim.aero["ceil_dist"]]),
    ]
    sel = {"i": 6, "graph": False}          # graphed sensor; graph hidden until G / a click
    hist = {n: [] for n, *_ in SENSORS}     # name -> [(t, values)] last 10 s
    ROW_Y0, ROW_H = 84, 24
    GRAPH = pygame.Rect(VIEW_W + 15, ROW_Y0 + len(SENSORS) * ROW_H + 14, PANEL_W - 30, 170)
    MOVE_KEYS = (pygame.KSCAN_W, pygame.KSCAN_A, pygame.KSCAN_S, pygame.KSCAN_D,
                 pygame.KSCAN_UP, pygame.KSCAN_DOWN, pygame.KSCAN_LEFT, pygame.KSCAN_RIGHT)

    def take_control():
        """TAKE CONTROL: the tunnel autopilot flies (offboard) until a movement key is touched."""
        pilot.reset()
        n, e = sim.ned[0], sim.ned[1]
        ctl.update(ap=True, start=(n if n == n else 0.0, e if e == e else 0.0), t_cmd=0.0, phase="climb")

    to = {"on": False, "t_cmd": 0.0}       # take-off by climbing in offboard (works without GPS)

    def takeoff_start():
        """Space / auto restart: climb to ~0.9 m and hold in POSITION. PX4's AUTO.TAKEOFF mode
        needs a global (GPS) position, so without GPS it is refused; an offboard climb is not."""
        if not sim.armed and a_broken(sim):
            sim.repair()
        to.update(on=True, t_cmd=0.0)

    def release(msg_mode=True):
        if ctl["ap"]:
            ctl["ap"] = False
            if msg_mode and sim.armed:
                sim.set_mode(MODES["POSITION"])   # PX4 holds position until the pilot moves

    def do_reset(auto_takeoff):
        release(msg_mode=False)
        sim.arm(False, force=True)
        time.sleep(0.2)
        sim.reset(spawn)          # back to start + new props + fresh estimator
        score.reset()
        trail.clear()
        path_s["s"] = 0.0
        auto.update(phase="takeoff" if auto_takeoff else None, t=time.time(), tries=0)
    t_start = time.time()
    last_snap = 0
    REC_FPS = 10
    rec = {"n": 0, "next": time.time(), "landed": 0.0}
    if args.record:
        os.makedirs(args.record, exist_ok=True)
    test = {"done": set(), "log": [], "spawn": spawn}
    trail = []
    path_s = {"s": 0.0}
    air = {"last": None, "vt": (0.0, 0.0), "flow_err": float("nan"), "cells": {}, "parts": [], "t": time.time()}
    last_hb = 0
    running = True
    while running:
        dt = clock.tick(50) / 1000.0
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False; print("exit: window closed (QUIT event)", flush=True)
            elif ev.type == pygame.VIDEORESIZE:
                win = pygame.display.set_mode((ev.w, ev.h), pygame.RESIZABLE)
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                ww, wh = win.get_size()
                mx, my = ev.pos[0] * W / ww, ev.pos[1] * H / wh      # window -> design pixels
                if BUTTON.collidepoint(mx, my):
                    release() if ctl["ap"] else take_control()
                elif mx > VIEW_W and ROW_Y0 <= my < ROW_Y0 + len(SENSORS) * ROW_H:
                    sel["i"] = int((my - ROW_Y0) // ROW_H)
                    sel["graph"] = True
            elif ev.type == pygame.KEYDOWN:
                # physical key position (scancode), so a Hebrew (or any) layout still works
                k = ev.scancode
                if k == pygame.KSCAN_ESCAPE:
                    running = False; print("exit: Esc key", flush=True)
                elif k == pygame.KSCAN_SPACE:
                    takeoff_start()
                    score.reset()
                elif k == pygame.KSCAN_L:
                    sim.set_mode(4, 6)
                elif k == pygame.KSCAN_K:
                    sim.arm(False, force=True)
                elif k == pygame.KSCAN_1:
                    sim.set_mode(MODES["POSITION"])
                elif k == pygame.KSCAN_2:
                    sim.set_mode(MODES["ALTITUDE"])
                elif k == pygame.KSCAN_3:
                    sim.set_mode(MODES["STABILIZED"])
                elif k == pygame.KSCAN_TAB:
                    sel["i"] = (sel["i"] + 1) % len(SENSORS)
                elif k == pygame.KSCAN_G:
                    sel["graph"] = not sel["graph"]
                elif k == pygame.KSCAN_T:
                    release() if ctl["ap"] else take_control()
                elif k in MOVE_KEYS and ctl["ap"]:
                    release()                         # touching the sticks gives control back
                elif k == pygame.KSCAN_Z:
                    geo["zoom"] = not geo["zoom"]
                elif k == pygame.KSCAN_R:
                    do_reset(auto_takeoff=False)

        keys = _Scan(pygame.key.get_pressed())
        if args.selftest:
            keys, finished = selftest_keys(time.time() - t_start, sim, test)
            if finished:
                running = False
        gain = 0.5 if (keys[pygame.KSCAN_LSHIFT] or keys[pygame.KSCAN_RSHIFT]) else 1.0
        target = {
            "x": gain * (keys[pygame.KSCAN_W] - keys[pygame.KSCAN_S]),
            "y": gain * (keys[pygame.KSCAN_D] - keys[pygame.KSCAN_A]),
            "r": gain * (keys[pygame.KSCAN_RIGHT] - keys[pygame.KSCAN_LEFT]),
            "z": 0.5 + 0.5 * gain * (keys[pygame.KSCAN_UP] - keys[pygame.KSCAN_DOWN]),
        }
        # ramp toward the target like a stick being moved (full travel in ~0.3 s)
        for a in stick:
            d = target[a] - stick[a]
            step = 3.5 * dt
            stick[a] += max(-step, min(step, d))
        if args.reset and not ctl.get("reset_done") and time.time() - t_start > 1.5:
            ctl["reset_done"] = True
            print("reset to the start (--reset)", flush=True)
            do_reset(auto_takeoff=False)
        # after a reset give the fresh estimator time to settle before the autopilot arms
        if args.take_control and not ctl.get("auto_pressed") and time.time() - t_start > (10 if args.reset else 3):
            ctl["auto_pressed"] = True
            print("TAKE CONTROL pressed (--take-control)", flush=True)
            take_control()
        if ctl["phase"] != ctl.get("last_phase"):
            p_ = sim.pose
            print(f"t={time.time() - t_start:5.1f}s autopilot phase {ctl['phase'] or '-':7s} ap={ctl['ap']}"
                  + (f"  x {p_[0]:.2f} y {p_[1]:.2f} z {p_[2]:.2f}" if p_ else ""), flush=True)
            ctl["last_phase"] = ctl["phase"]
        # a movement key held down also takes control back (not only a new key press)
        if ctl["ap"] and any(keys[k] for k in MOVE_KEYS):
            release()
        if ctl["ap"]:
            n, e = sim.ned[0], sim.ned[1]
            flown = math.hypot(n - ctl["start"][0], e - ctl["start"][1]) if n == n else 0.0
            # Rob1 gets the ranges + PX4's heading (compass / IMU: what any drone knows)
            vx, vy, vz, phase, narrow = pilot.step(dict(sim.aero, yaw=math.radians(sim.att[2])), flown)
            if args.pilot_log and time.time() - ctl.get("t_dbg", 0) > 0.5 and getattr(pilot, "dbg", None):
                ctl["t_dbg"] = time.time()
                d_ = pilot.dbg
                p_ = sim.pose or (float("nan"),) * 4
                fm = lambda v: f"{v:5.2f}" if isinstance(v, float) and v == v else "  -  "
                print(f"PILOT x{p_[0]:6.2f} y{p_[1]:6.2f} yawT{math.degrees(p_[3]):6.1f} | df{fm(d_['df'])} dl{fm(d_['dl'])} "
                      f"dr{fm(d_['dr'])} dfl{fm(d_['dfl'])} dfr{fm(d_['dfr'])} fl{fm(d_['fl'])} ce{fm(d_['ce'])} "
                      f"psi{fm(d_['psi'])} e{fm(d_['e'])} n{int(d_['narrow'])} {d_['mode']:11s} "
                      f"vx{fm(d_['vx'])} vy{fm(d_['vy'])} yaw{fm(d_['yaw'])}", flush=True)
            ctl["phase"], ctl["cmd"] = (pilot.mode if phase == "cruise" else phase), (vx, vy, vz)
            if phase == "land":
                sim.set_mode(4, 6)
                ctl["ap"] = False
            else:
                sim.offboard_vel(vx, vy, vz, pilot.yaw_rate)
                if time.time() - ctl["t_cmd"] > 1.0:          # get into offboard + armed
                    ctl["t_cmd"] = time.time()
                    if sim.mode != "OFFBOARD":
                        sim.set_mode(6)
                    if not sim.armed:
                        if a_broken(sim):
                            sim.repair()
                        sim.arm(True)
        if to["on"] and not ctl["ap"]:
            fl_ = sim.aero.get("floor_dist", -1)
            if any(keys[k] for k in MOVE_KEYS) or (fl_ == fl_ and fl_ >= 0.8 and sim.armed):
                to["on"] = False
                sim.set_mode(MODES["POSITION"])      # at height (or the pilot took the sticks)
            else:
                sim.offboard_vel(0.0, 0.0, -0.5)
                if time.time() - to["t_cmd"] > 1.0:
                    to["t_cmd"] = time.time()
                    if sim.mode != "OFFBOARD":
                        sim.set_mode(6)
                    if not sim.armed:
                        sim.arm(True)
        # while an autopilot flies (the button, or autopilot.py), show its commands as sticks
        ext = sim.autopilot_active()
        ap = ctl["ap"] or ext
        if ctl["ap"]:
            vx, vy, vz = ctl["cmd"]
            shown = {"x": clip1(vx / pilot.vmax), "y": clip1(vy / 0.5), "z": min(1, max(0, 0.5 - vz)), "r": clip1(pilot.yaw_rate / 0.5)}
        elif ext:
            shown = sim.ap_stick
        else:
            shown = stick
            if not to["on"]:
                sim.manual(stick["x"], stick["y"], stick["z"], stick["r"])
        if time.time() - last_hb > 1:
            sim.heartbeat()
            last_hb = time.time()
        score.update(sim)
        # auto restart: crashed (disqualified) -> 2 s -> back to start -> take off again
        now = time.time()
        # PX4 latched something only a reboot clears -> restart the whole sim (~40 s)
        if not args.selftest and any("termination active" in m_ for m_ in sim.status[-3:])                 and now - auto.get("t_restart", 0) > 90:
            auto["t_restart"] = now
            sim.status.append("PX4 locked (flight termination): restarting the simulation, ~40 s")
            release(msg_mode=False)
            auto.update(phase=None, msg="restarting the simulation (~40 s)...")
            subprocess.Popen(["bash", str(REPO / "scripts" / "restart_sim.sh")],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        if auto["msg"].startswith("restarting the simulation") and now - auto.get("t_restart", 0) > 45:
            auto["msg"] = ""
            sim.status.clear()
        if not args.selftest and not args.quit_after_crash:     # tests: no auto restart
            if auto["phase"] is None and (score.crashed or (a_broken(sim) and not sim.armed)):
                auto.update(phase="crashed", t=now, ap=ctl["ap"])
                release(msg_mode=False)              # stop commanding a crashed drone
                to["on"] = False
            if auto["phase"] == "crashed":
                auto["msg"] = f"CRASHED - back to the start in {max(0, 2 - (now - auto['t'])):.0f} s"
                if now - auto["t"] > 2:
                    do_reset(auto_takeoff=True)
            elif auto["phase"] == "takeoff":
                auto["msg"] = "back at the start - taking off..."
                if now - auto["t"] > 8:              # the restarted estimator needs a few seconds
                    if auto.get("ap"):
                        take_control()               # the autopilot was flying: it flies again
                    else:
                        takeoff_start()
                    auto.update(phase=None, msg="")
        # crash reflex: a broken prop -> kill the motors (force disarm), like a pilot would.
        # Otherwise PX4 keeps spinning the broken props against the floor.
        if sim.armed and a_broken(sim) and time.time() - getattr(sim, "_last_kill", 0) > 1.0:
            sim.arm(False, force=True)
            sim._last_kill = time.time()
        if args.selftest and sim.pose:
            test.setdefault("rows", []).append(
                [round(time.time() - t_start, 3), *[round(v, 4) for v in sim.pose], sim.mode, int(sim.armed),
                 *[round(stick[k], 3) for k in ("x", "y", "z", "r")],
                 *[round(sim.aero[k], 4) for k in ("wall_dist", "wall_force", "turb_force", "floor_dist", "thrust", "props_broken")],
                 *[round(v, 3) for v in sim.att]])

        if time.time() - sim.t_req > 5:
            sim.request_sensor_streams()
            sim.t_req = time.time()
        now_s = time.time()
        for name, _u, _l, get in SENSORS:
            h = hist[name]
            h.append((now_s, get()))
            while h and now_s - h[0][0] > 10:
                h.pop(0)

        # ---------------------------------------------------------- draw
        scr.fill((18, 18, 22))
        layout(W, H, sim.pose[0] if sim.pose else 0.0)
        if WIND and sim.pose:
            geo["y0"] = sim.pose[1]
        scale = geo["scale"]
        scr.set_clip(pygame.Rect(0, 0, VIEW_W, geo["mid"]))
        pygame.draw.line(scr, (60, 60, 70), (0, geo["mid"]), (VIEW_W, geo["mid"]))
        scr.blit(font.render("TOP VIEW  (map, follows the drone)" if WIND else "TOP VIEW  (x along the tunnel, y left)",
                             True, (150, 150, 160)), (20, 8))
        scr.blit(font.render("SIDE VIEW (along the flight path, z up)" if WIND else "SIDE VIEW (x along the tunnel, z up)",
                             True, (150, 150, 160)), (20, geo["mid"] + 6))
        for (x0, x1, y0, y1, z0, z1, corners) in boxes:
            # top view: walls only = boxes standing on the floor (not ceilings)
            if z0 <= 0.3:
                pygame.draw.polygon(scr, (90, 84, 78), [(sx(cx_), sy_top(cy_)) for cx_, cy_ in corners])
            # side view: the ceiling / anything spanning the tunnel centre line
            if not WIND and y0 <= 0 <= y1:
                scr.set_clip(pygame.Rect(0, geo["mid"], VIEW_W, H - geo["mid"]))
                pygame.draw.rect(scr, (90, 84, 78), pygame.Rect(sx(x0), sy_side(z1), (x1 - x0) * scale, (z1 - z0) * scale))
            scr.set_clip(pygame.Rect(0, 0, VIEW_W, geo["mid"]))
        scr.set_clip(pygame.Rect(0, 0, VIEW_W, H))
        pygame.draw.line(scr, (120, 108, 90), (0, sy_side(0)), (VIEW_W, sy_side(0)), 3)
        # metre ticks along the floor (zoom) so speed and distance are readable
        if geo["zoom"]:
            for xm in range(int(geo["x0"]) - 1, int(geo["x0"] + ZOOM_SPAN) + 2):
                pygame.draw.line(scr, (80, 76, 70), (sx(xm), sy_side(0)), (sx(xm), sy_side(0) + 6), 1)
                if xm % 2 == 0:
                    scr.blit(font.render(f"{xm}m", True, (100, 96, 90)), (sx(xm) - 8, sy_side(0) + 8))

        if sim.pose:
            x, y, z, yaw = sim.pose
            if trail:
                path_s["s"] += math.hypot(x - trail[-1][0], y - trail[-1][1])
            cz_ = sim.aero.get("ceil_dist_true", -1)
            trail.append((x, y, z, path_s["s"], z + 0.30 + cz_ if cz_ == cz_ and cz_ >= 0 else None))
            # true velocity (Gazebo) vs PX4's estimate (flow camera + lidar): the flow error
            now_v = time.time()
            if air["last"] is not None:
                ddt = now_v - air["last"][0]
                if ddt > 0.05:
                    vx_t, vy_t = (x - air["last"][1]) / ddt, (y - air["last"][2]) / ddt
                    air["vt"] = (0.7 * air["vt"][0] + 0.3 * vx_t, 0.7 * air["vt"][1] + 0.3 * vy_t)
                    air["last"] = (now_v, x, y)
                    ve = getattr(sim, "vel_est", None)
                    if ve:            # NED north = Gazebo y, east = Gazebo x
                        air["flow_err"] = math.hypot(ve[0] - air["vt"][1], ve[1] - air["vt"][0])
                    # wake map: the air stirred here (thrust x confinement), decaying like in CaveAero
                    k_ = math.exp(-ddt / 20.0)
                    for c_ in air["cells"]:
                        air["cells"][c_] *= k_
                    stir = min(1.0, max(0.0, sim.aero.get("confinement", 0) * sim.aero.get("thrust", 0) / 20.0))
                    if sim.armed and stir > 0.02:
                        c_ = (int(math.floor(x / 0.4)), int(math.floor(y / 0.4)))
                        air["cells"][c_] = max(air["cells"].get(c_, 0.0), stir)
            else:
                air["last"] = (now_v, x, y)
            # draw the wake map (stirred air) under the trail: brighter = more stirred
            for (cx_, cy_), lev in air["cells"].items():
                if lev > 0.03:
                    rr = pygame.Rect(sx(cx_ * 0.4), sy_top((cy_ + 1) * 0.4), 0.4 * scale + 1, 0.4 * scale + 1)
                    sf_ = pygame.Surface((rr.w, rr.h), pygame.SRCALPHA)
                    sf_.fill((80, 140, 255, int(40 + 170 * min(1.0, lev))))
                    scr.blit(sf_, rr.topleft)
            trail = trail[-3000:]
            if len(trail) > 1:
                pygame.draw.lines(scr, (60, 110, 160), False, [(sx(t_[0]), sy_top(t_[1])) for t_ in trail], 1)
                if WIND:   # side view unrolled along the path: x = path length, drone at its screen x
                    ssx = lambda sv: sx(x) + (sv - path_s["s"]) * scale
                    pygame.draw.lines(scr, (60, 110, 160), False, [(ssx(t_[3]), sy_side(t_[2])) for t_ in trail], 1)
                    ceil_pts = [(ssx(t_[3]), sy_side(t_[4])) for t_ in trail if t_[4] is not None]
                    if len(ceil_pts) > 1:
                        pygame.draw.lines(scr, (150, 136, 120), False, ceil_pts, 3)
                else:
                    pygame.draw.lines(scr, (60, 110, 160), False, [(sx(t_[0]), sy_side(t_[2])) for t_ in trail], 1)
            # drone (top view): X frame, 4 prop discs, nose arrow, prop-tip circle
            col = (240, 80, 70) if score.touching or a_broken(sim) else (255, 215, 60)
            r = max(10, int(PROP_TIP * scale))
            cx, cy = sx(x), sy_top(y)
            arm = 0.246 * scale              # x500 hub distance from centre
            prop = max(4, int(0.14 * scale))
            for k in range(4):
                ang = yaw + math.pi / 4 + k * math.pi / 2
                hx, hy = cx + arm * math.cos(ang), cy - arm * math.sin(ang)
                pygame.draw.line(scr, col, (cx, cy), (hx, hy), 3)
                pygame.draw.circle(scr, col, (int(hx), int(hy)), prop, 2)
            nose = (cx + 1.6 * r * math.cos(yaw), cy - 1.6 * r * math.sin(yaw))
            pygame.draw.line(scr, (255, 255, 255), (cx, cy), nose, 3)
            pygame.draw.circle(scr, (255, 255, 255), (int(nose[0]), int(nose[1])), 4)
            pygame.draw.circle(scr, (120, 100, 40), (int(cx), int(cy)), r, 1)   # prop-tip reach
            scr.blit(font.render("DRONE", True, col), (cx - 22, cy - r - 22))
            # side view: body + prop line + legs
            bz = sy_side(z + 0.24)           # base_link sits 0.24 m above the model origin
            pygame.draw.rect(scr, col, pygame.Rect(cx - 0.18 * scale, bz - 0.03 * scale, 0.36 * scale, 0.05 * scale))
            pygame.draw.line(scr, col, (cx - r, bz - 0.06 * scale), (cx + r, bz - 0.06 * scale), 3)
            pygame.draw.line(scr, col, (cx - 0.1 * scale, bz), (cx - 0.13 * scale, bz + 0.22 * scale), 2)
            pygame.draw.line(scr, col, (cx + 0.1 * scale, bz), (cx + 0.13 * scale, bz + 0.22 * scale), 2)
            # dust cloud under the drone (side view)
            dust = sim.aero["dust"]
            if dust > 0.02:
                s = pygame.Surface((int(6 * r), int(3 * r)), pygame.SRCALPHA)
                pygame.draw.ellipse(s, (200, 180, 140, int(160 * min(1, dust))), s.get_rect())
                scr.blit(s, (sx(x) - 3 * r, sy_side(0) - 2 * r))

        # ---------------------------------------------------------- the drone's own wind
        if sim.pose:
            x, y, z, yaw = sim.pose
            a_ = sim.aero
            tnow = time.time()
            dtp = min(0.1, tnow - air["t"])
            air["t"] = tnow
            cx, cy = sx(x), sy_top(y)
            rz = z + 0.30                                   # rotor plane height (m)
            thr = max(0.0, a_.get("thrust", 0) or 0)
            dust_lv = a_.get("dust", 0) or 0
            dust_lv = dust_lv if dust_lv == dust_lv and dust_lv > 0 else 0.0
            # dust particles: kicked up under the drone, blown outward by the downwash, settling
            if sim.armed and thr > 5:
                want = int(140 * dust_lv)
                rnd_ = __import__("random")
                for _ in range(max(0, want - len(air["parts"])) // 4 + (1 if want > len(air["parts"]) else 0)):
                    ang = rnd_.uniform(0, 2 * math.pi)
                    r0 = rnd_.uniform(0.05, 0.35)
                    sp = rnd_.uniform(0.6, 1.6) * (0.5 + dust_lv)
                    air["parts"].append([x + r0 * math.cos(ang), y + r0 * math.sin(ang), rnd_.uniform(0.0, 0.08),
                                         sp * math.cos(ang), sp * math.sin(ang), rnd_.uniform(0.2, 0.6), 0.0,
                                         rnd_.uniform(1.0, 2.2)])
            keep = []
            for p_ in air["parts"]:
                p_[0] += p_[3] * dtp; p_[1] += p_[4] * dtp; p_[2] += p_[5] * dtp
                p_[3] *= 0.97; p_[4] *= 0.97; p_[5] -= 0.6 * dtp      # slows, settles
                p_[2] = max(0.0, p_[2]); p_[6] += dtp
                if p_[6] < p_[7]:
                    keep.append(p_)
            air["parts"] = keep[-400:]
            dot = pygame.Surface((4, 4), pygame.SRCALPHA)
            for p_ in air["parts"]:
                al = int(200 * (1 - p_[6] / p_[7]))
                dot.fill((215, 190, 140, al))
                scr.set_clip(pygame.Rect(0, 0, VIEW_W, geo["mid"]))
                scr.blit(dot, (sx(p_[0]) - 2, sy_top(p_[1]) - 2))
                scr.set_clip(pygame.Rect(0, geo["mid"], VIEW_W, H - geo["mid"]))
                # side view: along the path (winding) or along x
                pxs = (sx(x) + (p_[0] - x) * math.cos(yaw) * scale + (p_[1] - y) * math.sin(yaw) * scale) if WIND else sx(p_[0])
                scr.blit(dot, (pxs - 2, sy_side(p_[2]) - 2))
            # downwash (side view): columns of air from each side of the props to the floor,
            # spreading along the floor; length ~ thrust
            scr.set_clip(pygame.Rect(0, geo["mid"], VIEW_W, H - geo["mid"]))
            if sim.armed and thr > 2:
                k_ = min(1.0, thr / 25.0)
                col_w = (120, 190, 255)
                for side in (-1, 1):
                    xs_ = cx + side * 0.17 * scale
                    for j in range(3):
                        ph = (tnow * 2.5 + j / 3.0) % 1.0          # moving dashes = flowing air
                        z_top = rz - 0.05
                        z_a = z_top - ph * (z_top - 0.02)
                        z_b = max(0.02, z_a - 0.10)
                        pygame.draw.line(scr, col_w, (xs_, sy_side(z_a)), (xs_, sy_side(z_b)), 2)
                    # along the floor, outward
                    for j in range(2):
                        ph = (tnow * 2.5 + j / 2.0) % 1.0
                        x_a = xs_ + side * (0.05 + ph * 0.9 * k_) * scale
                        pygame.draw.line(scr, col_w, (x_a, sy_side(0.03)), (x_a + side * 0.12 * scale, sy_side(0.03)), 2)
                scr.blit(font.render("downwash", True, col_w), (cx + 0.5 * scale, sy_side(rz) - 6))
            # forces (top view): wall pull and turbulence, 0.5 m per newton
            scr.set_clip(pygame.Rect(0, 0, VIEW_W, geo["mid"]))
            for (kx, ky, colf, name_) in (("wall_fx", "wall_fy", (255, 140, 60), "wall pull"),
                                          ("turb_fx", "turb_fy", (200, 120, 255), "turbulence")):
                fx_, fy_ = a_.get(kx, 0) or 0, a_.get(ky, 0) or 0
                fx_ = fx_ if fx_ == fx_ else 0.0
                fy_ = fy_ if fy_ == fy_ else 0.0
                mag = math.hypot(fx_, fy_)
                if mag > 0.05:
                    L = min(1.5, 0.5 * mag) * scale
                    ex, ey = cx + fx_ / mag * L, cy - fy_ / mag * L
                    pygame.draw.line(scr, colf, (cx, cy), (ex, ey), 3)
                    ang_ = math.atan2(cy - ey, ex - cx)
                    for da in (2.6, -2.6):
                        pygame.draw.line(scr, colf, (ex, ey), (ex + 9 * math.cos(ang_ + da), ey - 9 * math.sin(ang_ + da)), 3)
                    scr.blit(font.render(f"{name_} {mag:.2f} N", True, colf), (ex + 6, ey - 8))
            scr.set_clip(None)
            scr.blit(font.render("blue squares = air the drone stirred (wake)   dots = dust   arrows = forces from its own air",
                                 True, (130, 150, 190)), (20, geo["mid"] - 52))

        # ---------------------------------------------------------- HUD
        a = sim.aero
        f = lambda v, n=2: "  -  " if (v is None or (isinstance(v, float) and math.isnan(v)) or v < 0) else f"{v:.{n}f}"
        hud = [
            f"{'ARMED' if sim.armed else 'disarmed':8s} {sim.mode:10s} "
            + (f"x {sim.pose[0]:5.2f} y {sim.pose[1]:5.2f} z {sim.pose[2]:4.2f} m" if sim.pose else "no pose yet")
            + f"  thrust {f(a['thrust'], 1)} N",
            f"aero: ground x{f(a['ground_ratio'], 3)} ceil x{f(a['ceiling_ratio'], 3)} "
            f"wall {f(a['wall_force'])}N turb {f(a['turb_force'])}N dust {f(a['dust'])}",
            (f"PROPS BROKEN: {int(a['props_broken'])}" if a["props_broken"] > 0 else ""),
        ]
        y0 = H - 92
        for line in hud:
            scr.blit(font.render(line, True, (220, 220, 220)), (20, y0))
            y0 += 20
        scr.blit(big.render(score.text(), True, (120, 220, 140)), (20, geo["mid"] - 30))
        if auto["msg"]:
            m_ = big.render(auto["msg"], True, (255, 120, 90))
            scr.blit(m_, (VIEW_W - m_.get_width() - 20, geo["mid"] - 60))
        help_ = "WASD move  arrows yaw/climb  Shift gentle | Space takeoff L land K kill R reset T auto Z zoom G graph"
        scr.blit(font.render(help_, True, (130, 130, 140)), (20, H - 24))
        if not sim.armed and any("position unstable" in m or "Drift" in m for m in sim.status[-2:]):
            scr.blit(font.render("estimator settling after reset: Space works in ~1 min", True, (230, 170, 90)),
                     (20, geo["mid"] - 52))
        scr.set_clip(None)
        # ---------------------------------------------------------- right panel
        pygame.draw.rect(scr, (26, 26, 32), pygame.Rect(VIEW_W, 0, PANEL_W, H))
        pygame.draw.line(scr, (60, 60, 70), (VIEW_W, 0), (VIEW_W, H))
        # TAKE CONTROL button
        if ctl["ap"]:
            pygame.draw.rect(scr, (30, 90, 140), BUTTON, border_radius=8)
            label = f"AUTOPILOT ({ctl['phase']}) - touch a key"
        else:
            pygame.draw.rect(scr, (40, 120, 60), BUTTON, border_radius=8)
            label = "TAKE CONTROL  [T]"
        pygame.draw.rect(scr, (200, 220, 200), BUTTON, 2, border_radius=8)
        t_ = font.render(label, True, (255, 255, 255))
        scr.blit(t_, (BUTTON.centerx - t_.get_width() // 2, BUTTON.centery - t_.get_height() // 2))
        # sensor list with live values
        scr.blit(font.render("SENSORS  (G or click = graph)", True, (150, 150, 160)), (VIEW_W + 15, 60))

        def _valid(v, unit):
            return v is not None and v == v and not (unit == "m" and v < 0)

        for i, (name, unit, labels, get) in enumerate(SENSORS):
            y_ = ROW_Y0 + i * ROW_H
            if i == sel["i"] and sel["graph"]:
                pygame.draw.rect(scr, (45, 55, 75), pygame.Rect(VIEW_W + 8, y_ - 2, PANEL_W - 16, ROW_H - 2), border_radius=4)
            vals = get()
            vtxt = " ".join(f"{v:6.2f}" if _valid(v, unit) else "   -  " for v in vals)
            scr.blit(font.render(f"{name:17s}", True, (210, 210, 220)), (VIEW_W + 14, y_))
            scr.blit(font.render(vtxt, True, (150, 220, 255) if i == sel["i"] else (170, 170, 180)), (VIEW_W + 165, y_))
        # live graph of the selected sensor (last 10 s), only when switched on
        name, unit, labels, _g = SENSORS[sel["i"]]
        if sel["graph"]:
            pygame.draw.rect(scr, (14, 14, 18), GRAPH)
            pygame.draw.rect(scr, (70, 70, 80), GRAPH, 1)
            scr.blit(font.render(f"{name} ({unit}) - last 10 s", True, (200, 200, 210)), (GRAPH.x + 6, GRAPH.y + 4))
            series_cols = [(255, 120, 100), (120, 230, 140), (110, 170, 255)]
            pts = [(t_, [v if _valid(v, unit) else None for v in vals_]) for t_, vals_ in hist[name]]
            allv = [v for _t, vs in pts for v in vs if v is not None]
            if len(allv) > 1:
                lo, hi = min(allv), max(allv)
                if hi - lo < 1e-6:
                    lo, hi = lo - 0.5, hi + 0.5
                pad = (hi - lo) * 0.1
                lo, hi = lo - pad, hi + pad
                gx0, gx1, gy0, gy1 = GRAPH.x + 52, GRAPH.right - 6, GRAPH.y + 24, GRAPH.bottom - 20
                tx = lambda t_: gx1 - (now_s - t_) / 10.0 * (gx1 - gx0)
                ty = lambda v: gy1 - (v - lo) / (hi - lo) * (gy1 - gy0)
                for frac in (0, 0.5, 1):
                    vv = lo + frac * (hi - lo)
                    pygame.draw.line(scr, (40, 40, 48), (gx0, ty(vv)), (gx1, ty(vv)))
                    scr.blit(font.render(f"{vv:7.2f}", True, (120, 120, 130)), (GRAPH.x + 2, ty(vv) - 8))
                for si, lab in enumerate(labels):
                    line = [(tx(t_), ty(vs[si])) for t_, vs in pts if si < len(vs) and vs[si] is not None]
                    if len(line) > 1:
                        pygame.draw.lines(scr, series_cols[si % 3], False, line, 2)
                    last = next((vs[si] for _t, vs in reversed(pts) if si < len(vs) and vs[si] is not None), None)
                    txt = f"{lab} {last:.2f}" if last is not None else f"{lab} -"
                    scr.blit(font.render(txt, True, series_cols[si % 3]), (gx0 + si * 100, GRAPH.bottom - 18))
            else:
                scr.blit(font.render("no data yet", True, (120, 120, 130)), (GRAPH.x + 10, GRAPH.centery))
        # AIR & PHYSICS: what the drone's own downwash does to it right now
        ay_ = GRAPH.bottom + 10 if sel["graph"] else GRAPH.y
        scr.blit(font.render("AIR & PHYSICS (the drone's own wind)", True, (150, 150, 160)), (VIEW_W + 15, ay_))
        ay_ += 20
        a_ = sim.aero

        def bar(label, val, vmax, unit, fmt="{:.2f}", warn=None):
            nonlocal ay_
            ok_ = val is not None and val == val and val >= 0
            txt = (fmt.format(val) + " " + unit) if ok_ else "-"
            col = (230, 120, 100) if (ok_ and warn is not None and val >= warn) else (200, 205, 215)
            scr.blit(font.render(f"{label:15s}", True, (175, 175, 185)), (VIEW_W + 14, ay_))
            scr.blit(font.render(txt, True, col), (VIEW_W + 165, ay_))
            if ok_ and vmax:
                w_ = int(min(1.0, val / vmax) * 70)
                pygame.draw.rect(scr, (60, 64, 76), pygame.Rect(VIEW_W + 265, ay_ + 4, 70, 9))
                pygame.draw.rect(scr, col, pygame.Rect(VIEW_W + 265, ay_ + 4, w_, 9))
            ay_ += 19

        bar("dust (seen)", 100 * a_.get("dust", float("nan")), 100, "%", "{:.0f}", warn=15)
        bar("old wake", 100 * a_.get("wake", float("nan")), 100, "%", "{:.0f}", warn=20)
        bar("turbulence", a_.get("turb_force"), 3.0, "N", warn=1.5)
        bar("wall pull", a_.get("wall_force"), 3.0, "N", warn=1.5)
        bar("ceiling lift", 100 * (a_.get("ceiling_ratio", float("nan")) - 1), 20, "%", "{:+.1f}", warn=5)
        bar("ground lift", 100 * (a_.get("ground_ratio", float("nan")) - 1), 20, "%", "{:+.1f}", warn=5)
        bar("flow error", air["flow_err"], 0.6, "m/s", warn=0.2)
        # PX4 status messages (wrapped)
        sy_ = ay_ + 6
        for s_ in sim.status[-3:]:
            for k_ in range(0, min(len(s_), 80), 40):
                if sy_ > H - 140:
                    break
                scr.blit(font.render(s_[k_:k_ + 40], True, (230, 170, 90)), (VIEW_W + 14, sy_))
                sy_ += 17
        # stick indicators
        scol = (90, 200, 255) if ap else (250, 210, 80)
        scr.blit(font.render("AUTOPILOT" if ap else "keyboard", True, scol), (VIEW_W + 15, H - 118))
        for i, (lx, ly, label) in enumerate([(shown["r"], 1 - 2 * shown["z"], "L"), (shown["y"], -shown["x"], "R")]):
            cx, cy = VIEW_W + 60 + i * 90, H - 60
            pygame.draw.rect(scr, (70, 70, 80), pygame.Rect(cx - 30, cy - 30, 60, 60), 1)
            pygame.draw.line(scr, (50, 50, 60), (cx - 30, cy), (cx + 30, cy))
            pygame.draw.line(scr, (50, 50, 60), (cx, cy - 30), (cx, cy + 30))
            pygame.draw.line(scr, scol, (cx, cy), (int(cx + lx * 28), int(cy + ly * 28)), 2)
            pygame.draw.circle(scr, scol, (int(cx + lx * 28), int(cy + ly * 28)), 6)
        if win.get_size() == scr.get_size():
            win.blit(scr, (0, 0))
        else:
            win.blit(pygame.transform.smoothscale(scr, win.get_size()), (0, 0))
        pygame.display.flip()
        if args.snapshot and time.time() - last_snap > 2:
            pygame.image.save(scr, args.snapshot)
            last_snap = time.time()
        # --record: one frame every 1/REC_FPS s of wall time (the window exactly as shown)
        if args.record and time.time() >= rec["next"]:
            while rec["next"] <= time.time():      # a slow frame is repeated, keeping real time
                pygame.image.save(scr, os.path.join(args.record, f"f{rec['n']:05d}.jpg"))
                rec["n"] += 1
                rec["next"] += 1.0 / REC_FPS
        # --quit-after-crash (tests): disqualified -> stop, no auto restart
        if args.quit_after_crash and score.crashed:
            rec["crashed"] = rec.get("crashed") or time.time()
            if time.time() - rec["crashed"] > 4:
                running = False; print("exit: crashed", flush=True)
        # --quit-after-land: the autopilot flew to the end and PX4 disarmed after landing
        if args.quit_after_land:
            if ctl["phase"] == "land" and not sim.armed:
                rec["landed"] = rec["landed"] or time.time()
                if time.time() - rec["landed"] > 3:
                    running = False; print("exit: landed at the end", flush=True)

    pygame.quit()
    if args.result:
        p_ = sim.pose
        prog = track.progress(p_[0], p_[1]) if p_ else 0.0
        t_ = ((score.t_end or time.time()) - score.t0) if score.t0 else None
        res = {"world": world, "title": track.meta.get("title", world), "desc": track.meta.get("desc", ""),
               # a pass = reached the end AND never touched (a prop closer than its tip = a touch)
               "finished": bool(score.t_end and not score.crashed and score.touches == 0),
               "reached_end": bool(score.t_end and not score.crashed), "crashed": bool(score.crashed),
               "landed_at_end": ctl.get("phase") == "land",
               "time_s": round(t_, 1) if t_ else None, "touches": score.touches,
               "closest_prop_gap_m": round(score.min_wall, 3) if score.min_wall < 99 else None,
               "progress_m": round(prog, 1), "length_m": round(track.length, 1),
               "end_pose": [round(v, 2) for v in p_[:3]] if p_ else None}
        with open(args.result, "w", encoding="utf-8") as f_:
            json.dump(res, f_, ensure_ascii=False, indent=1)
        print("result:", json.dumps(res, ensure_ascii=False), flush=True)
    if args.selftest:
        for line in test["log"]:
            print(line)
        import csv
        out = REPO / "logs" / "kbd_selftest.csv"
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "x", "y", "z", "yaw", "mode", "armed", "st_x", "st_y", "st_z", "st_r",
                        "wall_dist", "wall_force", "turb_force", "floor_dist", "thrust", "props_broken",
                        "roll", "pitch", "yaw_px4"])
            w.writerows(test.get("rows", []))
        print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
