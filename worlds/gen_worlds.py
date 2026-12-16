#!/usr/bin/env python3
"""Generate the SDF worlds in this folder.

All worlds carry the full list of PX4 systems: a world that lists its own <plugin>s
replaces PX4's server.config, so physics / IMU / baro / mag / navsat must be listed here.
The CaveAero plugin is in every world except open_air; tunnel_box_noaero has it with every
aerodynamic effect switched off (same sensors and prop-strike), as the A/B control.

    python3 worlds/gen_worlds.py      # rewrites worlds/*.sdf
"""
import json
import math
import random
import struct
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
FUEL = "https://fuel.gazebosim.org/1.0/OpenRobotics/models/"

SYSTEMS = """
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <plugin filename="gz-sim-air-pressure-system" name="gz::sim::systems::AirPressure"/>
    <plugin filename="gz-sim-air-speed-system" name="gz::sim::systems::AirSpeed"/>
    <plugin filename="gz-sim-apply-link-wrench-system" name="gz::sim::systems::ApplyLinkWrench"/>
    <plugin filename="gz-sim-navsat-system" name="gz::sim::systems::NavSat"/>
    <plugin filename="gz-sim-magnetometer-system" name="gz::sim::systems::Magnetometer"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <!-- PX4's optical-flow system: turns the x500_flow downward camera into flow messages -->
    <plugin filename="libOpticalFlowSystem.so" name="custom::OpticalFlowSystem"/>"""

def cave_aero(effects=True, prop_strike=True, extra=None):
    """CaveAero plugin block. effects=False keeps the sensors (rays), prop-strike and topics
    but switches off every aerodynamic force: the A/B control with identical sensing."""
    on = "true" if effects else "false"
    extra = dict(extra or {})
    rotor_radius = extra.pop("rotor_radius", 0.14)
    return f"""
    <!-- the drone's own near-surface aerodynamics (plugins/cave_aero){"" if effects else ": EFFECTS OFF (control)"} -->
    <plugin filename="CaveAero" name="cave_aero::CaveAero">
      <model_name>x500_0</model_name>
      <base_link>base_link</base_link>
      <rotor_count>4</rotor_count>
      <motor_constant>8.54858e-06</motor_constant>
      <rotor_velocity_slowdown>10</rotor_velocity_slowdown>  <!-- must match the motor model -->
      <rotor_radius>{rotor_radius}</rotor_radius>
      <ray_range>4.0</ray_range>
      <rotor_ray_offset>0.10</rotor_ray_offset>
      <body_ray_offset>0.25</body_ray_offset>
      <prop_strike>{"true" if prop_strike else "false"}</prop_strike>
      <enable_ground>{on}</enable_ground>
      <enable_ceiling>{on}</enable_ceiling>
      <enable_wall>{on}</enable_wall>
      <enable_turbulence>{on}</enable_turbulence>
      <seed>1</seed>
      <!-- range-sensor noise on the published distances (ToF / small lidar class) -->
      <range_noise_std>0.015</range_noise_std>
      <range_noise_frac>0.01</range_noise_frac>
      <range_dropout>0.02</range_dropout>
      <range_outlier>0.005</range_outlier>
      <range_dust_dropout>0.3</range_dust_dropout>{"".join(f"""
      <{k}>{v}</{k}>""" for k, v in (extra or {}).items())}
    </plugin>"""

COMMON = """
    <gravity>0 0 -9.8</gravity>
    <!-- PX4's default world field + location (Zurich), the pair PX4 is tested with. Changing either
         one alone gave PX4 a heading error of 10-12 deg (its declination lookup vs the simulated
         magnetometer). The location has no effect on the tunnel physics. -->
    <magnetic_field>6e-06 2.3e-05 -4.2e-05</magnetic_field>
    <atmosphere type="adiabatic"/>
    <scene>
      <grid>false</grid>
      <ambient>0.4 0.4 0.4 1</ambient>
      <background>0.1 0.1 0.12 1</background>
      <shadows>false</shadows>
    </scene>
    <light name="sun" type="directional">
      <pose>0 0 50 0 0 0</pose>
      <cast_shadows>false</cast_shadows>
      <direction>0.2 0.3 -0.9</direction>
      <diffuse>0.8 0.8 0.8 1</diffuse>
    </light>
    <spherical_coordinates>
      <surface_model>EARTH_WGS84</surface_model>
      <world_frame_orientation>ENU</world_frame_orientation>
      <latitude_deg>47.397971057728974</latitude_deg>
      <longitude_deg>8.546163739800146</longitude_deg>
      <elevation>488</elevation>
    </spherical_coordinates>"""

GROUND = """
    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <pose>0 0 -5 0 0 0</pose>
          <geometry><box><size>2000 2000 10</size></box></geometry>
        </collision>
        <visual name="visual">
          <geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
          <material><diffuse>0.55 0.5 0.42 1</diffuse></material>
        </visual>
      </link>
    </model>"""


def dust_layer(name, n, seed):
    """Airborne dust the downward optical-flow camera can see: n small light specks spread over
    1.6 x 1.6 m and 0..0.15 m high, visual only (no collision, no gravity). CaveAero moves the
    layer under the drone, drifting, while the dust level is high, and parks it below the floor
    otherwise (it starts there)."""
    rnd = random.Random(seed)
    vis = []
    for k in range(n):
        x, y, z = rnd.uniform(-0.8, 0.8), rnd.uniform(-0.8, 0.8), rnd.uniform(0, 0.15)
        sz = rnd.choice([0.012, 0.018, 0.025])
        g = rnd.uniform(0.75, 0.95)
        vis.append(f"""
        <visual name="s{k}"><pose>{x:.3f} {y:.3f} {z:.3f} 0 0 0</pose>
          <geometry><box><size>{sz} {sz} {sz}</size></box></geometry>
          <material><diffuse>{g:.2f} {g * 0.95:.2f} {g * 0.85:.2f} 1</diffuse><emissive>0.3 0.28 0.25 1</emissive></material></visual>""")
    return f"""
    <model name="{name}">
      <pose>0 0 -10 0 0 0</pose>
      <link name="link">
        <gravity>false</gravity>
        <inertial><mass>0.001</mass><inertia><ixx>1e-6</ixx><iyy>1e-6</iyy><izz>1e-6</izz></inertia></inertial>{"".join(vis)}
      </link>
    </model>"""


def world(name, body, aero=True, step=0.004, effects=True, dust=True, prop_strike=True, aero_extra=None):
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!-- generated by worlds/gen_worlds.py: edit that file, not this one -->
<sdf version="1.9">
  <world name="{name}">
    <physics type="ode">
      <max_step_size>{step}</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>{int(round(1 / step))}</real_time_update_rate>
    </physics>
{SYSTEMS}{cave_aero(effects, prop_strike, aero_extra) if aero else ""}
{COMMON}
{GROUND}
{body}
{dust_layer("dust_layer_1", 90, 11) + dust_layer("dust_layer_2", 160, 12) if aero and dust else ""}
  </world>
</sdf>
"""


def box(name, x0, x1, y0, y1, z0, z1, rgb="0.45 0.42 0.4"):
    """Static axis-aligned box from its min/max corners (m)."""
    cx, cy, cz = (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2
    sx, sy, sz = x1 - x0, y1 - y0, z1 - z0
    g = f"<geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry>"
    return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{cx:.3f} {cy:.3f} {cz:.3f} 0 0 0</pose>
      <link name="link">
        <collision name="c">{g}</collision>
        <visual name="v">{g}<material><diffuse>{rgb} 1</diffuse></material></visual>
      </link>
    </model>"""


def tunnel_box():
    """A straight rectangular tunnel along +x with a narrow section.

    x  -3 .. 12 : 2.0 m wide, 2.2 m high   (ground effect / wall tests)
    x  12 .. 20 : 1.0 m wide, 1.2 m high   (ceiling + both walls: worst case)
    x  20 .. 30 : 2.0 m wide, 2.2 m high
    The drone spawns at the origin, on the floor, centred.
    Known geometry, so the plugin's ray distances can be checked against it.
    """
    t = 0.3  # wall thickness
    parts = []
    for i, (x0, x1, w, h) in enumerate([(-3, 12, 2.0, 2.2), (12, 20, 1.0, 1.2), (20, 30, 2.0, 2.2)]):
        parts.append(box(f"wall_left_{i}", x0, x1, w / 2, w / 2 + t, 0, h + t))
        parts.append(box(f"wall_right_{i}", x0, x1, -w / 2 - t, -w / 2, 0, h + t))
        parts.append(box(f"ceiling_{i}", x0, x1, -w / 2 - t, w / 2 + t, h, h + t, "0.35 0.33 0.32"))
    # step faces where the section changes (block the gaps above / beside the narrow part)
    for i, xs in enumerate([12, 20]):
        parts.append(box(f"step_top_{i}", xs - 0.15, xs + 0.15, -1.3, 1.3, 1.2, 2.5))
        parts.append(box(f"step_l_{i}", xs - 0.15, xs + 0.15, 0.5, 1.3, 0, 1.2))
        parts.append(box(f"step_r_{i}", xs - 0.15, xs + 0.15, -1.3, -0.5, 0, 1.2))
    parts.append(box("end_back", -3.3, -3.0, -1.3, 1.3, 0, 2.5))
    parts.append(box("end_front", 30.0, 30.3, -1.3, 1.3, 0, 2.5))
    parts.append(floor_tiles(-3, 31, -1, 1))
    return "".join(parts)


def rock_texture(path, n=512, seed=7):
    """Grey speckled 'rock' PNG (pure python): optical flow needs texture to track; a flat
    colour gives it nothing, like a real flow sensor over a featureless floor."""
    rnd = random.Random(seed)
    img = [[0.5] * n for _ in range(n)]
    for _ in range(1800):                            # blobs of different sizes and shades
        cx, cy, r = rnd.randrange(n), rnd.randrange(n), rnd.choice([2, 3, 4, 6, 9, 14])
        shade = rnd.choice([0.05, 0.2, 0.8, 0.95])     # dark or light rock, sharp-edged
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy <= r * r:
                    row = img[(cy + dy) % n]                # wraps: the texture tiles seamlessly
                    row[(cx + dx) % n] = shade
    raw = b"".join(bytes([0]) + bytes(
        max(0, min(255, int(v * 255 + rnd.uniform(-12, 12)))) for v in row) for row in img)
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    png = (bytes([137, 80, 78, 71, 13, 10, 26, 10]) + chunk(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 0, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(png)


def floor_tiles(x0, x1, y0, y1, size=2.0):
    """Visual-only textured floor (1 mm above the ground) in size x size tiles: one texture
    per tile keeps ~4 mm per pixel, enough detail for the flow camera at 0.2..2 m."""
    vis = []
    x = x0
    while x < x1 - 1e-6:
        y = y0
        while y < y1 - 1e-6:
            vis.append(f"""
        <visual name="t_{len(vis)}">
          <pose>{x + size / 2:.3f} {y + size / 2:.3f} 0.001 0 0 0</pose>
          <geometry><plane><normal>0 0 1</normal><size>{size} {size}</size></plane></geometry>
          <material>
            <diffuse>1 1 1 1</diffuse>
            <pbr><metal><albedo_map>textures/rock.png</albedo_map></metal></pbr>
          </material>
        </visual>""")
            y += size
        x += size
    return f"""
    <model name="floor_texture">
      <static>true</static>
      <link name="link">{"".join(vis)}
      </link>
    </model>"""


def fuel(name, model, x, y, z=0.0, yaw=0.0):
    return f"""
    <include>
      <name>{name}</name>
      <uri>{FUEL}{model}</uri>
      <pose>{x} {y} {z} 0 0 {yaw}</pose>
    </include>"""


def subt_cave():
    """DARPA SubT cave tiles from Gazebo Fuel (downloaded on first run, then cached).

    Tiles are 25 m squares (as laid out in the SubT simple_cave worlds).
    """
    return "".join([
        fuel("tile_start", "Cave Starting Area", 0, 0),
        fuel("tile_1", "Cave Straight 01", 25, 0),
        fuel("tile_2", "Cave Straight 02", 50, 0),
        fuel("tile_3", "Cave Corner 01", 75, 0),
    ])


def rbox(name, cx, cy, cz, sx, sy, sz, yaw, rgb="0.45 0.42 0.4"):
    """Static box rotated by yaw (rad) about z, centred at (cx, cy, cz)."""
    g = f"<geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry>"
    return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{cx:.3f} {cy:.3f} {cz:.3f} 0 0 {yaw:.5f}</pose>
      <link name="link">
        <collision name="c">{g}</collision>
        <visual name="v">{g}<material><diffuse>{rgb} 1</diffuse></material></visual>
      </link>
    </model>"""


def _offset_line(segs, i, d):
    """Segment i of the centre line shifted sideways by d (+ = left)."""
    (ax, ay), (bx, by) = segs[i]
    L = math.hypot(bx - ax, by - ay)
    nx, ny = -(by - ay) / L, (bx - ax) / L
    return (ax + nx * d, ay + ny * d), (bx + nx * d, by + ny * d)


def _intersect(p1, p2, p3, p4):
    """Intersection of lines p1p2 and p3p4, None if (nearly) parallel."""
    d = (p2[0] - p1[0]) * (p4[1] - p3[1]) - (p2[1] - p1[1]) * (p4[0] - p3[0])
    if abs(d) < 1e-6:
        return None
    t = ((p3[0] - p1[0]) * (p4[1] - p3[1]) - (p3[1] - p1[1]) * (p4[0] - p3[0])) / d
    return p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])


def winding_tunnel(points, widths, heights, t=0.3, pillars=()):
    """A tunnel along a polyline: segment i runs points[i] -> points[i+1] with its own width and
    height. Walls follow the offset (mitred) polylines; a width change on a straight joint gets a
    step face. Returns (sdf models, metadata for the window: centre line, end point)."""
    segs = list(zip(points[:-1], points[1:]))
    n = len(segs)
    parts = []
    for side in (+1, -1):
        offs = [side * (w / 2 + t / 2) for w in widths]      # wall centre lines (inner face = w/2)
        pts = [(_offset_line(segs, 0, offs[0])[0], 0)]
        for i in range(n - 1):
            a1, a2 = _offset_line(segs, i, offs[i])
            b1, b2 = _offset_line(segs, i + 1, offs[i + 1])
            q = _intersect(a1, a2, b1, b2)
            if q is None:                                     # straight joint, width change: step
                pts += [(a2, i), (b1, i + 1)]
            else:
                pts.append((q, i + 1))
        pts.append((_offset_line(segs, n - 1, offs[-1])[1], n - 1))
        for k in range(len(pts) - 1):
            (ax, ay), _ = pts[k]
            (bx, by), si = pts[k + 1]
            si = min(si, n - 1)
            L = math.hypot(bx - ax, by - ay)
            if L < 1e-3:
                continue
            h = max(heights[max(0, si - 1)], heights[si]) + t
            parts.append(rbox(f"wall_{'l' if side > 0 else 'r'}_{k}", (ax + bx) / 2, (ay + by) / 2, h / 2,
                              L + t, t, h, math.atan2(by - ay, bx - ax)))
    tiles = []
    for i, ((ax, ay), (bx, by)) in enumerate(segs):
        L = math.hypot(bx - ax, by - ay)
        yaw = math.atan2(by - ay, bx - ax)
        w, h = widths[i], heights[i]
        # ceiling: the segment plus half a width at each end (covers the corners)
        ext = w / 2 + t
        cxm, cym = (ax + bx) / 2, (ay + by) / 2
        parts.append(rbox(f"ceiling_{i}", cxm, cym, h + t / 2, L + 2 * ext, w + 2 * t, t, yaw, "0.35 0.33 0.32"))
        # textured floor tiles (visual only) for the optical-flow camera
        ntile = max(1, int(math.ceil((L + w) / 2.0)))
        for k in range(ntile):
            s = -w / 2 + (k + 0.5) * (L + w) / ntile
            tx, ty = ax + math.cos(yaw) * s, ay + math.sin(yaw) * s
            tiles.append(f"""
        <visual name="t_{i}_{k}">
          <pose>{tx:.3f} {ty:.3f} {0.001 + 0.0002 * (i % 3):.4f} 0 0 {yaw:.5f}</pose>
          <geometry><plane><normal>0 0 1</normal><size>{(L + w) / ntile:.3f} {w:.3f}</size></plane></geometry>
          <material>
            <diffuse>1 1 1 1</diffuse>
            <pbr><metal><albedo_map>textures/rock.png</albedo_map></metal></pbr>
          </material>
        </visual>""")
    # end walls
    for name, (px, py), (qx, qy), w, h in (("end_back", points[0], points[1], widths[0], heights[0]),
                                           ("end_front", points[-1], points[-2], widths[-1], heights[-1])):
        yaw = math.atan2(qy - py, qx - px)
        parts.append(rbox(name, px - math.cos(yaw) * t / 2, py - math.sin(yaw) * t / 2, (h + t) / 2,
                          t, w + 2 * t, h + t, yaw))
    for k, (px, py, r) in enumerate(pillars):
        parts.append(rbox(f"pillar_{k}", px, py, 1.3, 2 * r, 2 * r, 2.6, 0.0, "0.5 0.4 0.3"))
    parts.append(f"""
    <model name="floor_texture">
      <static>true</static>
      <link name="link">{"".join(tiles)}
      </link>
    </model>""")
    meta = {"winding": True, "centerline": [list(p) for p in points], "widths": widths,
            "heights": heights, "end": list(points[-1]), "spawn": list(points[0]),
            "length": sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segs)}
    return "".join(parts), meta


def tunnel_hard():
    """~70 m winding tunnel: straight, 45 deg left bend, long narrow part, 90 deg right turn,
    low ceiling (1.0 m), 90 deg left turn, wide hall with a pillar, end wall."""
    points = [(-1.5, 0), (12, 0), (20, 8), (30, 8), (30, -4), (42, -4), (52, -4), (58, -4)]
    widths = [2.0, 1.8, 1.2, 2.0, 1.6, 3.0, 2.0]
    heights = [2.2, 2.0, 1.4, 2.2, 1.0, 2.4, 2.2]
    pillars = [(47.0, -4.2, 0.25)]      # in the way (the front ray sees it): 1.45 m gap left, 1.05 m right
    return winding_tunnel(points, widths, heights, pillars=pillars)


OBST = "0.55 0.42 0.3"     # obstacle colour


def tests():
    """The 10 tests: short caves (~16 m), each with ONE kind of obstacle. The drone starts at
    the origin facing +x and must reach the end wall and land. Returns {name: (body, meta)}."""
    S = [(-1.5, 0), (16, 0)]               # a straight 17.5 m cave
    T = {}

    def add(key, title, desc, points=S, widths=(2.0,), heights=(2.2,), pillars=(), extra=()):
        body, meta = winding_tunnel(list(points), list(widths), list(heights), pillars=pillars)
        body += "".join(extra)
        meta.update(title=title, desc=desc)
        T[key] = (body, meta)

    add("test_01", "עמוד באמצע", "עמוד ברוחב 40 ס״מ באמצע הדרך, במערה ברוחב 2.4 מ׳",
        widths=(2.4,), pillars=[(8.0, 0.1, 0.2)])
    add("test_02", "קורה נמוכה בתקרה", "התקרה יורדת ל־1.0 מ׳ לאורך חצי מטר",
        extra=[rbox("beam", 7.9, 0, 1.6, 0.5, 2.0, 1.2, 0.0, OBST)])
    add("test_03", "מדרגה ברצפה", "בליטה של 25 ס״מ ברצפה לאורך 2 מ׳, לכל הרוחב",
        extra=[rbox("floor_step", 8.0, 0, 0.125, 2.0, 2.0, 0.25, 0.0, OBST)])
    add("test_04", "היצרות", "המערה נהיית צרה ל־1.1 מ׳ לאורך 2 מ׳",
        extra=[rbox("choke_l", 8.0, 0.775, 1.1, 2.0, 0.45, 2.2, 0.0, OBST),
               rbox("choke_r", 8.0, -0.775, 1.1, 2.0, 0.45, 2.2, 0.0, OBST)])
    add("test_05", "פנייה של 90° ימינה", "8 מ׳ ישר ואז פנייה חדה ימינה",
        points=[(-1.5, 0), (8, 0), (8, -8)], widths=(2.0, 2.0), heights=(2.2, 2.2))
    add("test_06", "עיקול S", "45° שמאלה ומיד 45° ימינה",
        points=[(-1.5, 0), (4, 0), (8, 4), (14, 4)], widths=(2.0, 2.0, 2.0), heights=(2.2, 2.2, 2.2))
    add("test_07", "בליטה מהקיר", "סלע בולט 90 ס״מ מהקיר השמאלי, ונשאר מעבר של 1.5 מ׳ מימין",
        widths=(2.4,), extra=[rbox("bulge", 8.0, 0.75, 1.1, 2.0, 0.9, 2.2, 0.0, OBST)])
    add("test_08", "צינור תלוי", "צינור לרוחב המערה בגובה 0.95 מ׳ (עובי 15 ס״מ)",
        extra=[rbox("pipe", 8.0, 0, 1.025, 0.15, 2.0, 0.15, 0.0, OBST)])
    add("test_09", "פתח בקיר", "קיר לרוחב המערה עם פתח של 1.0 × 1.3 מ׳ באמצע",
        extra=[rbox("door_l", 8.0, 0.75, 1.1, 0.2, 0.5, 2.2, 0.0, OBST),
               rbox("door_r", 8.0, -0.75, 1.1, 0.2, 0.5, 2.2, 0.0, OBST),
               rbox("door_top", 8.0, 0, 1.75, 0.2, 1.0, 0.9, 0.0, OBST)])
    add("test_10", "צינור נמוך וצר", "קטע של 4 מ׳ ברוחב 1.2 ובגובה 0.95 מ׳",
        points=[(-1.5, 0), (6, 0), (10, 0), (16, 0)], widths=(2.0, 1.2, 2.0), heights=(2.2, 0.95, 2.2))
    return T


def blind_3pillars(seed=2911, w=2.6, title="מבחן 3 העמודים (בהתחלה עיוור)"):
    """Blind test: one 30 m cave (2.6 m wide) with THREE pillars at random spots Rob1 has never
    seen: one left of the centre line, one right, one near the middle, in random order and
    distance. Each leaves at least one gap >= 0.95 m (the drone is 0.63 m wide at the props)."""
    rnd = random.Random(seed)
    slots = [(-0.55, -0.25), (0.25, 0.55), (-0.12, 0.12)]          # right of, left of, middle
    rnd.shuffle(slots)
    xs = sorted(rnd.uniform(a, a + 3.0) for a in (5.0, 13.0, 21.0))
    xs = [x_ - 4.0 for x_ in xs]        # shortened: the same pillars 4 m closer (first at ~3.6 m)
    pillars = []
    for x_, (lo, hi) in zip(xs, slots):
        r_ = rnd.uniform(0.17, 0.25)
        y_ = rnd.uniform(lo, hi)
        assert max(w / 2 - (y_ + r_), (y_ - r_) + w / 2) >= 0.95
        pillars.append((round(x_, 2), round(y_, 2), round(r_, 2)))
    body, meta = winding_tunnel([(-1.5, 0), (26, 0)], [w], [2.2], pillars=pillars)
    meta.update(title=title, pillars=pillars,
                desc=f"מערה של 27.5 מ׳ ברוחב {w:g} מ׳ עם שלושה עמודים במקומות אקראיים "
                     "(אחד משמאל למרכז, אחד מימין ואחד באמצע). Rob1 לא ראה אותה ולא שונה לפניה.")
    return body, meta


def apartment(meta_path, height=2.6):
    """An apartment from a wall JSON (tools/apartment/export_flat.py, meters, Gazebo ENU).

    The SAME map as Yaron's 2D sim: every wall is his centerline + thickness, as a box with no
    end caps (like his thick_segment). No ceiling and no furniture (his sim has neither).
    The floor gets the flow texture over the whole flat: optical flow needs it to see motion.
    """
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    t = meta["wall_thickness_m"]
    parts = []
    for i, (x1, y1, x2, y2) in enumerate(meta["walls"]):
        if abs(y1 - y2) < 1e-6:          # along x
            x0, x1_ = sorted((x1, x2))
            parts.append(box(f"wall_{i}", x0, x1_, y1 - t / 2, y1 + t / 2, 0, height, "0.85 0.84 0.8"))
        elif abs(x1 - x2) < 1e-6:        # along y
            y0, y1_ = sorted((y1, y2))
            parts.append(box(f"wall_{i}", x1 - t / 2, x1 + t / 2, y0, y1_, 0, height, "0.85 0.84 0.8"))
        else:                            # diagonal: rotated box about its centre
            L = math.hypot(x2 - x1, y2 - y1)
            parts.append(rbox(f"wall_{i}", (x1 + x2) / 2, (y1 + y2) / 2, height / 2, L, t, height,
                              math.atan2(y2 - y1, x2 - x1), "0.85 0.84 0.8"))
    w, h = meta["size_m"]
    # 4 m tiles: 20 visuals instead of 72 (software rendering in WSL is the bottleneck). 512 px over
    # 4 m = 8 mm per pixel, the same as the flow camera's own pixel on the floor at 1.1 m (100 px, 42 deg).
    parts.append(floor_tiles(0.0, math.ceil(w / 4) * 4, -math.ceil(h / 4) * 4, 0.0, size=4.0))
    return "".join(parts)


def main():
    rock_texture(HERE / "textures" / "rock.png")
    # Yaron's flat (worlds/yaron_flat.json from tools/apartment/export_flat.py). CaveAero stays on
    # (ground effect, wall pull), dust is off: a flat is not a dusty cave. Prop strike is off: the
    # drone there is the 36 cm cage (models/x500_flow_cage), the props sit inside it; CaveAero's strike
    # rays assume the bare x500 props (38 cm from the centre). Crash = cage touching a wall.
    # Near-wall air effects in Yaron's flat (2026-12-03). The full CaveAero model (x500: 14 cm rotor
    # radius, turbulence 6 % of thrust) turned the drone and crashed his strategy at ~70 s; without it
    # 265 s, no crash. Until Gal's logs calibrate it:
    #   yaron_flat        MILD (default): scaled to Gal's ~5" props (R 6.35 cm -> wall pull (R/d)^2 is
    #                     ~1/5), turbulence force/torque about 1/3, wake memory shorter
    #   yaron_flat_noair  effects off (clean A/B control)
    #   yaron_flat_aero   the full x500-scale model, as before
    mild = {"rotor_radius": 0.0635, "turb_force_k": 0.02, "turb_torque_k": 0.0015,
            "wake_turb_gain": 0.5, "wake_tau": 5.0}
    flat = HERE / "yaron_flat.json"
    if flat.exists():
        body = apartment(flat)
        for name, kw in (("yaron_flat", {"aero_extra": mild}), ("yaron_flat_noair", {"effects": False}),
                         ("yaron_flat_aero", {})):
            (HERE / f"{name}.sdf").write_text(world(name, body, dust=False, prop_strike=False, **kw),
                                              encoding="utf-8", newline="\n")
            print("wrote", HERE / f"{name}.sdf")
    bb, bm = blind_3pillars()
    (HERE / "blind_3pillars.json").write_text(json.dumps(bm, indent=1, ensure_ascii=False), encoding="utf-8", newline=chr(10))
    (HERE / "blind_3pillars.sdf").write_text(world("blind_3pillars", bb), encoding="utf-8", newline=chr(10))
    # a NEW blind route: other seed, other width; Rob1 is not changed for it
    bb2, bm2 = blind_3pillars(seed=7342, w=2.4, title="מבחן עיוור חדש: 3 עמודים אחרים")
    (HERE / "blind_b.json").write_text(json.dumps(bm2, indent=1, ensure_ascii=False), encoding="utf-8", newline=chr(10))
    (HERE / "blind_b.sdf").write_text(world("blind_b", bb2), encoding="utf-8", newline=chr(10))
    hard_body, hard_meta = tunnel_hard()
    (HERE / "tunnel_hard.json").write_text(json.dumps(hard_meta, indent=1), encoding="utf-8", newline="\n")
    test_worlds = {}
    for name, (body, meta) in tests().items():
        (HERE / f"{name}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
        test_worlds[name] = world(name, body)
    out = {
        **test_worlds,
        "tunnel_hard": world("tunnel_hard", hard_body),
        "tunnel_box": world("tunnel_box", tunnel_box()),
        "subt_cave": world("subt_cave", subt_cave()),
        "tunnel_box_noaero": world("tunnel_box_noaero", tunnel_box(), effects=False),  # A/B control
        "open_air": world("open_air", "", aero=False),
    }
    for name, sdf in out.items():
        (HERE / f"{name}.sdf").write_text(sdf, encoding="utf-8", newline="\n")
        print("wrote", HERE / f"{name}.sdf")


if __name__ == "__main__":
    main()
