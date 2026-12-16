#!/usr/bin/env python3
"""flat_view.py: the WHOLE flat from the start, like Yaron's 2D viewer, with the Gazebo drone on it.

Walls, doors (green), room names and the start come from worlds/<world>.json (the same map as
Yaron's sim). The drone is drawn at its TRUE Gazebo pose, with its trail. Same orientation as
his viewer: his map is Y-down, Gazebo is Y-up, so screen_y = -y_gazebo (north/top stays on top).

    python3 tools/apartment/flat_view.py [--world yaron_flat] [--snapshot logs/flat_view.png]
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import pygame
from gz.transport13 import Node
from gz.msgs10.pose_v_pb2 import Pose_V

REPO = Path(__file__).resolve().parents[2]
RADIUS_M = 0.386          # x500 prop-tip radius (scripts/autopilot.py PROP_TIP)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="yaron_flat")
    ap.add_argument("--snapshot", default=str(REPO / "logs" / "flat_view.png"))
    ap.add_argument("--height", type=int, default=820)
    args = ap.parse_args()
    meta = json.loads((REPO / "worlds" / f"{args.world}.json").read_text(encoding="utf-8"))
    W_M, H_M = meta["size_m"]
    t = meta["wall_thickness_m"]

    pose = {"p": None}

    def cb(msg):
        for q in msg.pose:
            if q.name == "x500_0":
                o = q.orientation
                yaw = math.atan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y * o.y + o.z * o.z))
                pose["p"] = (q.position.x, q.position.y, q.position.z, yaw)
                return
    node = Node()
    node.subscribe(Pose_V, f"/world/{args.world}/dynamic_pose/info", cb)

    pygame.init()
    k = (args.height - 60) / H_M                      # pixels per metre
    W, H = int(W_M * k) + 40, args.height
    os.environ.setdefault("SDL_VIDEO_WINDOW_POS", "1240,20")
    scr = pygame.display.set_mode((W, H))
    pygame.display.set_caption(f"{meta.get('title', args.world)}  -  Gazebo")
    font = pygame.font.SysFont("dejavusans", 13)
    big = pygame.font.SysFont("dejavusans", 16, bold=True)
    sx = lambda x: 20 + x * k
    sy = lambda y: 40 + (-y) * k                     # Gazebo y up -> screen down (his Y-down map)
    trail, last_snap = [], 0.0
    clock = pygame.time.Clock()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_c:
                trail.clear()
        scr.fill((245, 244, 240))
        for x1, y1, x2, y2 in meta["walls"]:
            if abs(y1 - y2) < 1e-6:
                r = pygame.Rect(sx(min(x1, x2)), sy(y1 + t / 2), abs(x2 - x1) * k, t * k)
            else:
                r = pygame.Rect(sx(x1 - t / 2), sy(max(y1, y2)), t * k, abs(y2 - y1) * k)
            pygame.draw.rect(scr, (60, 60, 66), r)
        for d in meta["doors"]:
            a, b, c, e_ = d["seg"]
            pygame.draw.line(scr, (40, 170, 80), (sx(a), sy(b)), (sx(c), sy(e_)), 4)
        for room in meta["rooms"]:
            cx, cy = room.get("label_m") or (None, None)
            if cx is None and room["polygon"]:
                p = room["polygon"]
                cx, cy = sum(q[0] for q in p) / len(p), sum(q[1] for q in p) / len(p)
            if cx is not None:
                s = font.render(room["name"], True, (110, 110, 140))
                scr.blit(s, (sx(cx) - s.get_width() / 2, sy(cy) - 7))
        st = meta["start_m"]
        pygame.draw.circle(scr, (220, 60, 60), (sx(st[0]), sy(st[1])), 5, 2)
        p = pose["p"]
        if p:
            if not trail or math.hypot(p[0] - trail[-1][0], p[1] - trail[-1][1]) > 0.02:
                trail.append(p[:2])
            if len(trail) > 1:
                pygame.draw.lines(scr, (30, 110, 220), False, [(sx(a), sy(b)) for a, b in trail], 2)
            x, y, z, yaw = p
            pygame.draw.circle(scr, (30, 110, 220), (sx(x), sy(y)), max(3, int(RADIUS_M * k)), 1)
            pygame.draw.circle(scr, (30, 110, 220), (sx(x), sy(y)), 4)
            pygame.draw.line(scr, (230, 120, 20), (sx(x), sy(y)),
                             (sx(x + 0.5 * math.cos(yaw)), sy(y + 0.5 * math.sin(yaw))), 3)
            txt = f"x={x:.2f}  y={y:.2f}  z={z:.2f} m   yaw={math.degrees(yaw):.0f}°"
        else:
            txt = "waiting for the drone pose from Gazebo..."
        scr.blit(big.render(f"{args.world}: same map as Yaron's sim  (Gazebo, true position)", True, (40, 40, 50)), (20, 10))
        scr.blit(font.render(txt + "     C = clear trail", True, (60, 60, 70)), (20, H - 22))
        pygame.display.flip()
        if args.snapshot and time.time() - last_snap > 2:
            pygame.image.save(scr, args.snapshot)
            last_snap = time.time()
        clock.tick(20)


if __name__ == "__main__":
    sys.exit(main())
