#!/usr/bin/env python3
"""grab_flow_image.py [out.png]: save one frame of the x500_flow downward camera (debug:
does the optical-flow camera actually see the textured floor?)."""
import struct
import sys
import threading
import zlib

from gz.msgs10.image_pb2 import Image
from gz.transport13 import Node

TOPIC = "/world/tunnel_box/model/x500_0/link/flow_link/sensor/flow_camera/image"
out = sys.argv[1] if len(sys.argv) > 1 else "logs/flow_cam.png"
got = threading.Event()


def png(path, w, h, rows, color):
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    raw = b"".join(bytes([0]) + r for r in rows)
    with open(path, "wb") as f:
        f.write(bytes([137, 80, 78, 71, 13, 10, 26, 10])
                + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2 if color else 0, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def cb(msg):
    if got.is_set():
        return
    w, h, step = msg.width, msg.height, msg.step
    d = msg.data
    bpp = step // w if w else 0
    rows = [d[y * step:y * step + w * bpp] for y in range(h)]
    color = bpp == 3
    png(out, w, h, rows, color)
    vals = list(d)
    print(f"{w}x{h} format={msg.pixel_format_type} bpp={bpp} min={min(vals)} max={max(vals)} "
          f"mean={sum(vals) / len(vals):.1f} -> {out}")
    got.set()


node = Node()
node.subscribe(Image, TOPIC, cb)
if not got.wait(10):
    print("no image in 10 s on", TOPIC)
