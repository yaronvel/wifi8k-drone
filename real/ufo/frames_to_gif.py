#!/usr/bin/env python3
"""Build an animated GIF from a wall-hover flight's saved JPEG frames.

Default: newest flights/*/ with a frames/ directory.
Camera frames only (NNNNN_t….jpg) — skips diag_* overlays.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
FLIGHTS = os.path.join(HERE, "flights")
FRAME_RE = re.compile(r"^(\d{5})_t(\d+\.\d+)\.jpe?g$", re.IGNORECASE)


def newest_flight(root: str) -> str:
    names = []
    for n in os.listdir(root):
        d = os.path.join(root, n)
        fr = os.path.join(d, "frames")
        if os.path.isdir(fr) and any(
            FRAME_RE.match(f) for f in os.listdir(fr)
        ):
            names.append(n)
    if not names:
        raise FileNotFoundError(f"no flights with numbered frames under {root}")
    names.sort()
    return names[-1]


def list_camera_frames(frames_dir: str) -> list[tuple[float, str]]:
    out = []
    for name in os.listdir(frames_dir):
        m = FRAME_RE.match(name)
        if not m:
            continue
        out.append((float(m.group(2)), os.path.join(frames_dir, name)))
    out.sort(key=lambda x: (x[0], x[1]))
    return out


def load_resized(path: str, max_width: int) -> Image.Image:
    im = Image.open(path).convert("RGB")
    if max_width > 0 and im.width > max_width:
        h = int(round(im.height * (max_width / float(im.width))))
        im = im.resize((max_width, max(1, h)), Image.Resampling.BILINEAR)
    return im


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--flight",
        default="",
        help="flight id under flights/ (default: newest with frames)",
    )
    ap.add_argument(
        "-o",
        "--output",
        default="",
        help="output GIF path (default: flights/<id>/frames.gif)",
    )
    ap.add_argument(
        "--fps",
        type=float,
        default=10.0,
        help="playback frames per second (default 10)",
    )
    ap.add_argument(
        "--stride",
        type=int,
        default=1,
        help="keep every Nth camera frame (default 1 = all)",
    )
    ap.add_argument(
        "--max-width",
        type=int,
        default=320,
        help="downscale width in px; 0 = native (default 320)",
    )
    ap.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="optional cap on number of frames after stride (0 = all)",
    )
    args = ap.parse_args(argv)

    flight_id = args.flight.strip() or newest_flight(FLIGHTS)
    frames_dir = os.path.join(FLIGHTS, flight_id, "frames")
    if not os.path.isdir(frames_dir):
        print(f"no frames dir: {frames_dir}", file=sys.stderr)
        return 1

    pairs = list_camera_frames(frames_dir)
    if not pairs:
        print(f"no camera JPEGs in {frames_dir}", file=sys.stderr)
        return 1

    stride = max(1, int(args.stride))
    pairs = pairs[::stride]
    if args.max_frames > 0:
        pairs = pairs[: int(args.max_frames)]

    fps = max(0.5, float(args.fps))
    duration_ms = int(round(1000.0 / fps))
    out_path = args.output.strip() or os.path.join(FLIGHTS, flight_id, "frames.gif")

    print(
        f"flight {flight_id}: {len(pairs)} frames → {out_path} "
        f"({fps:g} fps, stride={stride}, max_width={args.max_width})"
    )
    images = [load_resized(p, int(args.max_width)) for _, p in pairs]
    images[0].save(
        out_path,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    size_mb = os.path.getsize(out_path) / (1024.0 * 1024.0)
    print(f"wrote {out_path} ({size_mb:.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
