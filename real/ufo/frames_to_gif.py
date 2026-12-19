#!/usr/bin/env python3
"""Build an animated GIF from a wall-hover flight's saved JPEG frames.

Default: newest flights/*/ with a frames/ directory.
Camera frames only (NNNNN_t….jpg) — skips diag_* overlays.
Each GIF frame is stamped with that camera frame's elapsed run time, plus a
3D arrow for the pose the drone wants: +x points right, y is relative to the
altitude lock, and s > 1 (too close) points back away from the wall.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import math
import os
import re
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
FLIGHTS = os.path.join(HERE, "flights")
FRAME_RE = re.compile(r"^(\d{5})_t(\d+\.\d+)\.jpe?g$", re.IGNORECASE)
_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
)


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


def list_camera_frames(frames_dir: str) -> list[tuple[int, float, str]]:
    out = []
    for name in os.listdir(frames_dir):
        m = FRAME_RE.match(name)
        if not m:
            continue
        out.append((int(m.group(1)), float(m.group(2)), os.path.join(frames_dir, name)))
    out.sort(key=lambda x: (x[1], x[0], x[2]))
    return out


def _finite(value) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return v


def flight_lock_y(rows: list[dict]) -> float | None:
    """Altitude lock used as the y origin. Prefer the recorded lock target."""
    for row in rows:
        lock = _finite(row.get("y_lock_target"))
        if lock is not None:
            return lock
    for row in rows:
        if str(row.get("alt_locked") or "") in ("1", "1.0", "true", "True"):
            base = _finite(row.get("y_baseline"))
            if base is not None:
                return base
    return None


def load_frame_poses(log_path: str) -> tuple[dict[int, tuple[float, float, float]], float | None]:
    """Last log pose per camera frame_id, and the flight's lock y.

    Returned pose is (x, y_rel, s). y_rel is image y minus the lock y.
    """
    if not os.path.isfile(log_path):
        return {}, None
    with open(log_path, newline="") as f:
        rows = list(csv.DictReader(f))
    lock_y = flight_lock_y(rows)
    poses: dict[int, tuple[float, float, float]] = {}
    for row in rows:
        fid = _finite(row.get("frame_id"))
        x = _finite(row.get("x"))
        y = _finite(row.get("y"))
        s = _finite(row.get("s"))
        if fid is None or x is None or y is None or s is None:
            continue
        origin = lock_y
        if origin is None:
            origin = _finite(row.get("y_baseline")) or 0.0
        poses[int(fid)] = (x, y - origin, s)
    return poses, lock_y


def pose_for_frame(
    poses: dict[int, tuple[float, float, float]],
    frame_ids: list[int],
    frame_id: int,
) -> tuple[float, float, float] | None:
    """Pose logged for this frame, or the latest earlier frame that has one."""
    if frame_id in poses:
        return poses[frame_id]
    i = bisect.bisect_right(frame_ids, frame_id) - 1
    if i < 0:
        return None
    return poses[frame_ids[i]]


def load_resized(path: str, max_width: int) -> Image.Image:
    im = Image.open(path).convert("RGB")
    if max_width > 0 and im.width > max_width:
        h = int(round(im.height * (max_width / float(im.width))))
        im = im.resize((max_width, max(1, h)), Image.Resampling.BILINEAR)
    return im


def _timestamp_font(width: int) -> ImageFont.ImageFont:
    size = max(12, int(round(width * 0.055)))
    for path in _FONT_CANDIDATES:
        if os.path.isfile(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def stamp_run_timestamp(im: Image.Image, t_s: float) -> Image.Image:
    """Burn the frame's elapsed run time onto a copy of the image."""
    out = im.copy()
    draw = ImageDraw.Draw(out)
    font = _timestamp_font(out.width)
    label = f"t={t_s:0.2f}s"
    pad = max(2, int(round(out.width * 0.012)))
    # textbbox is the tight ink box; anchor at pad,pad.
    bbox = draw.textbbox((0, 0), label, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    x0, y0 = pad, pad
    x1 = min(out.width - 1, x0 + tw + 2 * pad)
    y1 = min(out.height - 1, y0 + th + 2 * pad)
    draw.rectangle((x0, y0, x1, y1), fill=(0, 0, 0))
    # Shift so the glyph box starts inside the padding.
    draw.text((x0 + pad - bbox[0], y0 + pad - bbox[1]), label, font=font, fill=(255, 255, 255))
    return out


# Full-scale errors that map to one widget unit on the 3D arrow.
_X_FULL_PX = 40.0
_Y_FULL_PX = 40.0
_S_FULL = 0.15
_ARROW_MAX = 1.15


def desired_pose_vector(x: float, y_rel: float, s: float) -> tuple[float, float, float]:
    """Where the drone wants to move, in widget units.

    Front-camera signs:
      x > 0  picture right, drone drifted left  -> want to move right
      y_rel > 0  picture down, drone climbed    -> want to move down
      s > 1  picture grew, drone came closer    -> want to move back
    Axes returned: +x right, +y up, +z back (away from the wall).
    """
    vx = float(x) / _X_FULL_PX
    vy = -float(y_rel) / _Y_FULL_PX
    vz = (float(s) - 1.0) / _S_FULL
    mag = math.sqrt(vx * vx + vy * vy + vz * vz)
    if mag > _ARROW_MAX:
        scale = _ARROW_MAX / mag
        vx, vy, vz = vx * scale, vy * scale, vz * scale
    return vx, vy, vz


def _project(vx: float, vy: float, vz: float, origin: tuple[float, float], scale: float) -> tuple[float, float]:
    # Oblique view: +x right, +y up, +z back shifts right and down.
    ox, oy = origin
    return ox + scale * (vx + 0.48 * vz), oy - scale * vy + scale * 0.30 * vz


def _axis_label_font(width: int) -> ImageFont.ImageFont:
    size = max(10, int(round(width * 0.038)))
    for path in _FONT_CANDIDATES:
        if os.path.isfile(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def draw_pose_arrow(
    im: Image.Image,
    pose: tuple[float, float, float] | None,
    lock_y: float | None,
) -> Image.Image:
    """Overlay a 3D desired-pose arrow and the x, y-lock, s readout."""
    base = im.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = base.size
    font = _axis_label_font(w)
    pad = max(3, int(round(w * 0.012)))
    panel_w = max(124, int(round(w * 0.50)))
    panel_h = max(108, int(round(h * 0.58)))
    x0 = w - panel_w - pad
    y0 = h - panel_h - pad
    draw.rectangle((x0, y0, w - pad, h - pad), fill=(0, 0, 0, 185))

    line_h = int(getattr(font, "size", 12))
    origin = (x0 + panel_w * 0.40, y0 + panel_h * 0.62)
    axis_len = min(panel_w, panel_h) * 0.34
    axes = (
        ((1.0, 0.0, 0.0), (255, 120, 120, 255), "+x"),
        ((0.0, 1.0, 0.0), (120, 230, 140, 255), "+y"),
        ((0.0, 0.0, 1.0), (130, 200, 255, 255), "back"),
    )
    for (ax, ay, az), color, name in axes:
        tip = _project(ax, ay, az, origin, axis_len)
        neg = _project(-0.28 * ax, -0.28 * ay, -0.28 * az, origin, axis_len)
        draw.line((neg, tip), fill=color, width=max(1, w // 180))
        draw.text((tip[0] + 2, tip[1] - line_h), name, font=font, fill=color)

    if pose is None:
        draw.text((x0 + pad, y0 + pad), "no pose", font=font, fill=(220, 220, 220, 255))
    else:
        x, y_rel, s = pose
        vx, vy, vz = desired_pose_vector(x, y_rel, s)
        tip = _project(vx, vy, vz, origin, axis_len)
        mag = math.hypot(tip[0] - origin[0], tip[1] - origin[1])
        arrow = (255, 220, 70, 255)
        if mag < 3.0:
            r = 4
            draw.ellipse(
                (origin[0] - r, origin[1] - r, origin[0] + r, origin[1] + r),
                outline=arrow,
                width=2,
            )
        else:
            draw.line((origin, tip), fill=arrow, width=max(3, w // 80))
            ang = math.atan2(tip[1] - origin[1], tip[0] - origin[0])
            head = max(10.0, w * 0.040)
            left = (
                tip[0] - head * math.cos(ang - 0.42),
                tip[1] - head * math.sin(ang - 0.42),
            )
            right = (
                tip[0] - head * math.cos(ang + 0.42),
                tip[1] - head * math.sin(ang + 0.42),
            )
            draw.polygon((tip, left, right), fill=arrow)
        lock_txt = f"y rel lock {lock_y:.0f}" if lock_y is not None else "y rel lock —"
        draw.text(
            (x0 + pad, y0 + pad),
            f"x {x:+.0f}   y {y_rel:+.0f}   s {s:.2f}",
            font=font,
            fill=(255, 255, 255, 255),
        )
        draw.text((x0 + pad, y0 + pad + line_h + 2), lock_txt, font=font, fill=(200, 200, 200, 255))

    return Image.alpha_composite(base, overlay).convert("RGB")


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

    log_path = os.path.join(FLIGHTS, flight_id, "log.csv")
    poses, lock_y = load_frame_poses(log_path)
    pose_ids = sorted(poses)
    if not poses:
        print(f"no pose rows in {log_path}; arrow will be omitted", file=sys.stderr)

    stride = max(1, int(args.stride))
    pairs = pairs[::stride]
    if args.max_frames > 0:
        pairs = pairs[: int(args.max_frames)]

    fps = max(0.5, float(args.fps))
    duration_ms = int(round(1000.0 / fps))
    out_path = args.output.strip() or os.path.join(FLIGHTS, flight_id, "frames.gif")

    lock_note = f", lock_y={lock_y:.1f}" if lock_y is not None else ""
    print(
        f"flight {flight_id}: {len(pairs)} frames → {out_path} "
        f"({fps:g} fps, stride={stride}, max_width={args.max_width}{lock_note})"
    )
    images = []
    for fid, t, p in pairs:
        im = stamp_run_timestamp(load_resized(p, int(args.max_width)), t)
        pose = pose_for_frame(poses, pose_ids, fid) if poses else None
        images.append(draw_pose_arrow(im, pose, lock_y))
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
