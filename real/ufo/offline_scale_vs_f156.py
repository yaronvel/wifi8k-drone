#!/usr/bin/env python3
"""Offline scale of every saved frame vs frame 156.

One LK+Sim2 estimate and one edge-normal estimate per frame. Independent:
edge is not seeded from LK. Reference is frame 156 of the requested run.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from edge_normal_scale import estimate_edge_normal_scale
from lk_sim2_estimator import estimate_lk_sim2

_FRAME_RE = re.compile(r"^(\d+)_t([0-9.]+)\.jpg$")


def load_frames(frames_dir: str):
    out = []
    for fn in os.listdir(frames_dir):
        m = _FRAME_RE.match(fn)
        if not m:
            continue
        out.append((int(m.group(1)), float(m.group(2)), os.path.join(frames_dir, fn)))
    out.sort()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="20261218-203342-wallhover")
    ap.add_argument("--ref", type=int, default=156)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    run_dir = os.path.join(HERE, "flights", args.run)
    frames_dir = os.path.join(run_dir, "frames")
    frames = load_frames(frames_dir)
    by_id = {fid: (t, path) for fid, t, path in frames}
    if args.ref not in by_id:
        raise SystemExit(f"frame {args.ref} not found in {frames_dir}")

    ref_t, ref_path = by_id[args.ref]
    ref_bgr = cv2.imread(ref_path, cv2.IMREAD_COLOR)
    ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    if ref_bgr is None:
        raise SystemExit(f"failed to read {ref_path}")

    out_path = args.out or os.path.join(run_dir, f"s_vs_frame{args.ref}.csv")
    fields = [
        "frame_id",
        "t",
        "ref_frame_id",
        "lk_s",
        "lk_delta_s",
        "lk_ok",
        "lk_scale_valid",
        "lk_inliers",
        "lk_reason",
        "edge_s",
        "edge_delta_s",
        "edge_ok",
        "edge_scale_valid",
        "edge_inliers",
        "edge_reason",
    ]

    n = len(frames)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, (fid, t, path) in enumerate(frames, 1):
            cur_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
            cur_gray = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY)
            lk = estimate_lk_sim2(ref_gray, cur_gray)
            edge = estimate_edge_normal_scale(
                ref_bgr,
                cur_bgr,
                init_tx=0.0,
                init_ty=0.0,
                init_theta_deg=0.0,
                init_scale=1.0,
            )
            lk_s = float(lk.scale_raw) if lk.ok else float("nan")
            edge_s = float(edge.scale) if edge.ok or edge.scale_valid else float(edge.scale)
            # Always record the raw estimate; validity is a separate column.
            if not (edge.scale == edge.scale):  # NaN
                edge_s = float("nan")
            row = {
                "frame_id": fid,
                "t": f"{t:.3f}",
                "ref_frame_id": args.ref,
                "lk_s": "" if lk_s != lk_s else f"{lk_s:.6f}",
                "lk_delta_s": "" if lk_s != lk_s else f"{lk_s - 1.0:.6f}",
                "lk_ok": int(bool(lk.ok)),
                "lk_scale_valid": int(bool(lk.scale_valid)),
                "lk_inliers": int(lk.n_inliers or 0),
                "lk_reason": lk.scale_rejection_reason or "",
                "edge_s": "" if edge_s != edge_s else f"{float(edge.scale):.6f}",
                "edge_delta_s": ""
                if edge.scale != edge.scale
                else f"{float(edge.scale) - 1.0:.6f}",
                "edge_ok": int(bool(edge.ok)),
                "edge_scale_valid": int(bool(edge.scale_valid)),
                "edge_inliers": int(edge.n_inliers or 0),
                "edge_reason": edge.scale_rejection_reason or "",
            }
            w.writerow(row)
            if i == 1 or i % 50 == 0 or i == n:
                print(f"{i}/{n} frame {fid}", flush=True)

    print(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
