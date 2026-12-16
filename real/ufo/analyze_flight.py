"""Measure how the drone drifted in a recorded flight (black box video.mp4), from the picture alone.

The black-box video is the flight window: the camera picture (upright) fills the top 640 rows, with overlay text
in the top ~95 rows -> only rows 100..630 are used, so the features come from the scene, not from the text.
Per frame: shift vs the previous frame (px/s right/down) and zoom rate (closer/further), via vision_hold.
Output: drift.csv + drift.png (velocity over time, with the flight phases from log.csv).
Usage: python analyze_flight.py flights/<time>
"""
import csv, os, sys
import cv2
import numpy as np
from vision_hold import VisionHold


def main(d):
    cap = cv2.VideoCapture(os.path.join(d, "video.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 20
    modes = {}
    lp = os.path.join(d, "log.csv")
    if os.path.exists(lp):
        for r in csv.DictReader(open(lp, encoding="utf-8")):
            modes[round(float(r["t"]), 1)] = r["mode"]
    vh = VisionHold()
    rows, prev, i = [], None, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        crop = f[100:630]
        cur = vh._feat(crop)
        vx = vy = vs = np.nan
        n = 0
        if cur is not None and prev is not None:
            m = vh._between(prev, cur)
            if m is not None:
                vx, vy, vs, n = m[0] * fps, m[1] * fps, (m[2] - 1) * fps, m[3]
        prev = cur
        t = i / fps
        mode = modes.get(round(t, 1), "")
        rows.append((t, vx, vy, vs, n, mode))
        i += 1
    with open(os.path.join(d, "drift.csv"), "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["t", "vx_px_s", "vy_px_s", "zoom_per_s", "inliers", "mode"])
        for r in rows:
            w.writerow([f"{r[0]:.2f}"] + [("" if np.isnan(x) else f"{x:.1f}") for x in r[1:4]] + [r[4], r[5]])
    # summary per phase
    import collections
    ph = collections.defaultdict(list)
    for t, vx, vy, vs, n, mode in rows:
        if not np.isnan(vx):
            ph[mode.split(" ")[0]].append((vx, vy, vs))
    print(f"{d}: {len(rows)} frames at {fps:.0f} fps")
    for k, v in ph.items():
        a = np.array(v)
        print(f"  {k:9s} n={len(a):4d}  mean vx {a[:,0].mean():+7.1f}  vy {a[:,1].mean():+7.1f}  zoom {a[:,2].mean():+.3f}/s"
              f"   |v| median {np.median(np.hypot(a[:,0], a[:,1])):6.1f} px/s")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        a = np.array([(r[0], r[1], r[2]) for r in rows])
        fig, ax = plt.subplots(figsize=(10, 3.6))
        ax.plot(a[:, 0], a[:, 1], label="sideways (px/s, + = picture moves right = drone drifts left)")
        ax.plot(a[:, 0], a[:, 2], label="vertical (px/s, + = picture moves down = drone climbs)")
        last = None
        for t, *_, mode in rows:
            m = mode.split(" ")[0]
            if m != last and m:
                ax.axvline(t, color="gray", lw=0.6)
                ax.text(t, ax.get_ylim()[1] * 0.9, m, fontsize=8, rotation=90, va="top")
                last = m
        ax.set_xlabel("s"); ax.legend(fontsize=8, loc="lower left"); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(d, "drift.png"), dpi=110)
    except ImportError:
        pass


if __name__ == "__main__":
    main(sys.argv[1])
