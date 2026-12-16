"""Flight video with Yaron's analysis on it: for every frame, the point matches between the reference picture in use
and the current picture, drawn as arrows (wall_flow_v3: LK / wide search + homography), plus the black-box numbers.

    python flowvideo.py <flight folder> [out.mp4]

The reference in use is followed from the black box: the first frame, then a new one each time the code locks a new
reference (the rekeys counter goes up, or the height lock when the phase becomes hold). Nothing here flies.
"""
import csv, glob, os, subprocess, sys

import cv2
import numpy as np

import wall_flow_v3 as wf

HERE = os.path.dirname(os.path.abspath(__file__))
FF = r"C:\Users\User\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-7.1.1-full_build\bin\ffmpeg.exe"


def arrows(ref, cur):
    """-> (points in ref, points in cur) of the consistent matches, or None (same fit as wall_flow_v3)."""
    try:
        _, x, y, _ = wf.fit(ref, cur)
        return x, y
    except BaseException:                                  # its fit() ends with SystemExit when nothing matches
        return None


def make(flight_dir, out_mp4):
    files = sorted(glob.glob(os.path.join(flight_dir, "frames", "*.jpg")))
    if not files:
        return None
    times = [float(os.path.basename(f).split("_t")[1][:-4]) for f in files]
    rows = list(csv.DictReader(open(os.path.join(flight_dir, "log.csv"), encoding="utf-8", errors="replace")))
    rt = np.array([float(r["t"]) for r in rows]) if rows else np.array([0.0])
    tmp = out_mp4 + ".raw.mp4"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), 20, (1280, 480))
    ref_gray, ref_img, ref_t, last_key = None, None, 0.0, None
    for f, t in zip(files, times):
        img = cv2.imread(f)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        row = rows[int(np.argmin(np.abs(rt - t)))] if rows else {}
        key = (row.get("rekeys"), row.get("phase") == "hold")
        if ref_gray is None or key != last_key:            # the code took a new reference here
            ref_gray, ref_img, ref_t, last_key, new_ref = gray, img, t, key, True
        else:
            new_ref = False
        canvas = cv2.resize(img, (640, 480))
        left = cv2.resize(ref_img, (640, 480))
        sx, sy = 640 / gray.shape[1], 480 / gray.shape[0]
        m = None if new_ref else arrows(ref_gray, gray)
        if m is not None:
            for a, b in zip(*m):
                p0 = (int(a[0] * sx), int(a[1] * sy)); p1 = (int(b[0] * sx), int(b[1] * sy))
                cv2.arrowedLine(canvas, p0, p1, (0, 230, 255), 1, cv2.LINE_AA, tipLength=0.25)
                cv2.circle(left, p0, 3, (0, 230, 255), 1, cv2.LINE_AA)        # the same point in the reference
            # the overall shift of the picture, from the middle
            d = (np.median(m[1], axis=0) - np.median(m[0], axis=0)) * [sx, sy]
            c = (320, 240)
            cv2.arrowedLine(canvas, c, (int(c[0] + d[0] * 3), int(c[1] + d[1] * 3)), (0, 0, 255), 3, cv2.LINE_AA, tipLength=0.2)
        label = "NEW REFERENCE" if new_ref else (f"{len(m[0])} matches" if m is not None else "no match")
        lines = [f"t {t:5.2f}s  {row.get('phase', '')}  {label}",
                 f"x {row.get('x', '')}  y {row.get('y', '')}  s {row.get('s', '')}",
                 f"sent: roll {row.get('roll', '')}  pitch {row.get('pitch', '')}  thr {row.get('thr', '')}"]
        for i, ln in enumerate(lines):
            cv2.putText(canvas, ln, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, ln, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(left, f"REFERENCE (taken at {ref_t:.2f}s)", (8, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(left, f"REFERENCE (taken at {ref_t:.2f}s)", (8, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 255, 120), 1, cv2.LINE_AA)
        cv2.putText(canvas, "NOW", (8, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, "NOW", (8, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 200, 255), 1, cv2.LINE_AA)
        both = np.hstack([left, canvas]); cv2.line(both, (640, 0), (640, 480), (255, 255, 255), 2)
        vw.write(both)
    vw.release()
    subprocess.run([FF, "-nostdin", "-loglevel", "error", "-y", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p", out_mp4],
                   timeout=300)
    os.remove(tmp)
    return out_mp4 if os.path.exists(out_mp4) else None


if __name__ == "__main__":
    d = sys.argv[1]
    name = os.path.basename(os.path.normpath(d))
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "results", name[:8], name + "-flow.mp4")
    print(make(d, out))
