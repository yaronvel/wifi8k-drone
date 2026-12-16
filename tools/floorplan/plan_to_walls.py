"""Floor plan image -> wall map for a 2D drone simulation.

    python plan_to_walls.py sample_floorplan.jpg --cm-per-px 2.7

Writes next to the image:
  <name>_walls.json   {"cm_per_px", "size_m": [w, h], "polygons": [[[x, y], ...], ...], "segments": [[x1, y1, x2, y2], ...]}
                      every number in METERS, origin top-left, y down (like the image)
  <name>_walls.png    the wall mask (white = wall)
  <name>_overlay.png  the plan with the found walls in red, to check by eye

How: dark pixels -> close (fills the hatching inside walls) -> open 5x5 (removes thin lines: furniture, text,
door swings, dimension lines) -> drop small blobs (letters) -> windows (thin rectangles sitting in a wall gap)
are filled back in, so the lidar sees them as wall. Door openings stay open.
Scale: from a known width, e.g. an interior door ~0.8 m wide.
"""
import argparse, json, os
import cv2
import numpy as np


def walls(img, doors_px=(), dark_thr=110, min_blob=600):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dark = (g < dark_thr).astype(np.uint8) * 255
    closed = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    thick = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(thick)
    keep = np.zeros_like(thick)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a >= min_blob or max(w, h) >= 60:          # letters are small and short
            keep[lab == i] = 255
    # windows: a thin dark rectangle outline lying between two wall ends. Find outlines of 35-90 px x 5-14 px
    # in the dark pixels that touch the wall mask at both ends, and fill them.
    win = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(win, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    grown = cv2.dilate(keep, np.ones((7, 7), np.uint8))
    nwin = 0
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        long_, short = max(w, h), min(w, h)
        if not (30 <= long_ <= 95 and 4 <= short <= 16):
            continue
        if w >= h:
            ends = grown[y:y + h, max(x - 2, 0)].any() and grown[y:y + h, min(x + w + 1, grown.shape[1] - 1)].any()
        else:
            ends = grown[max(y - 2, 0), x:x + w].any() and grown[min(y + h + 1, grown.shape[0] - 1), x:x + w].any()
        if ends:
            cv2.rectangle(keep, (x, y), (x + w - 1, y + h - 1), 255, -1)
            nwin += 1
    # doors: marked by hand (pixel boxes over each opening, --doors file). Automatic detection from the swing
    # line was tried and was not reliable: text next to windows looked like swings, heavy door leaves were missed.
    for x, y, w, h in doors_px:
        cv2.rectangle(keep, (x, y), (x + w - 1, y + h - 1), 0, -1)
    return keep, nwin, len(doors_px)


def vectorize(mask, k):
    cnts, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)   # outer walls + room holes
    polys, segs = [], []
    for c in cnts:
        if cv2.contourArea(c) < 50:
            continue
        a = cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2)
        p = [[round(float(x) * k, 3), round(float(y) * k, 3)] for x, y in a]
        polys.append(p)
        for i in range(len(p)):
            (x1, y1), (x2, y2) = p[i], p[(i + 1) % len(p)]
            segs.append([x1, y1, x2, y2])
    return polys, segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--cm-per-px", type=float, required=True)
    ap.add_argument("--doors", help="JSON file: [[x, y, w, h], ...] pixel boxes over each door opening")
    a = ap.parse_args()
    img = cv2.imread(a.image)
    doors = json.load(open(a.doors)) if a.doors else []
    mask, nwin, ndoor = walls(img, doors)
    k = a.cm_per_px / 100
    polys, segs = vectorize(mask, k)
    base = os.path.splitext(a.image)[0]
    cv2.imwrite(base + "_walls.png", mask)
    ov = img.copy()
    ov[mask > 0] = (0.35 * ov[mask > 0] + 0.65 * np.array([40, 40, 230])).astype(np.uint8)
    cv2.imwrite(base + "_overlay.png", ov)
    h, w = mask.shape
    json.dump({"cm_per_px": a.cm_per_px, "size_m": [round(w * k, 2), round(h * k, 2)],
               "polygons": polys, "segments": segs}, open(base + "_walls.json", "w"), indent=0)
    print(f"{len(polys)} wall polygons, {len(segs)} segments, {nwin} windows filled, {ndoor} doors opened, plan {w * k:.1f} x {h * k:.1f} m")


if __name__ == "__main__":
    main()
