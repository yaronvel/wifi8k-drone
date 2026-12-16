"""Compare on a recorded drone video: our ORB match vs Yaron's wall_flow_v3 (LK + wide search), each frame
against the FIRST frame (the floor reference). Usage: python compare_matchers.py wall_flow_v3.py . results/20261213/flight_141715_manual_arm_liftoff.mp4"""
import csv, importlib.util, sys, time
import cv2, numpy as np

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m

wf = load(sys.argv[1], "wall_flow")
sys.path.insert(0, sys.argv[2])
from vision_hold import VisionHold
vh = VisionHold()
cap = cv2.VideoCapture(sys.argv[3]); frames = []
while True:
    ok, f = cap.read()
    if not ok: break
    frames.append(f)
print("frames", len(frames), frames[0].shape)
ref = frames[0]; ref_g = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY); ref_f = vh._feat(ref)
rows = []; t_orb = t_wf = 0.0
for i, fr in enumerate(frames):
    g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    t = time.perf_counter(); f = vh._feat(fr); p = vh._between(ref_f, f) if f is not None else None; t_orb += time.perf_counter() - t
    o = dict(n=0, tx=None, ty=None, s=None) if p is None else dict(n=p[3], tx=p[0], ty=p[1], s=p[2])
    t = time.perf_counter()
    try:
        wide, x, y, H = wf.fit(ref_g, g)
        sc = wf.similarity(x, y); c = (np.array(g.shape[::-1]) - 1) / 2
        if H is None:
            A = np.array([[sc.real, -sc.imag], [sc.imag, sc.real]]); sh = A @ (c - x.mean(0)) + y.mean(0) - c
        else:
            sh = cv2.perspectiveTransform(c.reshape(1, 1, 2), H).ravel() - c
        w = dict(n=len(x), tx=float(sh[0]), ty=float(sh[1]), s=abs(sc), wide=wide, homog=H is not None)
    except SystemExit:
        w = dict(n=0, tx=None, ty=None, s=None, wide=None, homog=None)
    t_wf += time.perf_counter() - t
    rows.append((i, o, w))
n = len(frames)
print(f"per frame: ORB {1000*t_orb/n:.1f} ms | wall_flow {1000*t_wf/n:.1f} ms")
print("ORB matched", sum(r[1]['n'] > 0 for r in rows), "| wall_flow matched", sum(r[2]['n'] > 0 for r in rows), "of", n)
fmt = lambda v: "   -  " if v is None else f"{v:+6.1f}"
# print the part where things move: from the first frame where either sees > 3 px motion
first = next((i for i, o, w in rows if (o['ty'] is not None and abs(o['ty']) > 3) or (w['ty'] is not None and abs(w['ty']) > 3)), n - 25)
for i, o, w in rows[max(0, first - 3):first + 40]:
    print(f"f{i:3d} ORB n={o['n']:3d} tx{fmt(o['tx'])} ty{fmt(o['ty'])} s{'  -  ' if o['s'] is None else f'{o[chr(115)]:.3f}'}"
          f" | WF n={w['n']:3d} tx{fmt(w['tx'])} ty{fmt(w['ty'])} s{'  -  ' if w['s'] is None else f'{w[chr(115)]:.3f}'} {'wide' if w['wide'] else ''} {'H' if w['homog'] else ''}")
last_o = max((i for i, o, w in rows if o['n'] >= 25), default=-1); last_w = max((i for i, o, w in rows if w['n'] >= 12), default=-1)
print("last frame still matched: ORB(>=25 pts)", last_o, "| wall_flow", last_w, "| motion starts at", first)
