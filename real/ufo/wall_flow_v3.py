"""Estimate apparent image motion. Run python wall_flow_v3.py a.jpg b.jpg --plot flow.jpg"""
import argparse
import cv2 as cv
import numpy as np


def wide_search(a, b):
    """Search the whole second frame for a coarse match per patch."""
    h, w = a.shape
    small = (round(w * 2/3), round(h * 2/3))
    x, y = [cv.resize(im, small, interpolation=cv.INTER_AREA) for im in (a, b)]
    p = cv.goodFeaturesToTrack(x, 80, .002, 18, blockSize=5)
    pairs = []
    if p is not None:
        for u, v in p.reshape(-1, 2).astype(int):
            i, j = max(0, u-23), max(0, v-23)
            patch = x[j:v+24, i:u+24]
            if patch.std() < 2:
                continue
            scores = cv.matchTemplate(y, patch, cv.TM_CCOEFF_NORMED)
            _, score, _, (m, n) = cv.minMaxLoc(scores)
            if score >= .72:
                pairs.append(((u, v), (u+m-i, v+n-j)))
    if len(pairs) < 6:
        return None, None
    points = np.float32(pairs) * np.float32([w/small[0], h/small[1]])
    return points[:, 0].copy(), points[:, 1].copy()


def track(a, b, wide, detect=None, mask=None):
    """LK from a onto b.

    detect: image used only for goodFeaturesToTrack. None detects on a, which is
    the baseline. Lucas-Kanade always runs on a and b.
    mask: optional detection mask. None keeps the original detector call.
    """
    track.last_stats = {"detected": 0, "tracked": 0, "fb_median": None}
    if wide:
        p, guess = wide_search(a, b)
    else:
        src = a if detect is None else detect
        if mask is None:
            p = cv.goodFeaturesToTrack(src, 300, .01, 10, blockSize=5)
        else:
            p = cv.goodFeaturesToTrack(src, 300, .01, 10, blockSize=5, mask=mask)
        guess = None
    if p is None or len(p) < 6:
        return None
    p = p.reshape(-1, 2)
    opts = dict(winSize=(25, 25), maxLevel=1 if wide else 3,
                flags=cv.OPTFLOW_USE_INITIAL_FLOW if wide else 0)
    q, ok, _ = cv.calcOpticalFlowPyrLK(a, b, p, guess, **opts)
    back, rev, _ = cv.calcOpticalFlowPyrLK(b, a, q, p.copy() if wide else None, **opts)
    fb = np.linalg.norm(back - p, axis=1)
    keep = (ok & rev).ravel().astype(bool)
    keep &= fb < 1.5
    keep &= ((q >= 0) & (q < a.shape[::-1])).all(axis=1)
    x, y = p[keep], q[keep]
    track.last_stats = {
        "detected": int(len(p)),
        "tracked": int(keep.sum()),
        "fb_median": float(np.median(fb[keep])) if keep.any() else None,
    }
    if len(x) < max(6, .2*len(p)):
        return None
    return x, y


track.last_stats = {"detected": 0, "tracked": 0, "fb_median": None}


def similarity(x, y):
    a, b = x-x.mean(axis=0), y-y.mean(axis=0)
    z = np.array([1, 1j])
    return np.vdot(a@z, b@z) / max(1e-9, np.sum(a*a))


def fit(a, b, detect=None, mask=None):
    for wide in (False, True):
        # Wide search is template matching. The detection/flow split applies to LK only.
        pair = track(a, b, wide, detect=None if wide else detect, mask=None if wide else mask)
        if pair is None:
            continue
        p, q = pair
        # Fit independently, so perspective matches survive similarity rejection.
        H, hm = cv.findHomography(p, q, cv.RANSAC, 3.0)
        if H is not None and hm.sum() >= max(12, .55*len(p)):
            x, y = p[hm.ravel()>0], q[hm.ravel()>0]
            coverage = min(cv.contourArea(cv.convexHull(t))/a.size for t in (x,y))
            corners = np.float64([[0,0],[a.shape[1],0],[0,a.shape[0]],a.shape[::-1]])
            den = corners @ H[2,:2] + H[2,2]
            if coverage > .12 and den.min() > .25 and np.linalg.det(H)>0:
                return wide, x, y, H
        M, mask = cv.estimateAffinePartial2D(p, q, method=cv.RANSAC,
                                            ransacReprojThreshold=6 if wide else 2)
        if M is None or mask.sum() < max(6, .55*len(p)):
            continue
        x, y = p[mask.ravel()>0], q[mask.ravel()>0]
        if np.linalg.norm(np.ptp(x, axis=0)) >= .25*max(a.shape):
            return wide, x, y, None
    raise SystemExit("Unknown: too few consistent, well-spaced matches.")


def pose(H, K, x):
    # Plane equation n.X=d in camera 1, camera axes right/down/forward.
    # X2=R X1 + t*d. Camera 2 center/d in frame 1 is -R.T t.
    _, rotations, translations, normals = cv.decomposeHomographyMat(H, K)
    rays = np.linalg.inv(K) @ np.c_[x, np.ones(len(x))].T
    results = []
    for R,t,n in zip(rotations, translations, normals):
        if not np.isfinite(R).all() or not np.isfinite(t).all():
            continue
        ratio = 1.0
        if np.linalg.norm(t)>1e-8:
            depth_inv = n.T @ rays
            if not (depth_inv > 0).all() or not ((R@rays+t@depth_inv)[2]>0).all():
                continue
            ratio += (n.T @ R.T @ t).item()
            if ratio <= 0:
                continue
        angles = cv.RQDecomp3x3(R.T)[0]
        results.append((ratio, angles))
    return results


def direction(r):
    return "CLOSER" if r < .99 else "FARTHER" if r > 1.01 else "WITHIN 1%"


def estimate(a, b, K=None):
    h, w = a.shape
    ratio = min(1, 960 / max(h, w))
    W, L = round(w * ratio), round(h * ratio)
    if min(W,L) < 64:
        raise SystemExit("Images too small")
    a, b = [cv.resize(im, (W,L), interpolation=cv.INTER_AREA) for im in (a,b)]
    wide, x, y, H = fit(a,b)
    print("Wide search + LK" if wide else "LK", "-", len(x), "inliers")
    center = (np.array([W,L])-1)/2
    s = similarity(x,y)
    if abs(s) < 1e-6:
        raise SystemExit("Degenerate scale")
    if H is None:
        A = np.array([[s.real,-s.imag],[s.imag,s.real]])
        shift = A@(center-x.mean(0))+y.mean(0)-center
        print("Similarity fallback: insufficient support for a reliable homography.")
    else:
        shift = cv.perspectiveTransform(center.reshape(1,1,2),H).ravel()-center
        print("Homography: regional scale sampled at matched points.")
    for axis,d,f,neg,pos in zip("XY",shift,[w/W,h/L],["left","up"],["right","down"]):
        print(f"Image {axis} {d*f:+.2f} px   {('small' if abs(d)<1 else pos if d>0 else neg)}")
    print(f"Fitted size change (approximate) {100*(abs(s)-1):+.2f}%")
    print(f"Image roll {np.angle(s,deg=True):+.2f} deg (positive clockwise)")
    print("Regional linear size change")
    regions = {}
    for i, names in enumerate([("Left","Right"),("Top","Bottom")]):
        for side,name in enumerate(names):
            keep = (x[:,i]>=center[i]) == side
            u,v = x[keep], y[keep]
            if len(u)<4 or np.linalg.norm(np.ptp(u,axis=0)) < .1*min(W,L):
                print(f"  {name:6} unknown ({len(u)} points)")
                continue
            if H is None:
                value = abs(similarity(u,v))
            else:
                # det J = det H / (h31*x+h32*y+h33)^3
                value = np.median(np.sqrt(np.linalg.det(H)/(u@H[2,:2]+H[2,2])**3))
            regions[name] = value
            print(f"  {name:6} {100*(value-1):+.2f}% ({len(u)} points)")
    for axis,lo,hi in [('Yaw','Left','Right'),('Pitch','Top','Bottom')]:
        if lo in regions and hi in regions:
            diff = 100*(regions[hi]-regions[lo])
            cue = 'possible tilt or parallax' if abs(diff)>2 else 'weak gradient'
            print(f"{axis} cue ({hi}-{lo}) {diff:+.2f} percentage points, {cue}")
        else:
            print(f"{axis} cue unknown")
    r = 1/abs(s)
    if K is None or H is None:
        print(f"Front-facing wall, fixed orientation and zoom only: {direction(r)} ({100*(r-1):+.2f}% distance)")
    if H is None:
        print("Depth confidence LOW. Physical motion unknown.")
    elif K is None:
        print("Depth confidence LOW. Supply --intrinsics for physical pose candidates.")
    else:
        T = np.array([[W/w,0,(W/w-1)/2],[0,L/h,(L/h-1)/2],[0,0,1]])
        candidates = pose(H,T@K,x)
        print("Camera angles in degrees (Rz roll @ Ry yaw @ Rx pitch, axes right/down/forward)")
        for j,(r,(pitch,yaw,roll)) in enumerate(candidates,1):
            print(f"  Candidate {j}: pitch {pitch:+.2f}, yaw {yaw:+.2f}, roll {roll:+.2f}, wall distance {100*(r-1):+.2f}%")
        labels = {direction(r) for r,_ in candidates}
        print("Wall distance:", next(iter(labels)) if len(labels)==1 else "UNKNOWN")
        print("Depth confidence: conditional on a single static plane and calibration." if len(labels)==1 else "Depth confidence LOW.")
    canvas = cv.cvtColor(a, cv.COLOR_GRAY2BGR)
    for start,end in zip(x,y):
        cv.arrowedLine(canvas,tuple(np.rint(start).astype(int)),tuple(np.rint(end).astype(int)),
                       (0,230,255),1,cv.LINE_AA,tipLength=.25)
    return canvas


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--plot", help="New output image with motion arrows")
    parser.add_argument("--intrinsics", nargs=4, type=float, metavar=("FX","FY","CX","CY"),
                        help="Calibrated focal lengths and principal point in original image pixels. Use undistorted photos.")
    args = parser.parse_args()
    first, second = [cv.imread(path, cv.IMREAD_GRAYSCALE) for path in (args.first, args.second)]
    if first is None or second is None:
        parser.error("Cannot read a photo. Check paths and image format.")
    if first.shape != second.shape:
        parser.error("Use photos with the same dimensions and orientation.")
    K = None
    if args.intrinsics:
        fx,fy,cx,cy = args.intrinsics
        if min(fx,fy)<=0 or not np.isfinite(args.intrinsics).all():
            parser.error("Use finite calibration values and positive focal lengths")
        K = np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    plot = estimate(first,second,K)
    if args.plot:
        success,data = cv.imencode("." + args.plot.split(".")[-1], plot)
        if not success:
            parser.error("Cannot encode plot")
        with open(args.plot, "xb") as out:
            out.write(data.tobytes())
