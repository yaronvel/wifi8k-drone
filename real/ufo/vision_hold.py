"""Hold position from the front camera only (the drone sends no telemetry).

Two measurements per frame, both a similarity transform (shift + scale) from matched ORB features:
  1. velocity: previous frame -> this frame (works even while moving fast)  -> damping, brakes drift at once
  2. position: reference frame -> this frame                                 -> pulls back to where hold started
     If the reference is lost (too few matches), it RE-LOCKS on the current frame instead of giving up.
Signs (front camera):
  picture moves right (tx > 0) -> drone drifted left / turned left -> roll right  (+)
  picture moves down  (ty > 0) -> drone climbed                    -> throttle down (-)
  picture grows       (s  > 1) -> drone came closer (forward)      -> pitch back    (-)
Run this file on a raw camera video to test it offline.
"""
import cv2
import numpy as np


class VisionHold:
    def __init__(self, kp=0.6, kv=0.2, ks=250.0, kvs=12.0, dead_px=3, limit=45, thr_limit=60, lost_descend=20,
                 kp_y=None, kv_y=None, ki=0.08, trim_limit=30, trim=(0.0, 0.0),
                 camera="front", k_alt=150.0, kv_alt=40.0, k_yaw=0.0, yaw_sign=0):
        """camera="front": the lens looks ahead. camera="down": the lens is tilted to the floor (top of the
        picture = ahead of the drone). Down: shift = sideways/forward motion over the floor, zoom = height
        (floor shrinks = climbing), rotation = yaw. k_yaw stays 0 until a hand test has confirmed the sign."""
        self.camera, self.k_alt, self.kv_alt, self.k_yaw, self.yaw_sign = camera, k_alt, kv_alt, k_yaw, yaw_sign
        self.orb = cv2.ORB_create(500, fastThreshold=7)
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.kp, self.kv, self.ks, self.kvs, self.dead, self.limit = kp, kv, ks, kvs, dead_px, limit
        self.kp_y = kp if kp_y is None else kp_y   # vertical gains (throttle) can be stronger than lateral
        self.kv_y = kv if kv_y is None else kv_y
        self.thr_limit = thr_limit        # throttle may cut harder: after takeoff the drone climbs on its own
        self.lost_descend = lost_descend  # blind (plain ceiling/wall): sink slowly rather than hold or climb
        # trim = the drone's own steady lean (in 20261129-183608 it accelerated to the right at a constant ~150
        # camera-px/s^2 = a fixed tilt). Learned by integrating the drift velocity; kept across re-locks and between
        # flights (trim.json), so each flight starts already leaning against the drift.
        self.ki, self.trim_limit = ki, trim_limit
        self.trim = np.array(trim, dtype=float)       # (roll, pitch) offsets
        self.ref = self.prev = None
        self.vel = np.zeros(3)                  # px/s, px/s, scale/s (smoothed)
        self.relocks = 0
        self.yaw_rate, self.yaw_corr = 0.0, 0
        self.odo = np.zeros(2)
        self.last = dict(ok=False, tx=0.0, ty=0.0, s=1.0, n=0, vx=0.0, vy=0.0, vs=0.0, relocks=0)

    def _feat(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # a dark, low-contrast floor (camera tilted down, 20261129-191224) gave < 30 corners: stretch the local
        # contrast first so faint tile edges and grain become trackable
        g = self.clahe.apply(g)
        kp, des = self.orb.detectAndCompute(g, None)
        return (kp, des, g.shape) if des is not None and len(kp) >= 30 else None

    def _between(self, f0, f1):
        """-> (tx, ty, s, inliers) of the centre of f0 seen in f1, or None."""
        (kp0, d0, (h, w)), (kp1, d1, _) = f0, f1
        m = self.bf.match(d0, d1)
        if len(m) < 15:
            return None
        a = np.float32([kp0[x.queryIdx].pt for x in m])
        b = np.float32([kp1[x.trainIdx].pt for x in m])
        M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        n = int(inl.sum()) if inl is not None else 0
        if M is None or n < 12:
            return None
        cx, cy = M @ np.array([w / 2, h / 2, 1.0])
        ang = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))      # picture rotation, + = clockwise on screen
        return float(cx - w / 2), float(cy - h / 2), float(np.hypot(M[0, 0], M[1, 0])), n, ang

    def set_ref(self, frame):
        f = self._feat(frame)
        self.ref = self.prev = f
        self.vel[:] = 0
        self.odo = np.zeros(2)
        self.relocks = 0
        return f is not None

    def correction(self, frame, dt=0.05):
        """-> ((roll, pitch, throttle) offsets from 128, measurement dict)."""
        f = self._feat(frame)
        if f is None or self.ref is None:
            self.last = dict(self.last, ok=False, n=0)
            return (0, 0, -self.lost_descend), self.last
        # 1. velocity from the previous frame
        v = self._between(self.prev, f) if self.prev is not None else None
        if v is not None and dt > 0:
            raw = np.array([v[0] / dt, v[1] / dt, (v[2] - 1.0) / dt])
            self.yaw_rate = v[4] / dt
            self.odo += np.array([v[0], v[1]])     # chained shifts = how far the picture moved since the lock
            self.vel = 0.5 * self.vel + 0.5 * raw
        else:
            self.vel *= 0.5
        self.prev = f
        # 2. position from the reference; re-lock if it is gone
        p = self._between(self.ref, f)
        if p is None:
            self.ref, self.relocks = f, self.relocks + 1
            p = (0.0, 0.0, 1.0, len(f[0]), 0.0)
        tx, ty, s, n, ang = p
        dz = lambda x: 0.0 if abs(x) < self.dead else x - np.sign(x) * self.dead
        ex, ey, es = dz(tx), dz(ty), (s - 1.0) if abs(s - 1.0) > 0.02 else 0.0
        vx, vy, vs = self.vel
        clamp = lambda x: int(max(-self.limit, min(self.limit, x)))
        yaw = 0
        if self.camera == "down":
            # position = chained frame-to-frame shifts (odometry), not the match to the lock frame: over the shaggy
            # rug the lock frame was lost every few frames (20261129-192139, 78 re-locks in 6 s), which reset the
            # position to 0 and left only damping -> it drifted off the rug
            ex, ey = dz(float(self.odo[0])), dz(float(self.odo[1]))
            tx, ty = float(self.odo[0]), float(self.odo[1])
            # picture moves right = drone slid left -> roll right; picture moves down = drone moved ahead -> pitch
            # back; floor shrinks (s < 1) = climbing -> throttle down; picture rotates = yaw (gain 0 until tested)
            if dt > 0:
                self.trim += self.ki * np.array([vx, -vy]) * dt
                self.trim = np.clip(self.trim, -self.trim_limit, self.trim_limit)
            kp = 0.15   # 0.35 + kv 0.2 overshot back and forth at full stick (20261129-192242, ~0.5 s delay)
            kv, lim = 0.1, 30
            roll = int(max(-lim, min(lim, kp * ex + kv * vx + self.trim[0])))
            pitch = int(max(-lim, min(lim, -(kp * ey + kv * vy) + self.trim[1])))
            thr = int(max(-self.thr_limit, min(self.limit, self.k_alt * es + self.kv_alt * vs)))
            yaw = clamp(self.yaw_sign * self.k_yaw * ang)   # yaw_sign from the hand test (handtest.json)
        else:
            if dt > 0:   # learn the trim from the drift that remains (velocity), anti-windup by clamping
                self.trim += self.ki * np.array([vx, -20 * vs]) * dt
                self.trim = np.clip(self.trim, -self.trim_limit, self.trim_limit)
            roll = clamp(self.kp * ex + self.kv * vx + self.trim[0])
            thr = int(max(-self.thr_limit, min(self.limit, -(self.kp_y * ey + self.kv_y * vy))))
            pitch = int(max(-90, min(self.limit, -(self.ks * es + self.kvs * vs) + self.trim[1])))   # back up to -90
        self.yaw_corr = yaw
        self.last = dict(ok=True, tx=tx, ty=ty, s=s, n=n, vx=float(vx), vy=float(vy), vs=float(vs), ang=ang,
                         relocks=self.relocks, trim_r=float(self.trim[0]), trim_p=float(self.trim[1]))
        return (roll, pitch, thr), self.last


if __name__ == "__main__":
    import sys
    cap = cv2.VideoCapture(sys.argv[1])
    fps = cap.get(cv2.CAP_PROP_FPS) or 20
    vh, i = VisionHold(), 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i == 0:
            vh.set_ref(fr)
        (roll, pitch, thr), r = vh.correction(fr, 1 / fps)
        if i % 5 == 0:
            print(f"frame {i:4d} n={r['n']:3d} relocks={r['relocks']} pos x{r['tx']:+6.1f} y{r['ty']:+6.1f} s{r['s']:.3f}"
                  f"  vel x{r['vx']:+7.1f} y{r['vy']:+7.1f}  -> roll {roll:+3d} pitch {pitch:+3d} thr {thr:+3d}")
        i += 1
