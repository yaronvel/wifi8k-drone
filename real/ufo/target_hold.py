"""Stay over a yellow mark on the floor (camera tilted down; top of the picture = ahead of the drone).

Finds the biggest yellow blob (HSV) and returns stick offsets that move the drone over it:
  blob right of centre -> the mark is to the right -> roll right (+)
  blob above centre    -> the mark is ahead        -> pitch forward (+)
With damping from how fast the blob moves. Returns None when no yellow is seen (the feature hold takes over).
"""
import cv2
import numpy as np


class TargetHold:
    def __init__(self, kp=0.35, kv=0.08, limit=40, min_area=60):
        self.kp, self.kv, self.limit, self.min_area = kp, kv, limit, min_area
        self.prev, self.vel = None, np.zeros(2)
        self.last = dict(seen=False, x=0.0, y=0.0, area=0)

    def find(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, (15, 80, 60), (40, 255, 255))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
        if n <= 1:
            return None
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[i, cv2.CC_STAT_AREA] < self.min_area:
            return None
        return float(cent[i][0]), float(cent[i][1]), int(stats[i, cv2.CC_STAT_AREA])

    def correction(self, frame, dt=0.05):
        h, w = frame.shape[:2]
        r = self.find(frame)
        if r is None:
            self.prev, self.last = None, dict(seen=False, x=0.0, y=0.0, area=0)
            return None
        ex, ey = r[0] - w / 2, r[1] - h / 2
        if self.prev is not None and dt > 0:
            self.vel = 0.5 * self.vel + 0.5 * (np.array([ex, ey]) - self.prev) / dt
        self.prev = np.array([ex, ey])
        c = lambda v: int(max(-self.limit, min(self.limit, v)))
        roll = c(self.kp * ex + self.kv * self.vel[0])
        pitch = c(-(self.kp * ey + self.kv * self.vel[1]))
        self.last = dict(seen=True, x=ex, y=ey, area=r[2])
        return roll, pitch
