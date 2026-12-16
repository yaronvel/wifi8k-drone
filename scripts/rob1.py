"""rob1.py: Rob1, the autonomous tunnel drone's logic (one file, used by every run: the TAKE
CONTROL button in keyboard_fly.py, the 10 tests, the long winding tunnel).

Rob1 has no map and no GPS. It sees only 9 noisy range readings (+ the compass heading), 50 times a second:
    dist_front, dist_left, dist_right             horizontal, from the body centre (m)
    dist_front_left/back_left/back_right/front_right   the 45 deg diagonals
    floor_dist, ceil_dist                         rotor-to-floor / rotor-to-ceiling (m)
Every reading goes through a short median filter (kills spurious short readings, bridges
dropouts up to 0.3 s). PX4 does the flying: Rob1 sends a body-frame velocity (forward, right,
down) and a yaw rate, PX4 (EKF2 on optical flow + downward lidar) holds them.

What it does, in order of priority:
  1. climb     : take off to the cruise height (rotors ~0.6 m above the floor)
  2. height    : keep the rotors at min(0.6 m, half-way between floor and ceiling); a low
                 ceiling pulls it down, a step in the floor pushes it up (only once it is over it)
  3. centre    : steer toward the middle, sideways speed ~ (left - right) / 2
  4. heading   : keep the nose along the walls. On a straight wall the two diagonals of one side
                 give the heading error psi: tan(psi) = (back - front) / (back + front); used only
                 when the left and right walls agree (a step or opening fools one side)
  5. speed     : 1 m/s; 0.35 m/s where narrow (< 1.4 m) or narrowing ahead; slows down near
                 something ahead and while off-centre or turned
  6. corners   : something ahead + one front diagonal much longer = the tunnel turns that way:
                 go on to ~1 m from the wall ahead, turn in place until the new corridor is
                 straight ahead (diagonals equal), then go on
  7. obstacle  : something close ahead but both front diagonals long = a pillar, not a wall:
                 side-step toward the side with more room
  8. one side  : a front diagonal much shorter on one side only (a bulge / box on one wall):
                 drift away from it before it is alongside
  9. finish    : a wall ahead (front and both front diagonals short) for 1 s, after flying
                 most of the way -> land
  0. keep-off  : above everything: a wall closer than 0.55 m pushes it away, by the range sensors
                 only (dust fools the flow camera, so PX4's own velocity can be wrong)
"""
import math
import time
from collections import deque


def ok(v):
    return v is not None and v == v and v >= 0


def clip(v, lo, hi):
    return max(lo, min(hi, v))


class Filtered:
    """Median of the last valid readings; a dropout keeps the last value for up to `hold` s."""

    def __init__(self, n=5, hold=0.3):
        self.buf, self.n, self.hold, self.t_ok = deque(maxlen=n), n, hold, 0.0

    def update(self, v, now):
        if ok(v):
            self.buf.append(v)
            self.t_ok = now
        elif now - self.t_ok > self.hold:
            self.buf.clear()
        if not self.buf:
            return float("nan")
        s = sorted(self.buf)
        return s[len(s) // 2]


KEYS = ["dist_front", "dist_front_l15", "dist_front_r15", "dist_front_l30", "dist_front_r30",
        "dist_back", "dist_left", "dist_right", "dist_front_left", "dist_back_left",
        "dist_back_right", "dist_front_right", "floor_dist", "ceil_dist"]


class Rob1:
    NAME = "Rob1"

    def __init__(self, vmax=1.0, vnarrow=0.35, cruise=0.6, stop=1.2, min_dist=20.0):
        self.vmax, self.vnarrow, self.cruise = vmax, vnarrow, cruise
        self.stop, self.min_dist = stop, min_dist
        self.reset()

    def reset(self):
        self.phase = "climb"
        self.f = {k: Filtered() for k in KEYS}
        self.yaw_rate = 0.0
        self.psi = float("nan")
        self.t_wall_ahead = None
        self.mode = "follow"
        self.turn_dir, self.turn_done, self.t_last = 0, 0.0, 0.0
        self.avoid_dir, self.avoid_until = 0, 0.0
        self.peek, self.peeked, self.wall_seen = None, False, False
        self.t_clear = None
        self.t_close = None
        self.hold_yaw = float("nan")
        self.slide_target = float("nan")
        self.pass_from, self.pass_len = 0.0, float("nan")
        self.t_turn = 0.0
        self.t_asym = None

    @staticmethod
    def _psi(front, back):
        """Heading error from one side's two diagonals (rad), NaN if unusable."""
        if not (ok(front) and ok(back)):
            return float("nan")
        p = math.atan2(back - front, back + front)
        return p if abs(p) < 0.5 else float("nan")   # a corner / step, not one straight wall

    def step(self, v, flown, now=None):
        """v: dict of raw sensor readings; flown: metres travelled since the start.
        Returns (vx_forward, vy_right, vz_down, phase, narrow); the yaw rate is self.yaw_rate."""
        now = time.time() if now is None else now
        r = {k: self.f[k].update(v.get(k), now) for k in KEYS}
        yaw_m = v.get("yaw", float("nan"))      # heading from PX4 (compass + IMU), rad; optional
        dl, dr, df = r["dist_left"], r["dist_right"], r["dist_front"]
        fl, ce = r["floor_dist"], r["ceil_dist"]
        width = dl + dr if ok(dl) and ok(dr) else float("nan")
        # what blocks the drone's PATH: of the 7 forward rays (0, +-15, +-30, +-45 deg) the nearest
        # hit that lies within the drone's width + margin (0.45 m to a side), as a distance ahead.
        # One front ray left a blind spot: a pillar just off the centre line was seen by nothing.
        path = []
        for k_, deg in (("dist_front", 0), ("dist_front_l15", 15), ("dist_front_r15", 15), ("dist_front_l30", 30),
                        ("dist_front_r30", 30), ("dist_front_left", 45), ("dist_front_right", 45)):
            d_ = r[k_]
            if ok(d_) and d_ * math.sin(math.radians(deg)) < 0.45:
                path.append(d_ * math.cos(math.radians(deg)))
        df_path = min(path) if path else float("nan")
        narrow = ok(width) and width < 1.4

        # heading: left wall psi > 0 = nose toward the left wall -> turn right (+ yaw rate)
        pl = self._psi(r["dist_front_left"], r["dist_back_left"])
        pr = self._psi(r["dist_front_right"], r["dist_back_right"])
        pr = -pr if pr == pr else pr          # right wall: nose toward it = turned right
        # trust it only when BOTH walls agree: at a step / opening the front diagonals hit the
        # step face on both sides, which gives opposite errors (and once turned the drone into
        # the corner of the narrow section)
        agree = pl == pl and pr == pr and abs(pl - pr) < 0.12
        self.psi = (pl + pr) / 2 if agree else float("nan")
        self.yaw_rate = clip(1.5 * self.psi, -0.5, 0.5) if agree else 0.0
        turned = abs(self.psi) if agree else 0.0
        # a narrowing / obstacle ahead: a front diagonal much shorter than its straight wall
        # would give (side distance x sqrt 2) -> slow down before going in
        narrowing = any(ok(d) and ok(side) and d < 0.75 * side * math.sqrt(2)
                        for d, side in ((r["dist_front_left"], dl), (r["dist_front_right"], dr)))

        target_h = self.cruise
        if ok(fl) and ok(ce):
            target_h = min(self.cruise, (fl + ce) / 2)
        vz = -clip(1.5 * (target_h - fl), -0.4, 0.5) if ok(fl) else -0.3

        # side distances measured at an angle are longer by 1/cos(psi): same for both, so the
        # centring error (left - right) / 2 stays right to first order
        e = (dl - dr) / 2 if ok(dl) and ok(dr) else 0.0
        lim = 0.25 if narrow else 0.5
        vy = -clip(1.4 * e, -lim, lim)

        vx = 0.0
        if self.phase == "climb":
            if ok(fl) and fl > target_h - 0.08:
                self.phase = "cruise"
        elif self.phase == "cruise":
            vx = self.vnarrow if (narrow or narrowing) else self.vmax
            # a wall ahead = the front ray and both front diagonals short (not one side wall)
            near = self.stop + 0.1
            diag = near * math.sqrt(2) + 0.3
            wall_ahead = (ok(df) and df < near and turned < 0.2
                          and ok(r["dist_front_left"]) and r["dist_front_left"] < diag
                          and ok(r["dist_front_right"]) and r["dist_front_right"] < diag)
            if ok(df_path) and turned < 0.2:
                vx = min(vx, max(0.0, 0.6 * (df_path - self.stop)))
            vx *= clip(1 - abs(e) / 0.35, 0.3, 1.0) * clip(1 - turned / 0.3, 0.2, 1.0)

            # corners: something ahead and one front diagonal much longer -> the tunnel turns
            # that way: yaw toward it (in place if needed) until the way ahead is open again.
            # "No return" = beyond the 4 m range = open.
            far = lambda d: d if ok(d) else 4.0
            dfe, dfl, dfr = far(df), far(r["dist_front_left"]), far(r["dist_front_right"])
            self.mode = "follow"
            dt = min(0.2, now - self.t_last) if self.t_last else 0.0
            # a turn, once started, goes on until the new corridor is straight ahead: both front
            # diagonals about equal and nothing close in front (or the walls agree on a small
            # heading error), capped at ~110 deg. Stopping when the front first opened left the
            # nose at ~50 deg, and the turn / follow back-and-forth ate the time at every corner.
            # (7) an obstacle ahead (a pillar): the front ray is short, but each front diagonal is
            # explained by its own side wall (about side x sqrt 2) or sees past the thing ahead.
            # (Test 1: "diagonals longer than front x sqrt 2" never held in a 2.4 m cave, so the
            # pillar was seen at 0.4 m and then taken for a corner.)
            # With one front ray a pillar and a wall across look the same from 1-2 m (the diagonals
            # hit the side walls either way), so Rob1 PEEKS like a pilot: stop, turn the nose 25 deg
            # right, then 25 deg left, then back. If the way ahead opens on a side, it is an
            # obstacle: side-step to that side and pass it. If not, it is a wall (the end).
            # only for something seen ahead for 0.4 s (a false short reading 3.5 m before the end
            # wall once started a peek -> "open" -> side-step into the wall: test 9)
            # EVERY decision near something ahead goes through a peek, also when it looks like a turn
            # (blind test: a pillar right of the centre line made one diagonal short and the other
            # long, Rob1 took it for a bend, turned without looking and hit it). A turn that is
            # still only approaching (not turning yet) is cancelled and becomes a peek.
            close = ok(df_path) and df_path < 1.7
            self.t_close = (self.t_close or now) if close else None
            approaching = self.turn_dir and self.turn_done < 0.05
            if (self.peek is None and (not self.turn_dir or approaching) and self.avoid_until <= now
                    and close and now - self.t_close > 0.4 and not self.peeked):
                self.turn_dir, self.turn_done = 0, 0.0
                self.peek = {"step": 0, "t_step": now, "df0": df_path, "best": {1: 0.0, -1: 0.0}, "db0": r["dist_back"],
                             "dl0": dl, "dr0": dr,
                             "a": 0.0, "yaw0": yaw_m, "clear_at": {1: None, -1: None}}
            if self.peek is not None:
                pk = self.peek
                # the nose angle relative to the start of the peek: from the compass / IMU heading
                # when available (PX4 is slow to start a yaw: the commanded 25 deg came out as ~5,
                # and Rob1 never saw past the pillar), else integrated from the commands
                if pk["yaw0"] == pk["yaw0"] and yaw_m == yaw_m:
                    pk["a"] = math.atan2(math.sin(yaw_m - pk["yaw0"]), math.cos(yaw_m - pk["yaw0"]))
                targets = [0.70, -0.70, 0.0]                      # +40 deg, -40 deg, back
                tgt = targets[pk["step"]]
                if pk["a"] > 0.15:                 # look while turned to a side
                    pk["best"][1] = max(pk["best"][1], far(df))
                elif pk["a"] < -0.15:
                    pk["best"][-1] = max(pk["best"][-1], far(df))
                # the smallest angle at which the way ahead opens, per side: the side that opens
                # sooner has more room (test 1: both sides "open" at 25 deg, it took the side with
                # 9 cm to spare instead of 32 cm)
                sgn = 1 if pk["a"] > 0 else -1
                if abs(pk["a"]) > 0.05 and far(df) > pk["df0"] + 0.7:
                    ca = pk["clear_at"][sgn]
                    pk["clear_at"][sgn] = abs(pk["a"]) if ca is None else min(ca, abs(pk["a"]))
                d_ = 1 if tgt > pk["a"] else -1
                self.yaw_rate = 0.8 * d_
                if not (pk["yaw0"] == pk["yaw0"] and yaw_m == yaw_m):
                    pk["a"] += 0.8 * dt * d_
                # hold position by the REAR range (corrected for the turned nose): PX4's own velocity
                # is fooled by dust under the flow camera, and "stand still" drifted 1 m into the
                # pillar during a peek
                vx, vy = 0.0, 0.0
                db = r["dist_back"]
                # (only near straight: turned 40 deg the rear ray hits the SIDE wall, reads short, and
                # the "hold" drove the drone forward)
                if ok(pk["db0"]) and ok(db) and abs(pk["a"]) < 0.3:
                    vx = clip(1.2 * (pk["db0"] - db * math.cos(pk["a"])), -0.3, 0.3)
                if ok(df_path) and df_path < 1.0:
                    vx = min(vx, -0.15)                # never closer than 1 m to it
                self.mode = "peek " + ("right" if d_ > 0 else "left")
                # up to 8 s a side: PX4 turns slower than asked; with 4 s the swing to the left ran
                # out while the nose still pointed right, the left side was never seen, and Rob1
                # went around the pillar on the narrow side
                if abs(tgt - pk["a"]) < 0.05 or now - pk["t_step"] > 8.0:
                    pk["step"] += 1
                    pk["t_step"] = now
                    if pk["step"] == len(targets):
                        self.peek, self.peeked = None, True
                        b = pk["best"]
                        open_side = max(b, key=b.get)
                        # room on a side = distance to that side wall minus how far out the
                        # obstacle's edge is (df0 x tan(angle at which the way opened))
                        ca = pk["clear_at"]
                        room = {}
                        # (side distances from the START of the peek: by the end the drone had drifted)
                        for s_, side_d in ((1, pk["dr0"]), (-1, pk["dl0"])):
                            if ca[s_] is not None:
                                room[s_] = far(side_d) - pk["df0"] * math.tan(ca[s_])
                        if room:
                            open_side = max(room, key=room.get)
                            # never a side narrower than the drone (0.63 m at the props) + 15 cm
                            if room[open_side] < 0.78 and len(room) == 1:
                                other = -open_side
                                sd_o = pk["dl0"] if other < 0 else pk["dr0"]
                                if ok(sd_o) and sd_o > 1.0:
                                    open_side = other
                        opened = [s_ for s_ in (1, -1) if b[s_] > pk["df0"] + 0.7]
                        if not (ok(df_path) and df_path < 2.5):
                            # the PATH is clear now: a false alarm. (Checked with the same 7-ray
                            # "path" as the trigger: the centre ray alone said "clear" while the
                            # side-forward rays still saw the pillar -> peek after peek, a loop)
                            pass
                        elif (len(opened) == 1 and ca[opened[0]] is not None and ca[opened[0]] > 0.45):
                            # opens on ONE side, and only at a wide angle (> 26 deg): a wall across
                            # ahead, the tunnel bends that way -> turn
                            self.turn_dir, self.turn_done, self.t_turn = opened[0], 0.06, now
                        elif opened:
                            # opens on both sides, OR on one side already at a small angle: something
                            # narrow in the way (a pillar, maybe off-centre) -> go around it
                            if len(opened) == 1:
                                open_side = opened[0]
                            self.avoid_dir = open_side
                            self.avoid_until = now + 2.2
                            self.hold_yaw = pk["yaw0"]   # fly the side-step / pass on the old heading
                            # aim for the MIDDLE of the gap between the obstacle's edge and the side
                            # wall (test 1: sliding "until 0.6 m from the wall" left 16 cm a side
                            # and it drifted into the wall while passing)
                            # pass by distance flown, not time: from here to past the obstacle
                            # (its distance + ~1.4 m for its depth and the drone's length)
                            self.pass_from, self.pass_len = flown, pk["df0"] + 1.4
                            sd0 = pk["dr0"] if open_side > 0 else pk["dl0"]
                            if ca[open_side] is not None and ok(sd0):
                                edge = pk["df0"] * math.tan(ca[open_side])
                                self.slide_target = max(0.5, (sd0 - edge) / 2)
                            else:
                                self.slide_target = float("nan")
                        else:
                            self.wall_seen = True                       # a wall across
            elif self.peeked and not (ok(df_path) and df_path < 2.6):
                self.peeked = False                # past it: ready to peek at the next thing
                self.wall_seen = False
            if self.peek is not None:
                pass
            elif self.avoid_until > now and not self.turn_dir:
                # side-step while the front still sees it, then ~0.6 m more (the front ray clears
                # the edge when the props still overlap it: tips are 0.39 m out), then fly past it
                # straight, without centring (centring pulls back into it)
                blocked = ok(df_path) and df_path < 2.6       # anything still in the drone's path
                side_d = dr if self.avoid_dir > 0 else dl
                if self.slide_target != self.slide_target and ok(side_d):
                    # slide until that side wall is ~0.9 m closer (or 0.6 m away): measured by the
                    # side ray, not by time (a timed extra step was spent straightening the nose
                    # once, and the props clipped the pillar)
                    self.slide_target = max(0.6, side_d - 0.9)
                if blocked:
                    self.avoid_until = max(self.avoid_until, now + 0.5)
                far_enough = ok(side_d) and side_d <= self.slide_target + 0.05
                if blocked or not far_enough:
                    self.mode = "avoid " + ("right" if self.avoid_dir > 0 else "left")
                    # never slide closer than 0.5 m to the side wall (prop tips are 0.39 m out)
                    vy = 0.35 * self.avoid_dir if (not ok(side_d) or side_d > max(0.5, self.slide_target)) else 0.0
                    if not blocked and not vy:
                        far_enough = True          # at the wall limit: go on
                    vx = (0.12 if dfe > 0.9 else 0.0)
                    self.avoid_until = now + 30.0          # the pass ends by distance (below)
                else:
                    # fixed speed: the normal off-centre slow-down (it IS off-centre on purpose)
                    # made it crawl, and it re-centred into the pillar 1 m before it (test 1)
                    self.mode = "pass " + ("right" if self.avoid_dir > 0 else "left")
                    # stay in the middle of the gap: hold the side-wall distance at the target
                    # (flying blind straight, it drifted a few cm into the wall)
                    vy = 0.0
                    if ok(side_d) and self.slide_target == self.slide_target:
                        vy = self.avoid_dir * clip(1.5 * (side_d - self.slide_target), -0.2, 0.2)
                    vx = 0.3 if dfe > 1.4 else 0.15
                    # done once far enough along (the time-based pass ended 1 m short: it had
                    # spent the time straightening the nose)
                    if self.pass_len == self.pass_len and flown - self.pass_from > self.pass_len:
                        self.avoid_until = now
                # hold the heading from before the peek (compass): PX4 had not finished turning
                # back, the nose stayed 16 deg off and the "sideways" step went into the wall
                if self.hold_yaw == self.hold_yaw and yaw_m == yaw_m:
                    err = math.atan2(math.sin(yaw_m - self.hold_yaw), math.cos(yaw_m - self.hold_yaw))
                    self.yaw_rate = clip(-1.5 * err, -0.5, 0.5)
                    if abs(err) > 0.25:
                        vx, vy = 0.0, 0.0          # straighten up first (only when far off)
                else:
                    self.yaw_rate = 0.0
            elif self.turn_dir:
                # "straight" from the diagonals only after some turning (mid-turn they can look
                # equal for a moment: a turn once stopped at -51 deg)
                straight = ((self.turn_done > 0.6 and dfe > 2.6 and abs(dfl - dfr) < 0.35)
                            or (self.turn_done > 0.3 and agree and abs(self.psi) < 0.08 and dfe > 2.0))
                if straight or self.turn_done > 1.9:
                    self.turn_dir, self.turn_done = 0, 0.0
            elif dfe < 2.5 and abs(dfl - dfr) > 0.6 and not wall_ahead and self.peek is None:
                # only when it holds for 0.5 s: one noisy diagonal reading near the pillar once
                # started a "turn" and the drone swung around the pillar, touching it
                self.t_asym = self.t_asym or now
                if now - self.t_asym > 0.5:
                    self.turn_dir, self.turn_done = (-1 if dfl > dfr else 1), 0.0      # + = right
                    self.t_turn = now
                    self.t_asym = None
            else:
                self.t_asym = None
            if self.turn_dir:
                self.mode = "turn " + ("right" if self.turn_dir > 0 else "left")
                # first go on to ~1 m from the wall ahead (about the middle of the new corridor)
                # with only a slow yaw, then turn there in place: turning while still 2 m out
                # swung the drone into the inner corner of the 90 deg turn into the low corridor
                # (the approach has its own speed: under the general "stop 1.2 m from what is
                # ahead" it crawled forever toward 1.15 m and never turned: test 6, the S-bend)
                # approach for at most 4 s: in a 45 deg bend there is no wall straight ahead to
                # come close to, it "approached" for 80 s without heading control (winding tunnel)
                if self.turn_done < 0.05 and dfe > 2.6:
                    self.turn_dir = 0                               # the way ahead opened: no turn
                    self.mode = "follow"
                elif dfe > 1.35 and self.turn_done < 0.05 and now - self.t_turn < 4.0:   # approach
                    self.yaw_rate = 0.0
                    vx = clip(0.5 * (dfe - 1.0), 0.12, 0.3)
                else:
                    self.yaw_rate = 0.6 * self.turn_dir
                    vx = 0.0 if dfe < 1.6 else min(vx, 0.2)
                self.turn_done += abs(self.yaw_rate) * dt + (1e-6 if self.yaw_rate else 0.0)
                vy *= 0.3          # side ranges in a corner see the opening: weak centring only
            elif self.avoid_until <= now and self.peek is None:
                # (8) something sticking out of one wall ahead: drift away from that side early
                # (not during a peek: it pushed the drone sideways mid-peek)
                nl = ok(r["dist_front_left"]) and ok(dl) and r["dist_front_left"] < 0.7 * dl * math.sqrt(2)
                nr = ok(r["dist_front_right"]) and ok(dr) and r["dist_front_right"] < 0.7 * dr * math.sqrt(2)
                if nl != nr and dfe > 2.0:
                    self.mode = "dodge " + ("right" if nl else "left")
                    vy = clip(vy + (0.3 if nl else -0.3), -0.5, 0.5)
                    vx = min(vx, 0.5)
            # land only on a wall a peek has confirmed (it once "landed at the end" mid-turn at
            # the narrow entrance of the winding tunnel)
            if wall_ahead and self.wall_seen and not self.turn_dir and self.peek is None:
                self.t_wall_ahead = self.t_wall_ahead or now
                if now - self.t_wall_ahead > 1.0:
                    self.phase = "land"
            else:
                self.t_wall_ahead = None
        # (0) keep-off reflex, in every mode: a wall closer than 0.55 m (centre -> wall; the props
        # reach 0.31 m to a side) pushes the drone away, by the RANGE sensors only. Dust under the
        # drone fools the optical-flow camera, so PX4's velocity is wrong and a "stop" still drifts:
        # in the pillar test the drone drifted into the wall after it had "stopped" sliding.
        if self.phase != "land":
            for d_, sgn in ((dl, 1.0), (dr, -1.0)):          # wall on the left -> push right (+vy)
                if ok(d_) and d_ < 0.55:
                    vy += sgn * clip(2.5 * (0.55 - d_), 0.0, 0.5)
            for d_, sgn in ((r["dist_front_left"], 1.0), (r["dist_front_right"], -1.0)):
                if ok(d_) and d_ < 0.6:                      # something close on a front diagonal
                    vy += sgn * clip(1.5 * (0.6 - d_), 0.0, 0.3)
                    vx = min(vx, 0.1)
            vy = clip(vy, -0.5, 0.5)
        if self.phase == "land":
            vx, vy, vz, self.yaw_rate = 0.0, 0.0, 0.0, 0.0
        self.t_last = now
        # what the pilot saw and decided (for debugging / logs)
        self.dbg = {"df": df, "dl": dl, "dr": dr, "dfl": r["dist_front_left"], "dfr": r["dist_front_right"],
                    "fl": fl, "ce": ce, "psi": self.psi, "e": e, "narrow": narrow, "mode": self.mode,
                    "vx": vx, "vy": vy, "vz": vz, "yaw": self.yaw_rate}
        return vx, vy, vz, self.phase, narrow
