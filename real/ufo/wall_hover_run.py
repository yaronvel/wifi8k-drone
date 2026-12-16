"""Runs Yaron's wall_hover.py unchanged, with one safety change around it: the landing keeps the lean-back.

wall_hover lands with drone.land_and_stop(), which puts every stick at neutral. On 2026-12-13 15:14 that let the
drone drift forward into the wall while it came down. Here the same landing sequence runs with the pitch stick
held at --pitch-trim. Nothing in the control loop or the matcher is touched.

    python ufo_session.py wall_hover_run.py --fly 5 --pitch-trim -30
"""
import sys, time

import ufo_fly
import wall_hover

bias = int(float(sys.argv[sys.argv.index("--pitch-trim") + 1])) if "--pitch-trim" in sys.argv else 0


def land_and_stop(self):
    self.press(ufo_fly.LAND, 1.0)
    t = time.time()
    while time.time() - t < 3.5:                      # LAND for 1 s, then throttle down, lean-back kept all the way
        with self.lock:
            self.sticks.update(roll=128, yaw=128, pitch=128 + bias, thr=128 if time.time() - t < 1.0 else 0)
        time.sleep(0.05)
    self.emergency(); time.sleep(1.6)
    self.stop.set()
    try:
        self.sock.sendto(b"\x08\x01", (ufo_fly.IP, ufo_fly.PORT))
    except OSError:
        pass


ufo_fly.Drone.land_and_stop = land_and_stop

# wall_hover pushes its artifacts to git at the end of run_loop, which is BEFORE the landing (4a0bd6d: the
# reference frame; f1eb313: every matcher frame). The drone would stay in the air on its last stick values for as
# long as the copy and git add/commit/push take. So the push is held back here and run after main() has landed.
_deferred = []
for _name in ("push_flight_artifacts_to_git", "push_reference_to_git"):
    if hasattr(wall_hover, _name):
        _real = getattr(wall_hover, _name)
        setattr(wall_hover, _name, lambda out_dir, _real=_real: (_deferred.append((_real, out_dir)),
                                                                 wall_hover.note("git push deferred until after landing"))[1])
try:
    wall_hover.main()
finally:
    for _real, _out in _deferred:
        try:
            _real(_out)
        except Exception as e:                      # sharing must never hide the flight result
            print("deferred push failed:", repr(e))
