"""Arm test 2: does a THROTTLE gesture start the motors without the takeoff program?

Tried on 2026-11-29 and did NOT start the motors: the 0x20 "unlock" flag, and the four stick-corner combos.
Not tried until now: the gesture many toy remotes use, throttle full UP then full DOWN.

HOLD THE DRONE DOWN BY ITS BODY, fingers away from the propellers: if a gesture arms it while the throttle is
high it will try to jump. SPACE = motors off at once. It ends with an emergency stop in every case.

  A  throttle up 0.5 s -> down
  B  throttle down 1 s -> up 0.5 s -> down
  C  throttle up 0.5 s -> down, twice
After each gesture: 3 s at throttle 0. Watch the propellers and note the letter.
"""
import msvcrt, os, sys, time

from ufo_fly import Drone

HERE = os.path.dirname(os.path.abspath(__file__))
UP, DOWN = 255, 0
STEPS = [("A up-down", [(UP, 0.5), (DOWN, 3.0)]),
         ("B down-up-down", [(DOWN, 1.0), (UP, 0.5), (DOWN, 3.0)]),
         ("C up-down twice", [(UP, 0.5), (DOWN, 0.6), (UP, 0.5), (DOWN, 3.0)])]


def note(msg):
    print(msg)
    with open(os.path.join(HERE, "arm_test2_last.txt"), "a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S ") + msg + "\n")


def main():
    drone = Drone()
    time.sleep(2.5)
    if not drone.last_reply or time.time() - drone.last_reply > 2:
        note("STOP: no reply from the drone"); sys.exit(1)
    if input("Holding the drone DOWN by its body, fingers clear? type GO: ").strip() != "GO":
        note("cancelled"); sys.exit(1)
    try:
        with drone.lock:
            drone.active = True
            drone.sticks.update(roll=128, pitch=128, yaw=128, thr=DOWN)
        time.sleep(1.5)
        for name, moves in STEPS:
            note(f"gesture {name}: watch the propellers")
            for thr, secs in moves:
                with drone.lock:
                    drone.sticks.update(thr=thr)
                end = time.time() + secs
                while time.time() < end:
                    if msvcrt.kbhit() and msvcrt.getch() == b" ":
                        note("SPACE: motors off"); return
                    time.sleep(0.02)
        note("all gestures sent")
    finally:
        drone.emergency(); time.sleep(1.8)
        drone.stop.set()
        note("emergency stop sent, motors off")


if __name__ == "__main__":
    main()
