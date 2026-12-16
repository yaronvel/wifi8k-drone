"""Guided hand test for rise10 (motors OFF): move the drone by hand, check that each move is measured in the
right direction and that the correction pushes back. The PC must already be on the drone WiFi.
A beep starts each step: 2 s to move, 3 s holding still while it measures. Results: rise10_handtest.json
"""
import json, os, time, winsound

import numpy as np

from rise10 import Rise, TEACH, HERE, wait_frame
from ufo_fly import Video, Drone

STEPS = [("STILL on the floor, facing the picture", None),
         ("LIFT it straight UP 10 cm", "up"),
         ("back DOWN to the floor, same spot", None),
         ("slide it 10 cm to the RIGHT (the drone's right = your right when you stand behind it)", "right"),
         ("back to the start spot", None),
         ("move it 10 cm CLOSER to the picture", "closer"),
         ("back to the start spot", "home")]
# what a correct system shows:  measurement sign, and the stick that must push back
EXPECT = {"up": ("ty", +1, "thr", -1), "right": ("tx", -1, "roll", -1), "closer": ("s", +1, "pitch", -1)}


def main():
    drone, video = Drone(), Video()          # Drone() only sends 08 01 here: motors off
    if not wait_frame(video):
        raise SystemExit("no video from the drone")
    target = json.load(open(TEACH))["px_per_10cm"] if os.path.exists(TEACH) else 47.5
    r = Rise(target_px=0)                    # target 0: corrections are relative to the floor frame
    input("Motors are OFF. Drone on the floor facing the picture. Press Enter to start...")
    print("reference points:", r.lock(video.frame))
    out = {}
    for i, (text, key) in enumerate(STEPS):
        winsound.Beep(1200, 250)
        print(f"\n>>> {i + 1}/{len(STEPS)}  {text}")
        time.sleep(2.0)
        rows, last, last_t, t_end = [], None, time.time(), time.time() + 3.0
        while time.time() < t_end:
            fr = video.frame
            if fr is None or fr is last:
                time.sleep(0.005); continue
            now = time.time()
            (roll, pitch, thr), m = r.step(fr, now - last_t)
            last, last_t = fr, now
            if m["ok"]:
                rows.append((m["tx"], m["ty"], m["s"], m["n"], roll, pitch, thr))
        if len(rows) < 5:
            print("    picture LOST in this step"); out[f"{i + 1}"] = dict(step=text, lost=True); continue
        tx, ty, s, n, roll, pitch, thr = (float(np.median([q[j] for q in rows])) for j in range(7))
        res = dict(step=text, tx=round(tx, 1), ty=round(ty, 1), s=round(s, 3), points=int(n),
                   roll=int(roll), pitch=int(pitch), thr=int(thr), frames=len(rows))
        print(f"    picture: right {tx:+.1f} px, down {ty:+.1f} px, size x{s:.3f}, {int(n)} points"
              f"  ->  roll {int(roll):+d} pitch {int(pitch):+d} throttle {int(thr):+d}")
        if key in EXPECT:
            mk, ms, sk, ss = EXPECT[key]
            mv = dict(tx=tx, ty=ty, s=s - 1.0)[mk]
            sv = dict(roll=roll, pitch=pitch, thr=thr)[sk]
            res["measured_ok"], res["correction_ok"] = bool(mv * ms > 0), bool(sv * ss > 0)
            print(f"    measured the right way: {'PASS' if res['measured_ok'] else 'FAIL'} | "
                  f"correction pushes back: {'PASS' if res['correction_ok'] else 'FAIL'}")
        if key == "home":
            res["returned"] = bool(abs(tx) < 8 and abs(ty) < 8 and abs(s - 1) < 0.03)
            print(f"    back at the start: {'PASS' if res['returned'] else 'not exactly (that is fine by hand)'}")
        out[f"{i + 1}"] = res
    winsound.Beep(800, 500)
    out["px_per_10cm_taught"] = target
    json.dump(out, open(os.path.join(HERE, "rise10_handtest.json"), "w"), indent=1)
    print("\nDONE. saved rise10_handtest.json")
    drone.stop.set(); video.stop.set()


if __name__ == "__main__":
    main()
