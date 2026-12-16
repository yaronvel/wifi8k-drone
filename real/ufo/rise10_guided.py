"""Guided hand test driven from the PC: shows each instruction on the live page (rise10_live.py must be running),
beeps, waits, then measures from the page's /state. Motors OFF. Writes rise10_guided.json."""
import json, os, statistics, sys, time, urllib.request, winsound

URL = "http://127.0.0.1:8765"
HERE = os.path.dirname(os.path.abspath(__file__))


def post(path, d=None):
    urllib.request.urlopen(urllib.request.Request(URL + path, data=json.dumps(d or {}).encode(), method="POST"), timeout=3)


def state():
    return json.load(urllib.request.urlopen(URL + "/state", timeout=3))


def step(text, move_s, measure_s=3.0):
    post("/instr", dict(text=text, secs=move_s)); winsound.Beep(1200, 250)
    time.sleep(move_s)
    post("/instr", dict(text="להחזיק יציב, מודד...", secs=measure_s)); winsound.Beep(1600, 120)
    rows, t_end = [], time.time() + measure_s
    while time.time() < t_end:
        s = state()
        if s["ok"] and time.time() - s["t"] < 0.5:
            rows.append(s)
        time.sleep(0.1)
    if len(rows) < 8:
        return dict(step=text, lost=True, samples=len(rows))
    med = lambda k: statistics.median(r[k] for r in rows)
    spread = lambda k: max(r[k] for r in rows) - min(r[k] for r in rows)
    return dict(step=text, tx=med("tx"), ty=med("ty"), s=med("s"), ang=med("ang"), n=med("n"), samples=len(rows),
                jitter_px=round(max(spread("tx"), spread("ty")), 1))


STEPS = [("up", "להרים 10 ס\"מ ישר למעלה", 6), ("floor1", "להחזיר לרצפה, לאותה נקודה", 6),
         ("right", "להזיז 10 ס\"מ ימינה", 6), ("floor2", "להחזיר לנקודת ההתחלה", 6),
         ("closer", "לקרב 10 ס\"מ לתמונה", 6), ("floor3", "להחזיר לנקודת ההתחלה", 6)]
out = {}
LEAD = float(sys.argv[1]) if len(sys.argv) > 1 else 6      # seconds to get the drone in place before the lock
post("/instr", dict(text="מתחילים: לשים את הרחפן על הרצפה מול התמונה ולא לגעת", secs=LEAD)); winsound.Beep(900, 400); time.sleep(LEAD)
post("/lock"); time.sleep(1.0)
out["still"] = step("לא לגעת, מודד את הרצפה", 1)
for key, text, secs in STEPS:
    out[key] = step(text, secs)
    print(key, json.dumps(out[key], ensure_ascii=True))
post("/instr", dict(text="סיימנו, תודה", secs=0)); winsound.Beep(700, 600)
json.dump(out, open(os.path.join(HERE, "rise10_guided.json"), "w"), indent=1, ensure_ascii=False)
time.sleep(4); post("/instr", dict(text="", secs=0))
