"""Live page for the hand test (motors OFF): the drone's camera with the measurement drawn on it, and a guided
test with ONE button.

    python rise10_live.py          then open http://localhost:8765

The PC must already be on the drone WiFi. Put the drone on the floor facing something with detail and press Start:
the page then tells you what to do at each step (with a countdown and a beep), measures, and shows the result.
Only 08 01 keep-alive packets are sent: the motors cannot start from here. Result: rise10_guided.json
"""
import json, os, statistics, threading, time, winsound
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

from rise10 import Rise, TEACH, HERE, wait_frame
from ufo_fly import Drone, Video

PORT = 8765
MIN_POINTS = 150
state = dict(ok=False, locked=False, tx=0.0, ty=0.0, s=1.0, ang=0.0, n=0, ref_n=0, fps=0.0, px_per_cm=4.75, t=0.0,
             instr="", instr_until=0.0, phase="", step=0, steps=0, running=False, result=[])
jpeg, lock, want_lock = b"", threading.Lock(), threading.Event()

# (key, instruction, seconds to move)
STEPS = [("up", "להרים את הרחפן 10 ס\"מ ישר למעלה", 6),
         ("floor1", "להחזיר לרצפה, לאותה נקודה", 6),
         ("right", "להזיז אותו על הרצפה 10 ס\"מ ימינה", 6),
         ("floor2", "להחזיר לנקודת ההתחלה", 6),
         ("closer", "לקרב אותו על הרצפה 10 ס\"מ אל השולחן", 6),
         ("floor3", "להחזיר לנקודת ההתחלה", 6)]


def worker():
    global jpeg
    drone, video = Drone(), Video()                      # Drone() here only keeps the video alive (08 01)
    wait_frame(video, 15)
    r = Rise(target_px=0)
    if os.path.exists(TEACH):
        state["px_per_cm"] = json.load(open(TEACH))["px_per_10cm"] / 10.0
    last, n_fr, t_fps = None, 0, time.time()
    while True:
        fr = video.frame
        if fr is None or fr is last:
            time.sleep(0.005); continue
        last = fr
        n_fr += 1
        if time.time() - t_fps > 1:
            state["fps"], n_fr, t_fps = round(n_fr / (time.time() - t_fps), 1), 0, time.time()
        f = r.vh._feat(fr)
        if want_lock.is_set() and f is not None:
            r.ref, state["ref_n"] = f, len(f[0])
            want_lock.clear()
        p = r.vh._between(r.ref, f) if (r.ref is not None and f is not None) else None
        big = cv2.resize(fr, (640, 480), interpolation=cv2.INTER_LINEAR)
        cx, cy = 320, 240
        cv2.line(big, (cx - 14, cy), (cx + 14, cy), (255, 255, 255), 1)
        cv2.line(big, (cx, cy - 14), (cx, cy + 14), (255, 255, 255), 1)
        if p is not None:
            tx, ty, s, n, ang = p
            state.update(ok=True, locked=True, tx=round(tx, 1), ty=round(ty, 1), s=round(s, 3), ang=round(ang, 1), n=n)
            px, py = int(cx + tx * 2), int(cy + ty * 2)          # where the reference centre is now
            cv2.arrowedLine(big, (cx, cy), (px, py), (60, 220, 60), 2, tipLength=0.2)
            cv2.circle(big, (px, py), 7, (60, 220, 60), -1)
            half = int(60 * s)
            cv2.rectangle(big, (px - half, py - half), (px + half, py + half), (60, 220, 60), 1)
            cv2.rectangle(big, (cx - 60, cy - 60), (cx + 60, cy + 60), (255, 255, 255), 1)
        else:
            state.update(ok=False, locked=r.ref is not None, n=0 if f is None else len(f[0]))
            if r.ref is not None:
                cv2.putText(big, "PICTURE LOST", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 255), 2)
        state["t"] = time.time()
        ok, buf = cv2.imencode(".jpg", big, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with lock:
                jpeg = buf.tobytes()


def say(text, secs, phase):
    state.update(instr=text, instr_until=time.time() + secs, phase=phase)


def measure(secs=3.0):
    rows, t_end = [], time.time() + secs
    while time.time() < t_end:
        if state["ok"] and time.time() - state["t"] < 0.5:
            rows.append(dict(tx=state["tx"], ty=state["ty"], s=state["s"], ang=state["ang"], n=state["n"]))
        time.sleep(0.08)
    if len(rows) < 8:
        return None
    return {k: statistics.median(q[k] for q in rows) for k in ("tx", "ty", "s", "ang", "n")}


def guided():
    state.update(running=True, result=[], step=0, steps=len(STEPS))
    out, res = {}, []
    try:
        if time.time() - state["t"] > 2:
            res.append(("bad", "אין וידאו מהרחפן. הוא דולק והמחשב מחובר לרשת שלו?")); return
        say("לא לגעת ברחפן, נועל על התמונה", 3, "wait"); winsound.Beep(900, 300)
        want_lock.set(); time.sleep(3)
        if state["ref_n"] < MIN_POINTS:
            res.append(("bad", f"המצלמה רואה רק {state['ref_n']} נקודות. צריך לכוון את הרחפן אל השולחן ולנסות שוב.")); return
        for i, (key, text, secs) in enumerate(STEPS):
            state["step"] = i + 1
            say(text, secs, "move"); winsound.Beep(1200, 250); time.sleep(secs)
            say("להחזיק יציב, מודד", 3, "hold"); winsound.Beep(1700, 120)
            out[key] = measure(3.0)
        k = state["px_per_cm"]
        up, right, closer = out.get("up"), out.get("right"), out.get("closer")
        if up is None:
            res.append(("bad", "הרמה: התמונה אבדה בזמן ההרמה."))
        else:
            good = up["ty"] > 6
            res.append(("good" if good else "bad",
                        f"הרמה: התמונה ירדה {up['ty']:.0f} פיקסלים" + (" (כיוון נכון)" if good else " (לא זוהתה עלייה)")))
            side, rot = abs(up["tx"]), abs(up["ang"])
            clean = side < 0.35 * abs(up["ty"]) and rot < 4 and abs(up["s"] - 1) < 0.05
            res.append(("good" if clean else "warn",
                        f"ניקיון ההרמה: {side:.0f} פיקסלים הצידה, סיבוב {rot:.1f} מעלות, מרחק {100 * (up['s'] - 1):+.0f}%"
                        + ("" if clean else " (ההרמה לא הייתה ישרה)")))
            if good and clean:
                json.dump(dict(px_per_10cm=up["ty"], when=time.strftime("%Y-%m-%d %H:%M"), source="guided"),
                          open(TEACH, "w"))
                state["px_per_cm"] = up["ty"] / 10.0
                res.append(("good", f"נשמר: 10 ס\"מ = {up['ty']:.0f} פיקסלים"))
        if right is None:
            res.append(("bad", "ימינה: התמונה אבדה."))
        else:
            good = right["tx"] < -6
            res.append(("good" if good else "bad", f"ימינה: התמונה זזה {right['tx']:+.0f} פיקסלים"
                        + (" (שמאלה בתמונה, כיוון נכון)" if good else " (הכיוון לא כמצופה)")))
        if closer is None:
            res.append(("bad", "קירוב: התמונה אבדה."))
        else:
            good = closer["s"] > 1.02
            res.append(("good" if good else "bad", f"קירוב: התמונה גדלה ב-{100 * (closer['s'] - 1):+.0f}%"
                        + (" (כיוון נכון)" if good else " (לא זוהה קירוב)")))
        back = [out.get(q) for q in ("floor1", "floor2", "floor3")]
        if all(b is not None for b in back):
            worst = max(max(abs(b["tx"]), abs(b["ty"])) for b in back)
            res.append(("good" if worst < 10 else "warn", f"חזרה לנקודת ההתחלה: סטייה של עד {worst:.0f} פיקסלים"))
        json.dump(dict(steps=out, result=res, px_per_cm_used=k, when=time.strftime("%Y-%m-%d %H:%M:%S")),
                  open(os.path.join(HERE, "rise10_guided.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    finally:
        winsound.Beep(700, 600)
        state.update(result=res, running=False, instr="", phase="", step=0)


PAGE = """<!doctype html><html lang="he" dir="rtl"><head><meta charset="utf-8"><title>רחפן - בדיקת יד</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
 body{font-family:system-ui,Arial;margin:0;background:#14171c;color:#e8eaed}
 .wrap{max-width:1100px;margin:0 auto;padding:10px;display:grid;grid-template-columns:minmax(0,1fr);gap:10px}
 @media(min-width:1000px){.wrap{grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:16px}}
 img{display:block;margin:0 auto;max-width:100%;max-height:52vh;border-radius:10px;background:#000}
 @media(min-width:1000px){img{max-height:80vh;width:100%}}
 #instr{font-size:24px;font-weight:700;line-height:1.3;padding:12px 16px;border-radius:12px;margin-bottom:8px;background:#1f242c;min-height:92px}
 #instr small{display:block;font-size:15px;font-weight:400;color:#cfd6e4;margin-bottom:6px}
 #count{font-size:34px;direction:ltr;float:left;margin-top:-6px}
 .move{background:#2f6fed !important}.hold{background:#b7791f !important}.wait{background:#555e6d !important}
 button{font-size:20px;font-weight:700;padding:11px;border-radius:12px;border:0;background:#2fa84f;color:#fff;cursor:pointer;width:100%;margin-bottom:10px}
 button:disabled{background:#3a4150;color:#8b93a3;cursor:default}
 .line{padding:9px 12px;border-radius:8px;margin-bottom:6px;background:#1f242c;border-inline-start:6px solid #555;font-size:15px}
 .good{border-color:#3ccf5a}.warn{border-color:#f0b429}.bad{border-color:#f25757}
 #pts{font-size:14px;color:#aab;margin:6px 2px}
</style></head><body>
<div class="wrap"><div>
<div id="instr"></div>
<button id="go" onclick="fetch('/start',{method:'POST'})">התחל</button>
<div id="res"></div>
</div>
<div><img src="/stream" alt="וידאו חי מהרחפן"><div id="pts"></div></div></div>
<script>
const $=id=>document.getElementById(id);
async function tick(){
 try{
  const s=await (await fetch('/state')).json();
  const now=Date.now()/1000, left=Math.max(0,Math.ceil(s.instr_until-now)), novideo=now-s.t>2;
  const box=$('instr'); box.className=s.running?s.phase:'';
  if(s.running){
   box.innerHTML='<span id="count">'+left+'</span><small>'+(s.step?('שלב '+s.step+' מתוך '+s.steps):'מתחילים')+'</small>'+s.instr;
  }else if(novideo){
   box.innerHTML='<small>אין וידאו</small>הרחפן לא משדר. לבדוק שהוא דולק.';
  }else{
   box.innerHTML='<small>מנועים כבויים</small>שים את הרחפן על הרצפה מול השולחן, ולחץ התחל.';
  }
  $('go').disabled=s.running||novideo;
  $('go').textContent=s.running?'הבדיקה רצה...':(s.result.length?'התחל שוב':'התחל');
  $('pts').textContent=novideo?'':('המצלמה רואה '+s.n+' נקודות'+(s.n<150&&!s.locked?' (מעט מדי, לכוון אל השולחן)':''));
  $('res').innerHTML=s.result.map(r=>'<div class="line '+r[0]+'">'+r[1]+'</div>').join('');
 }catch(e){$('instr').textContent='השרת לא עונה';}
 setTimeout(tick,200);
}
tick();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/":
            b = PAGE.encode("utf-8")
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        elif self.path == "/state":
            b = json.dumps(state).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store"); self.send_header("Content-Length", str(len(b)))
            self.end_headers(); self.wfile.write(b)
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f"); self.end_headers()
            prev = None
            try:
                while True:
                    with lock:
                        cur = jpeg
                    if cur and cur is not prev:
                        prev = cur
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(cur)).encode()
                                         + b"\r\n\r\n" + cur + b"\r\n")
                    time.sleep(0.04)
            except (BrokenPipeError, ConnectionError, OSError):
                pass
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/start":
            if not state["running"]:
                threading.Thread(target=guided, daemon=True).start()
            self.send_response(204); self.end_headers()
        elif self.path == "/lock":
            want_lock.set()
            self.send_response(204); self.end_headers()
        else:
            self.send_error(404)


if __name__ == "__main__":
    threading.Thread(target=worker, daemon=True).start()
    print(f"live page: http://localhost:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
