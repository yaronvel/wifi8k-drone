"""Local flight console: a wrapper around flight logics.  http://localhost:8765     python console.py

The console owns the link to the drone (stick packets + video) and only wraps the logic: pick a run option in the
combo, fly it, watch the live video with the choices of this run and the black-box values as they are written,
and on landing the run is packed into the flight log at the bottom (version, result, video, CSV, reference).

Run options (the combo):
  wall   wall_hover.py from this repo's main / working tree (always — never a historical git blob)
  cal    takeoff_calibration.py  supervised takeoff-throttle probe (no HOLD/stabilization)
  ref    ref_hover.py  one fixed reference picture from liftoff, sideways error on the yaw stick
  orb    rise10.py     picture locked in the air 2 s after takeoff, ORB + anchor frames
  dir    chancheck.py  per-channel direction pulses

Wall-hover always runs the algo checked out on main (on-disk files). The page shows the current git
commit hash (HEAD, with + if dirty). STOP (or space) cuts the motors immediately. LAND hold
(indefinite) is the fly-button-while-running / land key path. Flight log: flights/console_runs.json.
"""
import importlib.util, inspect, json, os, re, shutil, subprocess, sys, threading, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

import rise10, ref_hover
import ufo_fly

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
PORT = 8765
# cave-drone-gz wall-hover-roll-push tip this tree tracks for the wall-hover algo
WALL_HOVER_UPSTREAM = "e3bf93bf3f193134c74abec04333d5391f583267"
import drone_config as dcfg
SSID = dcfg.DRONE_SSID
HOME_SSID = dcfg.HOME_SSID or "Ori"
RUNS = os.path.join(HERE, "flights", "console_runs.json")
_FF_WIN = r"C:\Users\User\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-7.1.1-full_build\bin\ffmpeg.exe"
FF = shutil.which("ffmpeg") or ( _FF_WIN if os.name == "nt" and os.path.isfile(_FF_WIN) else "ffmpeg")
# Takeoff calibration is opt-in until P0/P1 runner guards are flight-proven.
OURS = {
    "wall": "wall hover (main) | אלגוריתם מהעץ הנוכחי",
    "ref": "שלנו: ייחוס קבוע (של אורי) + תיקון סיבוב | המראה של הרחפן",
    "refa": "שלנו: ייחוס קבוע (של אורי) + תיקון סיבוב | הקוד עושה ARM וממריא בגז",
    "orb": "שלנו: נעילה באוויר, ORB (rise10)",
    "cal": "שלנו: כיול גז המראה (ייעוץ, opt-in) | ARM + probe, בלי ייצוב/HOLD",
    "dir": "בדיקת כיוון לכל ערוץ: המראה, ואז פולס קטן לכל צד ב-roll, pitch, yaw, thr",
}
DEFAULT_PROGRAM = "wall"
REF_FILES = {"ref": "reference_wall.png", "refy": "reference_yaron.png", "refa": "reference_wall.png", "refya": "reference_yaron.png"}
REF_TAKEOFF = {"refa": "arm", "refya": "arm"}

drone = video = None
# Absolute stick takeoff throttle (0..254, center 128). Used by drone.takeoff() and
# mapped to wall_hover climb as (takeoff_thr - 128).
TAKEOFF_THR_DEFAULT = int(getattr(dcfg, "TAKEOFF_THR", 200))
S = dict(
    running=False, pre=False, arming=False, connecting="", current=None, tele={}, log=[],
    ssid="", commits=[], fetch_note="", note="", internet=False,
    head="", head_full="", wall_hover_upstream=WALL_HOVER_UPSTREAM[:12],
    takeoff_thr=TAKEOFF_THR_DEFAULT,
    preprocess="",
)
video_t, ssid_t = [0.0], [0.0]


def clamp_takeoff_thr(v):
    try:
        thr = int(round(float(v)))
    except (TypeError, ValueError):
        thr = TAKEOFF_THR_DEFAULT
    return max(129, min(254, thr))


class WebKeys:
    """Stands in for msvcrt: the page's STOP / LAND buttons arrive here as key presses."""

    def __init__(self):
        self.q = []

    def kbhit(self):
        return bool(self.q)

    def getch(self):
        return self.q.pop(0) if self.q else b""


keys = WebKeys()


class _FlushWriter:
    def __init__(self, w, f):
        self.w, self.f = w, f

    def writerow(self, row):
        self.w.writerow(row); self.f.flush()


class FlushCsv:
    """csv, with a writer that flushes each row: the black box on disk is then never behind the flight."""
    import csv as _csv

    def __getattr__(self, name):
        return getattr(self._csv, name)

    def writer(self, f, *a, **k):
        return _FlushWriter(self._csv.writer(f, *a, **k), f)


rise10.csv = ref_hover.csv = FlushCsv()


def log(msg):
    line = time.strftime("%H:%M:%S ") + str(msg)
    print(line)
    S["log"] = (S["log"] + [line])[-60:]
    try:                                                   # kept on disk: who pressed what, and when
        with open(os.path.join(HERE, "console_last.txt"), "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def apply_takeoff_thr(thr, *, note_change=True):
    """Set absolute takeoff thr for ufo_fly + wall-hover climb (thr - 128)."""
    thr = clamp_takeoff_thr(thr)
    prev = int(S.get("takeoff_thr") or TAKEOFF_THR_DEFAULT)
    S["takeoff_thr"] = thr
    climb = float(thr - 128)
    try:
        ufo_fly.TAKEOFF_THR = thr
    except Exception:
        pass
    mod = sys.modules.get("wall_hover")
    if mod is not None and hasattr(mod, "CLIMB_THR"):
        mod.CLIMB_THR = climb
    if note_change and thr != prev:
        log(f"takeoff_thr={thr} (wall climb offset {climb:+.1f})")
    return thr


def sh(cmd, cwd=None, timeout=60):
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=timeout, shell=isinstance(cmd, str))
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return 1, repr(e)


def wifi_now():
    if os.name == "nt":
        for ln in sh("netsh wlan show interfaces")[1].splitlines():
            if " SSID" in ln and "BSSID" not in ln:
                return ln.split(":", 1)[1].strip()
        return ""
    out = sh(["nmcli", "-t", "-f", "ACTIVE,SSID", "dev", "wifi"])[1]
    for ln in out.splitlines():
        if ln.startswith("yes:"):
            return ln.split(":", 1)[1]
    return ""


def switch_wifi(name):
    """Join drone WiFi. Windows: netsh (disconnect-first for fresh scan). Linux: nmcli."""
    log("מחליף לרשת " + name + "...")
    S["connecting"] = "מתחבר לרחפן... (זה לוקח עד חצי דקה)"
    try:
        if os.name == "nt":
            sh("netsh wlan disconnect")
        for attempt in range(8):
            time.sleep(3 if attempt == 0 else 4)
            S["connecting"] = f"מתחבר לרחפן... ניסיון {attempt + 1} מתוך 8 (זה לוקח עד חצי דקה)"
            if os.name == "nt":
                code, out = sh(f'netsh wlan connect name="{name}" ssid="{name}"')
            else:
                code, out = sh(["nmcli", "dev", "wifi", "connect", name])
            for _ in range(6):
                if wifi_now() == name:
                    S["ssid"] = name; log("מחובר לרשת " + name)
                    S["connecting"] = "מחובר לרשת הרחפן, מחכה לתשובה ולווידאו..."
                    for _ in range(20):
                        if drone.last_reply and time.time() - drone.last_reply < 2 and video_t[0] and time.time() - video_t[0] < 2:
                            break
                        time.sleep(0.5)
                    return True
                time.sleep(1)
        log("לא הצלחתי להתחבר לרשת " + name + ": " + out.strip()[:120])
        return False
    finally:
        S["connecting"] = ""


def refresh_commits(fetch=False):
    """Refresh HEAD hash shown in the UI. Console never loads historical wall-hover blobs."""
    del fetch  # kept for call-site compatibility (/refresh)
    code, full = sh(["git", "rev-parse", "HEAD"], cwd=REPO)
    code_s, short = sh(["git", "rev-parse", "--short", "HEAD"], cwd=REPO)
    dirty = sh(["git", "status", "--porcelain"], cwd=REPO)[1].strip() != ""
    head_short = (short.strip() if code_s == 0 else "?") + ("+" if dirty else "")
    head_full = (full.strip() if code == 0 else "") + ("+" if dirty else "")
    S["head"] = head_short
    S["head_full"] = head_full
    S["commits"] = []
    S["fetch_note"] = ""
    S["wall_hover_upstream"] = WALL_HOVER_UPSTREAM[:12]
    refresh_ours()


OUR_FILES = {
    "wall": "wall_hover.py",
    "cal": "takeoff_calibration.py",
    "ref": "ref_hover.py",
    "refy": "ref_hover.py",
    "refa": "ref_hover.py",
    "refya": "ref_hover.py",
    "orb": "rise10.py",
    "dir": "chancheck.py",
}
our_sha, our_time = {}, {}


def refresh_ours():
    """Commit hash for each run option: HEAD for wall (always main), else last touch of that file.
    Append + when the file on disk has uncommitted changes."""
    code_h, head = sh(["git", "rev-parse", "--short", "HEAD"], cwd=REPO)
    head = head.strip() if code_h == 0 else "?"
    code_t, head_meta = sh(
        ["git", "log", "-1", "--format=%ad|%ct", "--date=format:%d/%m %H:%M"], cwd=REPO
    )
    when_h, epoch_h = (head_meta.strip().split("|") + ["", "0"])[:2] if head_meta.strip() else ("", "0")
    for prog, fname in OUR_FILES.items():
        dirty = sh(["git", "status", "--porcelain", "--", "real/ufo/" + fname], cwd=REPO)[1].strip() != ""
        if prog == "wall":
            our_sha[prog] = head + ("+" if dirty else "")
            our_time[prog] = (when_h, int(epoch_h) if epoch_h.isdigit() else 0)
            continue
        code, out = sh(
            ["git", "log", "-1", "--format=%h|%ad|%ct", "--date=format:%d/%m %H:%M", "--", "real/ufo/" + fname],
            cwd=REPO,
        )
        sha, when, epoch = (out.strip().split("|") + ["?", "", "0"])[:3] if out.strip() else ("?", "", "0")
        our_sha[prog] = sha + ("+" if dirty else "")
        our_time[prog] = (when, int(epoch) if epoch.isdigit() else 0)


def options():
    """Run options from this checkout only (wall = main working tree)."""
    rows = [
        (our_time.get(k, ("", 0))[1], k, f"{our_sha.get(k, '?')} | {our_time.get(k, ('', 0))[0]} | {v}")
        for k, v in OURS.items()
    ]
    # wall first, then newest-touched among the rest
    rows.sort(key=lambda r: (0 if r[1] == "wall" else 1, -r[0]))
    return [[k, label] for _, k, label in rows]


def programs():
    """Program table: working-tree options only."""
    rows = [
        dict(
            key=k,
            sha=our_sha.get(k, "?"),
            time=our_time.get(k, ("", 0))[0],
            epoch=our_time.get(k, ("", 0))[1],
            who="main" if k == "wall" else "שלנו",
            desc=v.replace("שלנו: ", ""),
        )
        for k, v in OURS.items()
    ]
    rows.sort(key=lambda r: (0 if r["key"] == "wall" else 1, -r["epoch"]))
    return rows


def label_of(program):
    return next((text for key, text in options() if key == program), program)


# ---- flowchart of each run option, read from its source code only (flowcode.py: nothing is run) ----
import flowlogic
flow_cache, flow_err = {}, {}


def flow_key(program):
    commit = our_sha.get(program) if program in OURS else program
    return f"{program}-{commit}"


def flow_doc(program):
    """The flowchart of this option at its current version (ours: the file on disk, Yaron: that commit)."""
    if program not in [o[0] for o in options()]:
        return None
    k = flow_key(program)
    if k not in flow_cache or program in OURS:              # ours may change on disk: read again (it is fast)
        try:
            doc = dict(program=program, logic=flowlogic.build(program), source="logic",
                       label=label_of(program), commit=our_sha.get(program, program))
            flow_cache[k] = doc; flow_err.pop(program, None)
        except Exception as e:
            flow_err[program] = repr(e)[:300]
            return None
    return flow_cache[k]


def load_runs_journal():
    """Raw flights/console_runs.json only (local disk)."""
    try:
        return json.load(open(RUNS, encoding="utf-8"))
    except (OSError, ValueError):
        return []


def list_flight_frame_rels(flight_id):
    """Relative /media paths for JPEG frames under flights/<id>/frames/ (browser-playable)."""
    fr_dir = os.path.join(HERE, "flights", flight_id, "frames")
    if not os.path.isdir(fr_dir):
        return []
    names = sorted(
        n for n in os.listdir(fr_dir) if n.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    return [f"flights/{flight_id}/frames/{n}" for n in names]


def discover_disk_runs():
    """Scan real/ufo/flights/*/ for video/log/frames on local disk — no git, no network."""
    root = os.path.join(HERE, "flights")
    out = []
    if not os.path.isdir(root):
        return out
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d) or name.startswith("."):
            continue
        video_p = os.path.join(d, "video.mp4")
        csv_p = os.path.join(d, "log.csv")
        frames = list_flight_frame_rels(name)
        if not (os.path.isfile(video_p) or os.path.isfile(csv_p) or frames):
            continue
        when = ""
        if len(name) >= 15 and name[8] == "-":
            try:
                when = time.strftime(
                    "%Y-%m-%d %H:%M:%S", time.strptime(name[:15], "%Y%m%d-%H%M%S")
                )
            except ValueError:
                when = ""
        if not when:
            when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(d)))
        if "wallhover" in name:
            prog = "wall"
        elif "cal" in name:
            prog = "cal"
        else:
            prog = "disk"
        entry = dict(
            id=name,
            when=when,
            program=prog,
            commit="",
            label=name,
            secs="",
            trim="",
            result="(local disk)",
            held="",
            from_disk=True,
        )
        if os.path.isfile(video_p):
            entry["video"] = f"flights/{name}/video.mp4"
        if os.path.isfile(csv_p):
            entry["csv"] = f"flights/{name}/log.csv"
        ref_p = os.path.join(d, "reference.jpg")
        if os.path.isfile(ref_p):
            entry["reference"] = f"flights/{name}/reference.jpg"
        if frames:
            entry["frames"] = frames
        out.append(entry)
    return out


def load_results_journals():
    """Every results/<day>/runs.json (older packed flights), with log / frames found next to them on disk."""
    out = []
    root = os.path.join(HERE, "results")
    if not os.path.isdir(root):
        return out
    for day in sorted(os.listdir(root)):
        p = os.path.join(root, day, "runs.json")
        try:
            items = json.load(open(p, encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for r in items if isinstance(items, list) else []:
            rid = r.get("id")
            if not rid:
                continue
            r = dict(r)
            d = rid[:8]
            if not r.get("log") and os.path.isfile(os.path.join(root, d, rid + "-log.json")):
                r["log"] = f"{d}/{rid}-log.json"
            fr = os.path.join(root, d, rid + "-frames")
            if not r.get("dec_frames") and os.path.isdir(fr):
                r["dec_frames"] = f"{d}/{rid}-frames"
            out.append(r)
        # Packed flights that never made it into that day's runs.json.
        listed = {r.get("id") for r in out}
        for fn in sorted(os.listdir(os.path.join(root, day))):
            m = re.match(r"^(\d{8}-\d{6}-[a-z]+)\.csv$", fn)
            if not m or m.group(1) in listed:
                continue
            rid = m.group(1)
            when = time.strftime("%Y-%m-%d %H:%M:%S", time.strptime(rid[:15], "%Y%m%d-%H%M%S"))
            r = dict(id=rid, when=when, program=_program_from_run_id(rid), commit="", label=rid,
                     result="(results/ only)", csv=f"{day}/{fn}")
            for key, suffix in (("video", ".mp4"), ("reference", "-reference.jpg"), ("log", "-log.json"),
                                ("flow_video", "-refnow.mp4")):
                if os.path.isfile(os.path.join(root, day, rid + suffix)):
                    r[key] = f"{day}/{rid}{suffix}"
            if os.path.isdir(os.path.join(root, day, rid + "-frames")):
                r["dec_frames"] = f"{day}/{rid}-frames"
            out.append(r)
    return out


def _program_from_run_id(rid):
    """Map a flight folder name to the console program key."""
    parts = str(rid or "").split("-")
    prog = parts[2] if len(parts) >= 3 else ""
    if prog == "wallhover" or "wallhover" in str(rid or ""):
        return "wall"
    if prog == "takeoffcal" or "cal" in str(rid or ""):
        return "cal"
    return prog or "disk"


def load_runs():
    """Journal + results/<day>/runs.json + any local flights/ folders missing from them. Local disk only."""
    by_id = {}
    for r in load_results_journals() + load_runs_journal():
        key = r.get("id") or r.get("video") or r.get("when")
        if key:
            by_id[key] = dict(by_id.get(key, {}), **r)
    for disk in discover_disk_runs():
        key = disk["id"]
        if key not in by_id:
            by_id[key] = disk
            continue
        j = by_id[key]
        for k in ("video", "csv", "reference", "log", "frames"):
            if not j.get(k) and disk.get(k):
                j[k] = disk[k]
        # Prefer local JPEG frames for browser replay (OpenCV mp4v is not playable in Chrome).
        if disk.get("frames"):
            j["frames"] = disk["frames"]
        # A results-only row keeps the folder suffix (wallhover). The program table lists "wall".
        if j.get("program") in ("", None, "wallhover", "disk") and disk.get("program"):
            j["program"] = disk["program"]
    runs = list(by_id.values())
    for r in runs:
        if r.get("program") == "wallhover" or (
            r.get("program") in ("", None, "disk") and "wallhover" in str(r.get("id") or "")
        ):
            r["program"] = "wall"
    runs.sort(key=lambda r: (r.get("when") or "", r.get("id") or ""))
    return runs


def save_runs(runs):
    """Persist journal entries only (drop ephemeral from_disk-only rows)."""
    os.makedirs(os.path.dirname(RUNS), exist_ok=True)
    kept = [r for r in runs if not r.get("from_disk")]
    json.dump(kept, open(RUNS, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def resolve_media_rel(rel):
    """Map /media/<rel> to a local file under results/ or flights/. Reject .. paths."""
    rel = (rel or "").replace("\\", "/").lstrip("/")
    if not rel or ".." in rel.split("/"):
        return None
    candidates = [os.path.join(HERE, "results", *rel.split("/"))]
    if rel.startswith("flights/"):
        candidates.append(os.path.join(HERE, *rel.split("/")))
    # Packed results name → original flights/<dir>/ artifact when results copy is missing.
    base = rel.rsplit("/", 1)[-1]
    if base.endswith(".mp4") and not base.endswith("-refnow.mp4"):
        candidates.append(os.path.join(HERE, "flights", base[:-4], "video.mp4"))
    elif base.endswith(".csv") and "-udp-replies" not in base:
        candidates.append(os.path.join(HERE, "flights", base[:-4], "log.csv"))
    elif base.endswith("-reference.jpg"):
        candidates.append(os.path.join(HERE, "flights", base[: -len("-reference.jpg")], "reference.jpg"))
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def land_like_code():
    """What wall_hover's main() does after run_loop (ufo_fly.Drone.land_and_stop): LAND 1 s, neutral sticks with
    throttle 0 for 2.5 s, motors off. Only difference: the drone link is not closed, the console keeps it."""
    with drone.lock:
        drone.sticks.update(roll=128, pitch=128, yaw=128, thr=128)
    drone.press(ufo_fly.LAND, 1.0)
    t = time.time()
    while time.time() - t < 3.5:
        if keys.kbhit() and keys.getch() == b" ":
            break
        if time.time() - t >= 1.0:
            with drone.lock:
                drone.sticks.update(roll=128, pitch=128, yaw=128, thr=0)
        time.sleep(0.05)
    drone.emergency(); time.sleep(1.6)


def code_default(src, flag, fallback):
    """The default a commit's own main() gives a command-line option, read from its source."""
    import re
    m = re.search(r'arg\(\s*"' + re.escape(flag) + r'"\s*,\s*(-?[0-9.]+)', src)
    return float(m.group(1)) if m else fallback


def load_wall_main():
    """-> (module, source). Always load wall_hover* from the working tree (main), never git history."""
    companions_loaded = []
    for companion in (
        "wall_hover_vision.py",
        "wall_hover_core.py",
        "wall_hover_runtime.py",
        "takeoff_calibration.py",
    ):
        c_path = os.path.join(HERE, companion)
        if not os.path.isfile(c_path):
            continue
        mod_name = companion[:-3]
        sys.modules.pop(mod_name, None)
        c_spec = importlib.util.spec_from_file_location(mod_name, c_path)
        c_mod = importlib.util.module_from_spec(c_spec)
        sys.modules[mod_name] = c_mod
        c_spec.loader.exec_module(c_mod)
        companions_loaded.append(mod_name)

    path = os.path.join(HERE, "wall_hover.py")
    with open(path, encoding="utf-8", newline="\n") as f:
        src = f.read()
    sys.modules.pop("wall_hover", None)
    spec = importlib.util.spec_from_file_location("wall_hover", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["wall_hover"] = mod
    spec.loader.exec_module(mod)
    for name in ("push_flight_artifacts_to_git", "push_reference_to_git"):
        if hasattr(mod, name):
            setattr(mod, name, lambda out_dir: None)
    mod.csv = FlushCsv()
    real_note = mod.note
    mod.note = lambda m: (real_note(m), log(m))[0]
    sha = S.get("head") or our_sha.get("wall") or "HEAD"
    mod._console_loaded_from = sha
    mod._console_companions = list(companions_loaded)
    log(f"console load_wall_main {sha}: companions={companions_loaded or ['(none)']}")
    return mod, src


def newest_flight_dir(since):
    best = None
    for name in os.listdir(os.path.join(HERE, "flights")):
        p = os.path.join(HERE, "flights", name)
        if os.path.isdir(p) and os.path.getmtime(p) >= since - 1 and (best is None or name > os.path.basename(best)):
            best = p
    return best


def telemetry():
    """While a run flies: the last black-box row of its folder, plus the sticks that are going out right now."""
    while True:
        cur = S["current"]
        if S["running"] and cur:
            d = cur.get("dir") or newest_flight_dir(cur["started"])
            if d:
                cur["dir"] = d
                try:
                    with open(os.path.join(d, "log.csv"), encoding="utf-8", errors="replace") as f:
                        lines = [ln for ln in f.read().splitlines() if ln.strip()]
                    if len(lines) >= 2:
                        S["tele"] = dict(zip(lines[0].replace(",", " ").split(), lines[-1].split(",")))
                except OSError:
                    pass
            st = dict(drone.sticks)
            S["tele"] = dict(S["tele"], out_roll=st.get("roll", 128) - 128, out_pitch=st.get("pitch", 128) - 128,
                             out_yaw=st.get("yaw", 128) - 128, out_thr=st.get("thr", 128) - 128)
        time.sleep(0.15)


def pack(entry, out_dir):
    """After landing: copy the run to results/<day>/ (h264 so it plays in a browser), add it to the flight log, push."""
    try:
        name = os.path.basename(out_dir); day = name[:8]
        dst = os.path.join(HERE, "results", day); os.makedirs(dst, exist_ok=True)
        src = os.path.join(out_dir, "video.mp4")
        if os.path.exists(src) and os.path.getsize(src) > 20000:
            dst_mp4 = os.path.join(dst, name + ".mp4")
            ok_ff = False
            if shutil.which(FF) or (os.name == "nt" and os.path.isfile(FF)):
                try:
                    r = subprocess.run(
                        [FF, "-nostdin", "-loglevel", "error", "-y", "-i", src,
                         "-c:v", "libx264", "-pix_fmt", "yuv420p", dst_mp4],
                        timeout=120,
                    )
                    ok_ff = r.returncode == 0 and os.path.isfile(dst_mp4)
                except (OSError, subprocess.SubprocessError) as e:
                    log("ffmpeg pack failed: " + repr(e)[:120])
            if not ok_ff:
                # Still publish the raw mp4 so the console journal / replay work without ffmpeg.
                shutil.copy(src, dst_mp4)
                log("packed raw video (ffmpeg unavailable or failed)")
            entry["video"] = f"{day}/{name}.mp4"
        if os.path.exists(os.path.join(out_dir, "log.csv")):
            shutil.copy(os.path.join(out_dir, "log.csv"), os.path.join(dst, name + ".csv")); entry["csv"] = f"{day}/{name}.csv"
        for extra in (
            "udp-replies.csv",
            "flight_wifi_summary.json",
            "flight_local_summary.json",
            "flight_events.json",
            "flight_control_timing.json",
        ):
            src_extra = os.path.join(out_dir, extra)
            if os.path.exists(src_extra):
                shutil.copy(src_extra, os.path.join(dst, f"{name}-{extra}"))
                entry[extra.replace(".", "_")] = f"{day}/{name}-{extra}"
        if os.path.exists(os.path.join(out_dir, "reference.jpg")):
            shutil.copy(os.path.join(out_dir, "reference.jpg"), os.path.join(dst, name + "-reference.jpg"))
            entry["reference"] = f"{day}/{name}-reference.jpg"
        try:                                             # the program's own log lines and reference pictures, for the replay
            import replaydata
            replaydata.add(entry, out_dir, dst, name, time.mktime(time.strptime(entry["when"], "%Y-%m-%d %H:%M:%S")) + 1.0, time.time())
        except Exception as e:
            log("נתוני ההקלטה נכשלו: " + repr(e)[:120])
        try:                                             # the video with Yaron's analysis (arrows to the reference)
            import flowvideo
            if flowvideo.make(out_dir, os.path.join(dst, name + "-refnow.mp4")):
                entry["flow_video"] = f"{day}/{name}-refnow.mp4"
        except Exception as e:
            log("וידאו הניתוח נכשל: " + repr(e)[:120])
        fr = os.path.join(out_dir, "frames")
        if os.path.isdir(fr):
            shutil.rmtree(os.path.join(dst, name + "-frames"), ignore_errors=True); shutil.copytree(fr, os.path.join(dst, name + "-frames"))
        # Local journal only — never git add/commit/push (works offline).
        runs = load_runs_journal()
        runs = [r for r in runs if r.get("id") != entry.get("id")]
        runs.append(entry)
        save_runs(runs)
        json.dump(runs, open(os.path.join(dst, "runs.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        S["note"] = f"הטיסה {name} נארזה ליומן המקומי (disk)"
    except Exception as e:
        S["note"] = "אריזת הטיסה נכשלה: " + repr(e)
    log(S["note"])


def run_flight(program, takeoff_thr=None):
    """Film, run, pack. Everything the flight does (time in the air, pitch, lock, landing) is the chosen code's
    own: the options its main() gets when it is run with no arguments."""
    refresh_ours()
    thr = apply_takeoff_thr(TAKEOFF_THR_DEFAULT if takeoff_thr is None else takeoff_thr)
    mod = src = None
    if not program:
        program = DEFAULT_PROGRAM
    if program == "cal":
        secs, trim = 8.0, 0                                     # supervised probe; no stabilization trim
    elif program in REF_FILES:
        secs, trim = 20.0, -30                                  # ref_hover main(): --fly 20, --pitch-trim -30
    elif program == "orb":
        secs, trim = rise10.HOVER_DEFAULT_S, 0                  # rise10 main(): --hover, --pitch-trim 0
    elif program == "dir":
        secs, trim = 0, 0                                       # chancheck: fixed plan of pulses
    elif program == "wall":
        refresh_commits(False)
        mod, src = load_wall_main()
        # Re-apply after load_wall_main so the freshly imported module gets climb_thr.
        thr = apply_takeoff_thr(thr, note_change=False)
        secs, trim = code_default(src, "--fly", 10.0), int(code_default(src, "--pitch-trim", 0.0))
    else:
        raise RuntimeError(f"unknown program {program!r} (console only runs main working-tree options)")
    entry = dict(id="", when=time.strftime("%Y-%m-%d %H:%M:%S"), program=program, commit=our_sha.get(program, program),
                 label=label_of(program), secs=secs, trim=trim, takeoff_thr=thr,
                 result="", held="")
    keys.q.clear()
    S.update(running=True, pre=True, tele={}, note="", current=dict(entry, started=time.time() + 1.0, dir=None))
    log("מצלם שנייה לפני ההמראה")
    t_pre = time.time()
    while time.time() - t_pre < 1.0:                     # camera only: no packets beyond the usual keep-alive
        if keys.q:                                       # stopped before takeoff: nothing flew, nothing to pack
            keys.q.clear(); S.update(running=False, pre=False); log("בוטל לפני ההמראה"); return
        time.sleep(0.02)
    S["pre"] = False
    # the infrastructure films, runs and packs: takeoff (flag, ARM gesture or anything else) is the code's own
    S["current"]["started"] = time.time()
    return _run_code(program, entry, mod, src, secs, trim)


def _run_code(program, entry, mod, src, secs, trim):
    # Must be before any read/write of module-level video / ufo_fly (SyntaxError otherwise).
    global video, ufo_fly
    out_dir, reason = None, ""
    log(
        f"המראה: {entry['label']} | לפי הקוד: {secs:.0f} שניות, נטייה {trim:+d} | "
        f"takeoff_thr={entry.get('takeoff_thr', S['takeoff_thr'])}"
    )
    try:
        if program == "cal":
            from takeoff_calibration import run_supervised_calibration_flight

            log("takeoff_cal: supervised probe (opt-in; no wall-hover HOLD/stabilization)")
            reason, out_dir = run_supervised_calibration_flight(
                drone,
                video,
                keys,
                matcher_path=os.path.join(HERE, "wall_flow_v3.py"),
                store_path=os.path.join(HERE, "takeoff_calibration.json"),
                observe_s=min(3.0, float(secs)),
                max_total_s=max(8.0, float(secs)),
                note=log,
                commit=our_sha.get("cal"),
                land_fn=land_like_code,
            )
            # Runner lands/emergencies before analysis. Re-assert emergency on stop.
            if reason == "stop" or "stop" in str(reason):
                try:
                    drone.emergency()
                except Exception:
                    pass
        elif program in REF_FILES:
            ref = cv2.imread(os.path.join(HERE, REF_FILES[program]))
            reason, out_dir = ref_hover.fly(drone, video, secs, ref_hover.Control(pitch_trim=trim), ref_hover.RefTracker(ref), keys,
                                            takeoff=REF_TAKEOFF.get(program, "program"))
        elif program == "orb":
            reason, out_dir = rise10.hover_flight(drone, video, secs, trim, keys)
        elif program == "dir":
            import chancheck
            reason, out_dir = chancheck.fly(drone, video, keys)
        elif program == "wall":
            # wall_hover from working tree (main): controller, matcher, run_loop, then landing.
            trim_vec = (
                mod.default_flight_trim(False)
                if hasattr(mod, "default_flight_trim")
                else (0.0, 0.0, 0.0)
            )
            ctrl = mod.WallHoverControl(pitch_bias=trim, trim=trim_vec)
            kw = {"settle": code_default(src, "--settle", 2.0)} if "--settle" in src else {}
            sig = inspect.signature(mod.run_loop)
            call_kw = dict(kw)
            if "persist_trim" in sig.parameters:
                call_kw["persist_trim"] = False
            if "fly" in sig.parameters:
                call_kw["fly"] = True
            safety_done = {"v": False}

            def _safety_cb(kind):
                safety_done["v"] = True
                # land_hold: the control loop keeps sending LAND. Do not run the
                # finite land sequence — it ends in emergency and then the sender goes idle.
                if kind in ("emergency", "land_hold"):
                    return
                land_like_code()

            if "on_safety_action" in sig.parameters:
                call_kw["on_safety_action"] = _safety_cb
            if not callable(getattr(video, "take_if_newer", None)) or not callable(
                getattr(video, "camera_stats", None)
            ):
                log(
                    "console: live Video lacks decoder snapshot API — reloading "
                    "ufo_fly from disk then recreating Video (Drone link kept). "
                    "If this still fails, restart the console process."
                )
                try:
                    from wall_hover_runtime import reload_ufo_fly_driver

                    ufo_fly = reload_ufo_fly_driver(log)
                except Exception as e:
                    log(f"console: ufo_fly reload failed: {e!r}; trying importlib.reload")
                    try:
                        ufo_fly = importlib.reload(ufo_fly)
                    except Exception as e2:
                        log(f"console: importlib.reload(ufo_fly) failed: {e2!r}")
                try:
                    if hasattr(video, "stop") and hasattr(video.stop, "set"):
                        video.stop.set()
                except Exception:
                    pass
                video = ufo_fly.Video()
            log(
                f"console run_loop sha={getattr(mod, '_console_loaded_from', '?')} "
                f"companions={getattr(mod, '_console_companions', [])} "
                f"persist_trim={call_kw.get('persist_trim', 'n/a')} "
                f"on_safety_action={'yes' if 'on_safety_action' in call_kw else 'no'} "
                f"video_class={type(video).__module__}.{type(video).__qualname__} "
                f"take_if_newer={callable(getattr(video, 'take_if_newer', None))} "
                f"camera_stats={callable(getattr(video, 'camera_stats', None))} "
                f"ufo_fly_file={getattr(ufo_fly, '__file__', '?')} "
                f"ping_api={callable(getattr(drone, 'get_link_snapshot', None))}"
            )
            ensure_drone_tx_observability(drone)
            reason, out_dir = mod.run_loop(
                drone, video, secs, ctrl, os.path.join(HERE, "wall_flow_v3.py"), keys,
                **call_kw,
            )
            if reason != "stop" and not safety_done["v"]:
                land_like_code()
        else:
            raise RuntimeError(f"unknown program {program!r}")
    except BaseException as e:                           # also SystemExit from a program's die()
        reason = "שגיאה בקוד: " + repr(e)
        log(traceback.format_exc()[-600:])
        try:
            land_like_code()
        except Exception:
            drone.emergency()
    drone.armed = False
    try:
        del drone.press                                  # back to the class method
    except AttributeError:
        pass
    out_dir = out_dir or (S["current"] or {}).get("dir")
    held = next((ln.split("held", 1)[1].split("|")[0].strip() for ln in reversed(S["log"]) if "held" in ln), "")
    entry.update(result=str(reason), held=held, id=os.path.basename(out_dir) if out_dir else "", airtime=round(time.time() - S["current"]["started"], 1))
    S.update(running=False)
    log("נחת: " + str(reason))
    if out_dir and os.path.isdir(out_dir):
        threading.Thread(target=pack, args=(entry, out_dir), daemon=True).start()
    else:
        runs = load_runs_journal(); runs.append(entry); save_runs(runs)


_rise_note = rise10.note
rise10.note = ref_hover.note = lambda m: (_rise_note(m), log(m))[0]

PAGE = """<!doctype html><html lang="he" dir="rtl"><head><meta charset="utf-8"><title>רחפן - הרצות</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
 body{font-family:system-ui,Arial;margin:0;background:#14171c;color:#e8eaed}
 .page{max-width:1180px;margin:0 auto;padding:10px}
 .bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;background:#1f242c;border-radius:10px;padding:10px;margin-bottom:10px}
 select,input{font-size:16px;padding:9px;border-radius:8px;border:1px solid #3a4150;background:#14171c;color:#e8eaed}
 select#prog{flex:1;min-width:260px}input{width:64px}
 label{font-size:13px;color:#cfd6e4;display:flex;flex-direction:column;gap:2px}
 button{font-size:17px;font-weight:700;padding:11px 16px;border-radius:10px;border:0;color:#fff;cursor:pointer}
 button:disabled{background:#3a4150 !important;color:#8b93a3;cursor:default}
 #fly{background:#2fa84f}#stop{background:#e03e3e}#land{background:#b7791f}.small{font-size:13px;padding:8px 10px;background:#2b3340;font-weight:500}
 .live{display:grid;grid-template-columns:minmax(0,1fr);gap:10px}
 @media(min-width:900px){.live{grid-template-columns:minmax(0,3fr) minmax(0,2fr)}}
 img#cam{display:block;width:100%;max-height:60vh;object-fit:contain;border-radius:10px;background:#000}
 .card{background:#1f242c;border-radius:10px;padding:10px 12px}
 h2{font-size:14px;margin:0 0 8px;color:#aab;font-weight:600}
 #status{font-size:17px;font-weight:700;margin-bottom:8px}
 table{width:100%;border-collapse:collapse;font-size:13px}td,th{padding:5px 6px;text-align:right;border-bottom:1px solid #2b3340;vertical-align:top}
 th{color:#aab;font-weight:600}.num{direction:ltr;text-align:left;font-family:Consolas,monospace}
 .kv{display:grid;grid-template-columns:auto 1fr;gap:3px 10px;font-size:14px}.kv b{color:#aab;font-weight:500}.kv span{direction:ltr;text-align:right;font-family:Consolas,monospace}
 #log{font-family:Consolas,monospace;font-size:12px;background:#0f1216;border-radius:8px;padding:8px;height:110px;overflow:auto;direction:ltr;text-align:left;white-space:pre-wrap;margin-top:8px}
 .note{font-size:13px;color:#f0b429;margin:6px 2px}
 tr.run{cursor:pointer}tr.run:hover{background:#232c3d}
 video{width:100%;max-height:50vh;border-radius:10px;background:#000;margin-top:8px}
 a{color:#7fb0ff}
 .quad{position:relative;width:210px;height:170px;margin:4px auto}
 .mot{position:absolute;width:62px;height:62px;border-radius:50%;display:flex;flex-direction:column;align-items:center;justify-content:center;font-size:12px;font-weight:700;border:2px solid #3a4150}
 .mot span{font-size:16px;direction:ltr}
 .body{position:absolute;left:83px;top:63px;width:44px;height:44px;border-radius:8px;background:#2b3340;display:flex;align-items:center;justify-content:center;font-size:20px}
 .nose{position:absolute;left:96px;top:0;font-size:12px;color:#aab}
 .sticks{display:grid;grid-template-columns:auto 1fr auto;gap:3px 8px;font-size:13px;align-items:center}
 .sbar{height:10px;background:#14171c;border-radius:5px;position:relative}.sbar i{position:absolute;top:0;height:10px;border-radius:5px}
 .mixnote{font-size:11px;color:#8b93a3;margin-top:4px}
 table.pt tr.pr{cursor:pointer}table.pt tr.pr:hover{background:#232c3d}table.pt tr.sel{background:#1f3a2a !important}
 table.pt tr.rr td{background:#161b22;font-size:13px}table.pt tr.rr{cursor:pointer}table.pt tr.rr:hover td{background:#232c3d}
 table.pt tr.rh td{background:#161b22;color:#8b93a3;font-size:12px}.selp{font-size:15px;font-weight:700;color:#cfe8d6;flex:1;min-width:200px}
 .rctl{display:flex;gap:6px;align-items:center;margin-top:6px;flex-wrap:wrap}.rctl button{padding:6px 10px;font-size:14px;background:#2b3340}.rctl button.fr{background:#35507a}.rctl button.sec{background:#4a3a6b}#rpp{background:#2fa84f;min-width:100px}#rpp.on{background:#b7791f}.rctl select{padding:5px;font-size:14px}
 .flow{display:block}
 table.lt{width:100%;border-collapse:collapse;font-size:13px;direction:ltr}table.lt td,table.lt th{text-align:left;padding:4px 6px;border-bottom:1px solid #2a303a;vertical-align:top}
 table.lt tr.bh td{background:#211f38;padding-top:8px}table.lt td.fk{color:#aab;white-space:nowrap}table.lt td.chg{background:#5a4a12}
 .dn{color:#f0b429;font-size:12px}.sm{color:#3ccf5a;font-size:12px}
 .fcol h3{font-size:13px;margin:0 0 6px;color:#cfd6e4;font-weight:600}
 .fb{border-radius:10px;padding:8px 10px;border:1px solid #3a4150;background:#1a1f27}
 .fb.code{border-color:#5b4fc4;background:#211f38}.fb.end{border-color:#b55a3a;background:#2e1f1a}
 .fb .ft{font-weight:700;font-size:14px}.fb .tm{font-size:12px;color:#aab;margin-left:8px;direction:ltr;display:inline-block}
 .fb ul{margin:4px 0 0;padding-left:18px;padding-right:0;font-size:13px;direction:ltr}.fb li{text-align:left;font-size:13px;margin:1px 0}
 .fb li b{font-weight:600;color:#cfd6e4}.fb .sg{unicode-bidi:isolate;display:inline}.fb .cd{direction:ltr;unicode-bidi:isolate;display:inline;font-family:Consolas,monospace;font-size:12px}
 .fb.slot{border-color:#5b4fc4;background:#211f38}.fb.empty{opacity:.55}
 .fb .tm{font-size:12px}.fb li.chg{background:#5a4a12;border-radius:4px}
 .fb .nt{font-size:11px;color:#8b93a3;direction:ltr;text-align:left;margin-top:4px;white-space:pre-wrap}
 .farr{text-align:center;color:#6b7383;font-size:14px;line-height:12px;margin:2px 0}
 .dpics{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:10px}.dpics img{width:100%;border-radius:8px;background:#000;min-height:120px}
 .dinfo{font-size:12px;color:#cfd6e4;margin:6px 0;direction:ltr;text-align:left;font-family:Consolas,monospace}
 .dtw{max-height:48vh;overflow:auto;padding:4px}table.dtab{font-size:12px;font-family:Consolas,monospace;direction:ltr}
 table.dtab th,table.dtab td{padding:3px 6px;white-space:nowrap;text-align:right}table.dtab th{position:sticky;top:0;background:#1f242c}
 table.dtab tr{cursor:pointer}table.dtab tr:hover td{background:#232c3d}table.dtab tr.sel td{background:#2f3d24}
 table.dtab td.bad{color:#f25757;font-weight:700}table.dtab td.newref{color:#f0b429;font-weight:700}
 .dtab tr.ground td{background:#3a1d1d}.dtab tr.air td{background:#173a24}.dtab tr.sel td{outline:2px solid #7fb0ff}
 #runt{display:none;margin-top:4px;font-size:28px;font-weight:700;color:#f0b429;direction:ltr;font-family:Consolas,monospace}
</style></head><body><div class="page">
<div class="bar">
 <select id="prog" style="display:none"></select>
 <span id="selp" class="selp"></span>
 <label>גז המראה<input id="takeoff_thr" type="number" min="129" max="254" step="1" title="absolute thr 129..254 (center 128). Also sets wall-hover climb = thr−128" style="width:72px"></label>
 <button id="fly" onclick="runStop()">הרצה</button>
 <button id="stop" onclick="key('stop')" title="Cut motors immediately (space).">כבה מנועים (רווח)</button>
 <a id="histlink" href="/?decisions" target="_blank" style="font-size:14px">הסרטונים, הלוגים וההחלטות ↗</a>
 <button class="small" onclick="post('/refresh')">רענן קומיט</button>
 <button class="small" id="w_drone" onclick="post('/wifi',{to:'drone'})">התחבר לרחפן</button>
 <span id="lamps" style="display:flex;gap:6px"></span>
 <span id="net" style="font-size:13px;color:#aab"></span>
</div>
<div class="note" id="note"></div>
<div class="live">
 <div><img id="cam" alt="וידאו חי מהרחפן"><div id="rvbox" style="position:relative"><video id="rv" style="display:none;width:100%;max-height:60vh;border-radius:10px;background:#000" playsinline></video>
 <canvas id="rvo" style="display:none;position:absolute;left:0;top:0;pointer-events:none"></canvas></div>
 <div id="rref" style="display:none;margin-top:6px"><div class="mixnote">תמונת הייחוס שהתוכנית השתמשה בה ברגע הזה (מהתמונות שהיא שמרה): <span id="rreft"></span></div>
  <img id="refimg" style="width:50%;border-radius:8px;border:2px solid #3ccf5a"></div>
 <div id="rctl" class="rctl" style="display:none" dir="ltr">
  <button class="sec" onclick="seek(-1)" title="שנייה אחורה (Shift+←)">⏪ 1s</button>
  <button class="fr" onclick="step(-1)" title="תמונה אחורה (←)">◀ frame</button>
  <button id="rpp" onclick="playPause()" title="עצירה / המשך (P)">⏸ Pause</button>
  <button class="fr" onclick="step(1)" title="תמונה קדימה (→)">frame ▶</button>
  <button class="sec" onclick="seek(1)" title="שנייה קדימה (Shift+→)">1s ⏩</button>
  <select id="rspd" onchange="setSpeed(this.value)" title="מהירות"><option value="f1">תמונה בשנייה</option><option value="f2">2 תמונות בשנייה</option><option value="f5">5 תמונות בשנייה</option><option value="0.1">x0.1</option><option value="0.25">x0.25</option><option value="0.5">x0.5</option><option value="1" selected>x1</option><option value="2">x2</option></select>
  <input id="rpos" type="range" min="0" max="1000" value="0" style="flex:1;width:auto" oninput="const v=$('rv'); if(isFinite(v.duration)) v.currentTime=this.value/1000*v.duration">
  <span id="rtime" class="num" style="min-width:90px"></span>
 </div></div>
 <div class="card"><div id="status">מתחבר...</div><div id="runt"></div>
  <h2>הריצה הנוכחית</h2><div class="kv" id="cur"></div>
  <h2 style="margin-top:10px">מה הקוד פוקד עכשיו</h2><div id="mix"></div>
  <h2 style="margin-top:10px">הקופסה השחורה</h2><div class="kv" id="tele"></div>
  <div id="log"></div></div>
</div>
<div class="card" style="margin-top:10px"><h2>כיול גז המראה (ייעוץ בלבד)</h2>
 <div class="mixnote">לא מחיל אוטומטית על הטיסה. לא מריץ ניסיונות חוזרים. תוצאה פיזית לפי אישור מפעיל.</div>
 <div class="kv" id="calbox"></div>
 <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:8px">
  <select id="cal_phys"><option value="GROUNDED">על הקרקע</option><option value="LIFTED">המריא</option><option value="EXCESSIVE">תנועה מופרזת</option><option value="UNKNOWN">לא ידוע</option></select>
  <input id="cal_trial" placeholder="trial_id" style="min-width:220px">
  <button class="small" onclick="calLabel()">אשר תוצאה פיזית</button>
  <button class="small" onclick="calNewSession()">סשן סוללה חדש</button>
  <button class="small" onclick="calReset()">איפוס כיול</button>
 </div>
</div>
<div class="card" style="margin-top:10px"><h2>תוכניות</h2>
 <div class="mixnote">שורה לכל גרסה. לחיצה על תוכנית בוחרת אותה להרצה ופותחת את כל ההרצות שלה. לחיצה על הרצה מנגנת אותה.</div>
 <table class="pt"><thead><tr><th>קומיט</th><th>מתי</th><th>של מי</th><th>מה</th><th>הרצות</th><th>הכי טוב</th><th>אחרונה</th></tr></thead><tbody id="progs"></tbody></table>
</div>
<div class="card" style="margin-top:10px"><h2>יומן טיסות (מקומי — עובד גם בלי רחפן)</h2>
 <div class="mixnote">לחיצה על שורה מנגנת את ה־JPEG frames מהדיסק. לא צריך חיבור לרחפן.</div>
 <table><thead><tr><th>מתי</th><th>קומיט</th><th>מה הורץ</th><th>שניות (קוד)</th><th>נטייה (קוד)</th><th>איך נגמר</th><th>החזיק</th><th>קבצים</th></tr></thead><tbody id="runs"></tbody></table>
 </div>
<div id="decpage" style="display:none">
 <div class="bar"><a href="/">← למסך ההרצה</a><b>כל הריצות</b><span class="mixnote">לחיצה על ריצה: הסרטון, הלוג וההחלטות שלה מופיעים מתחת לטבלה</span></div>
 <div class="card" style="max-height:38vh;overflow:auto;padding:0"><table class="pt" id="runtab" dir="ltr" style="width:100%">
  <thead><tr><th>run</th><th>result</th><th>git</th><th>description</th><th>video</th></tr></thead><tbody id="runrows"></tbody></table></div>
 <div id="runhead" class="selp" style="margin:10px 0 4px"></div>
</div>
<div id="decview" style="display:none">
 <div class="card" style="margin-top:10px"><h2>כל ההחלטות של הריצה <span class="mixnote">(לחיצה על שורה: התמונה שנמדדה, הייחוס, והסרטון קופץ לרגע הזה. חצים למעלה / למטה = החלטה קודמת / הבאה)</span></h2></div>
 <div class="dpics">
  <div class="card"><h2>התמונה שעליה נמדדה ההחלטה</h2><div style="position:relative"><img id="dfimg" style="display:block"><canvas id="dfarr" style="position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none"></canvas></div><div class="dinfo" id="dfinfo"></div></div>
  <div class="card"><h2>תמונת הייחוס שאליה הושוותה</h2><img id="drimg"><div class="dinfo" id="drinfo"></div></div>
 </div>
 <div class="card dtw"><table class="dtab"><thead><tr><th>#</th><th>t</th><th>frame</th><th>age ms</th><th>proc ms</th><th>track</th><th>detected</th><th>ref</th><th>ref age</th><th>ref reason</th><th>land</th><th>state</th><th>valid</th><th>match method</th><th>inliers</th><th>x</th><th>y</th><th>s</th><th>roll</th><th>pitch</th><th>thr</th><th>thr_alt</th><th>thr_alt_raw</th><th>alt_cut</th><th>yaw</th><th>phase</th><th>pose</th><th>command</th></tr></thead><tbody id="drows"></tbody></table></div>
 <div class="mixnote" id="dsum"></div>
</div>
</div>
<script>
const $=id=>document.getElementById(id); let lastLog='', lastProgs='', lastRuns='';
const DECMODE=location.search.indexOf('decisions')>=0;
let API='';
const post=(u,b)=>fetch(API+u,{method:'POST',body:JSON.stringify(b||{})});
const key=k=>{ if(!VIEW) post('/key',{k}); };
async function calLabel(){ const trial_id=$('cal_trial').value.trim(); if(!trial_id) return;
 await post('/calibration',{action:'label',trial_id,physical:$('cal_phys').value}); }
async function calReset(){ if(!confirm('לאפס את מאגר הכיול?')) return; await post('/calibration',{action:'reset'}); }
async function calNewSession(){ await post('/calibration',{action:'new_session',battery:prompt('מזהה סוללה/סשן (אופציונלי)')||''}); }
function drawCal(c){ if(!$('calbox')) return; if(!c||!c.ok){ $('calbox').innerHTML=kv({'סטטוס':(c&&c.error)||'אין'}); return; }
 const r=c.recommendation||{};
 $('calbox').innerHTML=kv({'ייעוץ בלבד':'כן','המלצה (offset)':r.recommended_offset,'סיבה':r.reason,
  'לא מספיק (מקס)':r.highest_insufficient,'מספיק (מינ)':r.lowest_sufficient,'probe הבא':r.next_probe,
  'מונוטוניות':r.monotonicity_ok?'תקינה':(r.monotonicity_note||'חשודה'),'ניסויים':c.n_trials,
  'סשן':(c.session&&c.session.session_id)||'','סוללה':(c.session&&c.session.battery_or_session_id)||''});
 const last=(c.recent_trials||[])[0]; if(last&&!$('cal_trial').value) $('cal_trial').value=last.trial_id||'';
}
const esc=s=>String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
let isRunning=false; let VIEW=!!window.VIEW;
function viewOnly(){ ['stop','w_drone'].forEach(i=>$(i)&&$(i).remove()); document.querySelectorAll('button.small').forEach(b=>b.remove()); }
if(VIEW){                // the server page opened on the PC that runs the console: same page, full control through it
 document.querySelectorAll('button').forEach(b=>b.style.visibility='hidden');
 const ac=new AbortController(); setTimeout(()=>ac.abort(),1500);
 fetch('http://localhost:8765/ping',{cache:'no-store',signal:ac.signal}).then(r=>r.ok&&r.json())
  .then(j=>{ if(j&&j.console){ API='http://localhost:8765'; VIEW=false; $('cam').src=API+'/stream'; lastProgs=''; } })
  .catch(()=>{}).finally(()=>{ if(VIEW) viewOnly(); document.querySelectorAll('button').forEach(b=>b.style.visibility=''); });
}
let runT0=null, runClockSaw=false, runClockTimer=0;
function paintRunT(){
 const el=$('runt'); if(!el) return;
 if(runT0==null){ el.style.display='none'; el.textContent=''; return; }
 el.style.display='block';
 el.textContent='t '+((performance.now()-runT0)/1000).toFixed(2);
}
function startRunClock(){
 runT0=performance.now(); runClockSaw=false;
 const started=runT0;
 paintRunT();
 if(!runClockTimer) runClockTimer=setInterval(paintRunT,50);
 setTimeout(()=>{ if(runT0===started && !runClockSaw && !isRunning) stopRunClock(); }, 8000);
}
function stopRunClock(){
 runT0=null; runClockSaw=false;
 if(runClockTimer){ clearInterval(runClockTimer); runClockTimer=0; }
 paintRunT();
}
function noteRunClock(running){
 if(runT0==null) return;
 if(running) runClockSaw=true;
 else if(runClockSaw) stopRunClock();
}
function runStop(){
 if(mode==='replay'){ const v=$('rv'); if(v.paused&&!stepTimer) playPause(); else live(); return; }   // Play, or Stop = back to live
 if(VIEW) return;
 if(isRunning){ key('land'); return; }
 if($('prog').value){
  const thr=parseInt(($('takeoff_thr')&&$('takeoff_thr').value)||'',10);
  startRunClock();
  post('/fly',{program:$('prog').value, takeoff_thr:Number.isFinite(thr)?thr:undefined});
 }
}
function syncTakeoffThr(s){
 const el=$('takeoff_thr'); if(!el||VIEW) return;
 if(document.activeElement===el) return;
 if(s.takeoff_thr!=null) el.value=String(s.takeoff_thr);
}
document.addEventListener('keydown',e=>{ if(!VIEW&&e.code==='Space'&&!['INPUT','SELECT'].includes(e.target.tagName)){e.preventDefault();key('stop');} });
document.addEventListener('change',e=>{
 if(VIEW||!e.target||e.target.id!=='takeoff_thr') return;
 const thr=parseInt(e.target.value,10);
 if(Number.isFinite(thr)) post('/config',{takeoff_thr:thr});
});
let RUNS=[], mode='live', rec=null, recRows=[], recHead=[];
let recLog=[], lastRef='', lastLogN=-1;
function live(){ stopSteps(); stopFramePlayer(); useFrames=false; mode='live'; rec=null; $('rref').style.display='none'; $('rvo').style.display='none'; if($('decview')) $('decview').style.display='none'; DD=null; lastLogN=-1; const v=$('rv'); v.pause(); v.style.display='none'; $('rctl').style.display='none'; $('cam').style.display='block'; if(!DECMODE) $('cam').src=API+'/stream?'+Date.now(); }
// replay controls: the video is 20 frames a second, one frame = 0.05 s
const FRAME=0.05;
function seek(sec){
 if(useFrames){ stopFramePlayer(); showFrame(frameIdx+Math.round(sec*FRAME_FPS)); rctlShow(); return; }
 const v=$('rv'); v.currentTime=Math.max(0,Math.min((v.duration||0),v.currentTime+sec));
}
function step(n){
 if(useFrames){ stopFramePlayer(); showFrame(frameIdx+n); rctlShow(); return; }
 const v=$('rv'); stopSteps(); v.pause(); seek(n*FRAME); rctlShow();
}
// frame-by-frame playing: the browser cannot play slower than about x0.06, so here a timer steps one frame at a time
let stepTimer=null, stepFps=0;
function stopSteps(){ if(stepTimer){ clearInterval(stepTimer); stepTimer=null; } }
function setSpeed(val){
 if(useFrames){ /* JPEG player is fixed ~20fps */ rctlShow(); return; }
 const v=$('rv'); const wasPlaying=!v.paused||!!stepTimer; stopSteps();
 if(val[0]==='f'){ stepFps=+val.slice(1); v.pause(); if(wasPlaying) startSteps(); }
 else { stepFps=0; v.playbackRate=+val; if(wasPlaying) v.play(); }
 rctlShow();
}
function startSteps(){ const v=$('rv'); stopSteps(); if(v.ended||v.currentTime>=v.duration-FRAME) v.currentTime=0;
 stepTimer=setInterval(()=>{ if(v.currentTime>=v.duration-FRAME){ stopSteps(); rctlShow(); return; } v.currentTime=Math.min(v.duration,v.currentTime+FRAME); },1000/stepFps); rctlShow(); }
function playPause(){
 if(useFrames){ if(framePlaying) stopFramePlayer(); else startFramePlay(); rctlShow(); return; }
 const v=$('rv');
 if(stepFps){ if(stepTimer) stopSteps(); else startSteps(); rctlShow(); return; }
 if(v.paused){ if(v.ended) v.currentTime=0; v.play(); } else v.pause();
}
function rctlShow(){
 if(useFrames){
  const playing=framePlaying; $('rpp').textContent=playing?'⏸ Pause':'▶ Play'; $('rpp').classList.toggle('on',playing);
  const t=frameIdx/FRAME_FPS; $('rtime').textContent=t.toFixed(2)+' / '+(frameList.length/FRAME_FPS).toFixed(2)+' s  ['+(frameIdx+1)+'/'+frameList.length+']';
  return;
 }
 const v=$('rv'); const playing=!v.paused||!!stepTimer; $('rpp').textContent=playing?'⏸ Pause':'▶ Play'; $('rpp').classList.toggle('on',playing);
 $('rtime').textContent=v.currentTime.toFixed(2)+' / '+(isFinite(v.duration)?v.duration.toFixed(2):'?')+' s';
 if(isFinite(v.duration)&&v.duration>0) $('rpos').value=Math.round(v.currentTime/v.duration*1000);
}
['timeupdate','play','pause','seeked','loadedmetadata'].forEach(e=>$('rv').addEventListener(e,rctlShow));
document.addEventListener('keydown',e=>{ if(mode!=='replay'||['INPUT','SELECT'].includes(e.target.tagName)) return;
 if(e.code==='ArrowLeft'){ e.preventDefault(); e.shiftKey?seek(-1):step(-1); }
 else if(e.code==='ArrowRight'){ e.preventDefault(); e.shiftKey?seek(1):step(1); }
 else if(e.code==='KeyP'){ e.preventDefault(); playPause(); } });
let frameList=[], frameIdx=0, framePlaying=false, useFrames=false;
const FRAME_FPS=20;
function stopFramePlayer(){ framePlaying=false; if(stepTimer){ clearInterval(stepTimer); stepTimer=null; } }
function showFrame(i){
 if(!frameList.length) return;
 frameIdx=Math.max(0,Math.min(frameList.length-1,i|0));
 $('cam').src=frameList[frameIdx];
 const t=frameIdx/FRAME_FPS;
 $('rtime').textContent=t.toFixed(2)+' / '+(frameList.length/FRAME_FPS).toFixed(2)+' s  ['+(frameIdx+1)+'/'+frameList.length+']';
 $('rpos').max=Math.max(1,frameList.length-1); $('rpos').value=frameIdx;
 showRec();
}
function startFramePlay(){
 stopFramePlayer(); framePlaying=true; useFrames=true;
 stepTimer=setInterval(()=>{
  if(frameIdx>=frameList.length-1){ stopFramePlayer(); rctlShow(); return; }
  showFrame(frameIdx+1);
 }, 1000/FRAME_FPS);
 rctlShow();
}
async function openRun(i){
 const x=RUNS[i];
 const hasFrames=x&&x.frames&&x.frames.length;
 if(!x||(!x.video&&!hasFrames&&!x.csv)){ alert('לריצה הזו אין סרטון / תמונות / CSV'); return; }
 if(isRunning&&!DECMODE) return;                                   // never while something flies
 stopFramePlayer(); useFrames=false; frameList=[];
 mode='replay'; rec=x; const v=$('rv');
 $('rctl').style.display=(x.video||hasFrames)?'flex':'none'; $('rvo').style.display=(x.video||hasFrames)?'block':'none';
 recLog=[]; if(x.log){ try{ recLog=await (await fetch(API+'/media/'+x.log)).json(); }catch(e){} }
 $('rref').style.display=x.refs&&x.refs.length?'block':'none';
 recRows=[]; recHead=[];
 if(x.csv){ try{ const t=await (await fetch(API+'/media/'+x.csv)).text(); const L=t.trim().split(/\\r?\\n/); recHead=L[0].split(','); recRows=L.slice(1).map(l=>l.split(',')); }catch(e){} }
 // OpenCV writes FMP4/mp4v — browsers cannot play it. Prefer local JPEG frames/.
 if(hasFrames){
  useFrames=true;
  frameList=x.frames.map(f=>API+'/media/'+f);
  v.pause(); v.removeAttribute('src'); v.load(); v.style.display='none';
  $('cam').style.display='block';
  $('rpos').oninput=function(){ stopFramePlayer(); showFrame(+this.value); };
  showFrame(0);
 }else if(x.video){
  $('cam').style.display='none'; v.style.display='block';
  v.src=API+'/media/'+x.video;
  v.onerror=()=>{ alert('הווידאו לא נתמך בדפדפן (mp4v). אין תיקיית frames לריצה הזו.'); };
  v.currentTime=0;
  $('rpos').oninput=function(){ const vv=$('rv'); if(isFinite(vv.duration)) vv.currentTime=this.value/1000*vv.duration; };
 }else{
  $('cam').style.display='none'; v.style.display='none';
 }
 if(x.csv){ $('decview').style.display='block'; decLoad(x); } else { $('decview').style.display='none'; DD=null; }
 showRec(); if(!DECMODE) window.scrollTo({top:0,behavior:'smooth'});
}
function recRow(){ if(!recRows.length) return null; const t=useFrames?(frameIdx/FRAME_FPS):$('rv').currentTime; const i=Math.min(recRows.length-1,Math.floor(t*20)); const o={}; recHead.forEach((h,k)=>o[h]=recRows[i][k]); return o; }
function drawArrows(t){
 // only the program's own numbers for this frame: x / y = shift of the picture vs its reference (pixels of its
 // 320x240 frame), s = size vs the reference. Red arrow = the shift (x3), ring = the size change.
 const v=useFrames?$('cam'):$('rv'), c=$('rvo'); const W=v.clientWidth, H=v.clientHeight; if(!W||!H) return;
 if(c.width!==W||c.height!==H){ c.width=W; c.height=H; }
 const g=c.getContext('2d'); g.clearRect(0,0,W,H);
 if(!t||t.x===undefined||t.x==='') return;
 const k=W/320, x=+t.x, y=+t.y, scRaw=displayS(t), sc=isFinite(scRaw)?scRaw:(+t.s||1), cx=W/2, cy=H/2, ex=cx+x*k*3, ey=cy+y*k*3;
 g.lineWidth=4; g.strokeStyle='#ff3030'; g.fillStyle='#ff3030';
 g.beginPath(); g.moveTo(cx,cy); g.lineTo(ex,ey); g.stroke();
 const a=Math.atan2(ey-cy,ex-cx), L=14; if(Math.hypot(ex-cx,ey-cy)>3){ g.beginPath(); g.moveTo(ex,ey);
  g.lineTo(ex-L*Math.cos(a-0.4),ey-L*Math.sin(a-0.4)); g.lineTo(ex-L*Math.cos(a+0.4),ey-L*Math.sin(a+0.4)); g.closePath(); g.fill(); }
 const r0=H*0.18; g.lineWidth=2; g.strokeStyle='rgba(255,255,255,0.7)'; g.beginPath(); g.arc(cx,cy,r0,0,7); g.stroke();
 g.strokeStyle=sc>1?'#ffb020':'#40c0ff'; g.lineWidth=3; g.beginPath(); g.arc(cx,cy,r0*sc,0,7); g.stroke();
 g.font='bold 15px Consolas,monospace'; g.fillStyle='#fff'; g.strokeStyle='#000'; g.lineWidth=3;
 const txt='x '+x.toFixed(1)+'  y '+y.toFixed(1)+'  s '+sc.toFixed(3)+'  ('+(t.phase||'')+')';
 g.strokeText(txt,10,22); g.fillText(txt,10,22);
}
function showRec(){
 const x=rec; if(!x) return;
 { const t=recRow()||{}; drawMix(displayRoll(t)||t.roll, t.pitch, t.thr, t.yaw); drawArrows(t); }
 { const playT=useFrames?(frameIdx/FRAME_FPS):$('rv').currentTime;
   const ft=parseFloat((recRow()||{}).t||playT);       // the program's own time of this frame
   const R=x.refs||[]; let ri=0; R.forEach((r,k)=>{ if(r[0]<=ft+0.001) ri=k; }); const r=R[ri];
   if(r&&r[1]!==lastRef){ lastRef=r[1]; $('refimg').src=API+'/media/'+r[1];
     $('rreft').textContent='ייחוס מספר '+(ri+1)+' מתוך '+R.length+' (נלקחה ב-'+r[0].toFixed(2)+' שניות)'; }
   const L=recLog.filter(l=>l[0]<=ft); if(L.length!==lastLogN){ lastLogN=L.length;
     $('log').textContent=L.map(l=>'+'+l[0].toFixed(1)+'s  '+l[1]).join('\\n'); $('log').scrollTop=1e9; } }
 $('cur').innerHTML=kv({'קומיט':x.commit||x.program,'מה רץ':x.label,'מתי':x.when,'שניות (קוד)':x.secs,'נטייה (קוד)':x.trim,'איך נגמר':x.result,'החזיק':x.held});
 const row=recRow()||{};
 const pick={'זמן':row.t,'שלב':row.phase,'עיבוד':row.preprocess,'מעקב':row.track_class,'יש תמונה':row.ok==='1'?'כן':(row.ok==='0'?'לא':''),'הצידה (px)':row.x,'גובה (px)':row.y,'גודל':displaySText(row)||row.s,'פינות':row.n_detected,'התאמות':row.inlier_count||row.n,'שיטת התאמה':row.match_method,'עיבוד ms':row.processing_duration_ms,'גיל פריים ms':row.measurement_age_ms,'ייחוס':refId(row),'גיל ייחוס ms':row.reference_age_ms,'סיבת ייחוס':row.reference_change_reason,'סיבת נחיתה':row.landing_trigger_reason,'סיבוב':row.yaw,'גלגול':displayRoll(row),'עלרוד':row.pitch,'גז':row.thr};
 Object.keys(pick).forEach(k=>{ if(pick[k]===undefined||pick[k]==='') delete pick[k]; });
 $('tele').innerHTML=Object.keys(pick).length?kv(pick):'<b>אין קופסה שחורה לריצה הזו</b><span></span>';
 const playT=useFrames?(frameIdx/FRAME_FPS):$('rv').currentTime;
 const dur=useFrames?(frameList.length/FRAME_FPS):(isFinite($('rv').duration)?$('rv').duration:NaN);
 $('status').textContent='צפייה בריצה '+x.when+' | '+playT.toFixed(1)+' / '+(isFinite(dur)?dur.toFixed(1):'?')+' שניות'+(useFrames?' (JPEG frames)':'');
 $('status').style.color='#7fb0ff';
}
$('rv').addEventListener('timeupdate',()=>{ if(mode==='replay') showRec(); });
const recBtn=()=>{ if(mode!=='replay') return; const v=$('rv'); const p=v.paused&&!stepTimer; $('fly').textContent=p?'Play':'Stop'; $('fly').style.background=p?'#2f6fed':'#b7791f'; };
['play','playing','pause','ended'].forEach(e=>$('rv').addEventListener(e,recBtn));
$('rv').addEventListener('ended',()=>{ if(mode==='replay') showRec(); });
function drawMix(r,p,t,y){
 const el=$('mix'); if([r,p,t,y].every(v=>v===undefined||v===null||isNaN(v))){ el.innerHTML='<div class="mixnote">יופיע כשהקוד ישלח פקודות</div>'; return; }
 r=+r||0; p=+p||0; t=+t||0; y=+y||0;
 // stick offsets from 128. pitch negative = lean back (nose up: front motors faster), roll positive = right (left motors faster)
 const M={FL:t-p+r, FR:t-p-r, RL:t+p+r, RR:t+p-r};
 const col=v=>{const a=Math.min(1,Math.abs(v)/60); return v>=0?'rgba(60,207,90,'+(0.15+0.75*a)+')':'rgba(242,87,87,'+(0.15+0.75*a)+')';};
 const mot=(k,name,x,yy)=>'<div class="mot" style="left:'+x+'px;top:'+yy+'px;background:'+col(M[k])+'">'+name+'<span>'+(M[k]>0?'+':'')+Math.round(M[k])+'</span></div>';
 const yawTxt=y?('<div class="body" title="סיבוב">'+(y>0?'↻':'↺')+'</div>'):'<div class="body">·</div>';
 const bar=(name,v,txt)=>{const w=Math.min(50,Math.abs(v)/127*50); return '<span>'+name+'</span><div class="sbar"><i style="background:'+(v>=0?'#3ccf5a':'#f25757')+';'+(v>=0?'left:50%':'right:50%')+';width:'+w+'%"></i></div><span style="direction:ltr">'+(v>0?'+':'')+Math.round(v)+' '+txt+'</span>';};
 el.innerHTML='<div class="sticks">'+bar('גז',t,t>0?'למעלה':(t<0?'למטה':''))+bar('עלרוד',p,p<0?'אחורה':(p>0?'קדימה':''))+bar('גלגול',r,r>0?'ימינה':(r<0?'שמאלה':''))+bar('סיבוב',y,y>0?'ימינה':(y<0?'שמאלה':''))+'</div>'
  +'<div class="mixnote">מה שהקוד שלח לשלט בתמונה הזו: סטייה מ-128 בכל מקל (מהקופסה השחורה).</div>';
}
const kv=o=>Object.entries(o).map(([k,v])=>'<b>'+esc(k)+'</b><span>'+esc(v)+'</span>').join('');
const refId=o=>{ if(!o) return ''; const p=(o.primary_reference_id!=null&&o.primary_reference_id!=='')?o.primary_reference_id:o.primary_ref; return (p!=null&&p!==''&&p!=='-1')?p:o.reference_id; };
let runsT=0, PROGS=[], openP=null, userPicked=false;
async function runs(){
 if(Date.now()-runsT<3000) return; runsT=Date.now();
 const r=await (await fetch(API+'/runs')).json(); const j=JSON.stringify(r); if(j===lastRuns) return; lastRuns=j;
 RUNS=r; drawProgs(); drawRunsLog();
}
const held=x=>parseFloat(String(x.held||'0'))||0;
function runFiles(x){
 return ((x.frames&&x.frames.length)||x.video?'<span style="color:#7fb0ff">▶ וידאו</span> ':'')+(x.log?'<a href="'+API+'/media/'+x.log+'" target="_blank" onclick="event.stopPropagation()">לוג</a> ':'')+
  (x.csv?'<a href="'+API+'/media/'+x.csv+'" target="_blank" onclick="event.stopPropagation()">CSV</a> <a href="'+API+'/?decisions#'+encodeURIComponent(x.id||'')+'" target="_blank" onclick="event.stopPropagation()">החלטות</a> ':'')+(x.reference?'<a href="'+API+'/media/'+x.reference+'" target="_blank" onclick="event.stopPropagation()">ייחוס</a>':'')+
  (x.frames&&x.frames.length?' <span class="mixnote">'+x.frames.length+' frames</span>':'');
}
function runRow(x,i){
 return '<tr class="rr" onclick="openRun('+i+')"><td></td><td class="num">'+esc(x.when)+'</td><td>'+esc(x.result)+'</td><td class="num">'+esc(x.held)+'</td><td colspan="3">'+runFiles(x)+'</td></tr>';
}
function drawRunsLog(){
 if(!$('runs')) return;
 const rows=RUNS.slice().map((x,i)=>[x,i]).reverse();
 $('runs').innerHTML=rows.map(([x,i])=>'<tr class="run" onclick="openRun('+i+')"><td class="num">'+esc(x.when)+'</td><td class="num">'+esc(x.commit||'')+'</td><td>'+esc(x.label||x.program)+'</td><td class="num">'+esc(x.secs)+'</td><td class="num">'+esc(x.trim)+'</td><td>'+esc(x.result)+'</td><td class="num">'+esc(x.held)+'</td><td>'+runFiles(x)+'</td></tr>').join('')
  ||'<tr><td colspan="8">אין טיסות מקומיות תחת flights/ או console_runs.json</td></tr>';
}
function pickProg(k){                                    // choose the program to run, and open / close its runs
 if(isRunning) return;
 const sel=$('prog'); if([...sel.options].some(o=>o.value===k)){ sel.value=k; userPicked=true; }
 openP=(openP===k)?null:k;
 // Do not exit replay here — browsing programs/logs must work offline without killing playback.
 drawProgs();
}
function runProgram(x){
 const p=(x&&x.program)||'';
 if(p==='wallhover'||(!p&&String((x&&x.id)||'').indexOf('wallhover')>=0)) return 'wall';
 return p;
}
function drawProgs(){
 const rows=PROGS.slice(), known=new Set(rows.map(p=>p.key));
 RUNS.forEach(x=>{ const prog=runProgram(x); if(!known.has(prog)){ known.add(prog); rows.push({key:prog,sha:x.commit||prog,time:'',epoch:0,who:'',desc:x.label,old:true}); } });
 const sel=$('prog').value;
 $('selp').textContent=(()=>{ const p=rows.find(p=>p.key===sel); return p?('נבחרה: '+p.sha+' | '+p.time+' | '+p.who+' | '+p.desc):''; })();
 let h='';
 rows.forEach(p=>{
  const rr=RUNS.map((x,i)=>[x,i]).filter(([x])=>runProgram(x)===p.key);
  const best=rr.length?Math.max(...rr.map(([x])=>held(x))):0, last=rr.length?rr[rr.length-1][0]:null;
  const canRun=!p.old;
  h+='<tr class="pr'+(p.key===sel&&canRun?' sel':'')+'" data-k="'+esc(p.key)+'" onclick="pickProg(this.dataset.k)"><td class="num">'+(openP===p.key?'▾ ':'▸ ')+esc(p.sha)+'</td><td class="num">'+esc(p.time)+'</td><td>'+esc(p.who)+'</td><td>'+esc(p.desc)+(p.old?' <span class="mixnote">(גרסה ישנה, להיסטוריה)</span>':'')+'</td>'+
     '<td class="num">'+rr.length+'</td><td class="num">'+(rr.length?best.toFixed(1)+'s':'')+'</td><td>'+(last?esc(last.result):'')+'</td></tr>';
  if(openP===p.key){
   h+= rr.length?'<tr class="rh"><td></td><td>מתי</td><td>איך נגמר</td><td>החזיק</td><td colspan="3">קבצים</td></tr>'+rr.slice().reverse().map(([x,i])=>runRow(x,i)).join('')
              :'<tr class="rh"><td></td><td colspan="6">עוד לא הורצה</td></tr>';
  }
 });
 $('progs').innerHTML=h||'<tr><td colspan="7">אין תוכניות</td></tr>';
}
function viewTick(s){
 // same page as the PC, but nothing here touches the drone
 const pc=s.pc_age<5, ok=pc&&s.drone_age<2&&s.video_age<2, c=s.current, t=s.tele||{};
 $('fly').style.display='none'; $('prog').disabled=!!s.running;
 const sel=s.options.find(o=>c&&o[0]===c.program); if(s.running&&sel) $('prog').value=sel[0];
 const headTxt=s.head?(' | commit '+s.head):'';
 $('status').textContent=(!pc?'המחשב שמחובר לרחפן לא מחובר כרגע':(s.running?(s.pre?'מצלם שנייה לפני ההמראה...':('בטיסה: '+Math.floor(s.elapsed)+' שניות')):(ok?'הרחפן מוכן (צפייה בלבד)':'אין קשר לרחפן')))+headTxt;
 $('status').style.color=!pc?'#f25757':(s.running?'#f0b429':(ok?'#3ccf5a':'#f25757'));
 if(pc&&s.connecting&&!s.running){ $('status').textContent=s.connecting+headTxt; $('status').style.color='#f0b429'; }
 const lamp=(on,tx)=>'<span style="padding:6px 10px;border-radius:14px;font-size:13px;font-weight:600;background:'+(on?'#1f5f33':'#5a2626')+'">'+tx+(on?' ✓':' ✗')+'</span>';
 $('lamps').innerHTML=lamp(pc,'מחשב הרחפן')+lamp(ok,'רחפן');
 $('net').innerHTML=(s.head?('main @ '+esc(s.head)+' | '):'')+'צפייה בלבד. במחשב של הרחפן: <a href="http://localhost:8765/">פתח את השליטה</a> (או אשר בדפדפן גישה לרשת המקומית)';
 $('cur').innerHTML=c?kv({'קומיט':c.commit,'HEAD':s.head||'','מה רץ':c.label,'עיבוד':s.preprocess,'התחיל':c.when,'שניות':c.secs,'נטייה אחורה':c.trim}):kv({'HEAD':s.head||'?','עיבוד':s.preprocess});
 if(s.running) drawMix(t.out_roll,t.out_pitch,t.out_thr,t.out_yaw); else drawMix();
 $('tele').innerHTML=Object.keys(t).length?kv({'זמן':t.t,'שלב':t.phase,'עיבוד':t.preprocess||s.preprocess,'מעקב':t.track_class,'יש תמונה':t.ok==='1'?'כן':(t.ok==='0'?'לא':''),'הצידה (px)':t.x,'גובה (px)':t.y,'גודל':displaySText(t)||t.s,'פינות':t.n_detected,'התאמות':t.inlier_count||t.n,'שיטת התאמה':t.match_method,'עיבוד ms':t.processing_duration_ms,'גיל פריים ms':t.measurement_age_ms,'ייחוס':refId(t),'גיל ייחוס ms':t.reference_age_ms,'סיבת ייחוס':t.reference_change_reason,'סיבת נחיתה':t.landing_trigger_reason,
    'סיבוב שנשלח':t.out_yaw,'גלגול שנשלח':t.out_roll,'עלרוד שנשלח':t.out_pitch,'גז שנשלח':t.out_thr}):'<b>יופיע בזמן הטיסה</b><span></span>';
 $('note').textContent='';
 const l=(s.log||[]).join('\\n'); if(mode!=='replay'&&l!==lastLog){lastLog=l;$('log').textContent=l;$('log').scrollTop=1e9;}
}
// ---- flowchart: the selected option, optionally next to another one; lines that differ are marked ----
const PH={takeoff:'המראה',hold:'החזקה',climb:'טיפוס',search:'חיפוש הייחוס',land:'נחיתה של הקוד',flight:'טיסה',wait_ref:'מחכה לייחוס',rise:'עלייה',lock:'נעילה'};
let flowA=null, flowB=null, flowWait=null, flowSel='';
async function getFlow(p){ if(!p) return null; try{ return await (await fetch(API+'/flow?p='+encodeURIComponent(p))).json(); }catch(e){ return null; } }
async function flowLoad(){ if(!$('flow')) return;
 clearTimeout(flowWait); const a=$('prog').value, b=$('cmp').value;
 const [ra,rb]=await Promise.all([getFlow(a),getFlow(b)]);
 flowA=ra&&ra.doc; flowB=rb&&rb.doc; drawFlow(ra,rb);
 if((ra&&!ra.doc&&!ra.error)||(b&&rb&&!rb.doc&&!rb.error)) flowWait=setTimeout(flowLoad,3000);
}
const GH='https://github.com/yaronvel/wifi8k-drone/commit/';
const shaOf=d=>String(d.commit||'').replace('+','');
function fieldMap(d,i){ const o={}; ((d&&d.logic[i]||{}).fields||[]).forEach(f=>o[f.k]=f); return o; }
function drawFlow(ra,rb){
 const A=ra&&ra.doc, B=$('cmp').value?(rb&&rb.doc):null, two=!!$('cmp').value;
 $('flowhead').textContent=A?('Logical card, read from the source code only (nothing is run): the 11 fixed building blocks, each with fixed fields recognized in the code, so different code that does the same thing shows the same. Hover a value to see the code it came from. '+(two?'Yellow = the two versions differ.':'')):'';
 if(!A){ $('flow').innerHTML='<div class="mixnote">'+(ra&&ra.error?'Could not read the code: '+esc(ra.error):'Loading...')+'</div>'; return; }
 if(two&&!B){ $('flow').innerHTML='<div class="mixnote">'+(rb&&rb.error?'Could not read the code: '+esc(rb.error):'Loading...')+'</div>'; return; }
 const head=d=>{ const sha=String(d.commit||'').replace('+',''); return '<a href="'+GH+sha+'" target="_blank">'+esc(sha)+'</a>'+(String(d.commit||'').includes('+')?' (+ uncommitted)':''); };
 let h='<table class="lt"><thead><tr><th style="width:20%">Field</th><th>'+head(A)+' <span class="mixnote">'+esc(A.label)+'</span></th>'+(two?'<th>'+head(B)+' <span class="mixnote">'+esc(B.label)+'</span></th>':'')+'</tr></thead><tbody>';
 A.logic.forEach((blk,i)=>{
  const fa=fieldMap(A,i), fb=two?fieldMap(B,i):{};
  const keys=[...new Set(Object.keys(fa).concat(Object.keys(fb)))];
  const ndiff=two?keys.filter(k=>String((fa[k]||{}).v)!==String((fb[k]||{}).v)).length:0;
  h+='<tr class="bh"><td colspan="'+(two?3:2)+'"><b>'+esc(blk.title)+'</b> <span class="mixnote">'+esc(blk.what)+'</span>'+(two?(ndiff?' <span class="dn">'+ndiff+' different</span>':' <span class="sm">same</span>'):'')+'</td></tr>';
  keys.forEach(k=>{
   const x=fa[k], y=fb[k], diff=two&&String((x||{}).v)!==String((y||{}).v);
   const cell=f=>'<td'+(diff?' class="chg"':'')+' title="'+esc(f&&f.ev||'')+'">'+esc(f?f.v:'—')+'</td>';
   h+='<tr><td class="fk">'+esc(k)+'</td>'+cell(x)+(two?cell(y):'')+'</tr>';
  });
 });
 $('flow').innerHTML=h+'</tbody></table>';
}
function flowOptions(opts){ if(!$('cmp')) return;
 const keep=$('cmp').value;
 $('cmp').innerHTML='<option value="">No comparison</option>'+opts.map(o=>'<option value="'+o[0]+'">'+esc(o[1])+'</option>').join('');
 $('cmp').value=keep; $('cmp').onchange=flowLoad;
}
let wasDown=false, lastVideoOk=true;
async function tick(){
 try{
  const s=await (await fetch(API+'/state')).json();
  // Live camera only — never clobber JPEG-frame replay with /stream (works offline).
  const vok=s.video_age<2;
  if(mode!=='replay' && (wasDown||(vok&&!lastVideoOk))){ $('cam').src=API+'/stream?'+Date.now(); }
  wasDown=false; lastVideoOk=vok;
  if(JSON.stringify(s.programs)!==JSON.stringify(PROGS)){ PROGS=s.programs||[]; drawProgs(); }
  const opts=JSON.stringify(s.options); if(opts!==lastProgs){ lastProgs=opts; const keep=$('prog').value;
    $('prog').innerHTML=s.options.map(o=>'<option value="'+o[0]+'">'+esc(o[1])+'</option>').join('');
    if(keep && s.options.some(o=>o[0]===keep)) $('prog').value=keep;
    else if(s.options.length) $('prog').value=s.options[0][0];
    flowOptions(s.options); drawProgs(); }
  $('prog').onchange=()=>{ flowLoad(); };

  const ok=s.drone_age<2&&s.video_age<2, c=s.current;
  isRunning=s.running;
  noteRunClock(s.running);
  if(s.running&&mode==='replay'&&!DECMODE) live();                   // a run started: back to the live picture
  if(mode==='replay'){
    const playing=useFrames?framePlaying:(!$('rv').paused||!!stepTimer);
    $('fly').style.display=''; $('fly').textContent=playing?'Stop':'Play';
    $('fly').style.background=playing?'#b7791f':'#2f6fed'; $('fly').disabled=false;
    $('prog').disabled=false;
    if($('takeoff_thr')) $('takeoff_thr').disabled=false;
    runs(); setTimeout(tick,300); return;
  }
  if(VIEW){ viewTick(s); runs(); setTimeout(tick,300); return; }
  $('fly').style.display='';
  $('fly').textContent=s.running?'עצור':'הרצה'; $('fly').style.background=s.running?'#b7791f':'#2fa84f';
  const headTxt=s.head?(' | commit '+s.head):'';
  $('status').textContent=(s.running?(s.pre?'מצלם שנייה לפני ההמראה...':s.arming?'ARM: מפעיל מנועים...':('רץ: '+Math.floor(s.elapsed)+' שניות')):(ok?'מוכן להרצה':'אין קשר לרחפן — אפשר לצפות בטיסות מקומיות למטה'))+headTxt;
  $('status').style.color=s.running?'#f0b429':(ok?'#3ccf5a':'#f0b429');
  if(s.connecting&&!s.running){ $('status').textContent=s.connecting+headTxt; $('status').style.color='#f0b429'; }
  $('fly').disabled=!s.running&&!ok; $('prog').disabled=s.running;
  if($('takeoff_thr')) $('takeoff_thr').disabled=!!s.running;
  syncTakeoffThr(s);
  const onD=s.ssid===s.drone_ssid;
  $('w_drone').style.display=onD&&!s.connecting?'none':''; $('w_drone').disabled=s.running||!!s.connecting;
  $('w_drone').textContent=s.connecting?'מתחבר...':'התחבר לרחפן';
  const lamp=(on,t)=>'<span style="padding:6px 10px;border-radius:14px;font-size:13px;font-weight:600;background:'+(on?'#1f5f33':'#5a2626')+'">'+t+(on?' ✓':' ✗')+'</span>';
  $('lamps').innerHTML=lamp(ok,'רחפן')+lamp(s.internet,'אינטרנט');
  $('net').textContent=(s.head?('main @ '+s.head+(s.wall_hover_upstream?' (algo '+s.wall_hover_upstream+')': '')+' | '):'')+(ok?'':(onD?'מחכה לתשובה ולווידאו מהרחפן...':'לא מחובר לרחפן — יומן הטיסות למטה עובד מהדיסק'));
  $('cur').innerHTML=c?kv({'קומיט':c.commit,'HEAD':s.head||'','מה רץ':c.label,'עיבוד':s.preprocess,'גז המראה':c.takeoff_thr!=null?c.takeoff_thr:s.takeoff_thr,'התחיל':c.when,'שניות':c.secs,'נטייה אחורה':c.trim,'תיקייה':(c.dir||'').split(/[\\\\/]/).pop()}):kv({'HEAD':s.head||'?','algo upstream':s.wall_hover_upstream||'','עיבוד':s.preprocess,'גז המראה':s.takeoff_thr});
  const t=s.tele||{};
  if(s.running) drawMix(t.out_roll,t.out_pitch,t.out_thr,t.out_yaw); else drawMix();
  $('tele').innerHTML=Object.keys(t).length?kv({'זמן':t.t,'שלב':t.phase,'עיבוד':t.preprocess||s.preprocess,'מעקב':t.track_class,'יש תמונה':t.ok==='1'?'כן':(t.ok==='0'?'לא':''),'הצידה (px)':t.x,'גובה (px)':t.y,'גודל':displaySText(t)||t.s,'פינות':t.n_detected,'התאמות':t.inlier_count||t.n,'שיטת התאמה':t.match_method,'עיבוד ms':t.processing_duration_ms,'גיל פריים ms':t.measurement_age_ms,'ייחוס':refId(t),'גיל ייחוס ms':t.reference_age_ms,'סיבת ייחוס':t.reference_change_reason,'סיבת נחיתה':t.landing_trigger_reason,
     'סיבוב שנשלח':t.out_yaw,'גלגול שנשלח':t.out_roll,'עלרוד שנשלח':t.out_pitch,'גז שנשלח':t.out_thr}):'<b>יופיע בזמן הטיסה</b><span></span>';
  $('note').textContent=[s.fetch_note,s.note].filter(Boolean).join(' | ');
  const l=s.log.join('\\n'); if(l!==lastLog){lastLog=l;$('log').textContent=l;$('log').scrollTop=1e9;}
  drawCal(s.takeoff_calibration);
  runs();
 }catch(e){$('status').textContent='השרת לא עונה — נסה לרענן'; wasDown=true; runs();}
 setTimeout(tick,300);
}
window.addEventListener('load',()=>{
 runs();
 setTimeout(()=>{ if(mode!=='replay') $('cam').src=API+'/stream?'+Date.now(); },50);
});

// ---- decisions mode (?decisions): CSV rows with measured frame + reference picture ----
let DD=null, dcur=0;
if(DECMODE){
 ['fly','stop','w_drone','lamps','net','histlink'].forEach(i=>$(i)&&($(i).style.display='none'));
 document.querySelectorAll('.bar label').forEach(l=>l.style.display='none');
 document.querySelectorAll('.bar button.small').forEach(b=>b.style.display='none');
 document.querySelectorAll('.page > .bar').forEach(b=>b.style.display='none');
 document.querySelectorAll('.page > .note').forEach(n=>n.style.display='none');
 document.querySelectorAll('.page > .card').forEach(c=>c.style.display='none');
 const pg=document.querySelector('.page'); pg.insertBefore($('decpage'), pg.firstChild); $('decpage').style.display='block';
 // Keep the live/replay pane so video + black box still show under the selected run.
 decInit();
}
async function decInit(){
 let list=[]; try{ list=await (await fetch(API+'/dec/runs')).json(); }catch(e){ list=[]; }
 // Prefer decision-capable runs; fall back to all RUNS with csv.
 RUNS=await (await fetch(API+'/runs')).json(); lastRuns=JSON.stringify(RUNS);
 const hasDec=new Set(list.map(d=>d.id));
 const r=RUNS.map((x,i)=>[x,i]).filter(([x])=>x.csv||x.video||(x.frames&&x.frames.length)).reverse();
 $('runrows').innerHTML=r.map(([x,i])=>'<tr class="pr" id="run'+i+'" onclick="pickRun('+i+')"><td class="num">'+esc(String(x.when||'').slice(5,16))+'</td><td>'+esc(x.result||'')+'</td><td class="num">'+esc(String(x.commit||x.program||'').slice(0,8))+'</td><td>'+esc(x.label||'')+'</td><td>'+((x.frames&&x.frames.length)||x.video?'▶':'')+(hasDec.has(x.id)?' <span style="color:#3ccf5a">החלטות</span>':'')+'</td></tr>').join('')||'<tr><td colspan="5">אין עדיין ריצות</td></tr>';
 const want=decodeURIComponent(location.hash.slice(1)), k=r.findIndex(([x])=>x.id===want);
 if(r.length) pickRun(r[k>=0?k:0][1], k>=0);
}
function pickRun(i,scroll=true){
 document.querySelectorAll('#runrows tr.sel').forEach(t=>t.classList.remove('sel')); const row=$('run'+i); if(row) row.classList.add('sel');
 const x=RUNS[i]||{}; $('runhead').textContent='ריצה '+String(x.when||'').slice(0,16)+'  ·  '+(x.commit||x.program||'')+'  ·  '+(x.result||'');
 openRun(i); if(scroll) setTimeout(()=>$('runhead').scrollIntoView({behavior:'smooth'}),300);
}
async function decLoad(x){
 const res=await fetch(API+'/dec/data?id='+encodeURIComponent(x.id));
 if(!res.ok){ DD=null; $('dsum').textContent='אין נתוני החלטות לריצה הזו (או שה־CSV עוד לא זמין)'; $('drows').innerHTML=''; return; }
 const d=await res.json();
 const img=f=>f?(API+'/media/'+d.frames_dir+'/'+f):'';
 // Normalize field names used by the table / pictures.
 const raw=(d.rows||[]).map((z,i)=>({
  ...z,
  _dec_i:i,
  reference_id:z.reference_id||z.ref||'',
  measurement_age_ms:z.measurement_age_ms||z.age_ms||'',
  processing_duration_ms:z.processing_duration_ms||z.proc_ms||'',
  measurement_valid:z.measurement_valid||z.valid||'',
  tracking_state:z.tracking_state||z.state||'',
  match_method:z.match_method||z.method||'',
  inlier_count:z.inlier_count||z.inliers||'',
  reason_for_reference_change:z.reason_for_reference_change||z.ref_reason||'',
  cap: (z.cap!=null?+z.cap:(z.capture_t!=null?+z.capture_t:NaN))
 }));
 // Control ticks reuse the same camera frame; keep only the last row per frame_id
 // (freshest sticks/phase for that picture). Rows without a frame_id are kept as-is.
 const lastAt=new Map();
 raw.forEach((z,i)=>{ const f=String(z.frame_id??''); if(f!=='') lastAt.set(f,i); });
 const rows=raw.filter((z,i)=>{
  const f=String(z.frame_id??'');
  return f==='' || lastAt.get(f)===i;
 });
 DD={id:d.id||x.id, rows, refs:d.refs||{}, img, frames_dir:d.frames_dir||'', raw_n:raw.length}; dcur=0; decDraw(); decShow(0,false);
}
function inWords(z){
 if(['arming','post_arm'].includes(z.phase)) return 'arming motors';
 const amt=v=>{ const a=Math.abs(v); return a>=50?'strong ':a<20?'slight ':''; };
 const part=(v,pos,neg)=>{ v=+v; if(isNaN(v)||Math.abs(v)<5) return ''; return amt(v)+(v>0?pos:neg); };
 const w=[part(z.pitch,'forward','back'),part(displayRoll(z),'right','left'),part(z.thr,'up','down'),part(z.yaw,'turn right','turn left')].filter(Boolean);
 return w.length?w.join(' + '):'hold';
}
const edgeScaleOk=z=>z&&(z.edge_normal_scale_valid==='1'||z.edge_normal_scale_valid===1)
  && z.edge_normal_scale!==undefined && z.edge_normal_scale!=='';
/** UI `s` is the control scale (CSV `s`), not raw edge-normal. */
function displayS(z){
 const v=+z.s; return isFinite(v)?v:NaN;
}
function displaySText(z){
 if(z&&z.s!=null&&z.s!=='') return String(z.s);
 const v=displayS(z); return isFinite(v)?String(v):'';
}
/** Applied roll after thr<0 boost (prefer requested_roll when present). */
function displayRoll(z){
 if(z&&z.requested_roll!=null&&z.requested_roll!=='') return String(z.requested_roll);
 if(z&&z.roll!=null&&z.roll!=='') return String(z.roll);
 return '';
}
const airOf=z=>{ if(z.liftoff_confirmed!==undefined&&z.liftoff_confirmed!=='') return z.liftoff_confirmed==='1'||z.liftoff_confirmed==='True';
  if(['arming','post_arm'].includes(z.phase)) return false; return null; };
function decDraw(){ let prev=null;
 $('drows').innerHTML=DD.rows.map((z,k)=>{ const cur=refId(z); const nr=prev!==null&&cur!==prev; prev=cur; const age=+z.measurement_age_ms, pr=+z.processing_duration_ms;
  const air=airOf(z);
  const decN=(z._dec_i!=null?z._dec_i:k);
  return '<tr data-k="'+k+'" onclick="decShow('+k+')"'+(air===true?' class="air"':air===false?' class="ground"':'')+'><td>'+decN+'</td><td>'+esc(z.t)+'</td><td>'+esc(z.frame_id)+'</td><td'+(age>300?' class="bad"':'')+'>'+(isNaN(age)?'':Math.round(age))+'</td>'
   +'<td'+(pr>100?' class="bad"':'')+'>'+(isNaN(pr)?'':Math.round(pr))+'</td><td>'+esc(z.track_class||'')+'</td><td>'+esc(z.n_detected||'')+'</td><td'+(nr?' class="newref"':'')+'>'+esc(cur)+'</td><td>'+esc(z.reference_age_ms||z.ref_age_ms||'')+'</td><td>'+esc(z.reason_for_reference_change)+'</td><td>'+esc(z.landing_trigger_reason||'')+'</td>'
   +'<td'+(z.tracking_state&&z.tracking_state!=='TRACKING'?' class="bad"':'')+'>'+esc(z.tracking_state)+'</td><td'+(z.measurement_valid!=='1'&&z.measurement_valid!=='True'?' class="bad"':'')+'>'+esc(z.measurement_valid)+'</td>'
   +'<td>'+esc(z.match_method)+'</td><td>'+esc(z.inlier_count)+'</td><td>'+esc(z.x)+'</td><td>'+esc(z.y)+'</td><td>'+esc(displaySText(z))+'</td><td>'+esc(displayRoll(z))+'</td><td>'+esc(z.pitch)+'</td><td>'+esc(z.thr)+'</td>'
   +'<td>'+esc(z.thr_alt||'')+'</td><td>'+esc(z.thr_alt_raw||'')+'</td>'
   +'<td'+(z.alt_cut_allow==='1'||z.alt_cut_allow===1?' style="color:#3ccf5a;font-weight:700"':'')+'>'
   +(z.alt_cut_eligible==='1'||z.alt_cut_eligible===1?((z.alt_cut_allow==='1'||z.alt_cut_allow===1)?'ALLOW':'block'):'')+'</td>'
   +(z.yaw!==undefined&&z.yaw!==''?'<td>'+esc(z.yaw)+'</td>':'<td style="color:#8b93a3" title="fixed yaw=128">0*</td>')+'<td>'+esc(z.phase)+'</td>'
   +'<td>'+esc(z.pose_mode||'')+'</td><td style="white-space:nowrap">'+esc(inWords(z))+'</td></tr>'; }).join('');
 const ages=DD.rows.map(z=>+z.measurement_age_ms).filter(v=>!isNaN(v)).sort((a,b)=>a-b);
 const rawN=DD.raw_n!=null?DD.raw_n:DD.rows.length;
 $('dsum').textContent=DD.rows.length+' פריימים (מתוך '+rawN+' טיקים) | גיל תמונה חציוני '+Math.round(ages[Math.floor(ages.length/2)]||0)+' ms | '+Object.keys(DD.refs).length+' תמונות ייחוס';
}
function gradRoleColor(role){
 if(role==='sim_inlier') return '#2ecc71';
 if(role==='trans_inlier') return '#3498db';
 if(role==='ambiguous'||role==='weak') return '#e67e22';
 if(role==='outlier') return '#e74c3c';
 if(role==='gray'||role==='selected') return '#95a5a6';
 if(role==='oob') return '#7f8c8d';
 if(role==='reliable') return '#f1c40f';
 return '#bdc3c7';
}
function drawGradientPatches(g,z,k){
 const viz=z.joint_patch_viz||z.gradient_patch_viz; if(!viz) return;
 viz.split(';').forEach(part=>{
  const p=part.split(','); if(p.length<5) return;
  const xr=+p[0], yr=+p[1], xc=+p[2], yc=+p[3], role=p[4];
  if(!isFinite(xr)||!isFinite(yr)||!isFinite(xc)||!isFinite(yc)) return;
  const col=role==='contrib'?'#2ecc71':gradRoleColor(role);
  g.strokeStyle=col; g.fillStyle=col; g.lineWidth=2;
  g.beginPath(); g.arc(xr*k, yr*k, 4, 0, 7); g.stroke();
  g.beginPath(); g.moveTo(xr*k, yr*k); g.lineTo(xc*k, yc*k); g.stroke();
  g.beginPath(); g.arc(xc*k, yc*k, 3, 0, 7); g.fill();
 });
}
function decArrow(){
 const im=$('dfimg'), c=$('dfarr'); if(!DD||!im.clientWidth) return; const z=DD.rows[dcur];
 const W=im.clientWidth, H=im.clientHeight; c.width=W; c.height=H; const g=c.getContext('2d'); g.clearRect(0,0,W,H);
 if(z.x===undefined||z.x==='') return;
 const k=W/320, x=+z.x, y=+z.y, scRaw=displayS(z), sc=isFinite(scRaw)?scRaw:1, cx=W/2, cy=H/2, ex=cx+x*k, ey=cy+y*k, ok=z.measurement_valid==='1'||z.measurement_valid==='True';
 const col=ok?'#ff4d4d':'#9aa3b2';
 drawGradientPatches(g,z,k);
 g.strokeStyle='rgba(255,255,255,0.7)'; g.lineWidth=1; g.beginPath(); g.moveTo(cx-8,cy); g.lineTo(cx+8,cy); g.moveTo(cx,cy-8); g.lineTo(cx,cy+8); g.stroke();
 g.strokeStyle=col; g.fillStyle=col; g.lineWidth=3; g.beginPath(); g.moveTo(cx,cy); g.lineTo(ex,ey); g.stroke();
 const a=Math.atan2(ey-cy,ex-cx), L=Math.hypot(ex-cx,ey-cy); if(L>6){ g.beginPath(); g.moveTo(ex,ey); g.lineTo(ex-12*Math.cos(a-0.4),ey-12*Math.sin(a-0.4)); g.lineTo(ex-12*Math.cos(a+0.4),ey-12*Math.sin(a+0.4)); g.closePath(); g.fill(); }
 g.strokeStyle='#3fb6ff'; g.lineWidth=2; g.beginPath(); g.arc(cx,cy,Math.max(4,40*k),0,7); g.stroke();
 g.font='bold 14px Consolas,monospace'; g.fillStyle='#000'; g.fillRect(6,6,210,22); g.fillStyle=col;
 g.fillText('x '+x.toFixed(1)+'  y '+y.toFixed(1)+'  s '+sc.toFixed(3)+(ok?'':'  (old)'),10,22);
}
function decJump(t){
 t=Math.max(0, parseFloat(t)||0);
 if(useFrames){ stopFramePlayer(); showFrame(Math.round(t*FRAME_FPS)); rctlShow(); return; }
 const v=$('rv'); if(!v.src) return; stopSteps(); v.pause(); v.currentTime=t;
}
// Rapid ↑↓ aborts in-flight <img> loads and leaves a stale bitmap while the
// caption already moved. Prefetch with a generation token; only commit the
// latest URL. Debounce replay seeks so they don't starve the decision pics.
let decJumpTimer=0;
function setDecImg(img, url, onReady){
 if(img._probe){ img._probe.onload=img._probe.onerror=null; try{ img._probe.src=''; }catch(e){} img._probe=null; }
 const gen=(img._decGen=(img._decGen|0)+1);
 const want=url||'';
 img.dataset.want=want;
 const done=()=>{ if(img._decGen!==gen) return; if(onReady) onReady(); };
 if(!want){
  img.dataset.have='';
  img.removeAttribute('src');
  done();
  return;
 }
 if(img.dataset.have===want && img.complete && img.naturalWidth){ done(); return; }
 const probe=new Image();
 img._probe=probe;
 probe.onload=()=>{
  if(img._probe===probe) img._probe=null;
  if(img._decGen!==gen || img.dataset.want!==want) return;
  img.dataset.have=want;
  img.src=want;
  done();
 };
 probe.onerror=()=>{
  if(img._probe===probe) img._probe=null;
  if(img._decGen!==gen || img.dataset.want!==want) return;
  img.dataset.have='';
  img.removeAttribute('src');
  done();
 };
 probe.src=want;
}
function decShow(k,jump=true){ if(!DD||!DD.rows.length) return; dcur=Math.max(0,Math.min(DD.rows.length-1,k)); const z=DD.rows[dcur];
 document.querySelectorAll('#drows tr').forEach(tr=>tr.classList.toggle('sel',+tr.dataset.k===dcur));
 const tr=document.querySelector('#drows tr[data-k="'+dcur+'"]'); if(tr) tr.scrollIntoView({block:'nearest'});
 setDecImg($('dfimg'), DD.img(z.frame), ()=>{ if(DD&&DD.rows[dcur]===z) decArrow(); });
 const cap=isFinite(z.cap)?z.cap.toFixed(2):'?';
 const eccBits=[z.ecc_supporting_cells,z.ecc_eligible_cells,z.ecc_required_cells].every(v=>v!==undefined&&v!=='')
  ?(' | ecc support '+z.ecc_supporting_cells+'/'+z.ecc_eligible_cells+' need '+z.ecc_required_cells
    +(z.ecc_support_ratio?(' ratio '+z.ecc_support_ratio):'')
    +(z.ecc_supporting_rows?(' rows '+z.ecc_supporting_rows):'')
    +(z.ecc_supporting_columns?(' cols '+z.ecc_supporting_columns):'')
    +(z.ecc_flat_cells!==undefined&&z.ecc_flat_cells!==''?(' flat '+z.ecc_flat_cells):'')
    +(z.ecc_oob_cells!==undefined&&z.ecc_oob_cells!==''?(' oob '+z.ecc_oob_cells):'')
    +(z.ecc_disagreeing_cells!==undefined&&z.ecc_disagreeing_cells!==''?(' disagree '+z.ecc_disagreeing_cells):''))
  :'';
 const gradBits=(z.gradient_reliable_matches!==undefined&&z.gradient_reliable_matches!=='')
  ?(' | grad '+z.gradient_reliable_matches+'/'+z.gradient_selected_patches
    +' inl '+(z.gradient_consensus_inliers||'?')
    +(z.gradient_model_type?(' '+z.gradient_model_type):'')
    +(z.gradient_scale_valid==='1'||z.gradient_scale_valid===1?(' s='+(z.gradient_scale||'?')):' s=inv')
    +(z.gradient_processing_ms?(' '+z.gradient_processing_ms+'ms'):'')
    +(z.gradient_rejection_reason?(' '+z.gradient_rejection_reason):''))
  :'';
 const jointBits=(z.joint_contributing_patches!==undefined&&z.joint_contributing_patches!=='')
  ?(' | joint '+z.joint_contributing_patches+'/'+z.joint_selected_patches
    +' score '+(z.joint_best_score||'?')
    +' mx/my/ms '+(z.joint_margin_x||'?')+'/'+(z.joint_margin_y||'?')+'/'+(z.joint_margin_scale||'?')
    +' peakΔ '+(z.joint_peak_margin||'?')
    +' dx '+(z.joint_dx_valid==='1'||z.joint_dx_valid===1?((z.joint_dx||'?')+' conf '+(z.joint_dx_confidence||'?')):('inv raw='+(z.joint_raw_dx||'?')+(z.joint_dx_rejection_reason?(' '+z.joint_dx_rejection_reason):'')))
    +' dy '+(z.joint_dy_valid==='1'||z.joint_dy_valid===1?((z.joint_dy||'?')+' conf '+(z.joint_dy_confidence||'?')):('inv raw='+(z.joint_raw_dy||'?')+(z.joint_dy_rejection_reason?(' '+z.joint_dy_rejection_reason):'')))
    +(z.joint_scale_valid==='1'||z.joint_scale_valid===1
      ?(' joint_s='+(z.joint_scale||'?')+' conf '+(z.joint_scale_confidence||'?'))
      :(' joint_s=inv raw='+(z.joint_raw_scale||'?')+' rawConf '+(z.joint_raw_scale_confidence||'?')+(z.joint_scale_rejection_reason?(' '+z.joint_scale_rejection_reason):'')))
    +(z.joint_rotation_deg!==undefined&&z.joint_rotation_deg!==''
      ?(' θ='+z.joint_rotation_deg+'° conf '+(z.joint_rotation_confidence||'?')
        +(z.joint_rotation_boundary==='1'||z.joint_rotation_boundary===1?' BOUND':'')
        +(z.joint_rotation_score_gain?(' Δθscore '+z.joint_rotation_score_gain):'')
        +(z.joint_zero_rotation_score?(' zero='+z.joint_zero_rotation_score):''))
      :'')
    +(z.joint_competitor_x?(' cx '+z.joint_competitor_x):'')
    +(z.joint_competitor_y?(' cy '+z.joint_competitor_y):'')
    +(z.joint_pred_dx!==undefined&&z.joint_pred_dx!==''?(' pred '+z.joint_pred_dx+','+z.joint_pred_dy):'')
    +(z.joint_frame_age_start_ms?(' age0 '+z.joint_frame_age_start_ms+'ms'):'')
    +(z.joint_queue_wait_ms?(' q '+z.joint_queue_wait_ms+'ms'):'')
    +(z.joint_total_ms?(' '+z.joint_total_ms+'ms'):'')
    +(z.joint_rejection_reason?(' '+z.joint_rejection_reason):''))
  :'';
 const edgeBits=(z.edge_normal_invoked==='1'||z.edge_normal_invoked===1||edgeScaleOk(z)||(z.edge_normal_scale!==undefined&&z.edge_normal_scale!==''))
  ?(' | edge '
    +(edgeScaleOk(z)?('s='+z.edge_normal_scale):('s=inv'+(z.edge_normal_scale?(' raw='+z.edge_normal_scale):'')))
    +(z.edge_normal_direction?(' dir '+z.edge_normal_direction+(z.edge_normal_direction_valid==='1'||z.edge_normal_direction_valid===1?'':'?')):'')
    +(z.edge_normal_snr?(' snr '+z.edge_normal_snr):'')
    +(z.edge_normal_n_inliers?(' inl '+z.edge_normal_n_inliers):'')
    +(z.edge_normal_ms?(' '+z.edge_normal_ms+'ms'):'')
    +(z.scale_source?(' src '+z.scale_source):'')
    +(z.edge_normal_rejection_reason?(' '+z.edge_normal_rejection_reason):''))
  :'';
 const sBits=' | s='+(isFinite(displayS(z))?String(displayS(z)):(z.s!=null&&z.s!==''?String(z.s):'inv'));
 const decN=(z._dec_i!=null?z._dec_i:dcur);
 $('dfinfo').textContent='decision #'+decN+' at t='+z.t+'s | frame '+z.frame_id+' taken at '+cap+'s ('+Math.round(+z.measurement_age_ms||0)+' ms old) | '+z.tracking_state+((z.measurement_valid==='1'||z.measurement_valid==='True')?'':' INVALID')+' | '+(z.match_method||'')+' '+(z.inlier_count||'')+' pts | ref '+(z.reference_id||'?')+sBits+eccBits+gradBits+jointBits+edgeBits;
 const rf=DD.refs[z.reference_id]; setDecImg($('drimg'), rf?DD.img(rf):'');
 $('drinfo').textContent='reference '+z.reference_id
  +' | tier '+(z.reference_quality_tier||'?')
  +' | sharp '+(z.reference_sharpness||'?')
  +' | cand sharp '+(z.candidate_sharpness||'-')
  +' | '+(z.reference_acceptance_or_rejection_reason||z.reason_for_reference_change||'')
  +' | ref age '+(z.reference_age_ms||z.ref_age_ms||'')+' ms'+(rf?'':' (no valid picture for it)');
 if((!DECMODE||mode==='replay')&&DD.id===(rec&&rec.id)&&jump){
  clearTimeout(decJumpTimer);
  decJumpTimer=setTimeout(()=>{ const zz=DD&&DD.rows[dcur]; if(zz) decJump(zz.t); }, 120);
 }
}
let decNavDelta=0, decNavRaf=0;
function decNav(delta){
 decNavDelta+=delta;
 if(decNavRaf) return;
 decNavRaf=requestAnimationFrame(()=>{
  decNavRaf=0;
  const d=decNavDelta; decNavDelta=0;
  if(d) decShow(dcur+d);
 });
}
document.addEventListener('keydown',e=>{ if(!DECMODE&&(!$('decview')||$('decview').style.display==='none')) return; if(['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName)) return; if(e.key==='ArrowDown'){e.preventDefault();decNav(1);} else if(e.key==='ArrowUp'){e.preventDefault();decNav(-1);} });

tick();
</script></body></html>"""


def _takeoff_cal():
    """Lazy-load advisory takeoff calibration store (never auto-applies throttle)."""
    from takeoff_calibration import TakeoffCalibration

    path = os.path.join(HERE, "takeoff_calibration.json")
    return TakeoffCalibration(path=path)


def calibration_public_state():
    try:
        cal = _takeoff_cal()
        rec = cal.recommendation()
        recent = []
        for t in cal.trials[-8:]:
            recent.append(
                {
                    "trial_id": t.trial_id,
                    "flight_id": t.flight_id,
                    "throttle_offset": t.throttle_offset,
                    "trial_outcome": t.trial_outcome,
                    "physical_outcome": t.physical_outcome,
                    "vision_quality": t.vision_quality,
                    "eligibility": t.eligibility,
                    "exclusion_reason": t.exclusion_reason,
                    "raises_throttle_evidence": t.raises_throttle_evidence,
                }
            )
        return {
            "ok": True,
            "advisory_only": True,
            "auto_apply": False,
            "session": {
                "session_id": cal.session.session_id,
                "battery_or_session_id": cal.session.battery_or_session_id,
                "thr_min": cal.session.thr_min,
                "thr_max": cal.session.thr_max,
            },
            "recommendation": rec,
            "recent_trials": recent,
            "n_trials": len(cal.trials),
        }
    except Exception as e:
        return {"ok": False, "error": str(e), "advisory_only": True, "auto_apply": False}


def state_dict():
    cur = S["current"]
    return dict(S, options=options(), programs=programs(),
                elapsed=time.time() - cur["started"] if (S["running"] and cur) else 0,
                drone_ssid=SSID, home_ssid=HOME_SSID,
                drone_age=time.time() - drone.last_reply if drone.last_reply else 99,
                video_age=time.time() - video_t[0] if video_t[0] else 99,
                takeoff_calibration=calibration_public_state())


# ---- relay: the same page on the server, view only (only this PC, on the drone's WiFi, can fly) ----
RELAY_HOST = os.environ.get("UFO_RELAY_HOST", "ufo.16-76-185-174.sslip.io")
RELAY_TOKEN_FILE = os.path.join(HERE, ".secrets", "relay_token")


class Relay:
    """One kept-alive HTTPS connection per thread; any error just reconnects on the next call."""
    def __init__(self, token):
        self.token, self.c = token, None

    def req(self, method, path, data=b"", ctype="application/octet-stream", timeout=6):
        import http.client
        for attempt in (0, 1):
            try:
                if self.c is None:
                    self.c = http.client.HTTPSConnection(RELAY_HOST, timeout=timeout)
                self.c.request(method, path, body=data or None, headers={"X-Token": self.token, "Content-Type": ctype})
                r = self.c.getresponse(); b = r.read()
                if r.status != 200:
                    raise OSError(f"relay {path}: HTTP {r.status}")
                return b
            except Exception:
                try:
                    self.c.close()
                except Exception:
                    pass
                self.c = None
                if attempt:
                    raise


def relay_state(token):
    R, page_sent, last_runs, last_flows = Relay(token), False, None, [None]
    while True:
        try:
            if not page_sent:
                R.req("POST", "/push/page", PAGE.encode("utf-8"), "text/html; charset=utf-8"); page_sent = True
            runs = load_runs(); rj = json.dumps(runs, ensure_ascii=False)
            d = {"state": state_dict()}
            if rj != last_runs:
                d["runs"] = runs
            flows = {}                                      # logical cards removed from the page
            fj = json.dumps(flows, ensure_ascii=False)
            if fj != last_flows[0]:
                d["flows"] = flows; last_flows[0] = fj
            R.req("POST", "/push/state", json.dumps(d, ensure_ascii=False).encode("utf-8"), "application/json")
            last_runs = rj; S["relay"] = time.time()
            time.sleep(0.4)
        except Exception:
            page_sent = False; last_runs = None; last_flows[0] = None; time.sleep(3)


def relay_frames(token):
    R, prev = Relay(token), None
    while True:
        try:
            fr = video.frame
            if fr is None or fr is prev:
                time.sleep(0.03); continue
            prev = fr
            ok, buf = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                R.req("POST", "/push/frame", buf.tobytes(), "image/jpeg", timeout=4)
            time.sleep(0.1)                                 # ~6-8 frames a second is plenty for watching
        except Exception:
            time.sleep(2)


def relay_media(token):
    R = Relay(token)
    while True:
        try:
            have = set(json.loads(R.req("GET", "/push/have")))
            want = [r.get(k) for r in load_runs() for k in ("csv", "reference", "video", "flow_video", "log") if r.get(k)] + \
                   [f for r in load_runs() for _, f in (r.get("refs") or [])]
            for rel in reversed(want):                      # newest flight first
                f = os.path.join(HERE, "results", *rel.split("/"))
                if rel not in have and os.path.isfile(f):
                    from urllib.parse import quote
                    R.req("POST", "/push/media?f=" + quote(rel), open(f, "rb").read(), timeout=120)
                    have.add(rel)
        except Exception:
            pass
        time.sleep(15)


def start_relay():
    if not os.path.isfile(RELAY_TOKEN_FILE):
        print("relay: no .secrets/relay_token, the server page will not update"); return
    token = open(RELAY_TOKEN_FILE).read().strip()
    for target in (relay_state, relay_frames, relay_media):
        threading.Thread(target=target, args=(token,), daemon=True).start()
    print(f"relay: https://{RELAY_HOST}/ (view only)")


# Browser cancelled the request (tab close, navigation, fetch abort) — not a server fault.
_CLIENT_GONE = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _cors(self):
        # the server page (view only) asks "is the console running on this PC?"; if yes it opens the console here
        self.send_header("Access-Control-Allow-Origin", "https://" + RELAY_HOST)
        self.send_header("Access-Control-Allow-Private-Network", "true")

    def do_OPTIONS(self):
        try:
            self.send_response(204); self._cors()
            self.send_header("Access-Control-Allow-Methods", "GET, POST"); self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Content-Length", "0"); self.end_headers()
        except _CLIENT_GONE:
            pass

    def _send(self, code, body=b"", ctype="application/json"):
        try:
            self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Cache-Control", "no-store"); self._cors()
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        except _CLIENT_GONE:
            pass

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/ping":
            self._send(200, b'{"console":true}')
        elif self.path == "/state":
            self._send(200, json.dumps(state_dict()).encode())
        elif self.path == "/runs":
            self._send(200, json.dumps(load_runs()).encode())
        elif self.path.startswith("/flow?p="):
            from urllib.parse import unquote
            prog = unquote(self.path.split("=", 1)[1])
            doc = flow_doc(prog)
            self._send(200, json.dumps(dict(doc=doc, building=False, queued=False, error=None if doc else (flow_err.get(prog) or "no flowchart"),
                                            flying=False), ensure_ascii=False).encode("utf-8"))
        elif self.path.startswith("/media/"):
            rel = self.path[len("/media/"):].split("?")[0]
            runs = load_runs()
            allowed = {r.get(k) for r in runs for k in ("video", "flow_video", "csv", "reference", "log")} | \
                {f for r in runs for _, f in (r.get("refs") or [])} | \
                {f for r in runs for f in (r.get("frames") or [])}
            path = resolve_media_rel(rel)
            # Local flights/, packed *-frames/, and flights/*/frames/ are allowed when the file exists.
            local_ok = bool(path and (
                rel.startswith("flights/") or "-frames/" in rel or "/frames/" in rel
            ))
            if (rel not in allowed and not local_ok) or not path:
                self.send_error(404); return
            ext = rel.rsplit(".", 1)[-1].lower()
            ctype = {
                "mp4": "video/mp4",
                "csv": "text/plain; charset=utf-8",
                "jpg": "image/jpeg",
                "jpeg": "image/jpeg",
                "png": "image/png",
                "json": "application/json; charset=utf-8",
            }.get(ext, "application/octet-stream")
            data = open(path, "rb").read()
            import re as _re
            try:
                m = _re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
                if m:                                        # seeking in the replay video needs byte ranges
                    a = int(m.group(1)) if m.group(1) else 0
                    z = min(int(m.group(2)), len(data) - 1) if m.group(2) else len(data) - 1
                    part = data[a:z + 1]
                    self.send_response(206); self.send_header("Content-Type", ctype); self._cors()
                    self.send_header("Content-Range", f"bytes {a}-{z}/{len(data)}"); self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(len(part))); self.end_headers(); self.wfile.write(part)
                    return
                self.send_response(200); self.send_header("Content-Type", ctype); self._cors(); self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
            except _CLIENT_GONE:
                return
        elif self.path.split("?")[0] == "/stream":
            try:
                self.send_response(200); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f"); self.end_headers()
                prev = None
                while True:
                    fr = video.frame
                    if fr is not None and fr is not prev:
                        prev = fr
                        # Keep native capture size — do not force 640x480 (that crushed quality).
                        ok, buf = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 90])
                        if ok:
                            b = buf.tobytes()
                            self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(b)).encode() + b"\r\n\r\n" + b + b"\r\n")
                    time.sleep(0.04)
            except (_CLIENT_GONE, ConnectionError, OSError):
                pass
        elif self.path == "/calibration":
            self._send(200, json.dumps(calibration_public_state(), ensure_ascii=False).encode("utf-8"))
        elif self.path == "/decisions":
            self.send_response(302)
            self.send_header("Location", "/?decisions")
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.path == "/dec/runs":
            import decisions
            self._send(200, json.dumps(decisions.runs(load_runs), ensure_ascii=False).encode("utf-8"))
        elif self.path.startswith("/dec/data"):
            import decisions
            from urllib.parse import parse_qs, urlparse
            rid = (parse_qs(urlparse(self.path).query).get("id") or [""])[0]
            run = next((r for r in decisions.runs(load_runs) if r["id"] == rid), None)
            if run is None:
                self.send_error(404)
                return
            self._send(200, json.dumps(decisions.data(run), ensure_ascii=False).encode("utf-8"))
        elif self.path.startswith("/frames/"):
            # Serve saved decision/reference frames for the decisions viewer.
            rel = self.path[len("/frames/"):].split("?")[0]
            if ".." in rel.split("/"):
                self.send_error(404); return
            path = os.path.join(HERE, "results", *rel.split("/"))
            if not os.path.isfile(path) and rel.startswith("flights/"):
                path = os.path.join(HERE, *rel.split("/"))
            if not os.path.isfile(path):
                self.send_error(404)
                return
            self._send(200, open(path, "rb").read(), "image/jpeg")
        else:
            self.send_error(404)

    def do_POST(self):
        try:
            d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except ValueError:
            d = {}
        if self.path == "/key":
            log(f"מקש מהדף: {d.get('k')} (מ-{self.client_address[0]}, דפדפן: {self.headers.get('User-Agent', '')[:40]})")
            if d.get("k") == "stop":
                keys.q.append(b" ")
                # Cut motors immediately — do not wait for the control loop.
                # (Land-hold reasserts LAND each tick unless it sees land_hold cleared.)
                try:
                    drone.emergency()
                except Exception:
                    pass
                log("נלחץ: כבה מנועים")
            else:
                keys.q.append(b"l"); log("נלחץ: עצור (נחיתה וסיום הריצה)")
        elif self.path == "/fly":
            ready = drone.last_reply and time.time() - drone.last_reply < 2 and video_t[0] and time.time() - video_t[0] < 2
            prog = str(d.get("program", "") or DEFAULT_PROGRAM)
            valid = prog in OURS
            if S["running"] or not ready or not valid:
                self._send(409, b'{"ok":false}'); return
            thr = d.get("takeoff_thr", S.get("takeoff_thr", TAKEOFF_THR_DEFAULT))
            thr = apply_takeoff_thr(thr)
            threading.Thread(target=run_flight, args=(prog, thr), daemon=True).start()
        elif self.path == "/config":
            if "takeoff_thr" in d:
                thr = apply_takeoff_thr(d.get("takeoff_thr"))
                self._send(200, json.dumps({"ok": True, "takeoff_thr": thr}).encode()); return
            self._send(400, b'{"ok":false,"error":"unknown config"}'); return
        elif self.path == "/refresh":
            threading.Thread(target=refresh_commits, daemon=True).start()
        elif self.path == "/wifi":
            if not S["running"]:
                threading.Thread(target=switch_wifi, args=(SSID,), daemon=True).start()
        elif self.path == "/calibration":
            # Advisory labeling / session management only — never applies throttle or auto-flies.
            try:
                from takeoff_calibration import PhysicalOutcome

                cal = _takeoff_cal()
                action = str(d.get("action") or "")
                if action == "reset":
                    cal.reset(); log("takeoff calibration reset")
                elif action == "new_session":
                    cal.new_session(battery_or_session_id=(d.get("battery") or None) or None)
                    log("takeoff calibration new session")
                elif action == "label":
                    tid = str(d.get("trial_id") or "")
                    phys = PhysicalOutcome(str(d.get("physical") or "UNKNOWN"))
                    cal.set_operator_outcome(tid, phys)
                    log(f"takeoff calibration label {tid[:8]}… -> {phys.value}")
                elif action == "ingest":
                    csv_rel = str(d.get("csv") or "")
                    path = os.path.join(HERE, "results", *csv_rel.split("/")) if csv_rel else ""
                    if not path or not os.path.isfile(path):
                        self._send(404, b'{"ok":false,"error":"csv not found"}'); return
                    frames = d.get("frames")
                    frames_path = os.path.join(HERE, "results", *str(frames).split("/")) if frames else None
                    phys = PhysicalOutcome(str(d.get("physical") or "UNKNOWN"))
                    cal.ingest_flight(path, frames_dir=frames_path, operator_physical=phys)
                    log(f"takeoff calibration ingest {csv_rel}")
                else:
                    self._send(400, b'{"ok":false,"error":"unknown action"}'); return
                self._send(200, json.dumps(calibration_public_state(), ensure_ascii=False).encode("utf-8")); return
            except Exception as e:
                self._send(400, json.dumps({"ok": False, "error": str(e)}).encode()); return
        else:
            self.send_error(404); return
        self._send(200, b'{"ok":true}')


def watch():
    prev = None
    while True:
        fr = video.frame
        if fr is not None and fr is not prev:
            prev, video_t[0] = fr, time.time()
        if time.time() - ssid_t[0] > 3:
            ssid_t[0] = time.time(); S["ssid"] = wifi_now()
            # internet is a separate thing from the WiFi: with the iPhone on the cable the PC is on the drone's
            # WiFi AND online at the same time
            S["internet"] = "TTL=" in sh("ping -n 1 -w 700 1.1.1.1", timeout=5)[1]
        time.sleep(0.1)


def ensure_drone_tx_observability(d):
    """Console always uses live ufo_fly.Drone; guarantee TX / ping / reply snapshot APIs."""
    if not hasattr(d, "tx_lock"):
        d.tx_lock = threading.Lock()
    if not hasattr(d, "tx_log"):
        d.tx_log = dict(seq=0, t_mono=0.0, ok=False, roll=0, pitch=0, thr=0, yaw=0)
    if not hasattr(d, "tx_seq"):
        d.tx_seq = 0
    if not hasattr(d, "note_stick_request"):
        def _note():
            with d.tx_lock:
                d.tx_log = dict(d.tx_log, req_t_mono=time.time())
        d.note_stick_request = _note
    if not hasattr(d, "get_tx_snapshot"):
        def _snap():
            with d.tx_lock:
                return dict(d.tx_log)
        d.get_tx_snapshot = _snap
    # Wi-Fi / UDP reply diagnostics used by wall-hover CSV.
    if hasattr(d, "ensure_ping_monitor"):
        d.ensure_ping_monitor()
    if not hasattr(d, "reset_link_stats"):
        def _reset():
            if hasattr(d, "ping_lock") and hasattr(d, "ping_samples"):
                with d.ping_lock:
                    d.ping_samples = []
                    d.ping_timeout_count = 0
                    d.consecutive_ping_timeouts = 0
            if hasattr(d, "reply_lock"):
                with d.reply_lock:
                    d.reply_count = 0
                    if hasattr(d, "_reply_events"):
                        d._reply_events.clear()
                    d._max_reply_gap_s = 0.0
                    d._reply_payload_hist = {}
        d.reset_link_stats = _reset
    if not hasattr(d, "get_link_snapshot"):
        def _link(now_mono=None):
            last = getattr(d, "last_reply", 0.0) or 0.0
            return dict(
                ping_ms=getattr(d, "ping_ms", None),
                ping_age_ms=None,
                reply_age_s=(None if not last else max(0.0, time.time() - float(last))),
                last_reply_hex=getattr(d, "reply", "") or "",
                reply_count=int(getattr(d, "reply_count", 0) or 0),
                ping_timeout_count=int(getattr(d, "ping_timeout_count", 0) or 0),
                consecutive_ping_timeouts=int(getattr(d, "consecutive_ping_timeouts", 0) or 0),
            )
        d.get_link_snapshot = _link
    if not hasattr(d, "drain_reply_events"):
        d.drain_reply_events = lambda: []
    if not hasattr(d, "wifi_flight_summary"):
        d.wifi_flight_summary = lambda: {}
    return d


if __name__ == "__main__":
    drone, video = ensure_drone_tx_observability(ufo_fly.Drone()), ufo_fly.Video()
    apply_takeoff_thr(TAKEOFF_THR_DEFAULT, note_change=False)
    refresh_ours()                                        # our commit numbers are local: show them from the start
    for target in (watch, telemetry, refresh_commits):
        threading.Thread(target=target, daemon=True).start()
    start_relay()
    from image_preprocess import Preprocess
    S["preprocess"] = Preprocess.from_drone_config().key
    print(
        f"flight console: http://localhost:{PORT}  takeoff_thr={S['takeoff_thr']}  "
        f"preprocess={S['preprocess']}"
    )
    class _ConsoleServer(ThreadingHTTPServer):
        def handle_error(self, request, client_address):
            err = sys.exc_info()[1]
            if isinstance(err, _CLIENT_GONE):
                return  # client went away mid-response — ignore
            super().handle_error(request, client_address)

    _ConsoleServer(("127.0.0.1", PORT), H).serve_forever()
