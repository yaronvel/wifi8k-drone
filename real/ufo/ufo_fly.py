"""Fly the toy drone from the keyboard, with live video and a black box.

Default hardware profile is WIFI_8K_ (see drone_config.py). Legacy WIFI-UFO still
available via PROFILE = "ufo".

WIFI_8K_:
  control UDP ip:8090  — 66 roll pitch thr yaw cmd xor 99 @ ~25 Hz
  video   UDP ip:8080  — MJPEG; send 42 76 to enter app mode first
  idle    AA 80 80 00 80 00 80 55 keepalive; flags 01 takeoff 02 land 04 stop 40 unlock

Keys:
  T takeoff | L land | SPACE emergency stop | ESC land + quit
  W/S forward/back | A/D left/right | arrows climb/descend + turn
  1/2/3 stick amount | R rotate picture | V start/stop recording
"""
import csv, os, socket, subprocess, sys, threading, time
from collections import deque
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;udp|fflags;nobuffer|flags;low_delay|buffer_size;4194304"
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import cv2
import numpy as np
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
import pygame
from vision_hold import VisionHold
from target_hold import TargetHold
import drone_config as dcfg
from wifi8k_mjpeg import Wifi8kMjpegAssembler

PROFILE = getattr(dcfg, "PROFILE", "wifi8k")
WIFI8K = PROFILE == "wifi8k"

if WIFI8K:
    IP = dcfg.DRONE_IP
    PORT = dcfg.CONTROL_PORT
    VIDEO_PORT = dcfg.VIDEO_PORT
    RTSP = None
    TAKEOFF, LAND, EMERG, CALIB, UNLOCK = 0x01, 0x02, 0x04, 0x80, 0x40
    KEEPALIVE = bytes.fromhex("aa80800080008055")
    APP_MODE_ON = bytes.fromhex("4276")
    APP_MODE_OFF = bytes.fromhex("4277")
    # The drone streams video to whichever socket sent 42 76 last. While Video's receiver
    # runs it must be the only sender, or the stream is redirected to the control socket.
    VIDEO_RX_ACTIVE = threading.Event()
    VIDEO_RX_TIMEOUT_S = 0.2
    SEND_PERIOD = 1.0 / getattr(dcfg, "SEND_HZ", 25)
    TAKEOFF_THR = int(getattr(dcfg, "TAKEOFF_THR", 200))
    CAMERA = getattr(dcfg, "CAMERA", "front")
    # 06 01 = front / first; 06 02 = bottom / second (KY UFO / E88 family)
    CAM_SELECT = b"\x06\x01" if CAMERA != "bottom" else b"\x06\x02"
    VIDEO_ROTATE = int(getattr(dcfg, "VIDEO_ROTATE", 180))
    _strict_env = os.environ.get("WIFI8K_VIDEO_STRICT", "").strip().lower()
    VIDEO_STRICT = _strict_env in ("1", "true", "yes", "on") or bool(
        getattr(dcfg, "VIDEO_STRICT", False)
    )
    VIDEO_SAVE_JPEG = os.environ.get("WIFI8K_SAVE_JPEG", "").strip() or str(
        getattr(dcfg, "VIDEO_SAVE_JPEG", "") or ""
    )
    VIDEO_SAVE_JPEG_MAX = int(getattr(dcfg, "VIDEO_SAVE_JPEG_MAX", 40))
else:
    IP = dcfg.UFO_IP
    PORT = dcfg.UFO_CONTROL_PORT
    VIDEO_PORT = 7070
    RTSP = dcfg.UFO_RTSP_URL
    TAKEOFF, LAND, EMERG, CALIB, UNLOCK = 0x01, 0x02, 0x04, 0x80, 0x20
    KEEPALIVE = b"\x08\x01"
    APP_MODE_ON = APP_MODE_OFF = None
    VIDEO_RX_ACTIVE = threading.Event()
    VIDEO_RX_TIMEOUT_S = 0.5
    SEND_PERIOD = 0.05
    TAKEOFF_THR = 128
    CAMERA = "front"
    CAM_SELECT = b"\x06\x01"
    VIDEO_ROTATE = 90  # UFO sensor mounted on its side
    VIDEO_STRICT = False
    VIDEO_SAVE_JPEG = ""
    VIDEO_SAVE_JPEG_MAX = 0

AMOUNTS = {1: 35, 2: 70, 3: 120}
FENCE_PX = 170
TAKEOFF_S = 1.0 if WIFI8K else 0.5
HERE = os.path.dirname(os.path.abspath(__file__))

GL = (not WIFI8K) and ("--gl" in sys.argv)


def ctl(roll=128, pitch=128, thr=128, yaw=128, flags=0):
    if WIFI8K:
        r = max(0, min(254, int(roll)))
        p = max(0, min(254, int(pitch)))
        t = max(0, min(254, int(thr)))
        y = max(0, min(254, int(yaw)))
        f = int(flags) & 0xFF
        return bytes([0x66, r, p, t, y, f, r ^ p ^ t ^ y, 0x99])
    r, p, t, y = (max(1, min(255, int(v))) for v in (roll, pitch, thr, yaw))
    if thr == 0:
        t = 0
    if GL:
        f1 = (1 if flags & (TAKEOFF | LAND) else 0) | (2 if flags & EMERG else 0) | (4 if flags & CALIB else 0) | \
             (8 if flags & 0x08 else 0)
        f2 = (1 if flags & 0x10 else 0) | 2
        return bytes([0x03, 0x66, 0x14, r, p, t, y, f1, f2] + [0] * 10 + [r ^ p ^ t ^ y ^ f1 ^ f2, 0x99])
    f = int(flags) & 0xFF
    return bytes([0x03, 0x66, r, p, t, y, f, r ^ p ^ t ^ y ^ f, 0x99])


if WIFI8K:
    assert ctl() == bytes.fromhex("6680808080000099")
elif not GL:
    assert ctl() == bytes.fromhex("036680808080000099") and ctl(flags=TAKEOFF) == bytes.fromhex("036680808080010199")
else:
    assert len(ctl()) == 21


class Drone:
    """Sends a packet every 50 ms from its own thread; the UI only changes the state."""

    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(0.01)
        self.lock = threading.Lock()
        self.active = False                     # False: 08 01 (motors off), True: stick packets
        self.sticks = dict(roll=128, pitch=128, thr=128, yaw=128)
        self.calibrating = False
        self.extra_flags = 0          # bits held in every stick packet (--holdflag)
        self.gl_air = False           # GL toggle state (see press)
        self.flag, self.flag_from, self.flag_until = 0, 0.0, 0.0   # a flag is held for a while, like the app
        self.land_hold = False            # while set, every TX packet is LAND with centered sticks
        self.last_reply, self.reply = 0.0, ""
        self.ping_ms = None  # latest *successful* ICMP ping (ms); never cleared on timeout
        self.ping_ok_mono = None
        self.ping_timeout_count = 0
        self.consecutive_ping_timeouts = 0
        self.ping_samples = []  # successful ping values for flight summary
        self.ping_lock = threading.Lock()
        self.sent = b""
        # UDP reply diagnostics (same sock as TX — no second consumer).
        self.reply_lock = threading.Lock()
        self.reply_count = 0
        self._last_reply_raw = b""
        self._last_reply_mono = None
        self._reply_events = deque(maxlen=4000)  # drained by wall-hover / tools
        self._max_reply_gap_s = 0.0
        self._reply_payload_hist = {}
        # Actual UDP TX observability (not an ACK from the aircraft).
        self.tx_lock = threading.Lock()
        self.tx_seq = 0
        self.tx_log = dict(
            seq=0,
            t_mono=0.0,
            ok=False,
            roll=0,
            pitch=0,
            thr=0,
            yaw=0,
            overwritten=0,
            pkt_hex="",
            req_seq=0,
            req_t_mono=0.0,
        )
        self._req_seq = 0
        self._req_t_mono = 0.0
        self._last_tx_req_seq = 0
        self._overwritten_before_tx = 0
        self.stop = threading.Event()
        self._pinger_started = False
        self.app_mode = False
        if WIFI8K and APP_MODE_ON is not None and not VIDEO_RX_ACTIVE.is_set():
            try:
                self.sock.sendto(APP_MODE_ON, (IP, VIDEO_PORT))
                self.sock.sendto(CAM_SELECT, (IP, PORT))
                self.app_mode = True
            except OSError:
                pass
        threading.Thread(target=self._loop, daemon=True).start()
        self.ensure_ping_monitor()

    def select_camera(self, which=None):
        """which: 'front' | 'bottom' | None (use drone_config.CAMERA)."""
        which = which or CAMERA
        pkt = b"\x06\x01" if which != "bottom" else b"\x06\x02"
        try:
            self.sock.sendto(pkt, (IP, PORT))
            print(f"camera select: {which} ({pkt.hex(' ')})")
        except OSError as e:
            print(f"camera select failed: {e}")

    def note_stick_request(self):
        """Call after updating sticks so TX can detect overwrite-before-send."""
        with self.tx_lock:
            if self._req_seq > self._last_tx_req_seq:
                self._overwritten_before_tx += 1
            self._req_seq += 1
            self._req_t_mono = time.monotonic()

    def get_tx_snapshot(self):
        """Latest successful/attempted UDP stick send (not aircraft ACK / physical confirmation)."""
        with self.tx_lock:
            return dict(self.tx_log)

    def ensure_ping_monitor(self):
        """Idempotent: start ~1 Hz ICMP ping thread if not already running."""
        if getattr(self, "_pinger_started", False):
            return
        self._pinger_started = True
        if not hasattr(self, "ping_lock"):
            self.ping_lock = threading.Lock()
        if not hasattr(self, "ping_samples"):
            self.ping_samples = []
        if not hasattr(self, "ping_timeout_count"):
            self.ping_timeout_count = 0
        if not hasattr(self, "consecutive_ping_timeouts"):
            self.consecutive_ping_timeouts = 0
        if not hasattr(self, "ping_ok_mono"):
            self.ping_ok_mono = None
        threading.Thread(target=self._pinger, daemon=True, name="drone_pinger").start()

    def reset_link_stats(self):
        """Clear per-flight ping / reply aggregates (keeps last live ping_ms / reply)."""
        with self.ping_lock:
            self.ping_samples = []
            self.ping_timeout_count = 0
            self.consecutive_ping_timeouts = 0
        with self.reply_lock:
            self.reply_count = 0
            self._reply_events.clear()
            self._max_reply_gap_s = 0.0
            self._reply_payload_hist = {}
            # Keep last_reply / reply hex so CSV has a current value immediately.

    def get_link_snapshot(self, now_mono=None):
        """Latest ping / UDP-reply diagnostics for CSV (non-blocking)."""
        now = time.monotonic() if now_mono is None else float(now_mono)
        with self.ping_lock:
            ping_ms = self.ping_ms
            ping_ok = self.ping_ok_mono
            ping_timeout_count = int(self.ping_timeout_count)
            consecutive_ping_timeouts = int(self.consecutive_ping_timeouts)
        ping_age_ms = None if ping_ok is None else 1000.0 * max(0.0, now - float(ping_ok))
        with self.reply_lock:
            last_reply_wall = self.last_reply
            last_reply_hex = self.reply
            reply_count = int(self.reply_count)
            last_reply_mono = self._last_reply_mono
        if last_reply_mono is not None:
            reply_age_s = max(0.0, now - float(last_reply_mono))
        elif last_reply_wall:
            # Legacy wall-clock fallback.
            reply_age_s = max(0.0, time.time() - float(last_reply_wall))
        else:
            reply_age_s = None
        return dict(
            ping_ms=ping_ms,
            ping_age_ms=ping_age_ms,
            reply_age_s=reply_age_s,
            last_reply_hex=last_reply_hex or "",
            reply_count=reply_count,
            ping_timeout_count=ping_timeout_count,
            consecutive_ping_timeouts=consecutive_ping_timeouts,
        )

    def drain_reply_events(self):
        """Consume buffered UDP reply events (same socket path as TX)."""
        with self.reply_lock:
            ev = list(self._reply_events)
            self._reply_events.clear()
            return ev

    def wifi_flight_summary(self):
        """Aggregate ping / reply stats for JSON flight log."""
        with self.ping_lock:
            samples = list(self.ping_samples)
            timeouts = int(self.ping_timeout_count)
        with self.reply_lock:
            replies = int(self.reply_count)
            max_gap = float(self._max_reply_gap_s)
            hist = dict(self._reply_payload_hist)
        n_ping_attempts = len(samples) + timeouts
        def _pct(xs, p):
            if not xs:
                return None
            ys = sorted(xs)
            i = min(len(ys) - 1, max(0, int(round((p / 100.0) * (len(ys) - 1)))))
            return ys[i]
        return {
            "ping_count_ok": len(samples),
            "ping_timeout_count": timeouts,
            "ping_timeout_pct": (100.0 * timeouts / n_ping_attempts) if n_ping_attempts else None,
            "ping_min_ms": min(samples) if samples else None,
            "ping_median_ms": _pct(samples, 50),
            "ping_p95_ms": _pct(samples, 95),
            "ping_max_ms": max(samples) if samples else None,
            "udp_reply_count": replies,
            "udp_reply_max_gap_s": max_gap,
            "udp_reply_payload_histogram": hist,
        }

    def press(self, flag, secs):
        with self.lock:
            now, lead = time.time(), 0.0
            if GL and flag in (TAKEOFF, LAND):
                # GL has ONE takeoff/land toggle bit: a LAND on the ground would take off again, a second
                # TAKEOFF in the air would land. Send it only when it changes the state we believe in.
                want_air = flag == TAKEOFF
                if want_air == self.gl_air:
                    return
                self.gl_air = want_air
            if flag == CALIB:
                if self.active:          # calibrate only on the ground, from standby
                    return
                self.active, self.calibrating = True, True
                self.sticks.update(roll=128, pitch=128, thr=128, yaw=128)
            if flag == TAKEOFF and not self.active:
                # UFO: 1.5 s neutral first. WIFI_8K: unlock then high thr (see takeoff()).
                self.active, lead = True, (0.3 if WIFI8K else 1.5)
                if WIFI8K:
                    self.sticks.update(thr=TAKEOFF_THR)
            self.flag, self.flag_from, self.flag_until = flag, now + lead, now + lead + secs

    def takeoff(self, secs=None, thr=None):
        """WIFI_8K needs unlock + high absolute thr; UFO uses the takeoff flag alone."""
        secs = TAKEOFF_S if secs is None else float(secs)
        thr = TAKEOFF_THR if thr is None else int(thr)
        if WIFI8K:
            with self.lock:
                self.active = True
                self.sticks.update(roll=128, pitch=128, thr=thr, yaw=128)
            self.press(UNLOCK, 0.5)
            time.sleep(0.55)
            self.press(TAKEOFF, secs)
            def _settle():
                time.sleep(secs + 0.05)
                with self.lock:
                    if self.flag != EMERG:
                        self.sticks.update(thr=128)
            threading.Thread(target=_settle, daemon=True).start()
            return
        self.press(TAKEOFF, secs)

    def hold_land(self):
        """Keep sending the LAND flag with centered sticks. The TX thread repeats it until cleared."""
        with self.lock:
            self.land_hold = True
            self.active = True
            self.gl_air = False
            now = time.time()
            self.flag, self.flag_from, self.flag_until = LAND, now, now + 10.0
            self.sticks.update(roll=128, pitch=128, yaw=128, thr=128)

    def emergency(self):
        with self.lock:
            self.land_hold = False
            self.gl_air = False
            self.active = True
            self.flag, self.flag_from, self.flag_until = EMERG, time.time(), time.time() + 1.5
            self.sticks.update(roll=128, pitch=128, yaw=128, thr=0)
            self.motors_cut_t = time.time()

    def _loop(self):
        last_app = 0.0
        last_ka = 0.0
        while not self.stop.is_set():
            with self.lock:
                now = time.time()
                if self.land_hold:
                    self.active = True
                    self.gl_air = False
                    self.flag, self.flag_from, self.flag_until = LAND, now, now + 10.0
                    self.sticks.update(roll=128, pitch=128, yaw=128, thr=128)
                flag = self.flag if self.flag_from <= now < self.flag_until else 0
                if not flag and self.flag == CALIB and now >= self.flag_until and self.calibrating:
                    self.active, self.flag, self.calibrating = False, 0, False     # calibration done -> standby
                if not flag and self.flag == EMERG and now >= self.flag_until:      # emergency done -> back to standby, motors off
                    self.active, self.flag = False, 0
                    self.sticks.update(thr=128)
                xf = self.extra_flags if flag != EMERG else 0
                st = dict(self.sticks)
                if self.active:
                    pkt = ctl(**st, flags=flag | xf)
                else:
                    pkt = KEEPALIVE
            tx_ok = False
            try:
                if (
                    WIFI8K
                    and APP_MODE_ON is not None
                    and not VIDEO_RX_ACTIVE.is_set()
                    and now - last_app > 2
                ):
                    self.sock.sendto(APP_MODE_ON, (IP, VIDEO_PORT))
                    self.app_mode = True
                    last_app = now
                if self.active or not WIFI8K:
                    self.sock.sendto(pkt, (IP, PORT))
                    tx_ok = True
                    if not WIFI8K and now - last_ka > 1:
                        self.sock.sendto(b"\x01\x01", (IP, PORT))
                        last_ka = now
                else:
                    if now - last_ka > 0.79:
                        self.sock.sendto(KEEPALIVE, (IP, PORT))
                        tx_ok = True
                        last_ka = now
                    else:
                        tx_ok = True
                        pkt = KEEPALIVE
                if WIFI8K and tx_ok:
                    self.last_reply = time.time()
                    if not self.reply:
                        self.reply = "tx-ok"
            except OSError:
                tx_ok = False
            self.sent = pkt
            with self.tx_lock:
                self.tx_seq += 1
                # Stick changed after packet build, or a newer request superseded an older one.
                overwritten = 0
                with self.lock:
                    if self.active and (
                        self.sticks.get("roll") != st.get("roll")
                        or self.sticks.get("pitch") != st.get("pitch")
                        or self.sticks.get("thr") != st.get("thr")
                        or self.sticks.get("yaw") != st.get("yaw")
                    ):
                        overwritten = 1
                if self._req_seq > self._last_tx_req_seq + 1:
                    overwritten = 1
                self._last_tx_req_seq = self._req_seq
                self.tx_log = dict(
                    seq=self.tx_seq,
                    t_mono=time.monotonic(),
                    ok=tx_ok,
                    roll=int(st.get("roll", 128)) - 128,
                    pitch=int(st.get("pitch", 128)) - 128,
                    thr=int(st.get("thr", 128)) - 128,
                    yaw=int(st.get("yaw", 128)) - 128,
                    overwritten=overwritten,
                    overwritten_total=self._overwritten_before_tx,
                    pkt_hex=pkt.hex(" "),
                    req_seq=self._req_seq,
                    req_t_mono=self._req_t_mono,
                )
            try:
                d, _ = self.sock.recvfrom(64)
                now_mono = time.monotonic()
                hx = d.hex(" ")
                with self.reply_lock:
                    changed = d != self._last_reply_raw
                    gap = None
                    if self._last_reply_mono is not None:
                        gap = max(0.0, now_mono - float(self._last_reply_mono))
                        self._max_reply_gap_s = max(self._max_reply_gap_s, gap)
                    self.last_reply, self.reply = time.time(), hx
                    self._last_reply_mono = now_mono
                    self._last_reply_raw = d
                    self.reply_count += 1
                    self._reply_payload_hist[hx] = self._reply_payload_hist.get(hx, 0) + 1
                    self._reply_events.append(
                        dict(
                            t_mono=now_mono,
                            hex=hx,
                            length=len(d),
                            gap_s=gap,
                            changed=bool(changed),
                        )
                    )
            except (socket.timeout, OSError):
                pass
            time.sleep(SEND_PERIOD)

    def _pinger(self):
        """~1 Hz ICMP ping. Never blocks the control TX loop. Keeps last successful ping_ms."""
        is_win = os.name == "nt"
        while not self.stop.is_set():
            ms = None
            try:
                if is_win:
                    out = subprocess.run(
                        ["ping", "-n", "1", "-w", "800", IP],
                        capture_output=True,
                        text=True,
                        creationflags=0x08000000,
                        timeout=2.0,
                    ).stdout
                else:
                    out = subprocess.run(
                        ["ping", "-c", "1", "-W", "1", IP],
                        capture_output=True,
                        text=True,
                        timeout=2.0,
                    ).stdout
                for tok in out.replace("<", "=").replace(",", " ").split():
                    low = tok.lower()
                    if (low.startswith("time=") or tok.startswith("זמן=")) and (
                        low.endswith("ms") or tok.endswith("ms")
                    ):
                        try:
                            raw = tok.split("=")[1]
                            if raw.endswith("ms"):
                                raw = raw[:-2]
                            ms = int(round(float(raw)))
                        except ValueError:
                            pass
            except (OSError, subprocess.TimeoutExpired):
                ms = None
            with self.ping_lock:
                if ms is None:
                    self.ping_timeout_count += 1
                    self.consecutive_ping_timeouts += 1
                    # Keep self.ping_ms as last success; age exposes staleness.
                else:
                    self.ping_ms = ms
                    self.ping_ok_mono = time.monotonic()
                    self.consecutive_ping_timeouts = 0
                    self.ping_samples.append(ms)
                    if len(self.ping_samples) > 3600:
                        self.ping_samples = self.ping_samples[-1800:]
            # Pace ~1 Hz including ping duration.
            time.sleep(1)

    def land_keep_alive(self):
        """Land / cut throttle without shutting down the shared sender thread (console)."""
        self.press(LAND, 1.0); time.sleep(1.0)
        with self.lock:
            self.sticks.update(roll=128, pitch=128, yaw=128, thr=0)
        time.sleep(2.5)
        self.emergency(); time.sleep(1.6)

    def land_and_stop(self):
        """Used on quit: land, throttle 0, then motors off."""
        with self.lock:
            self.sticks.update(roll=128, pitch=128, yaw=128, thr=128)
        self.press(LAND, 1.0); time.sleep(1.0)
        with self.lock:
            self.sticks.update(roll=128, pitch=128, yaw=128, thr=0)
        time.sleep(2.5)
        self.emergency(); time.sleep(1.6)
        self.stop.set()
        try:
            if WIFI8K and APP_MODE_OFF is not None:
                self.sock.sendto(APP_MODE_OFF, (IP, VIDEO_PORT))
            else:
                self.sock.sendto(b"\x08\x01", (IP, PORT))
        except OSError:
            pass


class CameraSnapshot:
    """One decoded RTSP frame: id + monotonic decode time + image (acquisition thread only)."""

    __slots__ = (
        "frame_id",
        "decode_t",
        "image",
        "read_duration_ms",
        "interframe_ms",
    )

    def __init__(self, frame_id, decode_t, image, read_duration_ms, interframe_ms):
        self.frame_id = int(frame_id)
        self.decode_t = float(decode_t)
        self.image = image
        self.read_duration_ms = float(read_duration_ms)
        self.interframe_ms = float(interframe_ms)


class Video:
    """Continuous RTSP reader. No artificial sleep between successful reads.

    Publishes the newest frame only (latest-wins). Web preview / relay sleeps are
    independent consumers and must never gate this loop.
    """

    def __init__(self):
        self.frame, self.fps, self.stop = None, 0.0, threading.Event()
        self._lock = threading.Lock()
        self._latest = None  # CameraSnapshot
        self._frame_id = 0
        self._last_decode_t = None
        self._consumed_id = 0
        self.frames_decoded = 0
        self.frames_overwritten = 0
        self._interframe_ms = deque(maxlen=120)
        self._read_ms = deque(maxlen=120)
        self.decoded_size = None  # (w, h) straight out of cv2.imdecode
        self.oriented_size = None  # (w, h) after VIDEO_ROTATE
        self.native_sample_path = None
        self.video_rx_timeouts = 0  # recv gaps > VIDEO_RX_TIMEOUT_S (42 76 re-sent each time)
        self._mjpeg = None
        if WIFI8K:
            self._mjpeg = Wifi8kMjpegAssembler(
                strict=VIDEO_STRICT,
                save_dir=VIDEO_SAVE_JPEG or None,
                save_max=VIDEO_SAVE_JPEG_MAX,
            )
        threading.Thread(target=self._loop, daemon=True, name="ufo_video").start()

    def latest_snapshot(self):
        with self._lock:
            return self._latest

    def take_if_newer(self, last_id=0):
        """Return latest snapshot if frame_id > last_id; mark it consumed for overwrite stats."""
        with self._lock:
            snap = self._latest
            if snap is None or snap.frame_id <= int(last_id):
                return None
            self._consumed_id = max(self._consumed_id, snap.frame_id)
            return snap

    def camera_stats(self):
        with self._lock:
            intervals = list(self._interframe_ms)
            reads = list(self._read_ms)
            fps = float(self.fps)
            decoded = int(self.frames_decoded)
            overwritten = int(self.frames_overwritten)
            latest = self._latest
        def _pct(xs, p):
            if not xs:
                return None
            ys = sorted(xs)
            i = min(len(ys) - 1, max(0, int(round((p / 100.0) * (len(ys) - 1)))))
            return ys[i]
        below_50 = (
            100.0 * sum(1 for v in intervals if v < 50.0) / len(intervals) if intervals else None
        )
        above_100 = (
            100.0 * sum(1 for v in intervals if v > 100.0) / len(intervals) if intervals else None
        )
        out = {
            "camera_fps_rolling": fps,
            "camera_frames_decoded": decoded,
            "camera_frames_overwritten": overwritten,
            "camera_interframe_ms_median": _pct(intervals, 50),
            "camera_interframe_ms_p95": _pct(intervals, 95),
            "camera_interframe_ms_max": max(intervals) if intervals else None,
            "camera_interframe_pct_below_50ms": below_50,
            "camera_interframe_pct_above_100ms": above_100,
            "camera_read_duration_ms_median": _pct(reads, 50),
            "camera_latest_frame_id": None if latest is None else int(latest.frame_id),
            "camera_latest_decode_t": None if latest is None else float(latest.decode_t),
        }
        out["camera_decoded_size"] = self.decoded_size
        out["camera_oriented_size"] = self.oriented_size
        out["camera_video_rotate"] = VIDEO_ROTATE
        out["camera_native_sample"] = self.native_sample_path
        out["camera_video_rx_timeouts"] = self.video_rx_timeouts
        if self._mjpeg is not None:
            out.update(self._mjpeg.stats())
        return out

    def save_native_sample(self, out_dir):
        """Copy of the first incoming JPEG, byte-for-byte, into out_dir (None if no frame yet)."""
        if self._mjpeg is None:
            return None
        return self._mjpeg.save_native_sample(out_dir)

    def _save_native_once(self, asm):
        out_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "flights", "native_incoming"
        )
        try:
            self.native_sample_path = asm.save_native_sample(
                out_dir, stem=time.strftime("%Y%m%d-%H%M%S")
            )
            print(f"video: original incoming JPEG saved: {self.native_sample_path}")
        except OSError as e:
            print(f"video: native sample save failed: {e!r}")

    def _publish(self, image, decode_t, read_duration_ms, interframe_ms):
        with self._lock:
            if self._latest is not None and self._latest.frame_id > self._consumed_id:
                self.frames_overwritten += 1
            self._frame_id += 1
            snap = CameraSnapshot(
                self._frame_id, decode_t, image, read_duration_ms, interframe_ms
            )
            self._latest = snap
            self.frame = image  # compat for console preview / legacy readers
            self.frames_decoded += 1
            if interframe_ms == interframe_ms and interframe_ms > 0:
                self._interframe_ms.append(float(interframe_ms))
            self._read_ms.append(float(read_duration_ms))
            return snap

    def _loop(self):
        if WIFI8K:
            self._loop_wifi8k_mjpeg()
        else:
            self._loop_ufo_rtsp()

    def _orient(self, image):
        rot = VIDEO_ROTATE % 360
        if rot == 90:
            return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        if rot == 180:
            return cv2.rotate(image, cv2.ROTATE_180)
        if rot == 270:
            return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return image

    def _loop_wifi8k_mjpeg(self):
        """MJPEG over UDP VIDEO_PORT; app-mode 42 76 + camera select on control port.

        Fragments use an 8-byte header + optional 5-byte EOF trailer (see wifi8k_mjpeg).
        Latest-frame only — no reorder queue / no added latency.
        """
        asm = self._mjpeg or Wifi8kMjpegAssembler(strict=VIDEO_STRICT)
        self._mjpeg = asm
        logged_size = False
        stats_t = time.time()
        VIDEO_RX_ACTIVE.set()
        try:
            self._wifi8k_rx(asm, logged_size, stats_t)
        finally:
            VIDEO_RX_ACTIVE.clear()

    def _wifi8k_rx(self, asm, logged_size, stats_t):
        while not self.stop.is_set():
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.settimeout(VIDEO_RX_TIMEOUT_S)
            ctl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            n, t0 = 0, time.time()
            try:
                sock.sendto(APP_MODE_ON, (IP, VIDEO_PORT))
                try:
                    ctl.sendto(CAM_SELECT, (IP, PORT))
                except OSError:
                    pass
                while not self.stop.is_set():
                    t_read0 = time.monotonic()
                    try:
                        chunk, _ = sock.recvfrom(65535)
                    except (socket.timeout, OSError):
                        self.video_rx_timeouts += 1
                        try:
                            sock.sendto(APP_MODE_ON, (IP, VIDEO_PORT))
                            ctl.sendto(CAM_SELECT, (IP, PORT))
                        except OSError:
                            pass
                        continue
                    t_read1 = time.monotonic()
                    assembled = asm.push(chunk)
                    if assembled is None:
                        continue
                    image = cv2.imdecode(
                        np.frombuffer(assembled.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR
                    )
                    image_ok = image is not None
                    if not asm.note_decode(assembled, image_ok):
                        continue
                    dh, dw = image.shape[:2]
                    image = self._orient(image)
                    oh, ow = image.shape[:2]
                    self.decoded_size = (dw, dh)
                    self.oriented_size = (ow, oh)
                    if not logged_size:
                        sof = asm.native_last or {}
                        print(
                            f"video: jpeg_sof={sof.get('width')}x{sof.get('height')} "
                            f"q~{sof.get('quality_est')} {sof.get('sampling')}  "
                            f"decoded={dw}x{dh}  after_rotate={ow}x{oh}  "
                            f"camera={CAMERA} cam_select={CAM_SELECT.hex() if CAM_SELECT else '-'}  "
                            f"rotate={VIDEO_ROTATE}  strict={asm.strict}  "
                            f"hdr_byte7={asm.header_byte7}"
                        )
                        self._save_native_once(asm)
                        logged_size = True
                    decode_t = t_read1
                    inter = 0.0
                    if self._last_decode_t is not None:
                        inter = 1000.0 * max(0.0, decode_t - self._last_decode_t)
                    self._last_decode_t = decode_t
                    self._publish(
                        image,
                        decode_t,
                        1000.0 * max(0.0, t_read1 - t_read0),
                        inter,
                    )
                    n += 1
                    if time.time() - t0 > 1:
                        self.fps, n, t0 = n / (time.time() - t0), 0, time.time()
                    if time.time() - stats_t >= 2.0:
                        s = asm.stats()
                        print(
                            "mjpeg: "
                            f"pkts={s['mjpeg_pkts_rx']} miss={s['mjpeg_pkts_missing']} "
                            f"ooo={s['mjpeg_pkts_ooo']} dup={s['mjpeg_pkts_dup']} "
                            f"ok={s['mjpeg_frames_complete']} bad={s['mjpeg_frames_incomplete']} "
                            f"silent_corrupt={s['mjpeg_jpeg_silent_corrupt']} "
                            f"strict_drop={s['mjpeg_frames_discarded_strict']} "
                            f"bytes_p50={s['mjpeg_frame_bytes_p50']} "
                            f"valid_fps={s['mjpeg_valid_fps']}"
                        )
                        stats_t = time.time()
            finally:
                sock.close()
                ctl.close()
            time.sleep(0.3)

    def _loop_ufo_rtsp(self):
        while not self.stop.is_set():
            cap = cv2.VideoCapture(RTSP, cv2.CAP_FFMPEG)
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            n, t0 = 0, time.time()
            while cap.isOpened() and not self.stop.is_set():
                t_read0 = time.monotonic()
                ok, f = cap.read()
                t_read1 = time.monotonic()
                if not ok:
                    break
                image = self._orient(f)
                decode_t = t_read1
                inter = 0.0
                if self._last_decode_t is not None:
                    inter = 1000.0 * max(0.0, decode_t - self._last_decode_t)
                self._last_decode_t = decode_t
                self._publish(
                    image,
                    decode_t,
                    1000.0 * max(0.0, t_read1 - t_read0),
                    inter,
                )
                n += 1
                if time.time() - t0 > 1:
                    self.fps, n, t0 = n / (time.time() - t0), 0, time.time()
            cap.release()
            time.sleep(0.5)


def main():
    pygame.init()
    W, H = 720, 820
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Drone flight (WIFI-UFO): T takeoff, L land, SPACE STOP, ESC quit")
    font, big = pygame.font.SysFont("consolas", 18), pygame.font.SysFont("consolas", 34, bold=True)
    drone, video = Drone(), Video()
    import sys as _s
    late_flag = 0
    if "--holdflag-after" in _s.argv:   # 0x40 from the start blocked the takeoff (props did not spin, 204304):
        late_flag = int(_s.argv[_s.argv.index("--holdflag-after") + 1], 0)   # set it only once airborne
    if "--holdflag" in _s.argv:
        drone.extra_flags = int(_s.argv[_s.argv.index("--holdflag") + 1], 0)
        print(f"holding flag bits 0x{drone.extra_flags:02x} in every stick packet")
    amount, rot = 1, 0
    rec_dir, writer, logf, logw = None, None, None, None
    t_start = time.time()

    def start_rec():
        nonlocal rec_dir, writer, logf, logw
        rec_dir = os.path.join(HERE, "flights", time.strftime("%Y%m%d-%H%M%S"))
        os.makedirs(rec_dir, exist_ok=True)
        writer = cv2.VideoWriter(os.path.join(rec_dir, "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (W, 640))
        logf = open(os.path.join(rec_dir, "log.csv"), "w", newline="", encoding="utf-8")
        logw = csv.writer(logf)
        logw.writerow(["t", "mode", "roll", "pitch", "throttle", "yaw", "flag", "packet", "reply_age_s", "ping_ms", "video_fps",
                       "hold", "img_tx", "img_ty", "img_scale", "img_inliers", "img_vx", "img_vy", "relocks", "corr_roll", "corr_pitch", "corr_thr", "trim_roll", "trim_pitch", "img_rot_deg"])

    def stop_rec():
        nonlocal writer, logf
        if writer: writer.release(); writer = None
        if logf: logf.close(); logf = None

    start_rec()
    # --auto N: scripted hover shown live: 3 s standby -> TAKEOFF -> hover N s -> LAND -> throttle 0 -> STOP.
    # SPACE (stop) / L (land) / ESC still work and cancel the script.
    import sys
    auto = float(sys.argv[sys.argv.index("--auto") + 1]) if "--auto" in sys.argv else None
    if "--calibrate" in sys.argv:   # gyro calibration, then quit
        plan_cal = True
    else:
        plan_cal = False
    plan = []
    if auto:
        t = time.time() + 3
        u = t + 1.5 + TAKEOFF_S + auto     # takeoff = 1.5 s neutral sticks + takeoff flag, then hover
        h = t + 1.5 + TAKEOFF_S
        # no fixed throttle brake: below 128 means "descend" to this drone, and a brake right after takeoff kept it
        # on the floor with the props spinning (20261129-182015, -182105). The vision hold cuts throttle only when it
        # SEES a climb (stronger vertical gains, see VisionHold(kp_y, kv_y)).
        plan = [(t, "takeoff"), (h, "hold"), (u, "land"), (u + 1.0, "thr0"), (u + 3.5, "stop"), (u + 6.0, "quit")]
    import json
    cam = "down" if "--down" in sys.argv else "front"     # --down: the lens is tilted to the floor
    # one trim file per camera: the down flights saved a pitch trim of -25 that the next front flight then used
    trim_path = os.path.join(HERE, "trim.json" if cam == "front" else "trim_down.json")
    try:
        trim0 = tuple(json.load(open(trim_path))["trim"])
    except Exception:
        trim0 = (0.0, 0.0)
    if cam == "down" and not os.path.exists(trim_path):
        trim0 = (0.0, -6.0)         # down camera: start leaning slightly BACK (away from the dresser ahead, Ori)
    ht_path = os.path.join(HERE, "handtest.json")
    yaw_sign = 0
    try:
        ht = json.load(open(ht_path))
        if ht.get("camera") == cam and ht.get("all_pass"):
            yaw_sign = ht.get("yaw_sign", 0)
    except Exception:
        ht = None
    vh, hold_on, corr = VisionHold(kp_y=1.0, kv_y=0.35, trim=trim0, camera=cam,
                                   k_yaw=0.8 if yaw_sign else 0.0, yaw_sign=yaw_sign), False, (0, 0, 0)
    if cam == "down":
        print("down camera; hand test passed:", bool(ht and ht.get("camera") == "down" and ht.get("all_pass")),
              "yaw_sign:", yaw_sign)
    print("starting trim (roll, pitch):", trim0)
    last_frame, last_frame_t = None, time.time()
    th = TargetHold() if "--yellow" in sys.argv else None
    tv_frame = None
    # Ori asked to try the motors reversed (maybe the camera looks out of the back): roll/pitch flipped for the drone.
    # TESTED 20261129-194048: flipped, the TV grew x1.51 in 1 s (it flew at the TV even faster) -> the camera IS on
    # the front and the original signs were right; the drone just leans forward strongly. Flip only with --cam-back.
    CAM_ON_BACK = "--cam-back" in sys.argv
    dc = (0, 0, 0)     # stay over the yellow mark (down camera)
    tcorr = None
    # --tv: YOLO looks for the TV. No TV in the picture -> no takeoff. In the hover: the TV must not grow (= we got
    # closer): it pushes back in proportion, lands if it grew 35 %, and lands if the TV is lost for 2 s.
    tvc = None
    if "--tv" in sys.argv:
        from tv_check import TVCheck
        tvc = TVCheck()
    tv_last, tv_seen_t, tv_w0, tv_ratio = None, 0.0, None, 1.0
    if tvc is not None:
        # it lunges at the TV/dresser every flight: start leaning back hard, before any feedback
        if "--selfhold" not in sys.argv:
            vh.trim[1] = min(vh.trim[1], -50.0)
        if "--rollright" in sys.argv:          # it drifted a little left (Ori)
            vh.trim[0] = max(vh.trim[0], float(sys.argv[sys.argv.index("--rollright") + 1]))     # -30 was better but it still lunged (Ori: more back)
        vh.trim_limit = 60
    fence_on = False
    thr_bias = 0
    pulses, last_pulse = 0, 0.0
    hold_xy_only = False
    if "--hop" in sys.argv:
        # the very first flight (ufo_hop.py, 17:17) that went up ~1 s and came down low: 1.5 s neutral sticks,
        # TAKEOFF 1 s, neutral 0.5 s, LAND 1 s, throttle 0 for 3 s, STOP
        t = time.time() + 3
        # + vision hold for drift only (roll + pitch, not throttle: the long LAND already keeps it low; it drifted
        #   right into the cabinet in 20261129-183608 without it)
        plan = [(t, "takeoff1"), (t + 1.5 + 1.0 + 0.5, "land"), (t + 3.3, "hold_xy"), (t + 4.0, "thr0"),
                (t + 7.0, "hold_off"), (t + 7.0, "stop"), (t + 9.0, "quit")]
    if "--hophover" in sys.argv:
        # like --hop (takeoff 1 s + LAND 1 s keeps it low), but then HOVER N s with the hold on all axes instead of
        # cutting the throttle: stay over the spot where the hold locked (the centre of the rug)
        n = float(sys.argv[sys.argv.index("--hophover") + 1])
        t = time.time() + 3
        e = t + 4.0 + n
        # the fence (and the odometry it reads) starts 1 s after the hold, once the takeoff lurch is over: in
        # 20261129-192502 the lurch alone (170 px) tripped it
        up = float(sys.argv[sys.argv.index("--up") + 1]) if "--up" in sys.argv else 0.0   # Ori: higher
        # LAND 1 s right after the takeoff kept it low but it then sat down after ~1 s (Ori: "flew for a second, stayed
        # on the sofa"); --landpulse S shortens it so it only stops the climb and keeps flying
        lp = float(sys.argv[sys.argv.index("--landpulse") + 1]) if "--landpulse" in sys.argv else 1.0
        if lp > 0:
            plan = [(t, "takeoff1"), (t + 3.0, f"landp:{lp}"), (t + 3.3, "hold_xy"), (t + 4.3, "fence_on")]
        else:
            # any LAND pulse latches a full landing (0.5 s also sat it down, 20261129-200053). --landpulse 0: no LAND;
            # instead a throttle brake once it is airborne (the takeoff flag ends at t+2.5, it lifts ~t+2.9)
            plan = [(t, "takeoff1"), (t + 2.7, "brake"), (t + 3.0, "hold_xy"), (t + 4.5, "brake_off"),
                    (t + 4.3, "fence_on")]
        if up:
            plan += [(t + 4.3, "climb"), (t + 4.3 + up, "climb_off")]
        plan += [(e, "land"), (e + 1.0, "thr0"),
                (e + 1.0, "hold_off"), (e + 3.5, "stop"), (e + 6.0, "quit")]
    if "--manualtakeoff" in sys.argv:
        # Ori: take off WITHOUT the drone's takeoff program and control it from the start. Try to arm with the
        # protocol's UNLOCK flag (0x20, unverified) at throttle 0, then lift with the throttle stick only:
        # climb 170 for --climb S, then 128 (hold) with the vision hold, then land.
        n = float(sys.argv[sys.argv.index("--manualtakeoff") + 1])
        cl = float(sys.argv[sys.argv.index("--climb") + 1]) if "--climb" in sys.argv else 0.8
        t = time.time() + 3
        plan = [(t, "unlock"), (t + 2.5, "thr_climb"), (t + 2.5 + cl, "thr_hold"), (t + 2.6 + cl, "hold_xy"),
                (t + 3.6 + cl, "fence_on"), (t + 3.6 + cl + n, "land"), (t + 4.6 + cl + n, "thr0"),
                (t + 4.6 + cl + n, "hold_off"), (t + 7.0 + cl + n, "stop"), (t + 9.0 + cl + n, "quit")]
    ARM_COMBOS = [("1 inner corners", dict(thr=0, yaw=255, pitch=1, roll=1)),
                  ("2 outer corners", dict(thr=0, yaw=1, pitch=1, roll=255)),
                  ("3 both down-left", dict(thr=0, yaw=1, pitch=1, roll=1)),
                  ("4 both down-right", dict(thr=0, yaw=255, pitch=1, roll=255))]
    arm_stick = None
    if "--armtest" in sys.argv:
        # which stick combination starts the motors? (the UNLOCK flag did not). Each combo 2 s, then 2 s neutral at
        # throttle 0; Ori watches the propellers. Ends with an emergency stop.
        t = time.time() + 3
        for i in range(len(ARM_COMBOS)):
            plan += [(t, f"arm:{i}"), (t + 2.0, "arm_off")]
            t += 4.0
        plan += [(t, "stop"), (t + 2.5, "quit")]
    self_hold = "--selfhold" in sys.argv
    # the remote keeps its own trims; over WiFi there are none. In self-hold it turned right right after takeoff
    # (20261129-203455): --yawtrim N adds a fixed yaw offset (negative = turn left)
    yaw_trim = int(sys.argv[sys.argv.index("--yawtrim") + 1]) if "--yawtrim" in sys.argv else 0
    if self_hold:
        # Ori: flown by hand with its remote it is very stable: it holds itself with its belly camera (optical flow).
        # Our corrections (trim -50, saturated sticks) fought that. So: takeoff like the remote (1 s), then NEUTRAL
        # sticks only; the computer just watches the TV (land if it grows 15 %, shrinks to 75 % or is lost).
        n = float(sys.argv[sys.argv.index("--selfhold") + 1])
        t = time.time() + 3
        plan = [(t, "takeoff1"), (t + 3.2, "watch_on"), (t + 3.2 + n, "land"), (t + 4.2 + n, "thr0"),
                (t + 6.7 + n, "stop"), (t + 9.0 + n, "quit")]
    HT_STEPS = [("forward", "move it FORWARD ~20 cm"), ("right", "move it RIGHT ~20 cm"),
                ("up", "LIFT it UP ~20 cm"), ("turn", "TURN it RIGHT (clockwise from above) ~30 deg")]
    ht_prompt, ht_res = "", {}
    if "--handtest" in sys.argv:
        # guided, motors OFF (standby sends only 08 01). Each step: 4 s hold still at the start pose, then 3 s move.
        t = time.time() + 3
        for i in range(len(HT_STEPS)):
            plan += [(t, f"ht_ready:{i}"), (t + 4, f"ht_go:{i}"), (t + 7, f"ht_end:{i}")]
            t += 7.5
        plan += [(t, "ht_verdict"), (t + 12, "quit")]
    if plan_cal:
        t = time.time() + 2
        plan = [(t, "calib"), (t + 4.0, "quit")]
    clock, running = pygame.time.Clock(), True
    while running:
        while plan and time.time() >= plan[0][0]:
            _, step = plan.pop(0)
            if step in ("unlock",) and tvc is not None and time.time() - tv_seen_t > 1.0:
                print("ABORT: the TV is not in the picture -> no takeoff"); plan.clear(); running = False; break
            if step.startswith("takeoff") and tvc is not None and time.time() - tv_seen_t > 1.0:
                print("ABORT: the TV is not in the picture -> no takeoff"); plan.clear(); running = False; break
            if step.startswith("takeoff") and (not drone.last_reply or time.time() - drone.last_reply > 2):
                # no answer from the drone (PC not on its WiFi, drone off): do not run a flight script blind
                print("ABORT: no reply from the drone before takeoff"); plan.clear(); running = False; break
            if step == "calib": drone.press(CALIB, 2.0)
            elif step == "takeoff": drone.takeoff(TAKEOFF_S)
            elif step == "takeoff1": drone.takeoff(1.0)
            elif step == "unlock":
                with drone.lock:
                    drone.active = True                       # stick packets, neutral, throttle 0
                drone.press(UNLOCK, 1.0); thr_bias = -128
            elif step.startswith("arm:"):
                i = int(step.split(":")[1]); arm_stick = ARM_COMBOS[i][1]
                with drone.lock: drone.active = True
                ht_prompt = f"ARM TEST {ARM_COMBOS[i][0]}: props spinning?"; print(ht_prompt, time.strftime("%H:%M:%S"))
            elif step == "arm_off":
                arm_stick = dict(thr=0, yaw=128, pitch=128, roll=128); ht_prompt = "neutral, throttle 0"
            elif step == "thr_climb": thr_bias = 42          # 128 + 42 = 170: climb
            elif step == "thr_hold": thr_bias = 0
            elif step == "hold": hold_on = vh.set_ref(video.frame) if video.frame is not None else False
            elif step == "brake": thr_bias = -int(sys.argv[sys.argv.index("--brake") + 1]) if "--brake" in sys.argv else -45
            elif step == "brake_off": thr_bias = 0
            elif step.startswith("landp:"): drone.press(LAND, float(step.split(":")[1]))
            elif step == "land" and ("--hop" in sys.argv or "--hophover" in sys.argv): drone.press(LAND, 1.0)
            elif step == "land": hold_on = False; thr_bias = 0; drone.extra_flags = 0; drone.press(LAND, 1.0)
            elif step == "hold_xy":
                hold_xy_only = cam != "down"     # down camera: height from the floor's size, so throttle too
                hold_on = vh.set_ref(video.frame) if video.frame is not None else False
            elif step == "hold_off": hold_on = False
            elif step == "fence_on": vh.odo[:] = 0; fence_on = True
            elif step == "watch_on":       # self-hold: no corrections; only the TV watch
                hold_on, fence_on, hold_xy_only = True, True, True
                if late_flag:
                    drone.extra_flags = late_flag; print(f"airborne: holding flag 0x{late_flag:02x}")
            elif step == "climb": thr_bias = 30
            elif step == "climb_off": thr_bias = 0; tv_w0 = None     # new height: keep the TV size from here
            elif step.startswith("ht_ready"):
                i = int(step.split(":")[1])
                ht_prompt = f"{i + 1}/{len(HT_STEPS)}  hold it STILL at the start...  next: {HT_STEPS[i][1]}"
            elif step.startswith("ht_go"):
                i = int(step.split(":")[1])
                hold_on = vh.set_ref(video.frame) if video.frame is not None else False
                ht_prompt = f"{i + 1}/{len(HT_STEPS)}  NOW: {HT_STEPS[i][1]}"
            elif step.startswith("ht_end"):
                i = int(step.split(":")[1])
                m = dict(vh.last)
                ht_res[HT_STEPS[i][0]] = {k: round(float(m.get(k, 0)), 3) for k in ("tx", "ty", "s", "ang", "n")}
                ht_res[HT_STEPS[i][0]]["ok"] = bool(m.get("ok"))
                hold_on = False
                ht_prompt = "back to the start pose"
            elif step == "ht_verdict":
                r = ht_res
                if cam == "down":   # top of the picture = ahead of the drone
                    checks = {"forward": r["forward"]["ty"] > 8, "right": r["right"]["tx"] < -8,
                              "up": r["up"]["s"] < 0.97, "turn": abs(r["turn"]["ang"]) > 5}
                else:
                    checks = {"forward": r["forward"]["s"] > 1.03, "right": r["right"]["tx"] < -8,
                              "up": r["up"]["ty"] > 8, "turn": abs(r["turn"]["tx"]) > 8}
                yaw_sign_new = (-1 if r["turn"]["ang"] > 0 else 1) if checks["turn"] else 0
                out = {"camera": cam, "when": time.strftime("%Y-%m-%d %H:%M"), "results": r, "checks": checks,
                       "all_pass": all(checks.values()), "yaw_sign": yaw_sign_new}
                json.dump(out, open(ht_path, "w"), indent=1)
                ht_prompt = ("HAND TEST " + ("PASSED" if out["all_pass"] else "FAILED") + ": " +
                             "  ".join(f"{k} {'OK' if v else 'X'}" for k, v in checks.items()))
                print(json.dumps(out, indent=1))
            elif step == "thr0":
                with drone.lock: drone.sticks.update(roll=128, pitch=128, yaw=128, thr=0)
            elif step == "stop": drone.emergency()
            elif step == "quit": running = False
        auto_thr0 = any(s in ("stop", "quit") for _, s in plan) and not any(s == "thr0" for _, s in plan)
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                k = e.key
                if k in (pygame.K_SPACE, pygame.K_l, pygame.K_ESCAPE):
                    plan.clear()            # the pilot takes over from the script
                    hold_on, thr_bias = False, 0
                if k == pygame.K_SPACE:
                    drone.emergency()
                elif k == pygame.K_t:
                    drone.takeoff(TAKEOFF_S)
                elif k == pygame.K_l:
                    drone.press(LAND, 1.0)
                elif k == pygame.K_ESCAPE:
                    running = False
                elif k in (pygame.K_1, pygame.K_2, pygame.K_3):
                    amount = int(pygame.key.name(k))
                elif k == pygame.K_r:
                    rot = (rot + 1) % 4
                elif k == pygame.K_c:      # gyro calibration: drone flat on the floor, motors off
                    drone.press(CALIB, 2.0)
                elif k == pygame.K_h:      # vision hold: keep the picture where it is now
                    hold_on = (not hold_on) and video.frame is not None and vh.set_ref(video.frame)
                elif k == pygame.K_v:
                    stop_rec() if writer else start_rec()

        keys = pygame.key.get_pressed()
        a = AMOUNTS[amount]
        now_t = time.time()
        if hold_on and video.frame is not None and video.frame is not last_frame:   # once per new camera frame
            corr = vh.correction(video.frame, now_t - last_frame_t)[0]
            if th is not None:
                tcorr = th.correction(video.frame, now_t - last_frame_t)
                if tcorr is not None:          # the yellow mark wins for roll/pitch; height still from the hold
                    corr = (tcorr[0], tcorr[1], corr[2])
            last_frame, last_frame_t = video.frame, now_t
        if tvc is not None and video.frame is not None and video.frame is not tv_frame:
            tv_frame = video.frame
            tv_last = tvc.check(tv_frame)
            if tv_last[0]:
                tv_seen_t = time.time()
                if hold_on and tv_w0 is None:
                    tv_w0 = tv_last[3][2]            # TV width when the hold started = the distance to keep
                if tv_w0:
                    tv_ratio = tv_last[3][2] / tv_w0
        # the camera looks out of the drone's BACK: every "pitch back" in camera terms flew it forward into the
        # dresser (Ori: "reverse it with the motors"). The hold works in camera terms; flip roll and pitch for the
        # drone (front camera only; the tilted-down camera has the same mount -> flip too).
        dc = corr if (hold_on and not self_hold) else (0, 0, 0)   # self-hold: the drone steers itself
        if tvc is not None and hold_on and tv_w0:
            # Ori: "it starts fairly straight, then picks up speed toward the dresser -> make it go back". As soon as
            # the TV grows (or the picture zooms in), pull back HARD, well past the hold's normal limit.
            approaching = tv_ratio > 1.04 or vh.last.get("vs", 0) > 0.08
            back = 0 if self_hold else -int(min(100, max(0.0, (tv_ratio - 1.0) * 500)))
            if approaching and not self_hold:
                back = min(back, -70)
            dc = (dc[0], max(-120, min(dc[1], 0) + back) if back else dc[1], dc[2])
            lost = time.time() - tv_seen_t > 2.0
            # also land if it backs off a lot (TV shrank to 75 %): with the strong back lean and a level takeoff it may
            # fly backward instead
            if (tv_ratio > 1.15 or tv_ratio < 0.75 or lost) and plan and fence_on:
                print(f"TV FENCE: {'TV lost' if lost else f'TV grew x{tv_ratio:.2f}'} -> land")
                plan.clear(); hold_on = fence_on = False
                tl = time.time(); drone.press(LAND, 1.0)
                plan = [(tl + 1.0, "thr0"), (tl + 3.5, "stop"), (tl + 6.0, "quit")]
        if not hold_on:
            corr = (0, 0, 0)
        if hold_on and CAM_ON_BACK:
            dc = (-dc[0], -dc[1], dc[2])
        # fence (down camera): the camera cannot see furniture, so keep it near the spot it locked on; if the floor
        # moved more than FENCE_PX since the lock (~40 cm at hover height), land at once (Ori: stay away from the dresser)
        # front camera fence: the picture grew 30 % since the lock = it got much closer to what it faces (the TV)
        too_close = cam == "front" and vh.last.get("ok") and vh.last.get("s", 1.0) > 1.15
        if fence_on and hold_on and plan and (too_close or (cam == "down" and np.hypot(*vh.odo) > FENCE_PX)):
            print(f"FENCE: moved {np.hypot(*vh.odo):.0f} px from the lock point -> land")
            plan.clear(); hold_on = fence_on = False
            tl = time.time()
            drone.press(LAND, 1.0)
            plan = [(tl + 1.0, "thr0"), (tl + 3.5, "stop"), (tl + 6.0, "quit")]
        # break the drone's built-in takeoff climb (it ignores the throttle stick, 20261129-182238): when the camera
        # SEES the climb, send a short LAND pulse, at most 2, 0.6 s apart; then the hold keeps it there
        hm0 = vh.last
        if (hold_on and auto and pulses < 2 and hm0.get("ok") and time.time() - last_pulse > 0.6
                and (hm0.get("vy", 0) > 200 or hm0.get("ty", 0) > 25)):
            drone.press(LAND, 0.25)
            pulses, last_pulse = pulses + 1, time.time()
            print(f"climb break pulse {pulses}: vy {hm0.get('vy', 0):.0f} px/s ty {hm0.get('ty', 0):.0f} px")
        ax = lambda pos, neg: 128 + (a if keys[pos] else 0) - (a if keys[neg] else 0)
        with drone.lock:
            if drone.flag != EMERG:
                drone.sticks.update(roll=ax(pygame.K_d, pygame.K_a) + dc[0], pitch=ax(pygame.K_w, pygame.K_s) + dc[1],
                                    thr=0 if auto_thr0 else ax(pygame.K_UP, pygame.K_DOWN) + thr_bias
                                    + (0 if hold_xy_only else dc[2]),
                                    yaw=ax(pygame.K_RIGHT, pygame.K_LEFT) + (vh.yaw_corr if hold_on else 0)
                                    + (yaw_trim if drone.active else 0))
            if arm_stick is not None and drone.flag != EMERG:
                drone.sticks.update(arm_stick)
            st, active = dict(drone.sticks), drone.active
            flag = drone.flag if drone.flag_from <= time.time() < drone.flag_until else 0

        # picture
        screen.fill((15, 15, 20))
        f = video.frame
        if f is not None:
            g = np.rot90(f, rot) if rot else f
            g = cv2.cvtColor(g, cv2.COLOR_BGR2RGB)
            h, w = g.shape[:2]
            s = min(W / w, 640 / h)
            g = cv2.resize(g, (int(w * s), int(h * s)))
            surf = pygame.image.frombuffer(g.tobytes(), (g.shape[1], g.shape[0]), "RGB")
            ox, oy = (W - g.shape[1]) // 2, (640 - g.shape[0]) // 2
            screen.blit(surf, (ox, oy))
            if tvc is not None and tv_last and tv_last[0] and rot == 0:
                bx, by, bw_, bh_ = tv_last[3]
                pygame.draw.rect(screen, (60, 255, 120), (ox + bx * s, oy + by * s, bw_ * s, bh_ * s), 3)
        else:
            screen.blit(big.render("waiting for video...", True, (200, 200, 200)), (180, 300))

        # overlay
        age = time.time() - drone.last_reply if drone.last_reply else 99
        link_ok = age < 2.5
        mode = {TAKEOFF: "TAKEOFF", LAND: "LAND", EMERG: "STOP", CALIB: "CALIBRATING (keep still)"}.get(flag, "FLYING" if active else "STANDBY (motors off)")
        col = (255, 80, 80) if flag == EMERG else (255, 210, 60) if flag else (90, 230, 120) if active else (170, 170, 170)
        screen.blit(big.render(mode, True, col), (12, 8))
        screen.blit(font.render(f"link {'OK' if link_ok else 'LOST'}  ping {drone.ping_ms} ms  video {video.fps:4.1f} fps"
                                f"{'  REC' if writer else ''}", True, (90, 230, 120) if link_ok else (255, 80, 80)), (12, 48))
        hm = vh.last
        if hold_on or "--handtest" in sys.argv:
            screen.blit(font.render(f"VISION HOLD {'OK' if hm['ok'] else 'LOST'}  shift x {hm['tx']:+.0f} y {hm['ty']:+.0f} px"
                                    f" vel {hm.get('vx', 0):+.0f},{hm.get('vy', 0):+.0f}/s scale {hm['s']:.2f} pts {hm['n']} relock {hm.get('relocks', 0)}"
                                    f"  corr r{corr[0]:+d} p{corr[1]:+d} t{corr[2]:+d}  rot {hm.get('ang', 0):+.0f}deg  trim r{vh.trim[0]:+.0f} p{vh.trim[1]:+.0f}",
                                    True, (90, 230, 120) if hm["ok"] else (255, 120, 80)), (12, 72))
        if tvc is not None:
            ok_ = tv_last is not None and tv_last[0]
            screen.blit(font.render(f"TV {'seen %.2f' % tv_last[1] if ok_ else 'NOT SEEN'}  size x{tv_ratio:.2f}"
                                    f"{'  (keep distance)' if tv_w0 else ''}", True, (60, 255, 120) if ok_ else (255, 90, 90)),
                        (12, 120))
        if th is not None and f is not None:
            tl = th.last
            screen.blit(font.render(f"YELLOW {'seen' if tl['seen'] else 'not seen'}  x {tl['x']:+.0f} y {tl['y']:+.0f}"
                                    f"  area {tl['area']}", True, (255, 230, 60) if tl["seen"] else (160, 160, 160)), (12, 96))
        if ht_prompt:
            pr = big.render(ht_prompt[:42], True, (255, 230, 90))
            pygame.draw.rect(screen, (0, 0, 0), (0, 300, W, 50))
            screen.blit(pr, (10, 306))
            if len(ht_prompt) > 42:
                pygame.draw.rect(screen, (0, 0, 0), (0, 350, W, 50))
                screen.blit(big.render(ht_prompt[42:84], True, (255, 230, 90)), (10, 356))
        y0 = 650
        bars = [("roll", st["roll"]), ("pitch", st["pitch"]), ("throttle", st["thr"]), ("yaw", st["yaw"])]
        for i, (n, v) in enumerate(bars):
            x = 12 + i * 178
            pygame.draw.rect(screen, (60, 60, 70), (x, y0, 160, 14))
            pygame.draw.rect(screen, (90, 170, 255), (x + 80, y0, int((v - 128) / 127 * 80), 14) if v >= 128
                             else (x + 80 + int((v - 128) / 127 * 80), y0, int((128 - v) / 127 * 80), 14))
            screen.blit(font.render(f"{n} {v}", True, (220, 220, 220)), (x, y0 + 18))
        help_ = ["T takeoff  L land  SPACE = STOP  ESC land+quit  C calibrate (on floor)",
                 "W/S fwd/back  A/D left/right  arrows: climb/descend, turn",
                 f"1/2/3 amount ({AMOUNTS[amount]})  H vision hold {'ON' if hold_on else 'off'}  R rotate  V rec",
                 f"sent: {drone.sent.hex(' ')}   reply: {drone.reply}"]
        for i, line in enumerate(help_):
            screen.blit(font.render(line, True, (200, 200, 200)), (12, 700 + i * 26))
        pygame.display.flip()

        # black box
        if writer:
            frame = pygame.surfarray.array3d(screen).swapaxes(0, 1)[:640]
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            logw.writerow([f"{time.time() - t_start:.2f}", mode, st["roll"], st["pitch"], st["thr"], st["yaw"], flag,
                           drone.sent.hex(), f"{age:.2f}", drone.ping_ms, f"{video.fps:.1f}", int(hold_on),
                           f"{hm['tx']:.1f}", f"{hm['ty']:.1f}", f"{hm['s']:.3f}", hm["n"], f"{hm.get('vx', 0):.0f}",
                           f"{hm.get('vy', 0):.0f}", hm.get("relocks", 0), *corr, f"{vh.trim[0]:.1f}", f"{vh.trim[1]:.1f}",
                           f"{hm.get('ang', 0):.1f}"])
            logf.flush()   # a black box must survive a crash of this program
        clock.tick(20)

    # quit: if the motors may be on, land and stop them first
    pygame.display.set_caption("landing and stopping motors...")
    if drone.active:
        drone.land_and_stop()
    else:
        drone.stop.set()
    video.stop.set()
    stop_rec()
    if any(abs(x) > 0.5 for x in vh.trim):   # remember the learned lean for the next flight
        json.dump({"trim": [round(float(x), 1) for x in vh.trim], "from": rec_dir}, open(trim_path, "w"))
        print("saved trim:", vh.trim)
    pygame.quit()
    print("saved:", rec_dir)


if __name__ == "__main__":
    main()
