"""WIFI_8K_ / E88-family UDP MJPEG fragment reassembly.

Packet layout (huage-driver / E88 WiFiCam reverse engineering):

  byte 0     frame sequence number (1..255, wraps)
  byte 1     1 = last fragment of this frame, else 0
  bytes 2..7 opaque header (kept out of the JPEG)
  bytes 8..  JPEG payload

  On the last fragment, the final 5 bytes are a trailer; bytes [-4:-2] are the
  little-endian uint16 total JPEG length. Payload for that packet is [8:-5].

"TZH" firmware (bytes 4..6 == b"TZH", e.g. WIFI_8K_W488b11; measured with
wifi8k_video_probe and the saved native_incoming.datagrams.bin):

  byte 0     frame sequence number
  byte 1     1 = last fragment
  byte 2     on the last fragment: number of fragments in this frame (0 otherwise)
  byte 3     0
  bytes 4..6 b"TZH"
  byte 7     0x01 here (0x00 on a 640x480 unit seen in the maritaca capture)

  The last fragment ends with FFD9, zero padding to a 4-byte boundary, then 8 opaque
  bytes (no length field). Completeness = received fragments == byte 2.

The previous receiver concatenated whole UDP datagrams and scanned for FFD8/FFD9.
That injects protocol headers into the JPEG and still feeds truncated streams to
OpenCV, which often silently returns a partial image (horizontal band artifacts).
"""
from __future__ import annotations

import os
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional

HEADER_LEN = 8
TRAILER_LEN = 5  # last fragment only; length field at [-4:-2]
TZH_MAGIC = b"TZH"
TZH_TRAILER_LEN = 8  # after FFD9 + zero padding to a 4-byte boundary


@dataclass(frozen=True)
class AssembledJpeg:
    """One assembled JPEG blob with integrity flags (before OpenCV decode)."""

    frame_sn: int
    jpeg: bytes
    complete: bool
    length_ok: bool
    markers_ok: bool
    claimed_len: Optional[int]
    packets: int
    missing_hint: int
    out_of_order: int
    duplicates: int
    expected_packets: Optional[int] = None  # TZH: fragment count announced by the EOF header


@dataclass(frozen=True)
class PacketMeta:
    frame_sn: int
    is_eof: bool
    frag_hint: int  # header bytes[2:4] as LE u16 when present (discovery aid)
    payload: bytes
    raw_len: int
    tzh: bool = False


def is_tzh(raw: bytes) -> bool:
    return len(raw) >= HEADER_LEN and raw[4:7] == TZH_MAGIC


def tzh_strip_trailer(jpeg: bytes) -> bytes:
    """Cut a TZH frame right after its EOI (FFD9 + pad + 8-byte trailer follow)."""
    tail_start = max(0, len(jpeg) - (TZH_TRAILER_LEN + 3 + 2))
    k = jpeg.rfind(b"\xff\xd9", tail_start)
    return jpeg[: k + 2] if k >= 0 else jpeg


def parse_packet(raw: bytes) -> Optional[PacketMeta]:
    """Strip protocol header/trailer; None if datagram is too short / not video."""
    if len(raw) < HEADER_LEN + 1:
        return None
    frame_sn = raw[0]
    is_eof = raw[1] == 1
    if is_tzh(raw):
        # Trailer is removed after reassembly (its length depends on JPEG alignment).
        return PacketMeta(
            frame_sn=frame_sn,
            is_eof=is_eof,
            frag_hint=raw[2] if is_eof else 0,
            payload=raw[HEADER_LEN:],
            raw_len=len(raw),
            tzh=True,
        )
    frag_hint = struct.unpack_from("<H", raw, 2)[0] if len(raw) >= 4 else 0
    if is_eof:
        if len(raw) < HEADER_LEN + TRAILER_LEN:
            return None
        payload = raw[HEADER_LEN : len(raw) - TRAILER_LEN]
    else:
        payload = raw[HEADER_LEN:]
    return PacketMeta(
        frame_sn=frame_sn,
        is_eof=is_eof,
        frag_hint=frag_hint,
        payload=payload,
        raw_len=len(raw),
    )


def eof_claimed_jpeg_len(raw: bytes) -> Optional[int]:
    if len(raw) < HEADER_LEN + TRAILER_LEN or raw[1] != 1 or is_tzh(raw):
        return None
    return struct.unpack_from("<H", raw, len(raw) - 4)[0]


def jpeg_markers_ok(jpeg: bytes) -> bool:
    return (
        len(jpeg) >= 4
        and jpeg[0] == 0xFF
        and jpeg[1] == 0xD8
        and jpeg[-2] == 0xFF
        and jpeg[-1] == 0xD9
    )


# IJG standard luminance table (Annex K), natural order. Used only to estimate quality.
_STD_LUMA_Q = (
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
)


def _ijg_quality(qtable: List[int]) -> Optional[int]:
    """Estimate libjpeg quality (1..100) from a 64-entry luminance table (order-independent sum)."""
    if len(qtable) != 64:
        return None
    scale = 100.0 * sum(qtable) / sum(_STD_LUMA_Q)
    q = (200.0 - scale) / 2.0 if scale <= 100.0 else 5000.0 / scale
    return max(1, min(100, int(round(q))))


def jpeg_sof_info(jpeg: bytes) -> Optional[Dict[str, object]]:
    """Native size of an incoming JPEG from its SOF header, without decoding.

    -> {width, height, components, sampling, progressive, quality_est} or None.
    """
    if len(jpeg) < 4 or jpeg[0] != 0xFF or jpeg[1] != 0xD8:
        return None
    i, n = 2, len(jpeg)
    luma_q: Optional[List[int]] = None
    while i + 4 <= n:
        if jpeg[i] != 0xFF:
            i += 1
            continue
        m = jpeg[i + 1]
        if m == 0xFF:
            i += 1
            continue
        if m in (0x01, 0xD8) or 0xD0 <= m <= 0xD7:
            i += 2
            continue
        if m in (0xD9, 0xDA):
            break
        seg = struct.unpack_from(">H", jpeg, i + 2)[0]
        body = jpeg[i + 4 : i + 2 + seg]
        if m == 0xDB and luma_q is None:
            j = 0
            while j < len(body):
                pq, tq = body[j] >> 4, body[j] & 15
                width = 2 if pq else 1
                vals = body[j + 1 : j + 1 + 64 * width]
                if tq == 0 and len(vals) == 64 * width:
                    luma_q = list(vals) if width == 1 else list(struct.unpack(">64H", vals))
                j += 1 + 64 * width
        elif m in (0xC0, 0xC1, 0xC2, 0xC3) and len(body) >= 6:
            h, w = struct.unpack_from(">HH", body, 1)
            nc = body[5]
            comps = [body[6 + 3 * k : 9 + 3 * k] for k in range(nc)]
            sampling = "x".join(f"{c[1] >> 4}{c[1] & 15}" for c in comps if len(c) == 3)
            return {
                "width": int(w),
                "height": int(h),
                "components": int(nc),
                "sampling": sampling,
                "progressive": m == 0xC2,
                "quality_est": _ijg_quality(luma_q) if luma_q else None,
            }
        i += 2 + seg
    return None


def wrap_delta(prev: int, cur: int, modulus: int = 256) -> int:
    """Unsigned forward distance on a wrapping counter (0..modulus-1)."""
    return (cur - prev) % modulus


class Wifi8kMjpegAssembler:
    """Latest-frame assembler: no cross-frame reorder buffer (no added latency)."""

    def __init__(self, strict: bool = False, save_dir: Optional[str] = None, save_max: int = 40):
        self.strict = bool(strict)
        self.save_dir = save_dir
        self.save_max = int(save_max)
        self._save_n = 0
        self._lock = threading.Lock()

        self.pkts_rx = 0
        self.pkts_too_short = 0
        self.pkts_missing = 0
        self.pkts_ooo = 0
        self.pkts_dup = 0
        self.frames_complete = 0
        self.frames_incomplete = 0
        self.frames_length_mismatch = 0
        self.frames_bad_markers = 0
        self.jpeg_decode_ok = 0
        self.jpeg_decode_fail = 0
        self.jpeg_silent_corrupt = 0  # decoded despite incomplete / bad markers / bad len
        self.frames_published = 0
        self.frames_discarded_strict = 0
        self._sizes: Deque[int] = deque(maxlen=300)
        self._valid_times: Deque[float] = deque(maxlen=120)
        self._header_hex_samples: Deque[str] = deque(maxlen=8)
        self.frames_no_eof = 0
        # Native stream format from each JPEG's own SOF/DQT (no decode).
        self.native_formats: Dict[str, int] = {}
        self.native_last: Optional[Dict[str, object]] = None
        self.header_byte7: Dict[str, int] = {}
        # First assembled frame exactly as received (+ its raw datagrams), for offline proof.
        self.first_jpeg: Optional[bytes] = None
        self.first_datagrams: List[bytes] = []
        self.first_meta: Optional[Dict[str, object]] = None
        self._cur_raw: List[bytes] = []
        self.frames_tzh = 0
        self._tzh_trailer_samples: Deque[str] = deque(maxlen=4)

        self._cur_sn: Optional[int] = None
        self._tzh = False
        self._expected_pkts: Optional[int] = None
        self._last_sn: Optional[int] = None  # last frame SN that started (for gap detect)
        self._buf = bytearray()
        self._pkts = 0
        self._frag_hints: List[int] = []
        self._seen_eof = False
        self._claimed_len: Optional[int] = None
        self._ooo = 0
        self._dup = 0
        self._missing_hint = 0

    def reset_frame(self) -> None:
        self._cur_sn = None
        self._buf.clear()
        self._cur_raw = []
        self._pkts = 0
        self._frag_hints.clear()
        self._seen_eof = False
        self._claimed_len = None
        self._tzh = False
        self._expected_pkts = None
        self._ooo = 0
        self._dup = 0
        self._missing_hint = 0

    def _note_sn_gap(self, new_sn: int) -> int:
        """Count skipped frame SNs since the previous frame; return gap-1."""
        if self._last_sn is None:
            return 0
        gap = wrap_delta(self._last_sn, new_sn)
        skipped = max(0, gap - 1)
        if skipped:
            self.pkts_missing += skipped
        return skipped

    def push(self, raw: bytes) -> Optional[AssembledJpeg]:
        """Ingest one UDP datagram. Returns a finished assembly when a frame ends."""
        self.pkts_rx += 1
        meta = parse_packet(raw)
        if meta is None:
            self.pkts_too_short += 1
            return None
        if len(self._header_hex_samples) < self._header_hex_samples.maxlen:
            self._header_hex_samples.append(raw[:HEADER_LEN].hex())
        b7 = f"{raw[7]:02x}"
        self.header_byte7[b7] = self.header_byte7.get(b7, 0) + 1

        finished: Optional[AssembledJpeg] = None
        if self._cur_sn is None:
            skipped = self._note_sn_gap(meta.frame_sn)
            self._cur_sn = meta.frame_sn
            self._last_sn = meta.frame_sn
            self._missing_hint = skipped
        elif meta.frame_sn != self._cur_sn:
            # New frame SN — close previous (possibly incomplete) without waiting.
            finished = self._finish_current(expect_continue=False)
            skipped = self._note_sn_gap(meta.frame_sn)
            self.reset_frame()
            self._cur_sn = meta.frame_sn
            self._last_sn = meta.frame_sn
            self._missing_hint = skipped

        if meta.tzh:
            # No per-fragment index in TZH headers; loss is counted at EOF from byte 2.
            self._tzh = True
            if self._pkts == 0 and meta.payload[:2] != b"\xff\xd8":
                self._ooo += 1
                self.pkts_ooo += 1
        # Duplicate / OOO heuristics via frag_hint when it looks monotonic.
        elif self._frag_hints:
            prev = self._frag_hints[-1]
            if meta.frag_hint == prev and meta.frag_hint != 0:
                self._dup += 1
                self.pkts_dup += 1
            elif meta.frag_hint < prev and not meta.is_eof:
                self._ooo += 1
                self.pkts_ooo += 1
            elif meta.frag_hint > prev + 1:
                miss = meta.frag_hint - prev - 1
                self._missing_hint += miss
                self.pkts_missing += miss
        elif self._pkts == 0 and meta.payload[:2] != b"\xff\xd8":
            # First payload of a frame should normally start at SOI.
            self._ooo += 1
            self.pkts_ooo += 1

        self._frag_hints.append(meta.frag_hint)
        self._buf.extend(meta.payload)
        if self._want_sample():
            self._cur_raw.append(bytes(raw))
        self._pkts += 1

        if meta.is_eof:
            self._seen_eof = True
            if meta.tzh:
                self._expected_pkts = meta.frag_hint
            else:
                self._claimed_len = eof_claimed_jpeg_len(raw)
            finished = self._finish_current(expect_continue=True)
            self.reset_frame()
        return finished

    def _finish_current(self, expect_continue: bool) -> Optional[AssembledJpeg]:
        if self._cur_sn is None or self._pkts == 0:
            return None
        jpeg = bytes(self._buf)
        if self._tzh:
            self.frames_tzh += 1
            if self._seen_eof:
                stripped = tzh_strip_trailer(jpeg)
                self._tzh_trailer_samples.append(jpeg[len(stripped):].hex())
                jpeg = stripped
            length_ok = self._expected_pkts is not None and self._expected_pkts == self._pkts
            if self._expected_pkts is not None and self._pkts < self._expected_pkts:
                miss = self._expected_pkts - self._pkts
                self._missing_hint += miss
                self.pkts_missing += miss
            elif self._expected_pkts is not None and self._pkts > self._expected_pkts:
                self._dup += self._pkts - self._expected_pkts
                self.pkts_dup += self._pkts - self._expected_pkts
        else:
            length_ok = self._claimed_len is not None and self._claimed_len == len(jpeg)
        markers = jpeg_markers_ok(jpeg)
        complete = bool(self._seen_eof and markers and length_ok)
        if not markers:
            self.frames_bad_markers += 1
        if (self._claimed_len is not None or self._expected_pkts is not None) and not length_ok:
            self.frames_length_mismatch += 1
        if not self._seen_eof:
            self.frames_no_eof += 1
        if complete:
            self.frames_complete += 1
        else:
            self.frames_incomplete += 1
        self._sizes.append(len(jpeg))
        sof = jpeg_sof_info(jpeg)
        if sof is not None:
            key = f"{sof['width']}x{sof['height']} q{sof['quality_est']} {sof['sampling']}"
            self.native_formats[key] = self.native_formats.get(key, 0) + 1
            self.native_last = sof
            if self._want_sample() and (self.first_jpeg is None or complete):
                self.first_jpeg = jpeg
                self.first_datagrams = list(self._cur_raw)
                self.first_meta = dict(
                    sof,
                    frame_sn=int(self._cur_sn),
                    bytes=len(jpeg),
                    complete=complete,
                    markers_ok=markers,
                    length_ok=length_ok,
                    claimed_len=self._claimed_len,
                    expected_packets=self._expected_pkts,
                    seen_eof=self._seen_eof,
                    packets=self._pkts,
                )
        out = AssembledJpeg(
            frame_sn=int(self._cur_sn),
            jpeg=jpeg,
            complete=complete,
            length_ok=length_ok,
            markers_ok=markers,
            claimed_len=self._claimed_len,
            packets=self._pkts,
            missing_hint=self._missing_hint,
            out_of_order=self._ooo,
            duplicates=self._dup,
            expected_packets=self._expected_pkts,
        )
        self._maybe_save(out)
        return out

    def _want_sample(self) -> bool:
        """Keep collecting until the saved original sample is a complete frame."""
        return self.first_meta is None or not self.first_meta.get("complete")

    def note_decode(self, assembled: AssembledJpeg, image_ok: bool) -> bool:
        """Record decode outcome. Returns True if the frame should be published."""
        if image_ok:
            self.jpeg_decode_ok += 1
        else:
            self.jpeg_decode_fail += 1
        corrupt = (not assembled.complete) or (not assembled.markers_ok) or (
            (assembled.claimed_len is not None or assembled.expected_packets is not None)
            and not assembled.length_ok
        )
        if image_ok and corrupt:
            self.jpeg_silent_corrupt += 1
        publish = image_ok and (assembled.complete if self.strict else True)
        if self.strict and image_ok and not assembled.complete:
            self.frames_discarded_strict += 1
            publish = False
        if publish:
            self.frames_published += 1
            self._valid_times.append(time.monotonic())
        return publish

    def _maybe_save(self, assembled: AssembledJpeg) -> None:
        if not self.save_dir or self._save_n >= self.save_max:
            return
        try:
            os.makedirs(self.save_dir, exist_ok=True)
            tag = "ok" if assembled.complete else "bad"
            path = os.path.join(
                self.save_dir,
                f"frame_{self._save_n:04d}_sn{assembled.frame_sn:03d}_{tag}_"
                f"{len(assembled.jpeg)}b.jpg",
            )
            with open(path, "wb") as f:
                f.write(assembled.jpeg)
            # Sidecar with integrity flags for offline investigation.
            with open(path + ".txt", "w", encoding="utf-8") as f:
                f.write(
                    f"complete={assembled.complete} markers_ok={assembled.markers_ok} "
                    f"length_ok={assembled.length_ok} claimed_len={assembled.claimed_len} "
                    f"actual={len(assembled.jpeg)} packets={assembled.packets} "
                    f"missing_hint={assembled.missing_hint} ooo={assembled.out_of_order} "
                    f"dup={assembled.duplicates}\n"
                )
            self._save_n += 1
        except OSError:
            pass

    def effective_fps(self, window_s: float = 2.0) -> float:
        now = time.monotonic()
        xs = [t for t in self._valid_times if now - t <= window_s]
        if len(xs) < 2:
            return 0.0
        span = xs[-1] - xs[0]
        return (len(xs) - 1) / span if span > 0 else 0.0

    def stats(self) -> Dict[str, object]:
        sizes = list(self._sizes)
        def _pct(p: float) -> Optional[int]:
            if not sizes:
                return None
            ys = sorted(sizes)
            i = min(len(ys) - 1, max(0, int(round((p / 100.0) * (len(ys) - 1)))))
            return ys[i]
        return {
            "mjpeg_pkts_rx": self.pkts_rx,
            "mjpeg_pkts_too_short": self.pkts_too_short,
            "mjpeg_pkts_missing": self.pkts_missing,
            "mjpeg_pkts_ooo": self.pkts_ooo,
            "mjpeg_pkts_dup": self.pkts_dup,
            "mjpeg_frames_complete": self.frames_complete,
            "mjpeg_frames_incomplete": self.frames_incomplete,
            "mjpeg_frames_length_mismatch": self.frames_length_mismatch,
            "mjpeg_frames_bad_markers": self.frames_bad_markers,
            "mjpeg_jpeg_decode_ok": self.jpeg_decode_ok,
            "mjpeg_jpeg_decode_fail": self.jpeg_decode_fail,
            "mjpeg_jpeg_silent_corrupt": self.jpeg_silent_corrupt,
            "mjpeg_frames_published": self.frames_published,
            "mjpeg_frames_discarded_strict": self.frames_discarded_strict,
            "mjpeg_strict": self.strict,
            "mjpeg_frame_bytes_min": min(sizes) if sizes else None,
            "mjpeg_frame_bytes_p50": _pct(50),
            "mjpeg_frame_bytes_p95": _pct(95),
            "mjpeg_frame_bytes_max": max(sizes) if sizes else None,
            "mjpeg_valid_fps": round(self.effective_fps(), 2),
            "mjpeg_header_samples": list(self._header_hex_samples),
            "mjpeg_header_byte7": dict(self.header_byte7),
            "mjpeg_frames_tzh": self.frames_tzh,
            "mjpeg_tzh_trailer_samples": list(self._tzh_trailer_samples),
            "mjpeg_frames_no_eof": self.frames_no_eof,
            "mjpeg_native_formats": dict(self.native_formats),
            "mjpeg_native_width": None if not self.native_last else self.native_last["width"],
            "mjpeg_native_height": None if not self.native_last else self.native_last["height"],
            "mjpeg_native_quality_est": None
            if not self.native_last
            else self.native_last["quality_est"],
            "mjpeg_first_frame": self.first_meta,
        }

    def save_native_sample(self, out_dir: str, stem: str = "native_incoming") -> Optional[str]:
        """Write the first incoming JPEG byte-for-byte (no decode / re-encode) + its datagrams.

        <stem>.jpg            assembled JPEG exactly as the drone sent it
        <stem>.datagrams.bin  raw UDP payloads of that frame, each prefixed with u16 LE length
        <stem>.txt            SOF size / quality estimate / integrity flags / per-datagram anatomy
        """
        if self.first_jpeg is None:
            return None
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, stem + ".jpg")
        with open(path, "wb") as f:
            f.write(self.first_jpeg)
        with open(os.path.join(out_dir, stem + ".datagrams.bin"), "wb") as f:
            for d in self.first_datagrams:
                f.write(struct.pack("<H", len(d)))
                f.write(d)
        with open(os.path.join(out_dir, stem + ".txt"), "w", encoding="utf-8") as f:
            for k, v in (self.first_meta or {}).items():
                f.write(f"{k}={v}\n")
            f.write(f"native_formats_seen={self.native_formats}\n")
            f.write(f"header_byte7_counts={self.header_byte7}\n")
            for i, d in enumerate(self.first_datagrams):
                f.write(f"dgram {i:02d} len={len(d)} hdr={d[:8].hex()} tail={d[-8:].hex()}\n")
        return path


def build_fragment_packet(
    frame_sn: int,
    payload: bytes,
    *,
    is_eof: bool = False,
    frag_hint: int = 0,
    claimed_len: Optional[int] = None,
    header_pad: bytes = b"\x00\x00\x00\x00",
) -> bytes:
    """Test/helper: build one E88-style UDP video datagram."""
    hdr = bytes([frame_sn & 0xFF, 1 if is_eof else 0]) + struct.pack("<H", frag_hint) + header_pad[:4]
    hdr = hdr[:HEADER_LEN].ljust(HEADER_LEN, b"\x00")
    if not is_eof:
        return hdr + payload
    clen = len(payload) if claimed_len is None else int(claimed_len)
    # Trailer: 1 unknown + u16 LE length + 2 unknown (huage uses [len-4:len-2]).
    trailer = bytes([0x00]) + struct.pack("<H", clen & 0xFFFF) + bytes([0x00, 0x00])
    assert len(trailer) == TRAILER_LEN
    return hdr + payload + trailer


def split_jpeg_to_packets(
    jpeg: bytes,
    frame_sn: int,
    chunk: int = 1400,
    *,
    claimed_len: Optional[int] = None,
) -> List[bytes]:
    """Fragment a JPEG into protocol packets (for tests / offline replay)."""
    parts = [jpeg[i : i + chunk] for i in range(0, len(jpeg), chunk)] or [b""]
    total = int(claimed_len) if claimed_len is not None else len(jpeg)
    out: List[bytes] = []
    for i, part in enumerate(parts):
        last = i == len(parts) - 1
        out.append(
            build_fragment_packet(
                frame_sn,
                part,
                is_eof=last,
                frag_hint=i + 1,
                claimed_len=(total if last else None),
            )
        )
    return out


def split_jpeg_to_tzh_packets(
    jpeg: bytes, frame_sn: int, chunk: int = 1464, *, announced: Optional[int] = None
) -> List[bytes]:
    """Fragment a JPEG the way TZH firmware does (count in EOF byte 2, padded 8-byte trailer)."""
    body = jpeg + b"\x00" * (-len(jpeg) % 4) + bytes(range(1, TZH_TRAILER_LEN + 1))
    parts = [body[i : i + chunk] for i in range(0, len(body), chunk)]
    n = len(parts) if announced is None else int(announced)
    out: List[bytes] = []
    for i, part in enumerate(parts):
        last = i == len(parts) - 1
        hdr = bytes([frame_sn & 0xFF, 1 if last else 0, (n & 0xFF) if last else 0, 0]) + TZH_MAGIC + b"\x01"
        out.append(hdr + part)
    return out


def load_datagrams(path: str) -> List[bytes]:
    """Read a <stem>.datagrams.bin written by save_native_sample."""
    with open(path, "rb") as f:
        blob = f.read()
    out: List[bytes] = []
    i = 0
    while i + 2 <= len(blob):
        n = struct.unpack_from("<H", blob, i)[0]
        out.append(blob[i + 2 : i + 2 + n])
        i += 2 + n
    return out


def naive_concat_extract(datagrams: List[bytes]) -> List[bytes]:
    """Reproduce the old receiver: concat raw UDP payloads, scan SOI/EOI."""
    buf = bytearray()
    frames: List[bytes] = []
    for d in datagrams:
        buf.extend(d)
        while True:
            start = buf.find(b"\xff\xd8")
            if start < 0:
                buf.clear()
                break
            if start:
                del buf[:start]
            end = buf.find(b"\xff\xd9", 2)
            if end < 0:
                break
            frames.append(bytes(buf[: end + 2]))
            del buf[: end + 2]
    return frames
