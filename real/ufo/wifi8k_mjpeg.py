"""WIFI_8K_ / E88-family UDP MJPEG fragment reassembly.

Packet layout (huage-driver / E88 WiFiCam reverse engineering):

  byte 0     frame sequence number (1..255, wraps)
  byte 1     1 = last fragment of this frame, else 0
  bytes 2..7 opaque header (kept out of the JPEG)
  bytes 8..  JPEG payload

  On the last fragment, the final 5 bytes are a trailer; bytes [-4:-2] are the
  little-endian uint16 total JPEG length. Payload for that packet is [8:-5].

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


@dataclass(frozen=True)
class PacketMeta:
    frame_sn: int
    is_eof: bool
    frag_hint: int  # header bytes[2:4] as LE u16 when present (discovery aid)
    payload: bytes
    raw_len: int


def parse_packet(raw: bytes) -> Optional[PacketMeta]:
    """Strip protocol header/trailer; None if datagram is too short / not video."""
    if len(raw) < HEADER_LEN + 1:
        return None
    frame_sn = raw[0]
    is_eof = raw[1] == 1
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
    if len(raw) < HEADER_LEN + TRAILER_LEN or raw[1] != 1:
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

        self._cur_sn: Optional[int] = None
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
        self._pkts = 0
        self._frag_hints.clear()
        self._seen_eof = False
        self._claimed_len = None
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

        # Duplicate / OOO heuristics via frag_hint when it looks monotonic.
        if self._frag_hints:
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
        self._pkts += 1

        if meta.is_eof:
            self._seen_eof = True
            self._claimed_len = eof_claimed_jpeg_len(raw)
            finished = self._finish_current(expect_continue=True)
            self.reset_frame()
        return finished

    def _finish_current(self, expect_continue: bool) -> Optional[AssembledJpeg]:
        if self._cur_sn is None or self._pkts == 0:
            return None
        jpeg = bytes(self._buf)
        markers = jpeg_markers_ok(jpeg)
        length_ok = (
            self._claimed_len is not None and self._claimed_len == len(jpeg)
        )
        complete = bool(self._seen_eof and markers and length_ok)
        if not markers:
            self.frames_bad_markers += 1
        if self._claimed_len is not None and not length_ok:
            self.frames_length_mismatch += 1
        if complete:
            self.frames_complete += 1
        else:
            self.frames_incomplete += 1
        self._sizes.append(len(jpeg))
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
        )
        self._maybe_save(out)
        return out

    def note_decode(self, assembled: AssembledJpeg, image_ok: bool) -> bool:
        """Record decode outcome. Returns True if the frame should be published."""
        if image_ok:
            self.jpeg_decode_ok += 1
        else:
            self.jpeg_decode_fail += 1
        corrupt = (not assembled.complete) or (not assembled.markers_ok) or (
            assembled.claimed_len is not None and not assembled.length_ok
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
        }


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
