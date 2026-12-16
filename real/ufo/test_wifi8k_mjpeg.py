"""Measurements: WIFI_8K MJPEG reassembly vs naive SOI/EOI concat."""
from __future__ import annotations

import os
import tempfile
import unittest

import cv2
import numpy as np

from wifi8k_mjpeg import (
    Wifi8kMjpegAssembler,
    build_fragment_packet,
    is_tzh,
    jpeg_markers_ok,
    jpeg_sof_info,
    load_datagrams,
    naive_concat_extract,
    parse_packet,
    split_jpeg_to_packets,
    split_jpeg_to_tzh_packets,
)

TESTDATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "testdata")


def _make_jpeg(w=320, h=240, seed=0, quality=70) -> bytes:
    # Smooth gradients compress well so frames stay under the protocol's u16 length.
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = (xx * 255 // max(w - 1, 1)).astype(np.uint8)
    img[:, :, 1] = (yy * 255 // max(h - 1, 1)).astype(np.uint8)
    img[:, :, 2] = ((seed * 37) + (xx + yy) * 255 // max(w + h - 2, 1)) & 0xFF
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    data = buf.tobytes()
    assert len(data) < 65535, f"test jpeg too large for u16 trailer: {len(data)}"
    return data


class TestWifi8kMjpeg(unittest.TestCase):
    def test_parse_strips_header_and_eof_trailer(self):
        jpeg = _make_jpeg()
        pkts = split_jpeg_to_packets(jpeg, frame_sn=2, chunk=500)
        self.assertGreater(len(pkts), 1)
        first = parse_packet(pkts[0])
        last = parse_packet(pkts[-1])
        self.assertIsNotNone(first)
        self.assertIsNotNone(last)
        self.assertEqual(first.frame_sn, 2)
        self.assertFalse(first.is_eof)
        self.assertTrue(last.is_eof)
        self.assertTrue(first.payload.startswith(b"\xff\xd8"))
        # Header must not leak into payload.
        self.assertNotEqual(first.payload[:8], pkts[0][:8])
        rebuilt = b"".join(parse_packet(p).payload for p in pkts)
        self.assertEqual(rebuilt, jpeg)
        self.assertTrue(jpeg_markers_ok(rebuilt))

    def test_proper_reassembly_roundtrip(self):
        jpeg = _make_jpeg(seed=1)
        pkts = split_jpeg_to_packets(jpeg, frame_sn=5, chunk=700)
        asm = Wifi8kMjpegAssembler(strict=True)
        out = None
        for p in pkts:
            got = asm.push(p)
            if got is not None:
                out = got
        self.assertIsNotNone(out)
        self.assertTrue(out.complete)
        self.assertEqual(out.jpeg, jpeg)
        self.assertEqual(asm.frames_complete, 1)
        self.assertEqual(asm.frames_incomplete, 0)

    def test_naive_concat_injects_headers_into_jpeg(self):
        """Root-cause measurement: old path embeds 8-byte headers between fragments."""
        jpeg = _make_jpeg(w=640, h=480, seed=2, quality=85)
        pkts = split_jpeg_to_packets(jpeg, frame_sn=7, chunk=900)
        self.assertGreaterEqual(len(pkts), 3)
        naive = naive_concat_extract(pkts)
        self.assertEqual(len(naive), 1)
        naive_jpg = naive[0]
        # SOI/EOI still found, but payload is not the original JPEG.
        self.assertTrue(naive_jpg.startswith(b"\xff\xd8"))
        self.assertTrue(naive_jpg.endswith(b"\xff\xd9"))
        self.assertNotEqual(naive_jpg, jpeg)
        # Count how many protocol headers were swallowed into the JPEG.
        injected = 0
        for p in pkts[1:]:
            hdr = p[:8]
            if hdr in naive_jpg:
                injected += 1
        self.assertGreater(
            injected,
            0,
            "expected mid-frame UDP headers inside naive JPEG (corruption source)",
        )
        # OpenCV still decodes the polluted stream (silent accept).
        img = cv2.imdecode(np.frombuffer(naive_jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(img, "OpenCV silently decoded header-polluted JPEG")

    def test_drop_middle_packet_opencv_still_decodes_truncated(self):
        """Root-cause measurement: truncated JPEG often still imdecodes."""
        jpeg = _make_jpeg(w=640, h=480, seed=3, quality=90)
        pkts = split_jpeg_to_packets(jpeg, frame_sn=9, chunk=600)
        self.assertGreaterEqual(len(pkts), 3)
        # Drop a middle fragment; keep EOF so SOI..EOI may still appear if naive,
        # and proper assembler sees length mismatch / incomplete.
        dropped = pkts[:1] + pkts[2:]
        asm = Wifi8kMjpegAssembler(strict=False)
        out = None
        for p in dropped:
            got = asm.push(p)
            if got is not None:
                out = got
        self.assertIsNotNone(out)
        self.assertFalse(out.complete)
        self.assertFalse(out.length_ok)
        img = cv2.imdecode(np.frombuffer(out.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        # May or may not decode depending on what was dropped; record the behavior.
        if img is not None:
            asm.note_decode(out, True)
            self.assertGreaterEqual(asm.jpeg_silent_corrupt, 1)
        else:
            asm.note_decode(out, False)
            self.assertGreaterEqual(asm.jpeg_decode_fail, 1)

        # Strict mode must not publish a non-complete frame even if decode succeeds.
        asm_s = Wifi8kMjpegAssembler(strict=True)
        out_s = None
        for p in dropped:
            got = asm_s.push(p)
            if got is not None:
                out_s = got
        self.assertIsNotNone(out_s)
        img_s = cv2.imdecode(np.frombuffer(out_s.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        publish = asm_s.note_decode(out_s, img_s is not None)
        self.assertFalse(publish)
        self.assertEqual(asm_s.frames_published, 0)

    def test_frames_not_mixed_on_sn_change(self):
        j1 = _make_jpeg(seed=4)
        j2 = _make_jpeg(seed=5)
        self.assertNotEqual(j1, j2)
        p1 = split_jpeg_to_packets(j1, frame_sn=1, chunk=400)
        p2 = split_jpeg_to_packets(j2, frame_sn=2, chunk=400)
        self.assertGreaterEqual(len(p1), 2)
        # Deliver only first fragment of frame 1, then all of frame 2.
        asm = Wifi8kMjpegAssembler(strict=True)
        incomplete = asm.push(p1[0])
        self.assertIsNone(incomplete)
        outs = []
        for p in p2:
            got = asm.push(p)
            if got is not None:
                outs.append(got)
        # First push of frame 2 closes the remnant of frame 1 as incomplete.
        self.assertGreaterEqual(len(outs), 2)
        self.assertFalse(outs[0].complete)
        self.assertTrue(outs[-1].complete)
        self.assertEqual(outs[-1].jpeg, j2)
        # Incomplete remnant must not equal either full frame; complete is exactly j2.
        self.assertNotEqual(outs[0].jpeg, j1)
        self.assertNotEqual(outs[0].jpeg, j2)
        self.assertFalse(any(o.complete and o.jpeg == j1 for o in outs))

    def test_duplicate_and_missing_stats(self):
        jpeg = _make_jpeg(seed=6)
        pkts = split_jpeg_to_packets(jpeg, frame_sn=3, chunk=300)
        self.assertGreaterEqual(len(pkts), 2)
        asm = Wifi8kMjpegAssembler()
        # duplicate first packet before EOF
        asm.push(pkts[0])
        asm.push(pkts[0])
        for p in pkts[1:]:
            asm.push(p)
        self.assertGreaterEqual(asm.pkts_dup, 1)

        asm2 = Wifi8kMjpegAssembler()
        # skip an entire frame SN (3 -> 5) after a finished frame
        for p in split_jpeg_to_packets(jpeg, frame_sn=3, chunk=2000):
            asm2.push(p)
        for p in split_jpeg_to_packets(jpeg, frame_sn=5, chunk=2000):
            asm2.push(p)
        self.assertGreaterEqual(asm2.pkts_missing, 1)

    def test_save_assembled_jpeg_bytes(self):
        jpeg = _make_jpeg(seed=7)
        with tempfile.TemporaryDirectory() as d:
            asm = Wifi8kMjpegAssembler(save_dir=d, save_max=5)
            for p in split_jpeg_to_packets(jpeg, frame_sn=8, chunk=1200):
                asm.push(p)
            files = [f for f in os.listdir(d) if f.endswith(".jpg")]
            self.assertEqual(len(files), 1)
            with open(os.path.join(d, files[0]), "rb") as f:
                self.assertEqual(f.read(), jpeg)

    def test_tzh_real_drone_frames_decode_clean(self):
        """Datagrams captured from WIFI_8K_W488b11: count in EOF byte 2, FFD9+pad+8-byte trailer."""
        for name, n_pkts in (("wifi8k_tzh_frame.datagrams.bin", 6), ("wifi8k_tzh_frame2.datagrams.bin", 7)):
            dgrams = load_datagrams(os.path.join(TESTDATA, name))
            self.assertEqual(len(dgrams), n_pkts)
            self.assertTrue(all(is_tzh(d) for d in dgrams))
            asm = Wifi8kMjpegAssembler(strict=True)
            outs = [o for o in (asm.push(d) for d in dgrams) if o is not None]
            self.assertEqual(len(outs), 1)
            out = outs[0]
            self.assertTrue(out.complete, name)
            self.assertEqual(out.expected_packets, n_pkts)
            self.assertTrue(out.jpeg.endswith(b"\xff\xd9"))
            self.assertEqual(asm.pkts_missing, 0)
            info = jpeg_sof_info(out.jpeg)
            self.assertEqual((info["width"], info["height"]), (240, 320))
            img = cv2.imdecode(np.frombuffer(out.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(img.shape[:2], (320, 240))
            self.assertTrue(asm.note_decode(out, True))
            self.assertEqual(asm.jpeg_silent_corrupt, 0)

    def test_tzh_lost_fragment_detected(self):
        jpeg = _make_jpeg(w=240, h=320, seed=9, quality=80)
        pkts = split_jpeg_to_tzh_packets(jpeg, frame_sn=3, chunk=700)
        self.assertGreaterEqual(len(pkts), 3)
        asm = Wifi8kMjpegAssembler(strict=True)
        whole = [o for o in (asm.push(p) for p in pkts) if o is not None][0]
        self.assertTrue(whole.complete)
        self.assertEqual(whole.jpeg, jpeg)
        dropped = pkts[:1] + pkts[2:]
        asm2 = Wifi8kMjpegAssembler(strict=True)
        out = [o for o in (asm2.push(p) for p in dropped) if o is not None][0]
        self.assertFalse(out.complete)
        self.assertEqual(asm2.pkts_missing, 1)
        self.assertEqual(asm2.frames_length_mismatch, 1)
        self.assertFalse(asm2.note_decode(out, True))

    def test_wrong_claimed_length_marked(self):
        jpeg = _make_jpeg(seed=8)
        pkts = split_jpeg_to_packets(jpeg, frame_sn=4, chunk=1500, claimed_len=9999)
        asm = Wifi8kMjpegAssembler(strict=True)
        out = None
        for p in pkts:
            got = asm.push(p)
            if got is not None:
                out = got
        self.assertIsNotNone(out)
        self.assertFalse(out.length_ok)
        self.assertFalse(out.complete)
        self.assertEqual(asm.frames_length_mismatch, 1)


if __name__ == "__main__":
    unittest.main()
