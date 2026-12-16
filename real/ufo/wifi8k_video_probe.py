#!/usr/bin/env python3
"""Live measurement of WIFI_8K UDP MJPEG integrity + native format (no motors / no flight control).

  cd real/ufo && source .venv/bin/activate
  python wifi8k_video_probe.py --seconds 8 --strict
  python wifi8k_video_probe.py --sweep            # compare camera-select variants

Compares proper header-aware reassembly against the old naive concat path on the
same datagrams, prints packet/frame statistics, the native size/quality read from
each incoming JPEG's SOF/DQT headers (before any decode), and saves the first
incoming JPEG byte-for-byte under --native-dir.
"""
from __future__ import annotations

import argparse
import os
import socket
import time

import cv2
import numpy as np

import drone_config as dcfg
from wifi8k_mjpeg import (
    Wifi8kMjpegAssembler,
    naive_concat_extract,
    parse_packet,
)

APP_MODE_ON = bytes.fromhex("4276")
APP_MODE_OFF = bytes.fromhex("4277")
CAM_SELECTS = {"front": b"\x06\x01", "bottom": b"\x06\x02", "none": None}


def probe(ip, vport, cport, seconds, strict, save, cam, native_dir):
    cam_select = CAM_SELECTS[cam]
    asm = Wifi8kMjpegAssembler(strict=strict, save_dir=save, save_max=60)
    raw_log = []
    decoded_sizes = {}
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(0.5)
    ctl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    t_end = time.time() + seconds
    print(
        f"probing {ip}:{vport} for {seconds}s  cam={cam} "
        f"({cam_select.hex() if cam_select else 'no select'})  strict={strict} save={save or '-'}"
    )

    def kick():
        sock.sendto(APP_MODE_ON, (ip, vport))
        if cam_select:
            ctl.sendto(cam_select, (ip, cport))

    try:
        try:
            kick()
        except OSError:
            pass
        while time.time() < t_end:
            try:
                chunk, _ = sock.recvfrom(65535)
            except (socket.timeout, OSError):
                try:
                    kick()
                except OSError:
                    pass
                continue
            if len(raw_log) < 400:
                raw_log.append(chunk)
            assembled = asm.push(chunk)
            if assembled is None:
                continue
            img = cv2.imdecode(
                np.frombuffer(assembled.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR
            )
            if img is not None:
                key = f"{img.shape[1]}x{img.shape[0]}"
                decoded_sizes[key] = decoded_sizes.get(key, 0) + 1
            asm.note_decode(assembled, img is not None)
    finally:
        try:
            sock.sendto(APP_MODE_OFF, (ip, vport))
        except OSError:
            pass
        sock.close()
        ctl.close()

    naive_frames = naive_concat_extract(raw_log)
    naive_polluted = 0
    naive_decoded = 0
    # libjpeg prints "Corrupt JPEG data" for these on fd 2; they are expected, so mute them.
    saved_fd2 = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        for nf in naive_frames:
            # Header pollution: any non-first packet header appears inside JPEG.
            for d in raw_log[1:20]:
                if len(d) >= 8 and d[:8] in nf[2:-2]:
                    naive_polluted += 1
                    break
            if cv2.imdecode(np.frombuffer(nf, dtype=np.uint8), cv2.IMREAD_COLOR) is not None:
                naive_decoded += 1
    finally:
        os.dup2(saved_fd2, 2)
        os.close(saved_fd2)
        os.close(devnull)

    s = asm.stats()
    print("--- proper assembler ---")
    for k in sorted(s):
        print(f"  {k}: {s[k]}")
    print("--- naive concat on same datagrams (first batch) ---")
    print(f"  datagrams_sampled: {len(raw_log)}")
    print(f"  naive_frames: {len(naive_frames)}")
    print(f"  naive_frames_with_embedded_hdr: {naive_polluted}")
    print(f"  naive_frames_imdecode_ok: {naive_decoded}")
    if not raw_log:
        print("no packets received — join the drone WiFi first")
        return None
    p0 = raw_log[0]
    meta = parse_packet(p0)
    print("--- first packet ---")
    print(f"  raw_len={len(p0)} hdr={p0[:8].hex()} eof_byte={p0[1] if len(p0)>1 else None}")
    if meta:
        print(
            f"  sn={meta.frame_sn} eof={meta.is_eof} frag_hint={meta.frag_hint} "
            f"payload_len={len(meta.payload)} starts_soi={meta.payload[:2] == bytes([0xFF, 0xD8])}"
        )
    sample = asm.save_native_sample(os.path.join(native_dir, cam))
    print("--- native format ---")
    print(f"  jpeg_sof_formats: {s['mjpeg_native_formats']}")
    print(f"  opencv_decoded_sizes: {decoded_sizes}")
    print(f"  header_byte7: {s['mjpeg_header_byte7']}")
    print(f"  original_jpeg_saved: {sample}")
    return {
        "cam": cam,
        "sof": s["mjpeg_native_formats"],
        "decoded": decoded_sizes,
        "byte7": s["mjpeg_header_byte7"],
        "bytes_p50": s["mjpeg_frame_bytes_p50"],
        "fps": s["mjpeg_valid_fps"],
        "sample": sample,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Probe WIFI_8K MJPEG UDP integrity / native format")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--save", default=os.environ.get("WIFI8K_SAVE_JPEG", ""))
    ap.add_argument(
        "--cam",
        choices=sorted(CAM_SELECTS),
        default="bottom" if getattr(dcfg, "CAMERA", "front") == "bottom" else "front",
        help="camera-select packet sent to the control port (none = like the official app capture)",
    )
    ap.add_argument("--sweep", action="store_true", help="run none, front, bottom in turn")
    ap.add_argument("--native-dir", default="/tmp/wifi8k_native")
    args = ap.parse_args()

    save = args.save.strip() or None
    cams = ["none", "front", "bottom"] if args.sweep else [args.cam]
    results = []
    for i, cam in enumerate(cams):
        if i:
            time.sleep(1.5)  # let 42 77 take effect before the next variant
        r = probe(
            dcfg.DRONE_IP, dcfg.VIDEO_PORT, dcfg.CONTROL_PORT,
            args.seconds, args.strict, save, cam, args.native_dir,
        )
        if r:
            results.append(r)
    if len(cams) > 1:
        print("=== sweep summary ===")
        for r in results:
            print(
                f"  cam={r['cam']:<6} sof={r['sof']} decoded={r['decoded']} "
                f"byte7={r['byte7']} bytes_p50={r['bytes_p50']} fps={r['fps']}"
            )
    return 0 if results else 2


if __name__ == "__main__":
    raise SystemExit(main())
