#!/usr/bin/env python3
"""Live measurement of WIFI_8K UDP MJPEG integrity (no motors / no flight control).

  cd real/ufo && source .venv/bin/activate
  WIFI8K_SAVE_JPEG=/tmp/wifi8k_jpg python wifi8k_video_probe.py --seconds 8 --strict

Compares proper header-aware reassembly against the old naive concat path on the
same datagrams, and prints packet/frame statistics.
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
CAM_SELECT = (
    b"\x06\x01" if getattr(dcfg, "CAMERA", "front") != "bottom" else b"\x06\x02"
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Probe WIFI_8K MJPEG UDP integrity")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--save", default=os.environ.get("WIFI8K_SAVE_JPEG", ""))
    args = ap.parse_args()

    ip = dcfg.DRONE_IP
    vport = dcfg.VIDEO_PORT
    cport = dcfg.CONTROL_PORT
    save = args.save.strip() or None
    asm = Wifi8kMjpegAssembler(strict=args.strict, save_dir=save, save_max=60)
    raw_log = []
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(0.5)
    ctl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    t_end = time.time() + args.seconds
    print(f"probing {ip}:{vport} for {args.seconds}s  strict={args.strict} save={save or '-'}")
    try:
        sock.sendto(APP_MODE_ON, (ip, vport))
        try:
            ctl.sendto(CAM_SELECT, (ip, cport))
        except OSError:
            pass
        while time.time() < t_end:
            try:
                chunk, _ = sock.recvfrom(65535)
            except (socket.timeout, OSError):
                try:
                    sock.sendto(APP_MODE_ON, (ip, vport))
                    ctl.sendto(CAM_SELECT, (ip, cport))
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
            asm.note_decode(assembled, img is not None)
    finally:
        sock.close()
        ctl.close()

    naive_frames = naive_concat_extract(raw_log)
    naive_polluted = 0
    naive_decoded = 0
    for nf in naive_frames:
        # Header pollution: any non-first packet header appears inside JPEG.
        for d in raw_log[1:20]:
            if len(d) >= 8 and d[:8] in nf[2:-2]:
                naive_polluted += 1
                break
        if cv2.imdecode(np.frombuffer(nf, dtype=np.uint8), cv2.IMREAD_COLOR) is not None:
            naive_decoded += 1

    s = asm.stats()
    print("--- proper assembler ---")
    for k in sorted(s):
        if k == "mjpeg_header_samples":
            print(f"  {k}: {s[k]}")
        else:
            print(f"  {k}: {s[k]}")
    print("--- naive concat on same datagrams (first batch) ---")
    print(f"  datagrams_sampled: {len(raw_log)}")
    print(f"  naive_frames: {len(naive_frames)}")
    print(f"  naive_frames_with_embedded_hdr: {naive_polluted}")
    print(f"  naive_frames_imdecode_ok: {naive_decoded}")
    if not raw_log:
        print("no packets received — join the drone WiFi first")
        return 2
    # Show first packet header anatomy.
    p0 = raw_log[0]
    meta = parse_packet(p0)
    print("--- first packet ---")
    print(f"  raw_len={len(p0)} hdr={p0[:8].hex()} eof_byte={p0[1] if len(p0)>1 else None}")
    if meta:
        print(
            f"  sn={meta.frame_sn} eof={meta.is_eof} frag_hint={meta.frag_hint} "
            f"payload_len={len(meta.payload)} starts_soi={meta.payload[:2] == bytes([0xFF, 0xD8])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
