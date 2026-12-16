"""PC side of the ESP32 WiFi sniffer (sniffer/ufo_sniff): what the remote's red board and the drone say.

    python ufo_sniff.py COM5            # live: prints the small UDP packets, writes sniff/<time>.pcap
    python ufo_sniff.py COM5 --all      # also print the big (video) packets' headers

The pcap opens in Wireshark (802.11 frames; video frames are cut to 200 bytes).
Every 3 s it prints a summary: packets and bytes per (source -> destination:port), so you can see at once
whether the red board sends flight commands (small packets to 192.168.1.1:7099 like `03 66 ...`) or only
asks for video.
"""
import os, struct, sys, time
from collections import Counter

import serial

HERE = os.path.dirname(os.path.abspath(__file__))


def parse(frame):
    """802.11 frame (no FCS) -> dict or None. Open network: LLC/SNAP -> IPv4 -> UDP/TCP."""
    if len(frame) < 24:
        return None
    fc0, fc1 = frame[0], frame[1]
    ftype, sub = (fc0 >> 2) & 3, (fc0 >> 4) & 0xF
    mac = lambda o: ":".join(f"{b:02x}" for b in frame[o:o + 6])
    d = dict(type=ftype, sub=sub, a1=mac(4), a2=mac(10), a3=mac(16))
    if ftype == 0:
        d["kind"] = {0: "assoc-req", 1: "assoc-resp", 4: "probe-req", 5: "probe-resp", 10: "disassoc",
                     11: "auth", 12: "deauth"}.get(sub, f"mgmt{sub}")
        return d
    if ftype != 2 or fc1 & 0x40:                       # data only, not encrypted
        return d
    h = 24 + (6 if (fc1 & 3) == 3 else 0) + (2 if sub & 8 else 0)
    llc = frame[h:h + 8]
    if len(llc) < 8 or llc[:3] != b"\xaa\xaa\x03":
        return d
    etype = struct.unpack(">H", llc[6:8])[0]
    ip = frame[h + 8:]
    if etype != 0x0800 or len(ip) < 20:
        d["kind"] = "arp" if etype == 0x0806 else f"eth{etype:04x}"
        return d
    ihl = (ip[0] & 0xF) * 4
    proto, src, dst = ip[9], ".".join(map(str, ip[12:16])), ".".join(map(str, ip[16:20]))
    tot = struct.unpack(">H", ip[2:4])[0]
    l4 = ip[ihl:]
    d.update(src=src, dst=dst, iplen=tot)
    if proto in (6, 17) and len(l4) >= 4:
        sp, dp = struct.unpack(">HH", l4[:4])
        hl = 8 if proto == 17 else ((l4[12] >> 4) * 4 if len(l4) > 12 else 20)
        d.update(proto="udp" if proto == 17 else "tcp", sport=sp, dport=dp, payload=l4[hl:],
                 plen=tot - ihl - hl)
    else:
        d.update(proto=f"ip{proto}")
    return d


def main():
    port = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "COM5"
    show_all = "--all" in sys.argv
    os.makedirs(os.path.join(HERE, "sniff"), exist_ok=True)
    path = os.path.join(HERE, "sniff", time.strftime("%Y%m%d-%H%M%S") + ".pcap")
    pcap = open(path, "wb")
    pcap.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 105))   # 105 = IEEE 802.11
    s = serial.Serial(port, 921600, timeout=0.2)
    print("pcap ->", path)
    buf, flows, t_sum, t0 = b"", Counter(), time.time(), time.time()
    while True:
        buf += s.read(4096)
        while True:
            i = buf.find(b"\xa5\x5a")
            if i < 0:
                buf = buf[-1:]
                break
            if len(buf) < i + 5:
                buf = buf[i:]
                break
            typ, n = buf[i + 2], struct.unpack("<H", buf[i + 3:i + 5])[0]
            if len(buf) < i + 5 + n:
                buf = buf[i:]
                break
            data, buf = buf[i + 5:i + 5 + n], buf[i + 5 + n:]
            if typ == 2:
                print("[esp32]", data.decode(errors="replace"))
                continue
            if typ != 1 or len(data) < 7:
                continue
            t_us, rssi, olen = struct.unpack("<IbH", data[:7])
            fr = data[7:]
            cut = fr[:-4] if len(fr) == olen else fr          # strip the FCS when the frame is whole
            now = time.time()
            pcap.write(struct.pack("<IIII", int(now), int((now % 1) * 1e6), len(cut), max(len(cut), olen - 4)) + cut)
            d = parse(cut)
            if not d:
                continue
            if "src" in d:
                key = f"{d['src']} -> {d['dst']}:{d.get('dport', '')} {d.get('proto', '')}"
                flows[key, "pkts"] += 1
                flows[key, "bytes"] += d["iplen"]
                small = d.get("plen", 9999) <= 64
                if small or show_all:
                    pl = d.get("payload", b"")[:64].hex(" ")
                    print(f"{now - t0:7.2f}s {rssi:4d}dBm {d['src']}:{d.get('sport', '')} -> {d['dst']}:{d.get('dport', '')}"
                          f" {d.get('proto', '')} {d.get('plen', '?')}B  {pl}")
            elif "kind" in d:
                print(f"{now - t0:7.2f}s {d['kind']:10s} {d['a2']} -> {d['a1']}")
        if time.time() - t_sum > 3:
            t_sum = time.time()
            pcap.flush()
            if flows:
                print("--- last 3 s:")
                for k in sorted({k for k, _ in flows}):
                    print(f"   {k:45s} {flows[k, 'pkts']:5d} pkts {flows[k, 'bytes'] / 3 / 1024:7.1f} KB/s")
                flows.clear()


if __name__ == "__main__":
    main()
