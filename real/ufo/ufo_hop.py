# One short hop: join drone WiFi -> check the drone answers -> TAKEOFF 1 s -> hold 0.5 s -> LAND 1 s ->
# throttle 0 for 3 s -> EMERGENCY (motors off) 1.5 s -> CONTROL_OFF -> back to home WiFi "Ori".
# Records the camera during the hop. Any error after takeoff -> LAND then EMERGENCY.
import os, socket, subprocess, threading, time
DIR = os.path.dirname(os.path.abspath(__file__))
SSID, HOME, IP, PORT = "WIFI-UFO-b08741", "Ori", "192.168.1.1", 7099
FF = r"C:\Users\User\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-7.1.1-full_build\bin\ffmpeg.exe"
log = open(os.path.join(DIR, "ufo_hop.txt"), "w", encoding="utf-8")
T0 = time.time()
def p(*a):
    s = f"[{time.time()-T0:6.2f}] " + " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()
def sh(cmd, t=60):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=t)
    return (r.stdout or "") + (r.stderr or "")
def on(ssid):
    return f": {ssid}" in sh("netsh wlan show interfaces")
def ctl(roll=128, pitch=128, thr=128, yaw=128, flags=0):
    return bytes([0x03, 0x66, roll, pitch, thr, yaw, flags, roll ^ pitch ^ thr ^ yaw ^ flags, 0x99])
TAKEOFF, LAND, EMERG = 0x01, 0x02, 0x04
assert ctl() == bytes.fromhex("036680808080000099") and ctl(flags=TAKEOFF) == bytes.fromhex("036680808080010199")

s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.settimeout(0.02)
replies = []
def send_for(pkt, secs, label):
    p(label, pkt.hex(" "), f"{secs}s"); end = time.time() + secs; hb = 0
    while time.time() < end:
        s.sendto(pkt, (IP, PORT))
        if time.time() - hb > 1: s.sendto(b"\x01\x01", (IP, PORT)); hb = time.time()
        try:
            d, _ = s.recvfrom(64); replies.append(d.hex(" "))
        except (socket.timeout, OSError):
            pass
        time.sleep(0.05)

flying = False
try:
    for attempt in range(4):
        sh(f'netsh wlan connect name="{SSID}" ssid="{SSID}"')
        for _ in range(10):
            time.sleep(1)
            if on(SSID): break
        if on(SSID): break
        p("attempt", attempt + 1, "not on drone wifi")
    ok = False
    for _ in range(15):
        if "192.168.1." in sh("ipconfig") and "TTL=" in sh(f"ping -n 1 -w 500 {IP}"):
            ok = True; break
        time.sleep(1)
    p("on drone wifi + ping:", ok, sh(f"ping -n 3 -w 500 {IP}").strip().splitlines()[-1] if ok else "")
    if ok:
        send_for(b"\x08\x01", 2.0, "video keepalive")          # motors off; video comes up
        p("drone replies before takeoff:", replies[-3:])
        if not replies:
            p("ABORT: drone does not answer on 7099")
        else:
            rec = subprocess.Popen(f'"{FF}" -nostdin -loglevel error -rtsp_transport udp -i rtsp://{IP}:7070/webcam '
                                   f'-t 14 -c:v libx264 -pix_fmt yuv420p -y "{os.path.join(DIR, "ufo_hop.mp4")}"', shell=True)
            send_for(ctl(), 1.5, "neutral")
            flying = True
            send_for(ctl(flags=TAKEOFF), 1.0, "TAKEOFF")
            send_for(ctl(), 0.5, "hold")
            send_for(ctl(flags=LAND), 1.0, "LAND")
            send_for(ctl(thr=0), 3.0, "throttle 0 (descending)")
            send_for(ctl(thr=0, flags=EMERG), 1.5, "EMERGENCY motors off")
            flying = False
            send_for(b"\x08\x01", 2.0, "control off")
            rec.wait(timeout=20)
            p("replies during hop:", sorted(set(replies)))
except Exception as e:
    p("ERROR", repr(e))
    if flying:
        try:
            send_for(ctl(flags=LAND), 1.0, "LAND (error)"); send_for(ctl(thr=0), 3.0, "thr 0")
            send_for(ctl(thr=0, flags=EMERG), 1.5, "EMERGENCY (error)")
        except Exception as e2:
            p("ERROR2", repr(e2))
finally:
    s.close()
    p("reconnecting to", HOME)
    for i in range(5):
        sh(f'netsh wlan connect name="{HOME}"'); time.sleep(6)
        if on(HOME): p("back on", HOME); break
    p("end"); log.close()
