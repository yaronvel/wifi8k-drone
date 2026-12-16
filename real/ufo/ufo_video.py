# Join the drone WiFi, keep its RTSP alive with CONTROL_OFF (08 01, no motors), record ~8 s of video
# + one frame with ffmpeg, read the drone's 7099 replies, then ALWAYS return to the home WiFi "Ori".
# Protocol (E88/E99 "WIFI-UFO" family): rtsp://192.168.1.1:7070/webcam, UDP control 192.168.1.1:7099.
import os, socket, subprocess, threading, time
DIR = os.path.dirname(os.path.abspath(__file__))
SSID, HOME, IP = "WIFI-UFO-b08741", "Ori", "192.168.1.1"
FF = r"C:\Users\User\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-7.1.1-full_build\bin\ffmpeg.exe"
log = open(os.path.join(DIR, "ufo_video.txt"), "w", encoding="utf-8")
def p(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()
def sh(cmd, t=60):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=t)
    return (r.stdout or "") + (r.stderr or "")
def on_drone():
    return f": {SSID}" in sh("netsh wlan show interfaces")

stop = threading.Event(); replies = []
def keepalive():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.settimeout(0.05)
    last_hb = 0
    while not stop.is_set():
        try:
            s.sendto(b"\x08\x01", (IP, 7099))            # CONTROL_OFF: keeps video alive, motors off
            if time.time() - last_hb > 1:
                s.sendto(b"\x01\x01", (IP, 7099)); last_hb = time.time()   # heartbeat
            d, a = s.recvfrom(256)
            if len(replies) < 20: replies.append(d.hex(" "))
        except (socket.timeout, OSError):
            pass
    s.close()

try:
    p("start", time.strftime("%H:%M:%S"))
    for attempt in range(4):
        p(sh(f'netsh wlan connect name="{SSID}" ssid="{SSID}"').strip())
        for _ in range(10):
            time.sleep(1)
            if on_drone(): break
        if on_drone(): break
        p("attempt", attempt + 1, "not on drone wifi")
    ok = False
    for _ in range(15):   # wait for DHCP
        if "192.168.1." in sh("ipconfig") and sh(f"ping -n 1 -w 500 {IP}").count("TTL=") > 0:
            ok = True; break
        time.sleep(1)
    p("on drone wifi + ping:", ok)
    if ok:
        threading.Thread(target=keepalive, daemon=True).start()
        time.sleep(2)
        for tr in ("udp", "tcp"):
            mp4 = os.path.join(DIR, f"ufo_{tr}.mp4")
            out = sh(f'"{FF}" -nostdin -hide_banner -loglevel warning -rtsp_transport {tr} -i rtsp://{IP}:7070/webcam '
                     f'-t 8 -c:v libx264 -pix_fmt yuv420p -y "{mp4}"', t=25)
            size = os.path.getsize(mp4) if os.path.exists(mp4) else 0
            p(f"ffmpeg {tr}: {size} bytes", out[-600:])
            if size > 5000:
                sh(f'"{FF}" -nostdin -loglevel error -i "{mp4}" -frames:v 1 -y "{os.path.join(DIR, "ufo_frame.jpg")}"')
                break
        p("drone replies:", replies)
except Exception as e:
    p("ERROR", repr(e))
finally:
    stop.set()
    p("reconnecting to", HOME)
    for i in range(5):
        sh(f'netsh wlan connect name="{HOME}"'); time.sleep(6)
        if f": {HOME}" in sh("netsh wlan show interfaces"):
            p("back on", HOME); break
    p("end", time.strftime("%H:%M:%S")); log.close()
