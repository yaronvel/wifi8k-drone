"""One sitting with the drone, motors OFF the whole time: teach 10 cm, then a 20 s hand test.
Run it in a terminal you can see. The PC leaves the home WiFi only after the first Enter and ALWAYS returns to it.
"""
import os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
SSID, HOME, IP = "WIFI-UFO-b08741", "Ori", "192.168.1.1"


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.stdout + r.stderr


def on(s):
    return f": {s}" in sh("netsh wlan show interfaces")


def rise(*args):
    env = dict(os.environ, OPENCV_FFMPEG_LOGLEVEL="-8")      # hide the "dropping frame" lines
    return subprocess.run([sys.executable, os.path.join(HERE, "rise10.py"), *args], env=env).returncode


print("MOTORS STAY OFF in this whole session.")
print("Step 1 (teach): drone on the floor facing the picture -> Enter -> lift it straight up 10 cm -> Enter.")
print("Step 2 (hand test, 20 s): put it back on the floor, then move it by hand: up, down, left, right, closer.")
input("Press Enter to switch the PC to the drone WiFi and start (internet is off until the end)...")
try:
    for _ in range(4):
        sh(f'netsh wlan connect name="{SSID}" ssid="{SSID}"')
        for _ in range(10):
            time.sleep(1)
            if on(SSID):
                break
        if on(SSID):
            break
    ok = False
    for _ in range(15):
        if "TTL=" in sh(f"ping -n 1 -w 500 {IP}"):
            ok = True
            break
        time.sleep(1)
    print("on drone WiFi:", on(SSID), "| drone answers:", ok)
    if ok:
        if rise("--teach") == 0:
            cam = input("Put the drone back on the FLOOR, same spot. Press Enter, then move it by hand for 20 s...")
            rise("--dry")
        else:
            print("teach did not finish -> skipping the hand test")
finally:
    print("returning to", HOME)
    for _ in range(5):
        sh(f'netsh wlan connect name="{HOME}"')
        time.sleep(6)
        if on(HOME):
            print("back on", HOME)
            break
    print("DONE. You can close this tab.")
