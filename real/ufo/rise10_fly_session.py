"""REAL FLIGHT sitting: join the drone WiFi, run rise10.py --fly (it asks you to type GO), ALWAYS return home.
SPACE = motors off at once. Any other key = land. Extra arguments are passed on (--thr-only, --hold S, --cam-back).
"""
import os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
SSID, HOME, IP = "WIFI-UFO-b08741", "Ori", "192.168.1.1"


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.stdout + r.stderr


def on(s):
    return f": {s}" in sh("netsh wlan show interfaces")


print("REAL FLIGHT. Drone on the floor facing the picture, room clear, keep this window in front.")
print("SPACE = motors off at once.  Any other key = land.")
input("Press Enter to switch the PC to the drone WiFi (internet is off until the end)...")
try:
    for _ in range(4):
        sh(f'netsh wlan connect name="{SSID}" ssid="{SSID}"')
        for _ in range(10):
            time.sleep(1)
            if on(SSID):
                break
        if on(SSID):
            break
    ok = any("TTL=" in sh(f"ping -n 1 -w 500 {IP}") or time.sleep(1) for _ in range(15))
    print("on drone WiFi:", on(SSID), "| drone answers:", ok)
    if ok:
        env = dict(os.environ, OPENCV_FFMPEG_LOGLEVEL="-8")
        subprocess.run([sys.executable, os.path.join(HERE, "rise10.py"), "--fly", *sys.argv[1:]], env=env)
finally:
    print("returning to", HOME)
    for _ in range(5):
        sh(f'netsh wlan connect name="{HOME}"')
        time.sleep(6)
        if on(HOME):
            print("back on", HOME)
            break
    print("DONE.")
