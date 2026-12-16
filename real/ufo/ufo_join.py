# Join the drone WiFi and STAY there, as long as the internet still works (through the iPhone cable).
# If the internet is lost -> go back to "Ori" automatically.
import subprocess, time, sys
SSID, HOME, IP = "WIFI-UFO-b08741", "Ori", "192.168.1.1"
def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True, encoding="utf-8", errors="replace"); return r.stdout + r.stderr
def on(s): return f": {s}" in sh("netsh wlan show interfaces")
def net(): return "TTL=" in sh("ping -n 2 -w 1000 1.1.1.1")
print("internet before:", net())
for a in range(4):
    sh(f'netsh wlan connect name="{SSID}" ssid="{SSID}"')
    for _ in range(10):
        time.sleep(1)
        if on(SSID): break
    if on(SSID): break
time.sleep(4)
drone = "TTL=" in sh(f"ping -n 2 -w 800 {IP}")
inet = net()
print("on drone wifi:", on(SSID), "drone ping:", drone, "internet:", inet)
if not inet:
    sh(f'netsh wlan connect name="{HOME}"'); time.sleep(6); print("internet lost -> back on", HOME, on(HOME)); sys.exit(1)
print("OK: drone + internet together")
