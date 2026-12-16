# Connect to the drone's WiFi for ~40 s, look (listen / TCP connect / HTTP+RTSP GET only, no flight
# commands), then ALWAYS reconnect to the home WiFi "Ori". Output: ufo_probe.txt + any captured bytes.
import os, socket, subprocess, time, json, concurrent.futures as cf
DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(DIR, "ufo_probe.txt")
SSID, HOME = "WIFI-UFO-b08741", "Ori"
log = open(OUT, "w", encoding="utf-8")
def p(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n"); log.flush()
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return (r.stdout or "") + (r.stderr or "")

PROFILE = f"""<?xml version="1.0"?>
<WLANProfile xmlns="http://www.microsoft.com/networking/WLAN/profile/v1">
 <name>{SSID}</name><SSIDConfig><SSID><name>{SSID}</name></SSID></SSIDConfig>
 <connectionType>ESS</connectionType><connectionMode>manual</connectionMode>
 <MSM><security><authEncryption><authentication>open</authentication><encryption>none</encryption>
 <useOneX>false</useOneX></authEncryption></security></MSM></WLANProfile>"""

def gateway():
    out = sh("ipconfig")
    blk = out.split("Wireless LAN adapter")
    for b in blk[1:]:
        if "Default Gateway" in b:
            for line in b.splitlines():
                if "Default Gateway" in line and line.split(":")[-1].strip():
                    return line.split(":")[-1].strip(), b
    return None, out

def tcp_open(ip, port):
    s = socket.socket(); s.settimeout(0.4)
    try:
        s.connect((ip, port)); return port
    except Exception:
        return None
    finally:
        s.close()

def grab(ip, port, req=None, n=1500, t=2.0):
    s = socket.socket(); s.settimeout(t)
    try:
        s.connect((ip, port))
        if req: s.sendall(req)
        data = b""; end = time.time() + t
        while len(data) < n and time.time() < end:
            try:
                c = s.recv(4096)
            except socket.timeout:
                break
            if not c: break
            data += c
        return data
    except Exception as e:
        return f"ERR {e}".encode()
    finally:
        s.close()

try:
    p("start", time.strftime("%H:%M:%S"))
    pf = os.path.join(DIR, "ufo_profile.xml"); open(pf, "w").write(PROFILE)
    p(sh(f'netsh wlan add profile filename="{pf}" user=current').strip())
    SCAN = ("powershell -NoProfile -Command \"Add-Type -AssemblyName System.Runtime.WindowsRuntime;"
            "$m=[System.WindowsRuntimeSystemExtensions].GetMethods()|?{$_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1};"
            "$o=$m|?{$_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'}|select -First 1;"
            "$x=$m|?{$_.GetParameters()[0].ParameterType.Name -eq 'IAsyncAction'}|select -First 1;"
            "[Windows.Devices.WiFi.WiFiAdapter,Windows.System.Devices,ContentType=WindowsRuntime]|Out-Null;"
            "$t=$o.MakeGenericMethod([System.Collections.Generic.IReadOnlyList[Windows.Devices.WiFi.WiFiAdapter]]).Invoke($null,@([Windows.Devices.WiFi.WiFiAdapter]::FindAllAdaptersAsync()));$t.Wait();$a=$t.Result[0];"
            "$s=$x.Invoke($null,@($a.ScanAsync()));$s.Wait();$a.NetworkReport.AvailableNetworks|?{$_.Ssid -like 'WIFI-UFO*'}|%{$_.Ssid+' '+$_.SignalBars+' bars'}\"")
    for attempt in range(3):   # fresh scan right before each connect ("network not available" = stale list)
        p("scan:", sh(SCAN).strip() or "drone network NOT seen")
        p(sh(f'netsh wlan connect name="{SSID}" ssid="{SSID}"').strip())
        time.sleep(8)
        if f": {SSID}" in sh("netsh wlan show interfaces"):
            break
        p("attempt", attempt + 1, "not connected")
    gw, blk = None, ""
    for i in range(20):   # wait until we are really on the drone's WiFi, then for its IPv4 gateway
        time.sleep(1)
        if f": {SSID}" not in sh("netsh wlan show interfaces"):
            continue
        blk = sh("ipconfig")
        import re
        m = [x for x in re.findall(r"(\d+\.\d+\.\d+\.\d+)", blk.split("Wireless LAN adapter")[-1].split(" adapter ")[0])]
        ips = [x for x in m if not x.startswith("255.")]
        # ipconfig order: IPv4, mask, gateway -> the IPv4 address that is not ours is the gateway
        if len(ips) >= 2 and not ips[0].startswith("169.254"):
            gw = ips[-1]; break
    p("on drone wifi:", f": {SSID}" in sh("netsh wlan show interfaces"), "gateway:", gw)
    p("gateway:", gw)
    p(blk[:1500] if isinstance(blk, str) else "")
    if gw:
        p(sh(f"ping -n 2 -w 500 {gw}").strip())
        with cf.ThreadPoolExecutor(300) as ex:
            ports = [x for x in ex.map(lambda q: tcp_open(gw, q), range(1, 10001)) if x]
        extra = [x for x in (10000, 15000, 18080, 20000, 30000, 40000, 50000, 55555, 60000) if tcp_open(gw, x)]
        p("open TCP ports:", ports + extra)
        for port in ports + extra:
            d = grab(gw, port, None, 600, 1.5)
            p(f"--- {port} raw (no request): {d[:200]!r}")
            d = grab(gw, port, b"GET / HTTP/1.0\r\n\r\n", 1500, 2)
            p(f"--- {port} HTTP GET /: {d[:400]!r}")
            if port in (554, 7070, 8554):
                d = grab(gw, port, f"OPTIONS rtsp://{gw}:{port}/ RTSP/1.0\r\nCSeq: 1\r\n\r\n".encode(), 800, 2)
                p(f"--- {port} RTSP OPTIONS: {d[:400]!r}")
        # passive: who else is on this WiFi (the remote's screen board) and anything broadcast to us
        p(sh("arp -a").strip())
        u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); u.settimeout(0.5)
        try:
            u.bind(("0.0.0.0", 0)); p("udp listen port", u.getsockname()[1])
        except Exception as e:
            p("udp bind", e)
except Exception as e:
    p("ERROR", repr(e))
finally:
    p("reconnecting to", HOME)
    for i in range(5):
        p(sh(f'netsh wlan connect name="{HOME}"').strip())
        time.sleep(6)
        out = sh("netsh wlan show interfaces")
        if f"SSID                   : {HOME}" in out or f": {HOME}\n" in out.replace("\r", ""):
            p("back on", HOME); break
    p(sh("netsh wlan show interfaces"))
    p("end", time.strftime("%H:%M:%S"))
    log.close()
