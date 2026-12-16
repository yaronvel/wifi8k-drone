# Live video window from the drone (motors off): keeps the RTSP alive with 08 01 + heartbeat, shows it in ffplay.
# Close the window to stop.
import socket, subprocess, threading, time
IP, PORT = "192.168.1.1", 7099
FFPLAY = r"C:\Users\User\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-7.1.1-full_build\bin\ffplay.exe"
stop = threading.Event()
def keepalive():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); hb = 0
    while not stop.is_set():
        try:
            s.sendto(b"\x08\x01", (IP, PORT))
            if time.time() - hb > 1: s.sendto(b"\x01\x01", (IP, PORT)); hb = time.time()
        except OSError:
            pass
        time.sleep(0.05)
threading.Thread(target=keepalive, daemon=True).start()
time.sleep(1.5)
subprocess.run([FFPLAY, "-hide_banner", "-loglevel", "error", "-window_title", "Drone live (WIFI-UFO)",
                "-fflags", "nobuffer", "-flags", "low_delay", "-framedrop", "-rtsp_transport", "udp",
                "-vf", "scale=480:640", "-x", "480", "-y", "640", f"rtsp://{IP}:7070/webcam"])
stop.set()
