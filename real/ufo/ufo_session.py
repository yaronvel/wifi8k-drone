"""Run one drone script on the drone WiFi and ALWAYS return to the home WiFi:  python ufo_session.py SCRIPT.py [args]
The PC leaves the home WiFi only after you press Enter (the internet is off until the end)."""
import os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
SSID, HOME, IP = "WIFI-UFO-b08741", "Ori", "192.168.1.1"


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.stdout + r.stderr


def on(s):
    return f": {s}" in sh("netsh wlan show interfaces")


T_START = time.time()
input(f"Press Enter to switch the PC to the drone WiFi and run {sys.argv[1]} ...")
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
        subprocess.run([sys.executable, os.path.join(HERE, sys.argv[1]), *sys.argv[2:]], env=env, cwd=HERE)
finally:
    print("returning to", HOME)
    for _ in range(5):
        sh(f'netsh wlan connect name="{HOME}"')
        time.sleep(6)
        if on(HOME):
            print("back on", HOME)
            break
    # share what was flown: every flight recorded in this sitting goes to results/<day>/ in the repo (h264, so it
    # plays in a browser) and is pushed, so the team can watch it. Needs the internet, hence after the WiFi switch.
    try:
        import glob, shutil
        FF = r"C:\Users\User\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-7.1.1-full_build\bin\ffmpeg.exe"
        new = [d for d in glob.glob(os.path.join(HERE, "flights", "*")) if os.path.getmtime(d) >= T_START
               and os.path.exists(os.path.join(d, "video.mp4")) and os.path.getsize(os.path.join(d, "video.mp4")) > 50000]
        for d in new:
            name = os.path.basename(d); day = name[:8]
            dst = os.path.join(HERE, "results", day); os.makedirs(dst, exist_ok=True)
            mp4 = os.path.join(dst, name + ".mp4")
            subprocess.run([FF, "-nostdin", "-loglevel", "error", "-y", "-i", os.path.join(d, "video.mp4"),
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-vf", "scale=640:480:flags=neighbor", mp4])
            shutil.copy(os.path.join(d, "log.csv"), os.path.join(dst, name + ".csv"))
            ref = os.path.join(d, "reference.jpg")              # wall_hover saves the frame it locked on (Yaron, 4a0bd6d)
            if os.path.exists(ref):
                shutil.copy(ref, os.path.join(dst, name + "-reference.jpg"))
            frames = os.path.join(d, "frames")                  # every frame the matcher saw (Yaron, f1eb313)
            if os.path.isdir(frames):
                shared_frames = os.path.join(dst, name + "-frames")
                if os.path.isdir(shared_frames):
                    shutil.rmtree(shared_frames)
                shutil.copytree(frames, shared_frames)
            print("shared:", mp4)
        if new:
            repo = os.path.dirname(os.path.dirname(HERE))
            for cmd in (["git", "add", "real/ufo/results"], ["git", "commit", "-q", "-m", "Toy drone flight recordings " + time.strftime("%Y-%m-%d %H:%M")],
                        ["git", "push", "-q"]):
                subprocess.run(cmd, cwd=repo)
            print("pushed", len(new), "flight(s) to the repo: real/ufo/results/")
    except Exception as e:
        print("could not share the flight:", repr(e))
    print("DONE.")
