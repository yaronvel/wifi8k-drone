"""Hardware / WiFi profile for this checkout (WIFI_8K_ by default).

This repo is a port of cave-drone-gz for the WIFI_8K_ (E58-style) toy drone.
Set PROFILE = "ufo" only if you are flying the older WIFI-UFO / UDP 7099 unit.
"""

# "wifi8k" | "ufo"
PROFILE = "wifi8k"

# Open WiFi SSID the drone broadcasts
DRONE_SSID = "WIFI_8K_W488b11"

# Optional: network to restore after --join style scripts ("" = remember previous)
HOME_SSID = ""

# --- WIFI_8K_ ---
DRONE_IP = "192.168.4.153"
CONTROL_PORT = 8090
VIDEO_PORT = 8080
SEND_HZ = 25
# Absolute throttle used for the takeoff pulse (0..254, center 128).
# Console can override live via the "גז המראה" control (also sets wall climb = thr−128).
TAKEOFF_THR = 240  # = center 128 + 112; 168..220 did not lift (20261216-1401..1402)
# Minimum absolute thr that spins props on this airframe (approx)
SPIN_MIN_THR = 173

# Camera: "front" -> UDP 06 01 on control port; "bottom" -> 06 02
CAMERA = "front"
# Display orientation after decode: 0 | 90 | 180 | 270 (clockwise)
VIDEO_ROTATE = 270
# Drop incomplete / length-mismatched / bad-marker JPEGs instead of showing them.
# Also honored by env WIFI8K_VIDEO_STRICT=1
VIDEO_STRICT = False
# Save assembled JPEG bytes (before decode) for offline investigation; "" disables.
# Also honored by env WIFI8K_SAVE_JPEG=/path
VIDEO_SAVE_JPEG = ""
VIDEO_SAVE_JPEG_MAX = 40

# --- Legacy WIFI-UFO (PROFILE = "ufo") ---
UFO_IP = "192.168.1.1"
UFO_CONTROL_PORT = 7099
UFO_RTSP_URL = "rtsp://192.168.1.1:7070/webcam"
