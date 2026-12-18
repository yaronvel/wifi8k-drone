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
TAKEOFF_THR = 180  # = center 128 + 52
# Minimum absolute thr that spins props on this airframe (approx)
SPIN_MIN_THR = 173

# Camera: "front" -> UDP 06 01 on control port; "bottom" -> 06 02
CAMERA = "front"
# Display orientation after decode: 0 | 90 | 180 | 270 (clockwise)
VIDEO_ROTATE = 270
# Drop incomplete / length-mismatched / bad-marker JPEGs instead of showing them.
# Also honored by env WIFI8K_VIDEO_STRICT=1
VIDEO_STRICT = True
# Save assembled JPEG bytes (before decode) for offline investigation; "" disables.
# Also honored by env WIFI8K_SAVE_JPEG=/path
VIDEO_SAVE_JPEG = ""
VIDEO_SAVE_JPEG_MAX = 40
# Optical-flow preprocessing. The live default is the measured clahe_det_always
# config: CLAHE clip 1.2, 8x8 tiles, detection only. Lucas-Kanade still sees the
# original grayscale. WIFI8K_PREPROCESS=none launches the previous baseline.
PREPROCESS = "clahe"  # none|unsharp|clahe|bilateral|bilateral_unsharp|clahe_unsharp|gaussian
PREPROCESS_MODE = "detection_only"  # full|detection_only
PREPROCESS_PARAMS = {"clip": 1.2, "tile": 8}
# Photometric normalization and CLAHE-on-failure. "none" leaves matching unchanged.
PHOTO_NORM = "none"  # none|mean_shift|mean_std|robust_percentile|robust_affine|local_mean|local_contrast
PHOTO_NORM_APPLY = "both"  # flow|wide|both
PHOTO_NORM_PARAMS = {}
RECOVERY = "none"  # none|fail_only|low_inliers|low_confidence|brightness|before_replace

# --- Match pipeline: joint gradient primary, no fallback ---
# MATCH_ALGO: "joint" (default exclusive) | "gradient" | "ecc" | "lk"
MATCH_ALGO = "joint"
MATCH_PRIMARY = "joint"
MATCH_FALLBACK = "none"

# --- Joint gradient correlation (primary) ---
JOINT_PATCH = 48
JOINT_STRIDE = 24
JOINT_MAX_PATCHES = 12
JOINT_SEARCH_RADIUS = 24
JOINT_BUDGET_MS = 40.0
JOINT_MIN_ENERGY = 0.18
JOINT_MIN_SCORE = 0.10
JOINT_MIN_PEAK_MARGIN = 0.03  # diagnostic only (not an acceptance gate)
JOINT_MIN_CONTRIBUTING = 3
JOINT_OVERLAP_MIN = 0.45  # full-quality overlap
JOINT_OVERLAP_CONTROL_MIN = 0.10  # still usable for control; triggers immediate local rekey
JOINT_SCALE_BASELINE_FRAC = 0.28
# In-plane rotation candidates (degrees). Set to [0] to restore zero-rotation matcher.
JOINT_ROTATION_CANDIDATES_DEG = [-3.0, -1.5, 0.0, 1.5, 3.0]
JOINT_SCALE_CANDIDATES = [0.94, 0.97, 1.00, 1.03, 1.06]
# Independent per-axis / scale acceptance margins (full score volume).
MIN_MARGIN_X = 0.02
MIN_MARGIN_Y = 0.02
MIN_MARGIN_SCALE = 0.005
TRANSLATION_EXCLUSION_PX = 5.0
SCALE_EXCLUSION = 0.04

# Visual motion estimator: "lk_sim2" (default) | "joint" (legacy rollback).
# Env WIFI8K_VISUAL_ESTIMATOR overrides.
import os as _os_vis

VISUAL_ESTIMATOR = str(
    _os_vis.environ.get("WIFI8K_VISUAL_ESTIMATOR", "lk_sim2") or "lk_sim2"
).strip().lower()

# LK+Sim2 controller XY representation (WIFI8K_LK_SIM2_XY):
#   legacy         — center displacement of accumulated forward warp (old behavior)
#   inc_sum        — sum of incremental center translations (no rotation×Y coupling)
#   inverse_center — current center in reference coords via -A^{-1} t (centered)
LK_SIM2_XY = str(
    _os_vis.environ.get("WIFI8K_LK_SIM2_XY", "inc_sum") or "inc_sum"
).strip().lower()

# When using lk_sim2: never block the primary path on edge-normal.
#   async — default: edge-normal owns s on a background worker; LK publishes x/y immediately
#   off   — disable edge-normal; LK scale may drive pitch (not recommended after 190413)
#   sync  — old blocking behavior (not recommended; drops frames)
LK_SIM2_EDGE_NORMAL = str(
    _os_vis.environ.get("WIFI8K_LK_SIM2_EDGE_NORMAL", "async") or "async"
).strip().lower()
# How long an async edge-normal scale may be reused/propagated onto later frames (ms).
LK_SIM2_EDGE_ASYNC_MAX_AGE_MS = float(
    _os_vis.environ.get("WIFI8K_LK_SIM2_EDGE_ASYNC_MAX_AGE_MS", "250") or 250
)

# Axis command expiration when evidence is stale (ms). 0 disables.
VISUAL_CMD_EXPIRE_MS = float(_os_vis.environ.get("WIFI8K_VISUAL_CMD_EXPIRE_MS", "350") or 350)
# Reject velocity samples when |Δpos| exceeds this over one capture step (px).
VISUAL_VX_JUMP_REJECT_PX = float(_os_vis.environ.get("WIFI8K_VISUAL_VX_JUMP_REJECT_PX", "40") or 40)

del _os_vis

# --- Edge-normal scale (exclusive authority for s / conf_s) ---
# Always estimated after joint. Translation stays from joint; scale uses edge only
# (no joint-scale fallback). Direction-only gates follow offline calibration.
EDGE_NORMAL_SCALE_ENABLE = True
EDGE_NORMAL_ALWAYS = True  # always estimate edge scale (not only when joint scale invalid)
EDGE_NORMAL_COMPLEMENT = True  # apply edge scale into the measurement used for control
EDGE_NORMAL_DIRECTION_REQUIRE_SCALE_VALID = False
EDGE_NORMAL_DIRECTION_MAX_MEDIAN_RESIDUAL = 3.0
EDGE_NORMAL_DIRECTION_MIN_SIGNIFICANCE = 2.0
EDGE_NORMAL_SPATIAL_DIRECTION_VETO = True

# --- Independent gradient multi-patch (optional via MATCH_ALGO=gradient) ---
GRAD_EPS = 8.0
GRAD_PATCH = 48
GRAD_STRIDE = 24
GRAD_MAX_PATCHES = 12
GRAD_SEARCH_RADIUS = 24
GRAD_MIN_SCORE = 0.55
GRAD_MIN_PEAK_MARGIN = 0.05
GRAD_MIN_INLIERS = 5
GRAD_MIN_INLIER_RATIO = 0.60
GRAD_TRANS_MIN_SUPPORT = 4
GRAD_TRANS_MIN_RATIO = 0.60
GRAD_BUDGET_MS = 25.0
GRAD_MULTI_SCALE = True
GRAD_SCALE_BASELINE_FRAC = 0.35
GRAD_SCALE_MAD_MAX = 0.08
GRAD_SCALE_RANSAC_AGREE = 0.06

# --- ECC (optional via MATCH_ALGO=ecc) ---
# Accept when supporting_cells >= ECC_MIN_SUPPORT_CELLS (and row/col spreads).
# ECC_MIN_SUPPORT_RATIO is diagnostic only — do not raise the accept floor above MIN.
ECC_GRID_COLS = 6
ECC_GRID_ROWS = 4
ECC_CELL_MIN_STD = 2.0
ECC_CELL_MIN_ZNCC = 0.55
ECC_MIN_SUPPORT_CELLS = 6
ECC_MIN_SUPPORT_RATIO = 0.65
ECC_MIN_SUPPORT_COLS = 3
ECC_MIN_SUPPORT_ROWS = 2
# Absolute pose gate inlier floor — aligned with joint contributing-patch floor.
MIN_ABS_INLIERS = JOINT_MIN_CONTRIBUTING
# Soft-rekey "thin support" floor — method-aware at runtime; default matches joint.
SOFT_REKEY_BELOW = JOINT_MIN_CONTRIBUTING

# --- Local reacquisition when absolute tracking is LOST ---
# No cooldown between successive local references. On LOST, acquire immediately
# (skip acquire delay) and allow activation even past the normal reset cap.
LOCAL_MIN_RESET_INTERVAL_S = 0.0
LOCAL_ACQUIRE_DELAY_S = 0.0
LOCAL_VALIDATE_FRAMES_WHEN_LOST = 1
LOCAL_IGNORE_MAX_RESETS_WHEN_LOST = True

# --- Two-tier reference sharpness (soft-rekey + local acquisition) ---
# preferred >= REF_SHARP_PREFERRED; secondary in [REF_SHARP_SECONDARY, preferred);
# below secondary is rejected as a new reference (still usable for tracking).
REF_SHARP_PREFERRED = 35.0
REF_SHARP_SECONDARY = 8.0

# --- Legacy WIFI-UFO (PROFILE = "ufo") ---
UFO_IP = "192.168.1.1"
UFO_CONTROL_PORT = 7099
UFO_RTSP_URL = "rtsp://192.168.1.1:7070/webcam"
