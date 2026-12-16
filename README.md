# wifi8k-drone

Port of **cave-drone-gz** (wall-hover-roll-push + main console/replay UI) for the
**WIFI_8K_** toy drone (`WIFI_8K_W488b11`), not the older WIFI-UFO / UDP 7099 unit.

**Start here for the real drone:** [WIFI8K.md](WIFI8K.md) — console, wall-hover, recording relay.

Hardware config: `real/ufo/drone_config.py`.

---

# cave-drone-gz (upstream sim)

סימולציה של רחפן אוטונומי במערות ובמנהרות (בהשראת DARPA SubT), על **PX4 SITL + Gazebo Harmonic + ROS 2**.
**שלב 1:** מידול האווירודינמיקה שהרחפן עצמו יוצר בחלל צר: אפקט קרקע, יניקת תקרה וקיר, זרימה חוזרת (recirculation) ואבק. רק אחרי זה עוברים לניווט אוטונומי (SLAM / ראייה).

Autonomous cave/tunnel drone simulation (DARPA SubT style) on **PX4 SITL + Gazebo Harmonic + ROS 2**.
**Phase 1:** model the drone's *own* near-surface aerodynamics in confined spaces before autonomy.

> פרויקט "רחפן למנהרות". סימולטור ה-Python הקל נמצא בריפו נפרד: `drone-sim`.
> Part of the tunnel-drone project. The lightweight Python simulator lives in the separate `drone-sim` repo.

## Layout

| path | what |
|---|---|
| `scripts/setup_ubuntu.sh` | התקנה מלאה ל-Ubuntu 22.04/24.04: Gazebo Harmonic, ROS 2 (Humble/Jazzy) + ros_gz + PlotJuggler, PX4 v1.16 SITL, Micro XRCE-DDS Agent, px4_msgs, והפלאגין. אפשר להריץ שוב בבטחה. |
| `scripts/launch_headless.sh [world]` | Gazebo בלי GUI, PX4 עם x500, סוכן uXRCE-DDS, ו-MAVLink ל-QGroundControl. |
| `scripts/fly_test.py ground\|wall\|narrow\|all` | טיסות offboard לפי תסריט, ויוצא CSV ו-PNG לכל בדיקה. |
| `scripts/stop.sh` | עוצר את מה שה-launch הפעיל, לפי PID בלבד. |
| `plugins/cave_aero/` | **CaveAero**: system plugin ב-C++ ל-gz-sim 8. |
| `worlds/gen_worlds.py` | מייצר את העולמות: `tunnel_box` (גאומטריה ידועה), `tunnel_box_noaero` (אותה מנהרה בלי הפלאגין, לבדיקת A/B), `subt_cave` (אריחי מערה של SubT מ-Fuel), `open_air`. |
| `deploy/deploy-yaron.sh [dir]` | Yaron's own folder on the site: uploads `yaron-web/` (or `dir`) to https://cave.16-76-185-174.sslip.io/yaron/ as user `yaron` with his own SSH key. Mirrors the folder. |

## Quick start (Ubuntu / WSL2 / EC2)

```bash
bash scripts/setup_ubuntu.sh                 # ~1 h first time, ~20 GB
bash scripts/launch_headless.sh tunnel_box   # terminal 1
python3 scripts/fly_test.py all              # terminal 2  -> logs/latest/*.csv, *.png
```

- **QGroundControl:** ב-WSL2 ה-MAVLink נשלח אוטומטית ל-Windows (UDP 14550), אז פשוט פותחים QGC. בשרת: `QGC_IP=<ip>`, או מוסיפים ב-QGC חיבור UDP ל-`<server>:14555`. ב-EC2 פותחים את UDP 14555 רק ל-IP שלך.
- **גרפים:** `BRIDGE=1 bash scripts/launch_headless.sh` ואז `ros2 run plotjuggler plotjuggler`. הנושאים הם `/cave_aero/*`.
- **בלי ROS:** `gz topic -e -t /cave_aero/ground_ratio`.

## CaveAero: what it models

The plugin is a world system. It finds the PX4 model (`x500_0`) and uses the **Physics system's ray casting** (`components::RaycastData`), so it needs no rendering engine and runs headless on a CPU-only machine. Per rotor, thrust is read from the rotor joint speed (`T = k_f w^2`, the same motor model PX4 uses), so every effect scales with the actual throttle.

| effect | rays | force | form (coefficients are placeholders until Phase 1A CFD fit) |
|---|---|---|---|
| Ground effect | 1 down per rotor | extra lift **at each rotor**, so a ledge under one side also tilts the drone | Cheeseman–Bennett `1/(1-(R/4z)²)`, capped at 1.4 |
| Ceiling effect | 1 up per rotor | extra lift, i.e. a pull toward the ceiling | `1/(1-(R/z)²/k1)`, k1 = 6.924 (Sanchez-Cuevas 2017 form), capped at 1.6 |
| Wall suction (Coandă) | 8 horizontal from the body | lateral pull toward each near wall | `k·T·(R/d)²`, fading to 0 at 6R, capped at 25 % of T |
| Recirculation | all of the above | correlated random force + torque | Ornstein–Uhlenbeck, σ ∝ thrust × confinement |
| Brownout | floor ray | `dust` level 0..1 (published; particle emitter / sensor degradation later) | floor proximity × thrust/hover |

Published at 50 Hz (`gz.msgs.Double`): `floor_dist ceil_dist wall_dist ground_ratio ceiling_ratio wall_force turb_force confinement dust thrust` (`-1` means no surface in range).

Every coefficient can be set from the world SDF (`<wall_k>`, `<ge_max_ratio>`, …), and each effect can be switched off (`<enable_wall>false</enable_wall>`). The formulas are kept in `src/AeroModel.cc`, apart from Gazebo, so they can be replaced by lookup tables fitted from OpenFOAM / RotorPy (Phase 1A). `test/test_aero_model.cc` checks the textbook limits.

## Next (from the project plan)

1. Fit the coefficients: OpenFOAM / RotorPy for a 7" quad in a 1–2 m tunnel, giving tables per effect.
2. Dust: particle emitter + degrade the lidar / camera according to `dust`.
3. Natural cave airflow: Venturi in narrow sections, chimney gusts at entrances.
4. The real drone (Gal's 7": Kakute H7 + Jetson Orin Nano): its own airframe instead of the x500.
5. Phase 2 (GPU): cameras, 3D lidar, SLAM in `subt_cave`.
