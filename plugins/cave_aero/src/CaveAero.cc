// CaveAero: Gazebo Harmonic world system that adds the drone's own near-surface
// aerodynamics in a confined tunnel / cave:
//
//   * ground effect   per rotor (ray down from each rotor)   -> extra lift + tilt torque at ledges
//   * ceiling effect  per rotor (ray up from each rotor)     -> extra lift = pull toward the ceiling
//   * wall suction    8 horizontal rays from the body        -> lateral pull toward near walls
//   * recirculation   confinement x thrust                   -> correlated random force + torque
//   * brownout        floor distance x thrust                -> dust level 0..1 (published)
//   * prop strike     physics contact of a prop's collision   -> that prop is broken: its thrust is
//                     cancelled until repaired (publish anything on <topic_prefix>/repair)
//
// Distances come from the Physics system's ray casting (components::RaycastData),
// so it works headless with no rendering engine.
// Rotor thrust is read from the rotor joint speeds (T = k_f (w * slowdown)^2), the same
// model PX4's gz MulticopterMotorModel uses, so the effects scale with real throttle.
// NOTE: the motor model spins the joint `rotorVelocitySlowdownSim` (10 for x500) times slower
// than the real rotor; <rotor_velocity_slowdown> must match it or thrust is 100x too small.
//
// Published (gz-transport, gz.msgs.Double) under <topic_prefix> (default /cave_aero):
//   floor_dist, ceil_dist, wall_dist (nearest), ground_ratio (mean), ceiling_ratio (mean),
//   wall_force, turb_force, confinement, dust, thrust, props_broken,
//   dist_front, dist_left, dist_back, dist_right   (body-frame horizontal ranges from the centre)
//   dist_front_left, dist_back_left, dist_back_right, dist_front_right   (the 45 deg diagonals)
// Bridge them to ROS 2 with ros_gz_bridge and plot in PlotJuggler / Foxglove.
//
// SDF (inside <world>):
//   <plugin filename="CaveAero" name="cave_aero::CaveAero">
//     <model_name>x500_0</model_name>        model spawned by PX4
//     <base_link>base_link</base_link>
//     <rotor_count>4</rotor_count>          rotors: rotor_<i> links, rotor_<i>_joint joints
//     <motor_constant>8.54858e-06</motor_constant>
//     <rotor_velocity_slowdown>10</rotor_velocity_slowdown>
//     <prop_strike>true</prop_strike>
//     <rotor_radius>0.14</rotor_radius>       X500 sim prop: 0.279 m
//     <ray_range>4.0</ray_range>
//     <rotor_ray_offset>0.10</rotor_ray_offset>  floor/ceiling rays start this far from the rotor
//                                                (x500: clears its own body box under the rotor)
//     <body_ray_offset>0.25</body_ray_offset>    wall rays start outside the body box (rays run
//     <diag_ray_offset>0.42</diag_ray_offset>    the 45 deg rays start beyond the prop tips (they run along the arms)
//                                                at hub height minus 6 cm, under the props)
//     ... any AeroParams field by name, e.g. <wall_k>0.08</wall_k>
//     <enable_ground>true</enable_ground> <enable_ceiling>true</enable_ceiling>
//     <enable_wall>true</enable_wall> <enable_turbulence>true</enable_turbulence>
//     <seed>1</seed>  <topic_prefix>/cave_aero</topic_prefix>
//     Range-sensor noise (only on the published distances; the physics uses the true ones):
//     <range_noise_std>0.015</range_noise_std>   gaussian, m
//     <range_noise_frac>0.01</range_noise_frac>  + this fraction of the distance (ToF / lidar spec)
//     <range_dropout>0.02</range_dropout>        chance a reading has no return (published -1)
//     <range_outlier>0.005</range_outlier>       chance of a spurious short reading
//     <range_dust_dropout>0.3</range_dust_dropout>  extra dropout at full dust (brownout blinds it)
//     The true distances are also published as <name>_true (for scoring / plots, not for pilots).
//
//   The air remembers (wake): the downwash stirs the air where the drone flies (thrust x
//   confinement), and that stirred, dusty air stays for a while (decay time wake_tau, default
//   20 s) after the drone has gone. Flying back through it later gives extra turbulence
//   (wake_turb_gain) and airborne dust. Published: wake (what the drone feels now, 0..1).
//     <wake_tau>20</wake_tau> <wake_turb_gain>1.5</wake_turb_gain> <wake_cell>0.4</wake_cell>
//   Dust the camera sees: models named dust_layer_1 / dust_layer_2 (specks, no collision) are
//   moved under the drone, drifting, when the dust level passes 0.15 / 0.45, so the downward
//   optical-flow camera really sees moving dust over the floor and PX4 gets a wrong velocity.
//   Published: dust (0..1, downwash dust + dust still airborne in the wake).
//   </plugin>

#include <gz/plugin/Register.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/components/ContactSensorData.hh>
#include <gz/sim/components/Inertial.hh>
#include <gz/sim/components/JointVelocity.hh>
#include <gz/sim/components/Model.hh>
#include <gz/sim/components/Name.hh>
#include <gz/sim/components/RaycastData.hh>
#include <gz/sim/components/Pose.hh>
#include <gz/msgs/double.pb.h>
#include <gz/msgs/empty.pb.h>
#include <gz/transport/Node.hh>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <atomic>
#include <map>
#include <unordered_map>
#include <random>
#include <string>
#include <vector>

#include "AeroModel.hh"

namespace cave_aero {

using gz::math::Pose3d;
using gz::math::Vector3d;
namespace gzs = gz::sim;
namespace comps = gz::sim::components;

class CaveAero : public gzs::System,
                 public gzs::ISystemConfigure,
                 public gzs::ISystemPreUpdate {
 public:
  void Configure(const gzs::Entity &, const std::shared_ptr<const sdf::Element> &sdf,
                 gzs::EntityComponentManager &, gzs::EventManager &) override {
    auto getS = [&](const char *k, std::string d) { return sdf->Get<std::string>(k, d).first; };
    auto getD = [&](const char *k, double d) { return sdf->Get<double>(k, d).first; };
    auto getB = [&](const char *k, bool d) { return sdf->Get<bool>(k, d).first; };

    model_name_ = getS("model_name", "x500_0");
    base_link_name_ = getS("base_link", "base_link");
    rotor_count_ = sdf->Get<int>("rotor_count", 4).first;
    kf_ = getD("motor_constant", 8.54858e-06);
    slowdown_ = getD("rotor_velocity_slowdown", 10.0);
    en_strike_ = getB("prop_strike", true);
    ray_range_ = getD("ray_range", 4.0);
    rotor_ray_offset_ = getD("rotor_ray_offset", 0.10);
    body_ray_offset_ = getD("body_ray_offset", 0.25);
    diag_ray_offset_ = getD("diag_ray_offset", 0.42);
    en_ground_ = getB("enable_ground", true);
    en_ceiling_ = getB("enable_ceiling", true);
    en_wall_ = getB("enable_wall", true);
    en_turb_ = getB("enable_turbulence", true);
    rng_.seed(sdf->Get<unsigned>("seed", 1u).first);
    wake_tau_ = getD("wake_tau", 20.0);
    wake_gain_ = getD("wake_turb_gain", 1.5);
    wake_cell_ = getD("wake_cell", 0.4);
    sensor_rng_.seed(sdf->Get<unsigned>("seed", 1u).first + 1000);
    rn_std_ = getD("range_noise_std", 0.0);
    rn_frac_ = getD("range_noise_frac", 0.0);
    rn_drop_ = getD("range_dropout", 0.0);
    rn_out_ = getD("range_outlier", 0.0);
    rn_dust_ = getD("range_dust_dropout", 0.0);

    // every AeroParams field can be overridden from SDF by its name
    p_.rotor_radius = getD("rotor_radius", p_.rotor_radius);
#define P(name) p_.name = getD(#name, p_.name)
    P(ge_min_z_over_r); P(ge_max_ratio); P(ce_k1); P(ce_min_z_over_r); P(ce_max_ratio);
    P(wall_k); P(wall_range_over_r); P(wall_max_frac); P(turb_force_k); P(turb_torque_k);
    P(turb_tau); P(conf_range_over_r); P(dust_height_over_r);
#undef P

    const std::string prefix = getS("topic_prefix", "/cave_aero");
    for (const char *t : {"floor_dist", "ceil_dist", "wall_dist", "ground_ratio", "ceiling_ratio",
                          "wall_force", "turb_force", "confinement", "dust", "thrust", "props_broken",
                          "wake", "flow_dust_drift", "wall_fx", "wall_fy", "turb_fx", "turb_fy", "prop_gap",
                          "dist_front", "dist_left", "dist_back", "dist_right",
                          "dist_front_left", "dist_back_left", "dist_back_right", "dist_front_right",
                          "dist_front_l15", "dist_front_r15", "dist_front_l30", "dist_front_r30"})
      pubs_[t] = node_.Advertise<gz::msgs::Double>(prefix + "/" + t);
    for (const char *t : {"floor_dist", "ceil_dist", "wall_dist", "dist_front", "dist_left",
                          "dist_back", "dist_right", "dist_front_left", "dist_back_left",
                          "dist_back_right", "dist_front_right", "dist_front_l15", "dist_front_r15",
                          "dist_front_l30", "dist_front_r30"})
      pubs_[std::string(t) + "_true"] = node_.Advertise<gz::msgs::Double>(prefix + "/" + t + "_true");
    node_.Subscribe(prefix + "/repair", &CaveAero::OnRepair, this);

    gzmsg << "[CaveAero] waiting for model '" << model_name_ << "' (R=" << p_.rotor_radius
          << " m, kf=" << kf_ << ")\n";
  }

  void PreUpdate(const gzs::UpdateInfo &info, gzs::EntityComponentManager &ecm) override {
    if (info.paused) return;
    if (!ready_ && !Attach(ecm)) return;
    if (!ready_) return;
    if (!ecm.HasEntity(base_)) {  // model removed (e.g. PX4 restart): look for it again
      ready_ = false;
      return;
    }

    if (repair_.exchange(false)) {
      std::fill(broken_.begin(), broken_.end(), false);
      gzmsg << "[CaveAero] props repaired\n";
    }
    const double dt = std::chrono::duration<double>(info.dt).count();
    const Pose3d body = gzs::worldPose(base_, ecm);
    const Vector3d up_b = body.Rot().RotateVector(Vector3d::UnitZ);

    // ---- per-rotor thrust + ground / ceiling effect
    double T_total = 0, ge_sum = 0, ce_sum = 0, floor_min = NAN, ceil_min = NAN;
    for (int i = 0; i < rotor_count_; ++i) {
      double w = 0;
      if (auto *jv = ecm.Component<comps::JointVelocity>(rotor_joints_[i]); jv && !jv->Data().empty())
        w = jv->Data()[0];
      w *= slowdown_;  // joint spins slowed down; real rotor speed
      const double T = kf_ * w * w;

      // prop strike: the prop's own collision touched something that is not this drone
      if (en_strike_ && !broken_[i]) {
        std::string hit = PropContact(ecm, rotor_collisions_[i]);
        if (hit.empty() && PropGap(ecm, i) < 0.0) hit = "something inside the prop disk";
        if (!hit.empty()) {
          broken_[i] = true;
          gzwarn << "[CaveAero] PROP STRIKE on rotor " << i << " (touched '" << hit
                 << "'): prop broken, no thrust\n";
        }
      }
      if (broken_[i]) {
        // a broken prop makes no lift: cancel the motor model's thrust at this rotor
        gzs::Link(rotor_links_[i]).AddWorldForce(ecm, up_b * -T);
        continue;
      }
      T_total += T;

      const double z_floor = RayDist(ecm, rotor_links_[i], 0);
      const double z_ceil = RayDist(ecm, rotor_links_[i], 1);
      floor_min = NanMin(floor_min, z_floor);
      ceil_min = NanMin(ceil_min, z_ceil);
      const double ge = en_ground_ ? groundEffectRatio(z_floor, p_) : 1.0;
      const double ce = en_ceiling_ ? ceilingEffectRatio(z_ceil, p_) : 1.0;
      ge_sum += ge;
      ce_sum += ce;
      const double extra = T * (ge * ce - 1.0);
      if (extra > 0) gzs::Link(rotor_links_[i]).AddWorldForce(ecm, up_b * extra);
    }

    // gap between the prop tips and the nearest obstacle (min over rotors), NaN if > 15 cm
    double prop_gap = NAN;
    for (int i = 0; i < rotor_count_; ++i) prop_gap = NanMin(prop_gap, PropGap(ecm, i));

    // ---- wall suction from 8 horizontal body rays
    Vector3d wall_f_w = Vector3d::Zero;
    double wall_min = NAN;
    std::vector<double> conf_d;
    conf_d.reserve(10);
    for (size_t k = 0; k < wall_dirs_.size(); ++k) {
      const double d = RayDist(ecm, base_, k);
      conf_d.push_back(d);
      wall_min = NanMin(wall_min, d);
      if (en_wall_) {
        const double f = wallSuction(d, T_total, p_);
        // pull toward the wall: along the ray direction, in the world frame
        wall_f_w += body.Rot().RotateVector(wall_dirs_[k]) * f;
      }
    }
    conf_d.push_back(floor_min);
    conf_d.push_back(ceil_min);
    const double conf = confinement(conf_d.data(), static_cast<int>(conf_d.size()), p_);

    // ---- the wake: stirred air left behind, felt when flying back through it
    const double hover0 = mass_ * 9.81;
    const double t_now = std::chrono::duration<double>(info.simTime).count();
    const double wake = WakeStep(body.Pos(), t_now, dt, conf * (hover0 > 0 ? T_total / hover0 : 0));

    // ---- recirculation turbulence (correlated noise, body frame): this pass + the old wake
    Vector3d turb_f = Vector3d::Zero, turb_t = Vector3d::Zero;
    if (en_turb_) {
      const double stir = std::min(1.0, conf + wake_gain_ * wake);
      const double sf = p_.turb_force_k * T_total * stir;
      const double st = p_.turb_torque_k * T_total * stir;
      for (int a = 0; a < 3; ++a) {
        ou_f_[a] = ouStep(ou_f_[a], sf, p_.turb_tau, dt, gauss_(rng_));
        ou_t_[a] = ouStep(ou_t_[a], st, p_.turb_tau, dt, gauss_(rng_));
      }
      turb_f = body.Rot().RotateVector(Vector3d(ou_f_[0], ou_f_[1], ou_f_[2]));
      turb_t = body.Rot().RotateVector(Vector3d(ou_t_[0], ou_t_[1], ou_t_[2]));
    }

    gzs::Link(base_).AddWorldWrench(ecm, wall_f_w + turb_f, turb_t);

    // ---- brownout: dust kicked up now + dust still airborne in the old wake
    const double hover = mass_ * 9.81;
    const double dust = std::max(dustLevel(floor_min, hover > 0 ? T_total / hover : 0, p_), 0.8 * wake);
    const double drift = MoveDust(ecm, body, floor_min, dust, dt);

    // ---- publish (~50 Hz)
    if (info.simTime - last_pub_ >= std::chrono::milliseconds(20)) {
      last_pub_ = info.simTime;
      // range sensors: noisy reading + the true value (_true)
      PubRange("floor_dist", floor_min, dust);
      PubRange("ceil_dist", ceil_min, dust);
      PubRange("wall_dist", wall_min, dust);
      // per-direction body distances (what a 4-way range sensor would see): rays 0/2/4/6
      PubRange("dist_front", RayDist(ecm, base_, 0), dust);
      PubRange("dist_left", RayDist(ecm, base_, 2), dust);
      PubRange("dist_back", RayDist(ecm, base_, 4), dust);
      PubRange("dist_right", RayDist(ecm, base_, 6), dust);
      // diagonals (45 deg): with the side rays they give the heading relative to a wall
      PubRange("dist_front_left", RayDist(ecm, base_, 1), dust);
      PubRange("dist_back_left", RayDist(ecm, base_, 3), dust);
      PubRange("dist_back_right", RayDist(ecm, base_, 5), dust);
      PubRange("dist_front_right", RayDist(ecm, base_, 7), dust);
      PubRange("dist_front_l15", RayDist(ecm, base_, 8), dust);
      PubRange("dist_front_r15", RayDist(ecm, base_, 9), dust);
      PubRange("dist_front_l30", RayDist(ecm, base_, 10), dust);
      PubRange("dist_front_r30", RayDist(ecm, base_, 11), dust);
      Pub("ground_ratio", ge_sum / rotor_count_);
      Pub("ceiling_ratio", ce_sum / rotor_count_);
      Pub("wall_force", wall_f_w.Length());
      Pub("prop_gap", prop_gap);       // prop tip -> nearest obstacle (m), -1 = more than 15 cm
      Pub("wall_fx", wall_f_w.X());  Pub("wall_fy", wall_f_w.Y());     // world frame (N)
      Pub("turb_fx", turb_f.X());    Pub("turb_fy", turb_f.Y());
      Pub("turb_force", turb_f.Length());
      Pub("confinement", conf);
      Pub("dust", dust);
      Pub("wake", wake);
      Pub("flow_dust_drift", drift);
      Pub("thrust", T_total);
      int nb = 0;
      for (bool b : broken_) nb += b;
      Pub("props_broken", nb);
    }
  }

 private:
  bool Attach(gzs::EntityComponentManager &ecm) {
    const gzs::Entity m = ecm.EntityByComponents(comps::Name(model_name_), comps::Model());
    if (m == gzs::kNullEntity) return false;
    gzs::Model model(m);
    base_ = model.LinkByName(ecm, base_link_name_);
    if (base_ == gzs::kNullEntity) {
      gzerr << "[CaveAero] link '" << base_link_name_ << "' not found in " << model_name_ << "\n";
      return false;
    }
    rotor_links_.clear();
    rotor_joints_.clear();
    rotor_collisions_.clear();
    model_ = m;
    broken_.assign(rotor_count_, false);
    for (int i = 0; i < rotor_count_; ++i) {
      const auto l = model.LinkByName(ecm, "rotor_" + std::to_string(i));
      const auto j = model.JointByName(ecm, "rotor_" + std::to_string(i) + "_joint");
      if (l == gzs::kNullEntity || j == gzs::kNullEntity) {
        gzerr << "[CaveAero] rotor_" << i << " link/joint not found\n";
        return false;
      }
      rotor_links_.push_back(l);
      rotor_joints_.push_back(j);
      if (!ecm.Component<comps::JointVelocity>(j)) ecm.CreateComponent(j, comps::JointVelocity());

      // two rays per rotor, in the rotor link frame: down (floor) and up (ceiling)
      comps::RaycastDataInfo r;
      // start just outside the prop / motor so the ray does not hit the drone itself
      r.rays.push_back({Vector3d(0, 0, -rotor_ray_offset_), Vector3d(0, 0, -ray_range_)});
      r.rays.push_back({Vector3d(0, 0, rotor_ray_offset_), Vector3d(0, 0, ray_range_)});
      // the prop DISK: 8 short rays from the hub out to the tip, 2 cm above the prop plane. The
      // prop's collision is a thin bar that turns 10x slower than the real prop (slowdown), so it
      // can slip past a pillar a real spinning prop would hit; a hit on any of these = strike.
      for (int k = 0; k < 8; ++k) {
        const double a = k * M_PI / 4;
        const Vector3d dir(std::cos(a), std::sin(a), 0);
        // out to 15 cm past the tip, so the gap tip -> obstacle can be measured too
        r.rays.push_back({dir * 0.02 + Vector3d(0, 0, 0.02), dir * (p_.rotor_radius + 0.15) + Vector3d(0, 0, 0.02)});
      }
      ecm.CreateComponent(l, comps::RaycastData(r));

      // prop strike detection: ask Physics to report contacts of the prop's collision
      // (rays are not used for this: the ray detector's collision margin makes the drone's
      // own thin prop / body hit the rays and gave false strikes)
      gzs::Entity col = gzs::kNullEntity;
      for (auto c : gzs::Link(l).Collisions(ecm)) { col = c; break; }
      rotor_collisions_.push_back(col);
      if (col != gzs::kNullEntity && !ecm.Component<comps::ContactSensorData>(col))
        ecm.CreateComponent(col, comps::ContactSensorData());
    }

    // 8 horizontal rays from the body centre, every 45 degrees
    wall_dirs_.clear();
    comps::RaycastDataInfo r;
    for (int k = 0; k < 8; ++k) {
      const double a = k * M_PI / 4;
      const Vector3d dir(std::cos(a), std::sin(a), 0);
      wall_dirs_.push_back(dir);
      // start outside the frame + prop disks; distances stay measured from the body centre
      // the 45 deg rays run along the x500 arms: start beyond the prop tips (0.386 m), or they
      // measure the drone itself (the back diagonals read 0.26 m)
      const double off = (k % 2) ? diag_ray_offset_ : body_ray_offset_;
      r.rays.push_back({dir * off, dir * ray_range_});
    }
    // 4 more forward rays at +-15 and +-30 deg (indices 8..11): between the front ray and the 45 deg
    // diagonals there was a blind spot right in the drone's path (a pillar just off the centre
    // line was seen by nothing and the props hit it at full speed)
    for (double deg : {15.0, -15.0, 30.0, -30.0}) {
      const double a = deg * M_PI / 180.0;
      const Vector3d dir(std::cos(a), std::sin(a), 0);
      r.rays.push_back({dir * body_ray_offset_, dir * ray_range_});
    }
    ecm.CreateComponent(base_, comps::RaycastData(r));

    // total mass for the hover-thrust reference
    mass_ = 0;
    for (auto l : model.Links(ecm))
      if (auto *in = ecm.Component<comps::Inertial>(l)) mass_ += in->Data().MassMatrix().Mass();

    ready_ = true;
    gzmsg << "[CaveAero] attached to " << model_name_ << ": " << rotor_count_
          << " rotors, mass " << mass_ << " kg\n";
    return true;
  }

  // Wake memory on a grid of wake_cell_ cells. Fresh stirring goes into `fresh`; once the drone
  // has left a cell (no stirring there for 1.5 s) it becomes `old` air, decaying with wake_tau_.
  // Returns the old air felt at `pos` now (0..1).
  struct WakeCell { double fresh = 0, old = 0, t_dep = -1e9, t_upd = 0; };
  double WakeStep(const Vector3d &pos, double t, double dt, double stir) {
    auto key = [&](int ix, int iy) { return (static_cast<long long>(ix) << 32) ^ static_cast<unsigned>(iy); };
    const int cx = static_cast<int>(std::floor(pos.X() / wake_cell_));
    const int cy = static_cast<int>(std::floor(pos.Y() / wake_cell_));
    auto age = [&](WakeCell &c) {      // bring a cell up to time t
      const double k = std::exp(-(t - c.t_upd) / wake_tau_);
      c.old *= k;
      if (t - c.t_dep > 1.5 && c.fresh > 0) { c.old = std::max(c.old, c.fresh); c.fresh = 0; }
      c.t_upd = t;
    };
    WakeCell &here = wake_[key(cx, cy)];
    age(here);
    const double felt = std::clamp(here.old, 0.0, 1.0);
    if (stir > 0.02) {                 // stir this cell and its neighbours (the downwash spreads)
      for (int dx = -1; dx <= 1; ++dx)
        for (int dy = -1; dy <= 1; ++dy) {
          WakeCell &c = wake_[key(cx + dx, cy + dy)];
          age(c);
          const double w = (dx == 0 && dy == 0) ? 1.0 : 0.5;
          c.fresh = std::max(c.fresh, std::min(1.0, stir * w));
          c.t_dep = t;
        }
    }
    (void)dt;
    return felt;
  }

  // Dust the downward camera sees: move the dust_layer_* models (specks, no collision) under the
  // drone with a drifting offset while there is dust; park them under the floor otherwise.
  // Returns the drift speed (m/s) of the visible dust (0 when none is shown).
  double MoveDust(gzs::EntityComponentManager &ecm, const Pose3d &body, double floor_min, double dust, double dt) {
    if (dust_models_.empty() && !dust_looked_) {
      dust_looked_ = true;
      for (const char *n : {"dust_layer_1", "dust_layer_2"}) {
        const gzs::Entity m = ecm.EntityByComponents(comps::Name(n), comps::Model());
        if (m != gzs::kNullEntity) dust_models_.push_back(m);
      }
      if (!dust_models_.empty()) gzmsg << "[CaveAero] dust layers: " << dust_models_.size() << "\n";
    }
    if (dust_models_.empty()) return 0.0;
    // the dust swirls: its velocity is an OU process, faster with more dust
    const double vmax = 0.9 * dust;
    for (int a = 0; a < 2; ++a) dust_v_[a] = ouStep(dust_v_[a], vmax, 0.6, dt, gauss_(rng_));
    for (int a = 0; a < 2; ++a) dust_off_[a] = std::clamp(dust_off_[a] + dust_v_[a] * dt, -0.6, 0.6);
    const double floor_z = std::isfinite(floor_min) ? body.Pos().Z() - floor_min : 0.0;
    const double thresholds[2] = {0.15, 0.45};
    bool shown = false;
    for (size_t i = 0; i < dust_models_.size(); ++i) {
      Pose3d pose(body.Pos().X() + dust_off_[0], body.Pos().Y() + dust_off_[1], -10.0, 0, 0, 0);
      if (dust > thresholds[i]) { pose.Pos().Z() = floor_z + 0.04 + 0.05 * i; shown = true; }
      gzs::Model(dust_models_[i]).SetWorldPoseCmd(ecm, pose);
    }
    return shown ? std::hypot(dust_v_[0], dust_v_[1]) : 0.0;
  }

  // Gap (m) between rotor i's prop tip and the nearest thing in its plane (disk rays 2..9):
  // < 0 = inside the disk (a strike), NaN = nothing within 15 cm past the tip.
  double PropGap(const gzs::EntityComponentManager &ecm, int i) const {
    double g = NAN;
    for (size_t k = 2; k < 10; ++k) {
      const double d = RayDist(ecm, rotor_links_[i], k);
      if (std::isfinite(d)) g = NanMin(g, d - p_.rotor_radius);
    }
    return g;
  }

  // Distance (m) along ray `idx` of `entity`, NaN when nothing is hit in range.
  double RayDist(const gzs::EntityComponentManager &ecm, gzs::Entity e, size_t idx) const {
    const auto *rc = ecm.Component<comps::RaycastData>(e);
    if (!rc) return NAN;
    const auto &d = rc->Data();
    if (idx >= d.results.size() || idx >= d.rays.size()) return NAN;
    const double frac = d.results[idx].fraction;
    if (!std::isfinite(frac) || frac < 0 || frac > 1) return NAN;
    // rays point away from the link origin, so distance from the origin = |start| + hit length
    const auto &ray = d.rays[idx];
    return ray.start.Length() + frac * (ray.end - ray.start).Length();
  }

  // Name of something outside this drone that the prop collision touches, or "".
  std::string PropContact(const gzs::EntityComponentManager &ecm, gzs::Entity col) const {
    if (col == gzs::kNullEntity) return "";
    const auto *cs = ecm.Component<comps::ContactSensorData>(col);
    if (!cs) return "";
    for (const auto &c : cs->Data().contact()) {
      const gzs::Entity other = static_cast<gzs::Entity>(
          c.collision1().id() == col ? c.collision2().id() : c.collision1().id());
      if (gzs::topLevelModel(other, ecm) == model_) continue;  // own body (not expected)
      const auto *n = ecm.Component<comps::Name>(gzs::topLevelModel(other, ecm));
      return n ? n->Data() : std::string("?");
    }
    return "";
  }

  static double NanMin(double a, double b) {
    if (!std::isfinite(a)) return b;
    if (!std::isfinite(b)) return a;
    return std::min(a, b);
  }

  void OnRepair(const gz::msgs::Empty &) { repair_ = true; }

  void Pub(const std::string &t, double v) {
    gz::msgs::Double m;
    m.set_data(std::isfinite(v) ? v : -1.0);  // -1 = no surface in range
    pubs_[t].Publish(m);
  }

  // What a real ToF / lidar range sensor reports for true distance d (NaN = no return).
  double RangeReading(double d, double dust) {
    if (!std::isfinite(d)) return NAN;
    if (uni_(sensor_rng_) < rn_drop_ + rn_dust_ * std::clamp(dust, 0.0, 1.0)) return NAN;
    if (uni_(sensor_rng_) < rn_out_) return 0.05 + uni_(sensor_rng_) * std::max(0.0, d - 0.05);
    const double r = d + gauss_(sensor_rng_) * (rn_std_ + rn_frac_ * d);
    return std::max(0.02, r);
  }

  void PubRange(const std::string &t, double d, double dust) {
    Pub(t, RangeReading(d, dust));
    Pub(t + "_true", d);
  }

  // config
  double rn_std_ = 0, rn_frac_ = 0, rn_drop_ = 0, rn_out_ = 0, rn_dust_ = 0;
  std::mt19937 sensor_rng_;
  std::uniform_real_distribution<double> uni_{0.0, 1.0};
  std::string model_name_, base_link_name_;
  int rotor_count_ = 4;
  double kf_ = 8.54858e-06, slowdown_ = 10.0, ray_range_ = 4.0, mass_ = 0;
  bool en_strike_ = true;
  std::vector<bool> broken_;
  std::vector<gzs::Entity> rotor_collisions_;
  gzs::Entity model_ = gzs::kNullEntity;
  std::atomic<bool> repair_{false};
  double rotor_ray_offset_ = 0.06, body_ray_offset_ = 0.25, diag_ray_offset_ = 0.42;
  bool en_ground_ = true, en_ceiling_ = true, en_wall_ = true, en_turb_ = true;
  AeroParams p_;

  // state
  bool ready_ = false;
  gzs::Entity base_ = gzs::kNullEntity;
  std::vector<gzs::Entity> rotor_links_, rotor_joints_;
  std::vector<Vector3d> wall_dirs_;
  double ou_f_[3] = {0, 0, 0}, ou_t_[3] = {0, 0, 0};
  double wake_tau_ = 20.0, wake_gain_ = 1.5, wake_cell_ = 0.4;
  std::unordered_map<long long, WakeCell> wake_;
  std::vector<gzs::Entity> dust_models_;
  bool dust_looked_ = false;
  double dust_v_[2] = {0, 0}, dust_off_[2] = {0, 0};
  std::mt19937 rng_;
  std::normal_distribution<double> gauss_{0.0, 1.0};

  gz::transport::Node node_;
  std::map<std::string, gz::transport::Node::Publisher> pubs_;
  std::chrono::steady_clock::duration last_pub_{0};
};

}  // namespace cave_aero

GZ_ADD_PLUGIN(cave_aero::CaveAero, gz::sim::System, cave_aero::CaveAero::ISystemConfigure,
              cave_aero::CaveAero::ISystemPreUpdate)
GZ_ADD_PLUGIN_ALIAS(cave_aero::CaveAero, "cave_aero::CaveAero")
