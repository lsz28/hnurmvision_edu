#include "lessons.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <optional>

namespace training {
namespace {

// 【调参】额外的固定提前量，单位 s。
// 云台从收到指令到真正转到位、仿真器发弹使用的是上一帧姿态，
// 这些滞后都要算进“命中时刻”。先用环境变量扫描，确认后改成常量。
double extra_lead_seconds() {
  static const double value = [] {
    const char* text = std::getenv("TRAIN_LEAD_EXTRA_MS");
    return text ? std::atof(text) * 1e-3 : 0.0;
  }();
  return value;
}

// 重力加速度，单位 m/s^2。当前课程模型忽略空气阻力，只保留重力影响。
constexpr double kGravity = 9.81;

// 弹道解算的结果：theta 是相对于“水平线”的物理弹道角，单位 rad；
// flight_time 是弹丸从炮口飞到目标点所需的时间，单位 s。
struct BallisticSolution {
  double theta = 0.0;
  double flight_time = 0.0;
};

// 第三阶段：使用“恒定初速度 + 重力、忽略空气阻力”的抛体模型解弹道。
//
// 输入：
//   bullet_speed       弹丸初速度 v0，单位 m/s；必须为有限正数。
//   horizontal_range  目标相对于炮口的水平距离 d，单位 m；必须为正数。
//   relative_height   目标相对于炮口的高度 h，单位 m；目标低于炮口时为负。
//
// 输出：
//   有解时返回低伸弹道的 theta 和飞行时间；无解或输入非法时返回 nullopt。
//
// 物理方程：
//   d = v0 * cos(theta) * t
//   h = v0 * sin(theta) * t - 1/2 * g * t^2
//
// 消去 t 后，令 a = g*d^2/(2*v0^2)，得到：
//   a*tan(theta)^2 - d*tan(theta) + (a+h) = 0
//
// 二次方程有两个根时，使用减号根：
//   tan(theta) = (d - sqrt(discriminant)) / (2*a)
// 这个根对应低角度、短飞行时间的弹道；另一个根是高抛弹道。
std::optional<BallisticSolution> solve_ballistic(
    double bullet_speed, double horizontal_range, double relative_height) {
  // 先检查所有输入，避免 NaN/无穷大进入 sqrt、atan 和除法。
  if (!std::isfinite(bullet_speed) ||
      !std::isfinite(horizontal_range) ||
      !std::isfinite(relative_height) ||
      bullet_speed <= 0.0 ||
      horizontal_range <= 1e-9) {
    return std::nullopt;
  }

  const double a =
      kGravity * horizontal_range * horizontal_range /
      (2.0 * bullet_speed * bullet_speed);
  if (!std::isfinite(a) || a <= 0.0) {
    return std::nullopt;
  }

  // discriminant < 0 表示当前弹速无法把弹丸送到目标高度和距离。
  // 由于浮点误差，允许极小的负数按 0 处理；明显为负则明确判定无解。
  const double discriminant =
      horizontal_range * horizontal_range -
      4.0 * a * (a + relative_height);
  const double discriminant_tolerance =
      1e-12 * std::max(1.0, horizontal_range * horizontal_range);
  if (!std::isfinite(discriminant) ||
      discriminant < -discriminant_tolerance) {
    return std::nullopt;
  }

  const double root = std::sqrt(std::max(0.0, discriminant));
  const double tan_theta =
      (horizontal_range - root) / (2.0 * a);
  if (!std::isfinite(tan_theta)) {
    return std::nullopt;
  }

  const double theta = std::atan(tan_theta);
  const double cos_theta = std::cos(theta);
  if (!std::isfinite(theta) ||
      !std::isfinite(cos_theta) ||
      cos_theta <= 1e-9) {
    return std::nullopt;
  }

  const double flight_time =
      horizontal_range / (bullet_speed * cos_theta);
  if (!std::isfinite(flight_time) || flight_time <= 0.0) {
    return std::nullopt;
  }

  return BallisticSolution{theta, flight_time};
}

}  // namespace

// 第五讲：弹道解算
//
// 输入格式：
//   target       : const Target&；position / velocity / muzzle_offset 均采用
//                  第四讲规定的 x 向前、y 向左、z 向上的 IMU 稳定系，单位 m / m/s。
//                  position 相对云台原点，muzzle_offset 是枪口相对云台原点的位置。
//   timestamp    : TimePoint，target 对应的图像时刻，用于计算预测时间。
//   bullet_speed : double，弹丸初速度，单位 m/s，必须为有限正数。
// 输出格式：
//   Command：
//   - control : true 表示请求云台跟随；无法产生安全解时必须为 false；
//   - shoot   : true 表示请求发射，最终仍受 IO 层 allow_fire 和有效性门控；
//   - yaw     : 教学 IMU 世界系下的绝对偏航角，单位 rad；
//   - pitch   : 仿真器俯仰命令角，单位 rad，25° 表示枪口水平。
// 验收：仿真器完成静止靶、平移靶任务。
Command lesson05_aiming(const Target& target, TimePoint timestamp, double bullet_speed) {
  // 先检查第四讲传入的状态，避免非法位置或速度进入后面的几何和物理计算。
  // 无法得到可信状态时，返回默认 Command：control=false、shoot=false。
  if (!target.position.allFinite() ||
      !target.velocity.allFinite() ||
      !target.muzzle_offset.allFinite() ||
      !std::isfinite(bullet_speed) ||
      bullet_speed <= 0.0) {
    return Command{};
  }

  // timestamp 和 Clock::now() 使用同一个 steady_clock 时钟域，因此两者
  // 可以直接相减。dt1 表示“图像观测时刻到本次第五讲开始计算”的延迟。
  // 如果由于调用顺序或异常输入得到负数，说明时间戳不可信，不能拿它预测。
  const double observation_delay =
      std::chrono::duration<double>(Clock::now() - timestamp).count();
  if (!std::isfinite(observation_delay) || observation_delay < 0.0) {
    return Command{};
  }

  // 仿真器没有电控/摩擦轮发弹延迟；实车版本可将这个常量替换成实测值。
  // 云台响应时间不能加到这里：云台响应只决定能否跟上指令，不改变弹丸
  // 从炮口到目标的飞行时间。
  constexpr double kLaunchDelay = 0.0;

  // 这些边界与第四讲 PnP 的有效距离、仿真器训练场景的范围保持一致。
  // 它们不是弹道公式的一部分，而是最后一道安全门：目标状态异常或过期时，
  // 宁可不控制，也不能把一个数值上“能算”但物理上不可信的命令发给云台。
  constexpr double kMaxObservationDelay = 0.5;  // 观测最多允许滞后 500 ms
  constexpr double kMaxTargetDistance = 12.0;   // 与第四讲距离门控保持一致
  constexpr double kMaxFlightTime = 1.0;        // 课程近距离场景的合理飞行时间

  if (observation_delay > kMaxObservationDelay) {
    return Command{};
  }

  // 这里不再用世界系 x <= 0 做半平面门控。云台 yaw 可以连续旋转，
  // 而且 PnP 已经保证目标在相机前方；车体转过方向后，同一个目标在
  // 世界系中的 x 完全可能为负，但它仍然是合法目标。真正需要检查的是
  // “枪口 -> 目标”向量是否有限、距离是否合理，下面用相对于枪口的
  // 位置来做这些检查。

  // 当前仿真模型的相机和枪口基准仰角为 25°。solve_ballistic() 返回的
  // theta 是相对于水平线的物理弹道角，最终发给仿真器的 Command.pitch
  // 必须转换到它使用的绝对 pitch 零位。
  constexpr double kPitchOffset = 25.0 * kPi / 180.0;
  constexpr double kPitchLimit = 45.0 * kPi / 180.0;

  // tf 会影响目标预测位置，而预测位置又会影响新的 tf，因此使用不动点
  // 迭代求解。对本课程的平移目标，通常两三轮即可收敛；20 轮是安全上限。
  constexpr int kMaxIterations = 20;
  constexpr double kFlightTimeTolerance = 0.001;  // 1 ms

  double flight_time = 0.0;
  // 第四讲的位置相对云台原点；弹道需要的是“枪口 -> 目标”，
  // 所以每次外推后都减去同一时刻的枪口偏移。
  Eigen::Vector3d predicted_from_muzzle =
      target.position - target.muzzle_offset;
  BallisticSolution final_solution{};
  bool converged = false;

  for (int iteration = 0; iteration < kMaxIterations; ++iteration) {
    // 目标在子弹命中时刻的位置。x/z 保持常速度外推；若第四讲确认
    // 当前位于平移靶端点区，则只对 y 轴使用连续谐振模型。
    const double lead_time =
        observation_delay + kLaunchDelay + flight_time + extra_lead_seconds();
    if (!std::isfinite(lead_time) || lead_time < 0.0) {
      return Command{};
    }

    const Eigen::Vector3d predicted_position =
        predict_target_position(target, lead_time);
    predicted_from_muzzle = predicted_position - target.muzzle_offset;
    if (!predicted_from_muzzle.allFinite()) {
      return Command{};
    }

    const double predicted_distance = predicted_from_muzzle.norm();
    if (!std::isfinite(predicted_distance) ||
        predicted_distance <= 0.0 ||
        predicted_distance > kMaxTargetDistance) {
      return Command{};
    }

    // 弹道公式的 d 是水平距离，不是三维直线距离；h 是相对炮口高度。
    const double horizontal_range = std::hypot(
        predicted_from_muzzle.x(), predicted_from_muzzle.y());
    const double relative_height = predicted_from_muzzle.z();

    const auto solution = solve_ballistic(
        bullet_speed, horizontal_range, relative_height);
    if (!solution) {
      // 判别式无解、输入退化或数值非法时，明确拒绝控制和开火。
      return Command{};
    }

    final_solution = *solution;
    if (!std::isfinite(final_solution.flight_time) ||
        final_solution.flight_time <= 0.0 ||
        final_solution.flight_time > kMaxFlightTime) {
      return Command{};
    }

    const double time_error =
        std::abs(solution->flight_time - flight_time);
    if (!std::isfinite(time_error)) {
      return Command{};
    }

    if (time_error < kFlightTimeTolerance) {
      // 此时 predicted_position 使用的旧 tf 与新 tf 已经只差不到 1 ms，
      // 可以把当前解视为循环依赖的收敛结果。
      flight_time = solution->flight_time;
      converged = true;
      break;
    }

    // 下一轮用新的飞行时间重新外推目标位置。
    flight_time = solution->flight_time;
  }

  if (!converged || !predicted_from_muzzle.allFinite() ||
      !std::isfinite(final_solution.theta) ||
      !std::isfinite(final_solution.flight_time) ||
      final_solution.flight_time <= 0.0) {
    return Command{};
  }

  // 第四阶段：水平面内用“枪口 -> 预测命中点”的几何关系计算绝对 yaw。
  // 项目坐标约定是 x 向前、y 向左，所以 atan2(y, x) 的正方向为左转。
  const double yaw = std::atan2(
      predicted_from_muzzle.y(), predicted_from_muzzle.x());

  // 第五阶段：物理弹道角转换成仿真器要求的 pitch。
  // 例如 theta=-2.4° 时，Command.pitch=25°-(-2.4°)=27.4°。
  const double pitch = kPitchOffset - final_solution.theta;
  const double target_distance = predicted_from_muzzle.norm();

  // 最终输出前再做一遍边界检查，防止非法角度或超出仿真器云台范围的
  // 指令进入 IO 层。弹道解算已收敛且目标状态有效时，请求跟随并开火；
  // IO 层仍会依据 allow_fire 决定是否真正发布 FIRE 状态。
  if (!std::isfinite(yaw) ||
      !std::isfinite(pitch) ||
      !std::isfinite(target_distance) ||
      target_distance <= 0.0 ||
      std::abs(pitch) > kPitchLimit) {
    return Command{};
  }

  Command command;
  command.control = true;
  // prediction_only 只允许云台继续跟随，不允许用陈旧状态发射。
  command.shoot = !target.prediction_only;
  command.yaw = yaw;
  command.pitch = pitch;
  command.target_distance = target_distance;
  return command;
}
}  // namespace training
