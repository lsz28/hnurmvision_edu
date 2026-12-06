#include "lessons.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <optional>
#include <vector>

#include <opencv2/calib3d.hpp>

// ========================== 命名说明 ==========================
// 代码流程：
//   1. 根据当前状态选候选装甲板：
//      - lost：没有历史目标，选离图像中心最近的一块；
//      - detecting/tracking/temp_lost：优先关联上一帧目标，避免左右横跳；
//   2. 按候选顺序做 PnP，取第一块几何校验通过的目标；
//   3. 用状态机确认目标：lost -> detecting -> tracking -> temp_lost -> lost；
//   4. 把装甲板中心从相机系变换到云台系，再变换到 IMU 稳定系；
//   5. 用匀速模型预测 250ms 后的位置；
//   6. 返回 Target（位置 + 速度）。
//
// 命名约定：
//   kXxx     编译期常量（k = constant）。
//   xxx_yyy  普通变量或函数，下划线分词。
//   rvec/tvec 沿用 OpenCV solvePnP 的命名：旋转向量、平移向量。
//
// 常量：
//   kSmallArmorWidth          小装甲灯条外包围框宽度，m。
//   kLargeArmorWidth          大装甲灯条外包围框宽度，m。
//   kArmorHeight              灯条长度（外包围框高度），m。
//   kMaxReprojectionErrorPx   PnP 允许的最大四角平均重投影误差，px。
//   kMinTargetDistanceM       允许的最小目标距离，m。
//   kMaxTargetDistanceM       允许的最大目标距离，m。
//   kDetectingFrames          detecting 状态需要连续命中的帧数。
//   kTempLostTimeoutSec       temp_lost 状态允许的最长丢失时间，s。
//   kPredictionHorizonSec     匀速预测向未来看多久，s。
//   kAssociationGateScale     二维关联门限，单位是“装甲板宽度”。
//
// 类型/函数：
//   ArmorPose                 一块装甲板的一次 PnP 结果。
//   object_points_for()       生成装甲板四角在装甲板坐标系中的三维点。
//   armor_center_px()         四角平均，得到装甲板图像中心，px。
//   corners_center_px()       四角平均，得到任意四边形的图像中心，px。
//   armor_width_px()          用四角计算装甲板宽度，px。
//   project_object_points()   把装甲板四角三维点按位姿投影到图像。
//   project_predicted_armor() 把预测的 IMU 位置转回相机系并投影成预测框。
//   drop_due_predictions()    无观测时丢掉已经到期的预测。
//   solve_armor_pose()        对一块装甲板做 PnP 并做有效性检查。
//   camera_to_imu()           相机系 -> 云台系 -> IMU 稳定系。
//   rank_by_image_center()    按到图像中心距离给候选排序（lost 阶段用）。
//   rank_by_association()     按到上一帧目标中心距离排序并做门限过滤。
//   clear_target()            丢失目标时清空上一帧目标状态。
//   handle_no_observation()   本帧无有效观测时的状态迁移。
//   update_phase_after_observation() 本帧有有效观测时的状态迁移。
//
// ArmorPose 字段：
//   rvec                      旋转向量：装甲板系 -> 相机系的旋转。
//   tvec                      平移向量：装甲板中心在相机系中的位置，m。
//   distance                  相机到装甲板中心的距离，m。
//   reprojection_error        四角平均重投影误差，px。
// ==============================================================

namespace training {  // training：本课程所有算法代码所在的命名空间
namespace {           // 匿名命名空间：下面的辅助函数只在本 .cpp 内可见

// 第四讲 PnP 与基础跟踪参数。
// W/H 是第三讲四角点对应的“两根灯条外包围框”尺寸，不是装甲板面板尺寸。
// 第三讲的灯条 mask 有膨胀，检测框会比模型外缘更宽；下面的 W 用 3 m 静止靶
// 实测框 68x25 px 反推：W ≈ 3.1 * 68 / 1303.7 ≈ 0.162 m，H ≈ 0.060 m。
constexpr double kSmallArmorWidth = 0.163;    // kSmallArmorWidth：小装甲有效外包围框宽度 W，m
constexpr double kLargeArmorWidth = 0.258;    // kLargeArmorWidth：大装甲有效外包围框宽度 W，m
constexpr double kArmorHeight = 0.05961;      // kArmorHeight：灯条长度 H，两种装甲相同，m
constexpr float kLargeArmorAspectRatio = 3.2F;  // 宽高比大于 3.2 判为大装甲；小装甲约 2.7，大装甲约 4.3

// PnP 有效性门控。仿真靶距离 3–3.6 m，最大距离收紧到 6 m 以排除背景目标。
constexpr double kMaxReprojectionErrorPx = 2.5;  // kMaxReprojectionErrorPx：允许的最大重投影误差，px
constexpr double kMinTargetDistanceM = 0.3;      // kMinTargetDistanceM：允许的最小目标距离，m
constexpr double kMaxTargetDistanceM = 6.0;      // kMaxTargetDistanceM：允许的最大目标距离，m（仿真靶 3–3.6 m，背景目标 6–9 m）

// 状态机时间参数。讲义只给了“五帧”和“250ms”两个示例，其余按 30fps 估算。
constexpr int kDetectingFrames = 5;              // kDetectingFrames：detecting 需要连续命中的帧数
constexpr int kDetectingMissTolerance = 1;       // kDetectingMissTolerance：detecting 阶段允许连续丢失的帧数
constexpr int kReacquireFrames = 2;              // kReacquireFrames：temp_lost 重关联后需要连续命中的帧数
constexpr double kTempLostTimeoutSec = 0.5;      // kTempLostTimeoutSec：temp_lost 最长丢失时间，s
constexpr double kPredictionHorizonSec = 0.25;   // kPredictionHorizonSec：向未来预测的时间，s
constexpr double kAssociationGateScale = 3.0;    // kAssociationGateScale：二维关联门限，单位=装甲板宽度
constexpr double kTrackingAssociationGateScale = 1.5;  // kTrackingAssociationGateScale：锁板期间的二维门限
constexpr double kPlateLockRadiusM = 0.35;       // kPlateLockRadiusM：同一块板的 3D 位置半径，m
constexpr double kTranslationMeasurementSigmaM = 0.025;  // 平移 PnP 位置测量标准差，m
constexpr double kTranslationInnovationGateSquared = 25.0;  // 三维创新平方门限
constexpr double kReverseMinSpeedMps = 0.15;      // kReverseMinSpeedMps：反向判断的最小原始 y 轴速度，m/s
constexpr int kReverseConfirmFrames = 2;           // kReverseConfirmFrames：连续确认反向所需帧数
constexpr int kShortLossMaxFrames = 3;             // kShortLossMaxFrames：短暂丢观测最多保持帧数
constexpr double kShortLossMaxSec = 0.08;           // kShortLossMaxSec：短暂丢观测最多保持时间，s
constexpr double kPositionConsistencyGateM = 0.6;   // kPositionConsistencyGateM：PnP 位置与预测位置的最大偏差，m
constexpr double kPositionConsistencyMaxDtSec = 0.6;  // kPositionConsistencyMaxDtSec：位置门控允许的最大 dt，s
constexpr int kMaxPendingPredictions = 30;       // kMaxPendingPredictions：预测队列最多保留条数

// 端点修正参数。当前训练仿真的平移靶为 y(t)=A*sin(2*pi*t/T)，
// 这里只在接近端点时约束 y 轴速度；中段仍完全保留常速度滤波结果。
// 可通过环境变量调整，便于之后更换振幅/周期而不改算法结构。
struct EndpointModelParameters {
  bool enabled = true;
  double center_m = 0.0;
  // 这是视觉端 IMU y 坐标的有效端点幅值；日志显示约为 0.59~0.60m，
  // 不直接等同于仿真器 Bevy 配置中的原始 z 振幅。
  double amplitude_m = 0.60;
  double period_s = 4.0;
  double enter_ratio = 0.75;
  double full_ratio = 0.95;
  double exit_ratio = 0.65;
  double correction_gain = 0.65;
  double reverse_gain = 0.80;
  double max_acceleration_mps2 = 3.0;
};

double endpoint_env_double(const char* name, double fallback, double minimum,
                           double maximum) {
  const char* text = std::getenv(name);
  if (text == nullptr || *text == '\0') return fallback;
  char* end = nullptr;
  const double value = std::strtod(text, &end);
  if (end == text || *end != '\0' || !std::isfinite(value) ||
      value < minimum || value > maximum) {
    return fallback;
  }
  return value;
}

EndpointModelParameters endpoint_model_parameters() {
  EndpointModelParameters parameters;
  const char* enabled = std::getenv("TRAIN_ENDPOINT_MODEL");
  if (enabled != nullptr && *enabled != '\0') {
    parameters.enabled = std::atoi(enabled) != 0;
  }
  parameters.center_m = endpoint_env_double(
      "TRAIN_ENDPOINT_CENTER_M", parameters.center_m, -10.0, 10.0);
  parameters.amplitude_m = endpoint_env_double(
      "TRAIN_ENDPOINT_AMPLITUDE_M", parameters.amplitude_m, 0.05, 10.0);
  parameters.period_s = endpoint_env_double(
      "TRAIN_ENDPOINT_PERIOD_S", parameters.period_s, 0.1, 60.0);
  parameters.enter_ratio = endpoint_env_double(
      "TRAIN_ENDPOINT_ENTER_RATIO", parameters.enter_ratio, 0.1, 0.99);
  parameters.full_ratio = endpoint_env_double(
      "TRAIN_ENDPOINT_FULL_RATIO", parameters.full_ratio,
      parameters.enter_ratio, 1.0);
  parameters.exit_ratio = endpoint_env_double(
      "TRAIN_ENDPOINT_EXIT_RATIO", parameters.exit_ratio, 0.05,
      parameters.enter_ratio);
  parameters.correction_gain = endpoint_env_double(
      "TRAIN_ENDPOINT_GAIN", parameters.correction_gain, 0.0, 1.0);
  parameters.reverse_gain = endpoint_env_double(
      "TRAIN_ENDPOINT_REVERSE_GAIN", parameters.reverse_gain, 0.0, 1.0);
  parameters.max_acceleration_mps2 = endpoint_env_double(
      "TRAIN_ENDPOINT_MAX_ACCEL_MPS2", parameters.max_acceleration_mps2,
      0.1, 20.0);
  return parameters;
}

const EndpointModelParameters& endpoint_parameters() {
  static const EndpointModelParameters parameters = endpoint_model_parameters();
  return parameters;
}

double smoothstep(double edge0, double edge1, double value) {
  if (!(edge1 > edge0) || !std::isfinite(value)) return value >= edge1 ? 1.0 : 0.0;
  const double t = std::clamp((value - edge0) / (edge1 - edge0), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

// 根据当前位置计算正弦轨迹在该位置对应的速度幅值。
// 若观测暂时超出设定包络，速度幅值安全地退化到 0，不制造额外外推。
double endpoint_speed_magnitude(double position_y,
                                const EndpointModelParameters& parameters) {
  const double normalized =
      (position_y - parameters.center_m) / parameters.amplitude_m;
  const double remaining = std::max(0.0, 1.0 - normalized * normalized);
  const double omega = 2.0 * kPi / parameters.period_s;
  return omega * parameters.amplitude_m * std::sqrt(remaining);
}

// 更新端点相位和独立预测速度。这里不修改 KF 的公开速度，避免平台
// 当前跟随在端点处被一次测量噪声硬翻；未来位置预测单独使用该速度。
void update_endpoint_prediction_state(
    TrackingState& state, const std::optional<double>& raw_track_velocity_y,
    double dt_seconds, double position_y, double fallback_velocity_y) {
  const EndpointModelParameters& parameters = endpoint_parameters();
  const auto clear = [&state]() {
    state.endpoint_correction_active = false;
    state.endpoint_side_sign = 0;
    state.endpoint_phase = EndpointPhase::kInactive;
    state.endpoint_prediction_velocity_y = 0.0;
    state.endpoint_prediction_velocity_valid = false;
  };
  if (!parameters.enabled || !std::isfinite(position_y) ||
      !std::isfinite(parameters.amplitude_m) ||
      !std::isfinite(parameters.period_s) || parameters.amplitude_m <= 0.0 ||
      parameters.period_s <= 0.0 || state.track_direction_sign == 0) {
    clear();
    return;
  }

  const double normalized_distance =
      std::abs(position_y - parameters.center_m) / parameters.amplitude_m;
  if (!std::isfinite(normalized_distance)) {
    clear();
    return;
  }
  const int measured_side = position_y >= parameters.center_m ? 1 : -1;
  if (!state.endpoint_correction_active) {
    if (normalized_distance < parameters.enter_ratio) return;
    state.endpoint_correction_active = true;
    state.endpoint_side_sign = measured_side;
    state.endpoint_phase = state.track_direction_sign == measured_side
                               ? EndpointPhase::kOutward
                               : EndpointPhase::kTurning;
    if (!state.endpoint_prediction_velocity_valid) {
      state.endpoint_prediction_velocity_y =
          std::isfinite(fallback_velocity_y)
              ? fallback_velocity_y
              : (state.endpoint_phase == EndpointPhase::kOutward
                     ? static_cast<double>(measured_side) *
                           endpoint_speed_magnitude(position_y, parameters)
                     : 0.0);
      state.endpoint_prediction_velocity_valid = true;
    }
  } else if (normalized_distance < parameters.exit_ratio ||
             measured_side != state.endpoint_side_sign) {
    clear();
    return;
  }

  const int side = state.endpoint_side_sign;
  const int inward_sign = -side;
  const bool raw_inward =
      raw_track_velocity_y && std::abs(*raw_track_velocity_y) >= 1e-3 &&
      ((*raw_track_velocity_y > 0.0) ? 1 : -1) == inward_sign;
  const bool reverse_confirmed =
      state.reverse_candidate_sign == inward_sign &&
      state.reverse_candidate_frames >= kReverseConfirmFrames;

  if (state.endpoint_phase == EndpointPhase::kOutward &&
      (normalized_distance >= parameters.full_ratio || raw_inward)) {
    state.endpoint_phase = EndpointPhase::kTurning;
  }
  if (state.endpoint_phase == EndpointPhase::kTurning && reverse_confirmed) {
    state.endpoint_phase = EndpointPhase::kInward;
  }

  const double model_speed = endpoint_speed_magnitude(position_y, parameters);
  if (!std::isfinite(model_speed)) return;
  double desired_velocity = 0.0;
  switch (state.endpoint_phase) {
    case EndpointPhase::kOutward:
      desired_velocity = static_cast<double>(side) * model_speed;
      break;
    case EndpointPhase::kTurning:
      desired_velocity = 0.0;
      break;
    case EndpointPhase::kInward:
      desired_velocity = static_cast<double>(inward_sign) * model_speed;
      break;
    case EndpointPhase::kInactive:
      return;
  }

  double current_prediction_velocity = state.endpoint_prediction_velocity_valid
                                           ? state.endpoint_prediction_velocity_y
                                           : fallback_velocity_y;
  if (!std::isfinite(current_prediction_velocity)) current_prediction_velocity = 0.0;
  if (std::isfinite(dt_seconds) && dt_seconds > 0.0 &&
      std::isfinite(parameters.max_acceleration_mps2)) {
    const double max_delta = parameters.max_acceleration_mps2 * dt_seconds;
    desired_velocity = std::clamp(
        desired_velocity, current_prediction_velocity - max_delta,
        current_prediction_velocity + max_delta);
  }
  state.endpoint_prediction_velocity_y = desired_velocity;
  state.endpoint_prediction_velocity_valid = true;
}

EndpointPrediction endpoint_prediction_for(const TrackingState& state,
                                           double position_y) {
  EndpointPrediction result;
  const EndpointModelParameters& parameters = endpoint_parameters();
  if (!state.endpoint_correction_active || state.track_direction_sign == 0 ||
      !std::isfinite(position_y) || !std::isfinite(parameters.amplitude_m) ||
      !std::isfinite(parameters.period_s) || parameters.amplitude_m <= 0.0 ||
      parameters.period_s <= 0.0) {
    return result;
  }
  const double normalized_distance =
      std::abs(position_y - parameters.center_m) / parameters.amplitude_m;
  if (!std::isfinite(normalized_distance) ||
      normalized_distance < parameters.exit_ratio) {
    return result;
  }
  result.active = true;
  result.center_m = parameters.center_m;
  result.amplitude_m = parameters.amplitude_m;
  result.angular_frequency_radps = 2.0 * kPi / parameters.period_s;
  result.blend = smoothstep(parameters.enter_ratio, parameters.full_ratio,
                             normalized_distance);
  result.velocity_y = state.endpoint_prediction_velocity_y;
  result.velocity_y_valid = state.endpoint_prediction_velocity_valid &&
                            std::isfinite(result.velocity_y);
  return result;
}

// 速度估计：最近 kVelocityFitSamples 个位置做线性最小二乘拟合。
// 平移靶的速度历史用于离线对照和运动诊断。
constexpr int kVelocityFitSamples = 4;           // kVelocityFitSamples：拟合使用的样本数
constexpr double kVelocityFitWindowSec = 0.35;   // kVelocityFitWindowSec：历史样本的最长保留时间，s
constexpr double kVelocityFitMinSpanSec = 0.05;  // kVelocityFitMinSpanSec：拟合所需的最短时间跨度，s

struct ArmorPose {  // ArmorPose：一块装甲板的一次 PnP 解算结果
  cv::Vec3d rvec{};                 // rvec：旋转向量，装甲板系 -> 相机系
  cv::Vec3d tvec{};                 // tvec：平移向量，装甲板中心在相机系中的位置，m
  double distance = 0.0;            // distance：相机到装甲板中心的距离，m
  double reprojection_error = 0.0;  // reprojection_error：四角平均重投影误差，px
};

// 返回第三讲角点 TL、TR、BR、BL 对应的物体点。
// armor_CENTER 约定：x 向右、z 向上、y 为板面法向；四角都位于 y=0 平面。
// 原点在装甲板中心，因此 tvec 直接就是装甲板中心在相机系下的坐标。
std::array<cv::Point3f, 4> object_points_for(bool large_armor) {  // large_armor：true=大装甲，false=小装甲
  const double width = large_armor ? kLargeArmorWidth : kSmallArmorWidth;  // width：按大小装甲选择宽度 W
  const float half_width = static_cast<float>(width * 0.5);   // half_width：W 的一半，四角的 x 坐标
  const float half_height = static_cast<float>(kArmorHeight * 0.5);  // half_height：H 的一半，四角的 z 坐标
  return {  // 返回顺序必须与第三讲角点 TL、TR、BR、BL 一一对应
      cv::Point3f(-half_width, 0.0F, half_height),   // TL：左上角，(-W/2, 0, +H/2)
      cv::Point3f(half_width, 0.0F, half_height),    // TR：右上角，(+W/2, 0, +H/2)
      cv::Point3f(half_width, 0.0F, -half_height),   // BR：右下角，(+W/2, 0, -H/2)
      cv::Point3f(-half_width, 0.0F, -half_height),  // BL：左下角，(-W/2, 0, -H/2)
  };
}

// 四个点的平均值，作为任意四边形的图像中心。
cv::Point2f corners_center_px(const std::array<cv::Point2f, 4>& corners) {  // corners：TL、TR、BR、BL 四角
  cv::Point2f center{};                            // center：四角坐标累加器，初始 (0,0)
  for (const auto& corner : corners) {             // corner：当前遍历到的图像角点
    center += corner;                              // 把当前角点累加到 center
  }
  return center * 0.25F;                           // 乘以 1/4，得到四角平均值
}

// 单块装甲板的图像中心。
cv::Point2f armor_center_px(const Armor& armor) {  // armor：输入的一块装甲板
  return corners_center_px(armor.corners);         // 直接复用四角平均
}

// 用四角计算装甲板宽度：取上边 TL->TR 和下边 BL->BR 的平均长度。
// 这里只用它作为关联门限的尺度，不参与 PnP。
float armor_width_px(const std::array<cv::Point2f, 4>& corners) {  // corners：TL、TR、BR、BL 四角
  const float top_width = cv::norm(corners[1] - corners[0]);      // top_width：上边长 TL->TR
  const float bottom_width = cv::norm(corners[2] - corners[3]);   // bottom_width：下边长 BR->BL
  return (top_width + bottom_width) * 0.5F;                        // 返回上下边平均宽度，px
}

// 用四角计算装甲板高度：取左边 TL->BL 和右边 TR->BR 的平均长度。
float armor_height_px(const std::array<cv::Point2f, 4>& corners) {  // corners：TL、TR、BR、BL 四角
  const float left_height = cv::norm(corners[3] - corners[0]);      // left_height：左边长 TL->BL
  const float right_height = cv::norm(corners[2] - corners[1]);     // right_height：右边长 TR->BR
  return (left_height + right_height) * 0.5F;                       // 返回左右边平均高度，px
}

// 用图像宽高比判断大小装甲。第三讲的 large_armor 阈值 2.5 会被检测框膨胀误判，
// 所以这里按实测比例重判：小装甲约 2.7，大装甲约 4.3。
bool is_large_armor(const Armor& armor) {  // armor：待判断的装甲板
  const float width = armor_width_px(armor.corners);   // width：检测框宽度，px
  const float height = armor_height_px(armor.corners); // height：检测框高度，px
  if (height <= 1e-3F) return armor.large_armor;       // 高度异常：退回第三讲标记
  return width / height > kLargeArmorAspectRatio;      // 宽高比超过阈值判为大装甲
}

// 对单块装甲板做 PnP。返回值同时带上距离和重投影误差，供门控和调试显示。
// diagnostics 只记录失败阶段和中间量，不改变任何判定条件。
std::optional<ArmorPose> solve_armor_pose(const Armor& armor,  // armor：待解算的装甲板
                                          const CameraCalibration& calibration,  // calibration：相机内参/畸变/外参
                                          TrackingCandidateDiagnostics* diagnostics) {  // diagnostics：诊断输出
  if (diagnostics) {
    diagnostics->pnp_attempted = true;
    diagnostics->pnp_ok = false;
    diagnostics->pnp_fail_reason = "";
  }
  if (!calibration.valid()) {                     // calibration.valid()：内参矩阵是否有效；无效则返回“无结果”
    if (diagnostics) diagnostics->pnp_fail_reason = "calibration_invalid";
    return std::nullopt;
  }
  if (calibration.matrix.rows != 3 || calibration.matrix.cols != 3) {  // matrix：3x3 相机内参矩阵
    if (diagnostics) diagnostics->pnp_fail_reason = "calibration_not_3x3";
    return std::nullopt;                          // 内参不是 3x3：返回“无结果”
  }

  // 统一转成 vector，避免依赖 InputArray 对 std::array 的扩展构造。
  const bool large_armor = is_large_armor(armor);  // large_armor：按第四讲宽高比重判的大小装甲
  if (diagnostics) {
    diagnostics->pnp_large_armor = large_armor;
    diagnostics->large_armor_fourth = large_armor;
  }
  const auto object_point_array = object_points_for(large_armor);  // 按实测宽高比选择大小装甲模型
  const std::vector<cv::Point3f> object_points(object_point_array.begin(),  // object_points：三维对象点数组
                                               object_point_array.end());   // 用 begin/end 转成 vector
  const std::vector<cv::Point2f> image_points(armor.corners.begin(),        // image_points：图像检测角点数组
                                              armor.corners.end());         // 用 begin/end 转成 vector

  // 角点必须是有限值；NaN/Inf 会让 solvePnP 返回不可用的位姿。
  for (const auto& point : image_points) {        // point：当前遍历到的图像角点
    if (!std::isfinite(point.x) || !std::isfinite(point.y)) {  // x 或 y 是 NaN/Inf
      if (diagnostics) diagnostics->pnp_fail_reason = "corner_not_finite";
      return std::nullopt;                        // 角点非法：返回“无结果”
    }
  }

  cv::Vec3d rvec{};                               // rvec：solvePnP 输出的旋转向量
  cv::Vec3d tvec{};                               // tvec：solvePnP 输出的平移向量
  try {                                           // try：兜住 solvePnP 可能抛出的 cv::Exception
    // 四角共面，IPPE 正是针对平面目标的方法，和讲义中的调用一致。
    const bool solved = cv::solvePnP(             // solved：solvePnP 是否成功
        object_points, image_points, calibration.matrix, calibration.distortion,  // 对象点、图像点、内参、畸变
        rvec, tvec, false, cv::SOLVEPNP_IPPE);    // false=不用初始猜测；IPPE=平面四点解法
    if (!solved) {                                // 解算失败：返回“无结果”
      if (diagnostics) diagnostics->pnp_fail_reason = "solvepnp_failed";
      return std::nullopt;
    }
  } catch (const cv::Exception&) {                // 捕获 OpenCV 异常
    if (diagnostics) diagnostics->pnp_fail_reason = "solvepnp_exception";
    return std::nullopt;                          // 点退化/标定异常：返回“无结果”
  }

  for (int i = 0; i < 3; ++i) {                   // i：rvec/tvec 的 x、y、z 分量下标
    if (!std::isfinite(rvec[i]) || !std::isfinite(tvec[i])) {  // 任一分量非有限
      if (diagnostics) diagnostics->pnp_fail_reason = "pose_not_finite";
      return std::nullopt;                        // 位姿非法：返回“无结果”
    }
  }
  // 相机光学系 z 轴向前；z<=0 说明解在相机后方，视为镜像/错误解。
  if (tvec[2] <= 0.0) {                           // tvec[2]：装甲板中心在相机前方的深度，m
    if (diagnostics) diagnostics->pnp_fail_reason = "tvec_z_nonpositive";
    return std::nullopt;
  }

  const double distance = std::sqrt(tvec[0] * tvec[0] +  // distance：tvec 的模长，即相机到装甲板中心距离
                                    tvec[1] * tvec[1] +  // tvec[1]：y 分量
                                    tvec[2] * tvec[2]);  // tvec[2]：z 分量
  if (diagnostics) diagnostics->distance_m = distance;
  if (distance < kMinTargetDistanceM || distance > kMaxTargetDistanceM) {  // 距离不在允许区间
    if (diagnostics) diagnostics->pnp_fail_reason = "distance_out_of_range";
    return std::nullopt;                          // 过近/过远：返回“无结果”
  }

  // 用解出的位姿把物体点投回图像，检查四角是否真的吻合。
  std::vector<cv::Point2f> projected;             // projected：按解出的位姿重新投影得到的二维点
  cv::projectPoints(object_points, rvec, tvec, calibration.matrix,  // 用对象点、rvec、tvec、内参做重投影
                    calibration.distortion, projected);  // distortion：镜头畸变；结果写入 projected
  if (projected.size() != image_points.size()) {  // 投影点数不匹配：无效
    if (diagnostics) diagnostics->pnp_fail_reason = "project_points_count_mismatch";
    return std::nullopt;
  }

  double squared_error = 0.0;                     // squared_error：四个角点的误差平方和
  for (std::size_t i = 0; i < image_points.size(); ++i) {  // i：当前角点下标
    const double dx = projected[i].x - image_points[i].x;  // dx：投影点与检测点的 x 差
    const double dy = projected[i].y - image_points[i].y;  // dy：投影点与检测点的 y 差
    squared_error += dx * dx + dy * dy;           // 累加当前角点的平方误差
  }
  const double reprojection_error =               // reprojection_error：四角平均重投影误差，px
      std::sqrt(squared_error / static_cast<double>(image_points.size()));  // 均方根误差
  if (diagnostics) diagnostics->reprojection_error_px = reprojection_error;
  if (!std::isfinite(reprojection_error) ||       // 误差非有限
      reprojection_error > kMaxReprojectionErrorPx) {  // 或超过阈值
    if (diagnostics) {
      diagnostics->pnp_fail_reason = !std::isfinite(reprojection_error)
                                         ? "reprojection_nonfinite"
                                         : "reprojection_too_large";
    }
    return std::nullopt;                          // 重投影不合格：返回“无结果”
  }

  ArmorPose pose;                                 // pose：准备返回的 PnP 结果
  pose.rvec = rvec;                               // 保存旋转向量
  pose.tvec = tvec;                               // 保存平移向量
  pose.distance = distance;                       // 保存距离
  pose.reprojection_error = reprojection_error;   // 保存重投影误差
  if (diagnostics) {
    diagnostics->pnp_ok = true;
    diagnostics->pnp_fail_reason = "";
    diagnostics->pnp_rvec = rvec;
    diagnostics->pnp_tvec = tvec;
    diagnostics->pnp_pose_finite = true;
  }
  return pose;                                    // 返回有效 PnP 结果
}

// 相机光学系 -> 云台系 -> IMU 稳定系，同时保留变换链上的中间坐标。
// 讲义约定 xyz_in_world = R_gimbal2world * xyz_in_gimbal，因此这里用 q * p_gimbal。
struct PoseCoordinates {
  Eigen::Vector3d camera = Eigen::Vector3d::Zero();  // camera：装甲板中心在相机系中的位置，m
  Eigen::Vector3d gimbal = Eigen::Vector3d::Zero();  // gimbal：装甲板中心在云台系中的位置，m
  Eigen::Vector3d imu = Eigen::Vector3d::Zero();     // imu：装甲板中心在 IMU 稳定系中的位置，m
};

PoseCoordinates transform_pose_coordinates(const cv::Vec3d& tvec,  // tvec：装甲板中心在相机系中的位置
                                           const Eigen::Quaterniond& imu_q,  // imu_q：云台姿态
                                           const CameraCalibration& calibration) {  // calibration：相机到云台外参
  PoseCoordinates coordinates;                       // coordinates：保存三套坐标
  coordinates.camera = Eigen::Vector3d(tvec[0], tvec[1], tvec[2]);  // tvec 转为相机系向量
  coordinates.gimbal = calibration.camera_to_gimbal * coordinates.camera +  // 相机系 -> 云台系旋转
                       calibration.camera_to_gimbal_translation;             // 加上相机到云台平移
  coordinates.imu = imu_q * coordinates.gimbal;       // 云台系 -> IMU 稳定系
  return coordinates;                                 // 返回完整坐标变换链
}

struct RotationObservation {
  Eigen::Vector3d position = Eigen::Vector3d::Zero();
  double confidence = 0.0;
};

// 旋转旁路只看原始候选，不受平移靶锁板的二维/三维关联门控影响。
// 这里不识别装甲板身份，只取本帧最可信的有效 PnP 位置。
std::optional<RotationObservation> find_rotation_observation(
    const std::vector<Armor>& armors, const Eigen::Quaterniond& imu_q,
    const CameraCalibration& calibration) {
  if (armors.empty() || !calibration.valid() ||
      !imu_q.coeffs().allFinite() || imu_q.norm() < 1e-9) {
    return std::nullopt;
  }
  Eigen::Quaterniond normalized_q = imu_q;
  normalized_q.normalize();

  std::optional<RotationObservation> best;
  for (const Armor& armor : armors) {
    const auto pose = solve_armor_pose(armor, calibration, nullptr);
    if (!pose) continue;
    const PoseCoordinates coordinates =
        transform_pose_coordinates(pose->tvec, normalized_q, calibration);
    if (!coordinates.imu.allFinite()) continue;
    if (!best || armor.confidence > best->confidence) {
      best = RotationObservation{coordinates.imu, armor.confidence};
    }
  }
  return best;
}

constexpr double kRotationMinInvisibleSec = 0.08;
constexpr double kRotationIntervalMinSec = 0.60;
constexpr double kRotationIntervalMaxSec = 0.95;
constexpr double kRotationIntervalSpreadSec = 0.15;
constexpr double kRotationPositionSpreadM = 0.30;
constexpr double kRotationDistanceSpreadM = 0.25;
constexpr double kRotationEvidenceTimeoutSec = 1.50;
constexpr double kRotationFireLeadSec = 0.1015;
constexpr double kRotationFireLateSec = 0.12;

void reset_rotation_reappearance(RotationReappearanceState& state) {
  state = RotationReappearanceState{};
}

bool rotation_positions_stable(const RotationReappearanceState& state) {
  if (state.event_positions.empty()) return false;
  for (std::size_t i = 0; i < state.event_positions.size(); ++i) {
    if (!state.event_positions[i].allFinite()) return false;
    for (std::size_t j = i + 1; j < state.event_positions.size(); ++j) {
      if ((state.event_positions[i] - state.event_positions[j]).norm() >
          kRotationPositionSpreadM) {
        return false;
      }
      if (std::abs(state.event_positions[i].norm() -
                   state.event_positions[j].norm()) >
          kRotationDistanceSpreadM) {
        return false;
      }
    }
  }
  return true;
}

void add_rotation_event(TrackingState& tracking, TimePoint timestamp,
                        const RotationObservation& observation) {
  RotationReappearanceState& state = tracking.rotation_reappearance;
  if (!state.event_times.empty()) {
    const double interval = std::chrono::duration<double>(
        timestamp - state.event_times.back()).count();
    if (!std::isfinite(interval) || interval < kRotationIntervalMinSec ||
        interval > kRotationIntervalMaxSec) {
      reset_rotation_reappearance(state);
    }
  }

  state.event_times.push_back(timestamp);
  state.event_positions.push_back(observation.position);
  while (state.event_times.size() > 3) state.event_times.pop_front();
  while (state.event_positions.size() > 3) state.event_positions.pop_front();
  state.last_position = observation.position;
  state.has_aim_position = true;

  if (state.event_times.size() >= 3) {
    const double first_interval = std::chrono::duration<double>(
        state.event_times[1] - state.event_times[0]).count();
    const double second_interval = std::chrono::duration<double>(
        state.event_times[2] - state.event_times[1]).count();
    if (std::isfinite(first_interval) && std::isfinite(second_interval) &&
        first_interval >= kRotationIntervalMinSec &&
        first_interval <= kRotationIntervalMaxSec &&
        second_interval >= kRotationIntervalMinSec &&
        second_interval <= kRotationIntervalMaxSec &&
        std::abs(first_interval - second_interval) <=
            kRotationIntervalSpreadSec && rotation_positions_stable(state)) {
      state.confirmed = true;
      state.interval_s = 0.5 * (first_interval + second_interval);
    } else {
      const TimePoint current_time = state.event_times.back();
      const Eigen::Vector3d current_position = state.event_positions.back();
      reset_rotation_reappearance(state);
      state.event_times.push_back(current_time);
      state.event_positions.push_back(current_position);
      state.last_position = current_position;
      state.has_aim_position = true;
    }
  }

  if (state.confirmed && state.interval_s > 0.0) {
    state.next_event_time = timestamp +
        std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(state.interval_s));
    state.fire_consumed = false;
  }
}

void update_rotation_fire_pending(RotationReappearanceState& state,
                                  TimePoint timestamp) {
  state.fire_pending = false;
  if (!state.confirmed || !state.has_fire_target || state.fire_consumed ||
      state.interval_s <= 0.0) {
    return;
  }
  const double until_next = std::chrono::duration<double>(
      state.next_event_time - timestamp).count();
  if (!std::isfinite(until_next)) return;
  if (until_next <= kRotationFireLeadSec &&
      until_next >= -kRotationFireLateSec) {
    state.fire_pending = true;
  }
}

void update_rotation_reappearance(
    TrackingState& tracking, TimePoint timestamp,
    const std::optional<RotationObservation>& observation) {
  RotationReappearanceState& state = tracking.rotation_reappearance;
  if (!observation) {
    if (state.visible && !state.has_missing_since) {
      state.has_missing_since = true;
      state.missing_since = timestamp;
    }
    if (state.has_missing_since) {
      const double missing_age = std::chrono::duration<double>(
          timestamp - state.missing_since).count();
      if (std::isfinite(missing_age) &&
          missing_age >= kRotationMinInvisibleSec) {
        state.visible = false;
      }
    }
    if (state.confirmed && !state.event_times.empty()) {
      const double age = std::chrono::duration<double>(
          timestamp - state.event_times.back()).count();
      if (!std::isfinite(age) || age > kRotationEvidenceTimeoutSec) {
        reset_rotation_reappearance(state);
      }
    }
    update_rotation_fire_pending(state, timestamp);
    return;
  }

  if (state.confirmed && !state.event_times.empty()) {
    const double age = std::chrono::duration<double>(
        timestamp - state.event_times.back()).count();
    if (!std::isfinite(age) || age > kRotationEvidenceTimeoutSec) {
      reset_rotation_reappearance(state);
    }
  }

  const bool new_event = !state.visible;
  state.visible = true;
  state.has_missing_since = false;
  state.missing_since = {};
  state.last_position = observation->position;
  state.has_aim_position = true;
  if (new_event) add_rotation_event(tracking, timestamp, *observation);
  update_rotation_fire_pending(state, timestamp);
}

// 把四个三维点按给定姿态投影到图像平面。
std::optional<std::array<cv::Point2f, 4>> project_object_points(  // 返回：四角投影像素坐标
    const std::array<cv::Point3f, 4>& object_points,             // object_points：装甲板四角三维点
    const cv::Vec3d& rvec,                                       // rvec：装甲板系 -> 相机系旋转
    const cv::Vec3d& tvec,                                       // tvec：装甲板中心在相机系位置
    const CameraCalibration& calibration) {                       // calibration：内参/畸变
  const std::vector<cv::Point3f> object_vector(object_points.begin(),  // object_vector：转成 vector
                                               object_points.end());   // 供 projectPoints 使用
  std::vector<cv::Point2f> projected;                              // projected：投影结果
  cv::projectPoints(object_vector, rvec, tvec, calibration.matrix,  // 用内参投影
                    calibration.distortion, projected);            // 畸变参与投影
  if (projected.size() != 4) return std::nullopt;                  // 投影点数不是 4：失败
  std::array<cv::Point2f, 4> corners{};                            // corners：返回的四角
  for (std::size_t i = 0; i < corners.size(); ++i) {               // i：角点下标
    corners[i] = projected[i];                                     // 拷贝第 i 个投影点
  }
  return corners;                                                  // 返回四角
}

// 把预测的 IMU 位置转回相机系，再用当前 rvec 投影出预测框。
// 这里假设 250ms 内装甲板姿态不变，所以沿用当前 rvec。
std::optional<std::array<cv::Point2f, 4>> project_predicted_armor(  // 返回：预测框四角
    const Armor& armor,                                            // armor：当前目标，提供大小装甲类型
    const cv::Vec3d& rvec,                                         // rvec：当前装甲板姿态
    const Eigen::Vector3d& predicted_position_imu,                 // predicted_position_imu：预测的 IMU 系位置
    const Eigen::Quaterniond& imu_q,                               // imu_q：云台系 -> IMU 系
    const CameraCalibration& calibration,                          // calibration：外参/内参
    TrackingDiagnostics* diagnostics) {                            // diagnostics：诊断输出
  if (diagnostics) {
    diagnostics->prediction_projection_attempted = true;
    diagnostics->prediction_projection_ok = false;
    diagnostics->prediction_projection_fail_reason = "";
  }
  const Eigen::Vector3d p_gimbal = imu_q.inverse() * predicted_position_imu;  // IMU 系 -> 云台系
  const Eigen::Vector3d p_camera =                                 // p_camera：云台系 -> 相机系
      calibration.camera_to_gimbal.transpose() *                   // R_cg^T：旋回相机系
      (p_gimbal - calibration.camera_to_gimbal_translation);       // 先减去相机原点平移
  if (p_camera.z() <= 0.0) {                                       // 预测点在相机后方：不画
    if (diagnostics) diagnostics->prediction_projection_fail_reason =
        "predicted_position_behind_camera";
    return std::nullopt;
  }
  const cv::Vec3d tvec_pred(p_camera.x(), p_camera.y(), p_camera.z());  // tvec_pred：预测中心在相机系
  const auto object_points = object_points_for(is_large_armor(armor));  // object_points：按宽高比选择大小装甲模型
  const auto projected =
      project_object_points(object_points, rvec, tvec_pred, calibration);  // 用当前姿态投影
  if (!projected) {
    if (diagnostics) diagnostics->prediction_projection_fail_reason =
        "project_points_failed";
    return std::nullopt;
  }
  if (diagnostics) {
    diagnostics->prediction_projection_ok = true;
    diagnostics->prediction_projection_fail_reason = "";
  }
  return projected;
}

// 无观测时丢弃已经到期的预测，避免之后拿很旧的目标状态结算误差。
void drop_due_predictions(TrackingState& state, TimePoint timestamp) {  // timestamp：本帧时刻
  while (!state.pending_predictions.empty() &&                    // 队列非空
         timestamp >= state.pending_predictions.front().target_time) {  // 队首预测已到期
    state.pending_predictions.pop_front();                        // 丢掉这条到期预测
  }
}

void reset_reverse_state(TrackingState& state);
EndpointPrediction endpoint_prediction_for(const TrackingState& state,
                                           double position_y);

// 短暂没有新观测时，沿用最后一次真实状态继续跟随。
// 这只在 tracking 状态下保持极短时间，返回的 Target 禁止发弹。
std::optional<Target> short_loss_prediction(
    TimePoint timestamp, const Eigen::Quaterniond& imu_q,
    const CameraCalibration& calibration, TrackingState& state,
    TrackingDiagnostics* diagnostics) {
  if (state.phase != TrackingPhase::kTracking || !state.has_last_state ||
      !state.has_last_rvec || !calibration.valid()) {
    return std::nullopt;
  }

  // 短暂丢帧期间保留 last_velocity 做跟随，但不保留新的反向候选。
  // 端点预测元数据在清理反向临时状态前保存，保证丢帧框仍与发弹预测一致。
  const EndpointPrediction endpoint_prediction =
      endpoint_prediction_for(state, state.last_position.y());
  const int confirmed_track_direction = state.track_direction_sign;
  const bool endpoint_active = state.endpoint_correction_active;
  const int endpoint_side_sign = state.endpoint_side_sign;
  const EndpointPhase endpoint_phase = state.endpoint_phase;
  const double endpoint_prediction_velocity_y =
      state.endpoint_prediction_velocity_y;
  const bool endpoint_prediction_velocity_valid =
      state.endpoint_prediction_velocity_valid;
  reset_reverse_state(state);
  state.track_direction_sign = confirmed_track_direction;
  state.endpoint_correction_active = endpoint_active;
  state.endpoint_side_sign = endpoint_side_sign;
  state.endpoint_phase = endpoint_phase;
  state.endpoint_prediction_velocity_y = endpoint_prediction_velocity_y;
  state.endpoint_prediction_velocity_valid = endpoint_prediction_velocity_valid;

  Eigen::Quaterniond imu_q_normalized = imu_q;
  if (!imu_q_normalized.coeffs().allFinite() ||
      imu_q_normalized.norm() < 1e-9) {
    return std::nullopt;
  }
  imu_q_normalized.normalize();

  const double elapsed = std::chrono::duration<double>(
      timestamp - state.last_update_time).count();
  if (!std::isfinite(elapsed) || elapsed < 0.0) return std::nullopt;

  if (state.short_loss_frames == 0) {
    state.short_loss_start_time = timestamp;
  }
  const double loss_age = std::chrono::duration<double>(
      timestamp - state.short_loss_start_time).count();
  if (state.short_loss_frames >= kShortLossMaxFrames ||
      !std::isfinite(loss_age) || loss_age > kShortLossMaxSec) {
    return std::nullopt;
  }
  ++state.short_loss_frames;

  Target base_target;
  base_target.position = state.last_position;
  base_target.velocity = state.last_velocity;
  base_target.endpoint_prediction = endpoint_prediction;
  const Eigen::Vector3d predicted_now =
      predict_target_position(base_target, elapsed);
  if (!predicted_now.allFinite() || !state.last_velocity.allFinite()) {
    return std::nullopt;
  }

  drop_due_predictions(state, timestamp);

  Target target;
  target.position = predicted_now;
  target.velocity = state.last_velocity;
  target.endpoint_prediction = endpoint_prediction;
  target.muzzle_offset =
      imu_q_normalized * calibration.gimbal_to_muzzle_translation;
  target.prediction_only = true;

  state.debug.phase = state.phase;
  state.debug.has_target = false;
  state.debug.has_stale_target = true;
  state.debug.prediction_only = true;
  state.debug.stale_corners = state.last_corners;
  state.debug.observed_center = corners_center_px(state.last_corners);
  state.debug.position = predicted_now;
  state.debug.velocity = target.velocity;

  Armor last_armor;
  last_armor.corners = state.last_corners;
  last_armor.large_armor = state.last_large_armor;
  // 灰框表示上一帧真实位置，但重新投影到当前图像坐标；
  // 投影失败时才回退到上一帧像素框，避免灰框本身制造额外跳动。
  if (const auto stale_corners = project_predicted_armor(
          last_armor, state.last_rvec, state.last_position,
          imu_q_normalized, calibration, nullptr)) {
    state.debug.stale_corners = *stale_corners;
    state.debug.observed_center = corners_center_px(*stale_corners);
  }
  const Eigen::Vector3d predicted_future = predict_target_position(
      base_target, elapsed + kPredictionHorizonSec);
  const auto predicted_corners = project_predicted_armor(
      last_armor, state.last_rvec, predicted_future, imu_q_normalized,
      calibration, diagnostics);
  if (predicted_corners) {
    state.debug.predicted_corners = *predicted_corners;
    state.debug.predicted_center = corners_center_px(*predicted_corners);
    state.debug.has_prediction = true;
  }
  if (diagnostics) {
    diagnostics->state_transition_reason = "tracking_short_prediction_hold";
    diagnostics->returned_target = true;
  }
  return target;
}

// 用最近的若干位置样本做线性最小二乘拟合。
// 返回的是最新样本时刻的位置（截距）和速度（斜率），位置顺带被平滑一次。
std::optional<std::pair<Eigen::Vector3d, Eigen::Vector3d>> fit_recent_motion(
    const std::deque<PositionSample>& history) {  // history：按时间递增的位置样本
  if (history.size() < 2) return std::nullopt;
  const TimePoint now = history.back().time;
  const double span = std::chrono::duration<double>(
      now - history.front().time).count();
  if (!std::isfinite(span) || span < kVelocityFitMinSpanSec) {
    return std::nullopt;
  }

  const double count = static_cast<double>(history.size());
  double mean_time = 0.0;
  Eigen::Vector3d mean_position = Eigen::Vector3d::Zero();
  for (const auto& sample : history) {
    const double t = std::chrono::duration<double>(sample.time - now).count();
    mean_time += t;
    mean_position += sample.position;
  }
  mean_time /= count;
  mean_position /= count;

  double sum_tt = 0.0;
  Eigen::Vector3d sum_tp = Eigen::Vector3d::Zero();
  for (const auto& sample : history) {
    const double t = std::chrono::duration<double>(sample.time - now).count();
    const Eigen::Vector3d dp = sample.position - mean_position;
    sum_tt += (t - mean_time) * (t - mean_time);
    sum_tp += (t - mean_time) * dp;
  }
  if (!(sum_tt > 1e-9)) return std::nullopt;

  const Eigen::Vector3d velocity = sum_tp / sum_tt;
  const Eigen::Vector3d position = mean_position - velocity * mean_time;
  if (!position.allFinite() || !velocity.allFinite()) return std::nullopt;
  return std::make_pair(position, velocity);
}

// 按 armor_index 取诊断槽位；越界或未启用诊断时返回 nullptr。
TrackingCandidateDiagnostics* candidate_diagnostics(
    TrackingDiagnostics* diagnostics, int armor_index) {
  if (diagnostics == nullptr || armor_index < 0 ||
      static_cast<std::size_t>(armor_index) >= diagnostics->candidates.size()) {
    return nullptr;
  }
  return &diagnostics->candidates[armor_index];
}

// 按“到图像中心的距离”给所有候选排序，距离小的排前面。
// 这是讲义里的基础筛选方式：优先打画面中间、云台正在指向的那一块。
std::vector<const Armor*> rank_by_image_center(  // 返回：排好序的候选装甲板指针
    const std::vector<Armor>& armors,            // armors：本帧所有检测结果
    const cv::Point2f& image_center,             // image_center：图像中心，px
    TrackingDiagnostics* diagnostics) {          // diagnostics：诊断输出
  std::vector<const Armor*> candidates;          // candidates：候选指针列表
  candidates.reserve(armors.size());             // 预留空间，避免反复扩容
  for (const auto& armor : armors) {             // armor：当前遍历到的装甲板
    candidates.push_back(&armor);                // 先把所有板放进候选列表
  }
  std::sort(candidates.begin(), candidates.end(),  // 按到图像中心的距离升序排序
            [&image_center](const Armor* first, const Armor* second) {  // first/second：待比较的两块板
              return cv::norm(armor_center_px(*first) - image_center) <  // 第一块到中心的距离
                     cv::norm(armor_center_px(*second) - image_center);  // 第二块到中心的距离
            });
  if (diagnostics != nullptr) {
    for (std::size_t rank = 0; rank < candidates.size(); ++rank) {
      const int armor_index = static_cast<int>(candidates[rank] - armors.data());
      TrackingCandidateDiagnostics* candidate =
          candidate_diagnostics(diagnostics, armor_index);
      if (candidate == nullptr) continue;
      candidate->passed_2d = true;
      candidate->rank_2d = static_cast<int>(rank);
      candidate->rank_distance_px =
          static_cast<float>(cv::norm(armor_center_px(*candidates[rank]) - image_center));
      candidate->rank_gate_px = 0.0F;
      candidate->association_reject_reason = "";
      candidate->final_reject_reason = "";
    }
  }
  return candidates;                             // 返回排序后的候选
}

// 按“到上一帧目标中心的距离”给候选排序，并用门限过滤掉离得太远的板。
// tracking/temp_lost/detecting 阶段使用，目的是锁住同一块板，避免左右横跳。
std::vector<const Armor*> rank_by_association(  // 返回：通过门限并按距离排序的候选
    const std::vector<Armor>& armors,           // armors：本帧所有检测结果
    const TrackingState& state,                 // state：上一帧保存的目标状态
    float gate_scale,                           // gate_scale：二维门限，单位=板宽
    TrackingDiagnostics* diagnostics) {         // diagnostics：诊断输出
  std::vector<const Armor*> candidates;         // candidates：通过门限的候选指针
  const float last_width = armor_width_px(state.last_corners);  // last_width：上一帧目标宽度，px
  for (const auto& armor : armors) {            // armor：当前遍历到的装甲板
    const int armor_index = static_cast<int>(&armor - armors.data());
    TrackingCandidateDiagnostics* candidate =
        candidate_diagnostics(diagnostics, armor_index);
    // class_id 可用时优先要求编号一致；第三讲当前恒为 -1，此时只靠二维距离。
    if (state.last_class_id >= 0 && armor.class_id >= 0 &&
        armor.class_id != state.last_class_id) {  // 两边都有编号但编号不同
      if (candidate != nullptr) {
        candidate->passed_2d = false;
        candidate->rank_2d = -1;
        candidate->rank_distance_px = static_cast<float>(
            cv::norm(armor_center_px(armor) - state.last_center_px));
        candidate->rank_gate_px = gate_scale *
            std::max(last_width, armor_width_px(armor.corners));
        candidate->association_reject_reason = "class_mismatch";
        candidate->final_reject_reason = "class_mismatch";
      }
      continue;                                 // 不是同一目标，跳过
    }
    const float center_distance =               // center_distance：当前板中心到上一帧中心的距离
        static_cast<float>(cv::norm(armor_center_px(armor) - state.last_center_px));
    const float gate =                          // gate：允许的最大关联距离，px
        gate_scale * std::max(last_width, armor_width_px(armor.corners));
    if (center_distance > gate) {               // 离上一帧目标太远
      if (candidate != nullptr) {
        candidate->passed_2d = false;
        candidate->rank_2d = -1;
        candidate->rank_distance_px = center_distance;
        candidate->rank_gate_px = gate;
        candidate->association_reject_reason = "association_distance_gate";
        candidate->final_reject_reason = "association_distance_gate";
      }
      continue;                                 // 认为不是同一目标，跳过
    }
    if (candidate != nullptr) {
      candidate->passed_2d = true;
      candidate->rank_distance_px = center_distance;
      candidate->rank_gate_px = gate;
      candidate->association_reject_reason = "";
      candidate->final_reject_reason = "";
    }
    candidates.push_back(&armor);               // 通过门限：加入候选
  }
  std::sort(candidates.begin(), candidates.end(),  // 按到上一帧中心的距离升序
            [&state](const Armor* first, const Armor* second) {  // first/second：待比较的两块板
              return cv::norm(armor_center_px(*first) - state.last_center_px) <
                     cv::norm(armor_center_px(*second) - state.last_center_px);
            });
  if (diagnostics != nullptr) {
    for (std::size_t rank = 0; rank < candidates.size(); ++rank) {
      const int armor_index = static_cast<int>(candidates[rank] - armors.data());
      TrackingCandidateDiagnostics* candidate =
          candidate_diagnostics(diagnostics, armor_index);
      if (candidate != nullptr) candidate->rank_2d = static_cast<int>(rank);
    }
  }
  return candidates;                            // 返回排序后的候选
}

// 清理固定直线运动反向检测的临时状态。
// 不清理 last_position/last_velocity；短暂丢帧跟随仍需要它们。
void reset_reverse_state(TrackingState& state) {
  state.last_track_coordinate = 0.0;
  state.has_last_track_coordinate = false;
  state.track_direction_sign = 0;
  state.reverse_candidate_sign = 0;
  state.reverse_candidate_frames = 0;
  state.endpoint_correction_active = false;
  state.endpoint_side_sign = 0;
  state.endpoint_phase = EndpointPhase::kInactive;
  state.endpoint_prediction_velocity_y = 0.0;
  state.endpoint_prediction_velocity_valid = false;
}

// 丢失目标时清空“上一帧目标”相关字段，避免下次误关联。
void clear_target(TrackingState& state) {       // state：需要清理的跨帧状态
  state.detecting_frames = 0;                   // 清零 detecting 连续命中计数
  state.detecting_misses = 0;                   // 清零 detecting 连续丢失计数
  state.temp_lost_hits = 0;                     // 清零 temp_lost 重关联计数
  state.has_last_state = false;                 // 标记没有上一帧有效位姿
  state.last_position = Eigen::Vector3d::Zero();  // 清空上一帧 IMU 位置
  state.last_velocity = Eigen::Vector3d::Zero();  // 清空速度
  state.translation_filter.invalidate();         // 清空平移滤波器，避免跨目标继承状态
  state.translation_filter_prediction_only = false;
  state.rotation_model.invalidate();              // 清空旋转模型，避免跨目标继承状态
  reset_reverse_state(state);                     // 清空 y 轴反向检测状态

  state.short_loss_frames = 0;                  // 清空短暂丢观测计数
  state.short_loss_start_time = {};             // 清空短暂丢观测起点
  state.last_rvec = cv::Vec3d{};                // 清空上一帧姿态
  state.has_last_rvec = false;                  // 清空姿态有效标志
  state.last_center_px = cv::Point2f{};         // 清空上一帧图像中心
  state.last_corners = {};                      // 清空上一帧四角
  state.last_class_id = -1;                     // 清空目标编号
  state.last_large_armor = false;               // 清空大小装甲标记
  state.pending_predictions.clear();            // 清空预测队列（P4 使用）
  state.position_history.clear();               // 清空速度拟合历史
  state.has_locked_plate = false;               // 清空锁板状态
  state.last_plate_seen_time = {};              // 清空锁定板最后观测时刻
}

// 本帧没有有效观测时的状态迁移。
void handle_no_observation(TrackingState& state, TimePoint timestamp,  // timestamp：本帧时刻
                           TrackingDiagnostics* diagnostics) {        // diagnostics：诊断输出
  // 丢帧后不跨观测间隔判断 y 轴反向；last_velocity 仍保留给短丢帧跟随。
  reset_reverse_state(state);
  drop_due_predictions(state, timestamp);       // 先丢掉已经到期的预测，避免陈旧误差
  switch (state.phase) {                        // 根据当前状态决定下一步
    case TrackingPhase::kTracking:              // 跟踪中突然丢失
      state.phase = TrackingPhase::kTempLost;   // 先进入 temp_lost，保留上一帧状态
      state.temp_lost_hits = 0;                 // 重新开始累计重关联命中帧数
      if (diagnostics) diagnostics->state_transition_reason =
          "tracking_to_temp_lost_no_observation";
      break;
    case TrackingPhase::kTempLost: {            // 已经处于短暂丢失
      state.temp_lost_hits = 0;                 // 本次没有观测，重关联计数清零
      const double lost_seconds =               // lost_seconds：从最后一次有效观测到现在的时间
          std::chrono::duration<double>(timestamp - state.last_seen_time).count();
      if (lost_seconds > kTempLostTimeoutSec) { // 超过允许的丢失时间
        state.phase = TrackingPhase::kLost;     // 进入 lost
        clear_target(state);                    // 清空目标状态
        if (diagnostics) diagnostics->state_transition_reason =
            "temp_lost_timeout_to_lost";
      } else if (diagnostics) {
        diagnostics->state_transition_reason = "temp_lost_no_observation";
      }
      break;
    }
    case TrackingPhase::kDetecting:             // 还没建立跟踪就丢了
      ++state.detecting_misses;                 // 记录一次连续丢失
      if (state.detecting_misses > kDetectingMissTolerance) {  // 超过允许的短暂丢失
        state.phase = TrackingPhase::kLost;     // 直接回到 lost
        clear_target(state);                    // 清空目标状态
        if (diagnostics) diagnostics->state_transition_reason =
            "detecting_miss_limit_to_lost";
      } else if (diagnostics) {
        diagnostics->state_transition_reason = "detecting_miss_tolerated";
      }
      break;
    case TrackingPhase::kLost:                  // 本来就是 lost
      if (diagnostics) diagnostics->state_transition_reason =
          "lost_no_observation";
      break;                                    // 什么都不做
  }
}

// 本帧有有效观测时的状态迁移。
void update_phase_after_observation(TrackingState& state,  // state：当前跨帧状态
                                    TrackingDiagnostics* diagnostics) {  // diagnostics：诊断输出
  switch (state.phase) {                        // 根据当前状态推进
    case TrackingPhase::kLost:                  // 第一次发现目标
      state.phase = TrackingPhase::kDetecting;  // 进入 detecting
      state.detecting_frames = 1;               // 第一帧计数为 1
      state.detecting_misses = 0;               // 清零连续丢失计数
      state.temp_lost_hits = 0;                 // 清零重关联计数
      if (diagnostics) diagnostics->state_transition_reason =
          "lost_to_detecting";
      break;
    case TrackingPhase::kDetecting:             // detecting 中又看到同一目标
      ++state.detecting_frames;                 // 连续命中帧数 +1
      state.detecting_misses = 0;               // 命中后连续丢失计数清零
      if (state.detecting_frames >= kDetectingFrames) {  // 达到讲义示例的 5 帧
        state.phase = TrackingPhase::kTracking;  // 进入 tracking
        if (diagnostics) diagnostics->state_transition_reason =
            "detecting_confirmed_to_tracking";
      } else if (diagnostics) {
        diagnostics->state_transition_reason = "detecting_hit";
      }
      break;
    case TrackingPhase::kTracking:              // 已经在 tracking
      if (diagnostics) diagnostics->state_transition_reason =
          "tracking_maintained";
      break;                                    // 保持 tracking
    case TrackingPhase::kTempLost:              // 短暂丢失后重新看到目标
      ++state.temp_lost_hits;                   // 累计连续命中帧数
      if (state.temp_lost_hits >= kReacquireFrames) {  // 连续确认后才恢复
        state.phase = TrackingPhase::kTracking;  // 恢复 tracking
        state.temp_lost_hits = 0;                // 清零重关联计数
        if (diagnostics) diagnostics->state_transition_reason =
            "temp_lost_reacquired_to_tracking";
      } else if (diagnostics) {
        diagnostics->state_transition_reason = "temp_lost_reacquire_wait";
      }
      break;
  }
}

}  // namespace

// 第四讲：位姿、坐标与基础跟踪
//
// 输入格式：
//   armors     : const std::vector<Armor>&，第三讲输出的本帧装甲板观测。
//   timestamp  : TimePoint，本帧图像时刻；只能与其他 TimePoint 求时间差。
//   imu_q      : const Eigen::Quaterniond&，图像时刻的归一化姿态四元数。
//   calibration: const CameraCalibration&：
//                matrix=3x3 CV_64F 相机内参；distortion=1x5 CV_64F 畸变；
//                camera_to_gimbal=相机到云台的 3x3 旋转矩阵；
//                camera_to_gimbal_translation=相机到云台平移，单位 m。
//   state      : TrackingState&，仅本讲使用的跨帧状态；函数需要原地更新。
// 输出格式：
//   std::optional<Target>。有目标时：
//   - position      : IMU 稳定参考系中、相对云台原点的目标向量，单位 m；
//   - velocity      : 同一参考坐标系中的目标速度，单位 m/s；
//   - muzzle_offset : 枪口相对云台原点在同一参考系中的位置，单位 m。
//   本课程统一使用 x 向前、y 向左、z 向上的右手坐标系。
//   无有效观测、PnP 失败或跟踪未建立时返回 std::nullopt。
std::optional<Target> lesson04_tracking(const std::vector<Armor>& armors,  // armors：本帧所有装甲板观测
    TimePoint timestamp, const Eigen::Quaterniond& imu_q, const CameraCalibration& calibration, TrackingState& state,  // timestamp：本帧时刻；imu_q：云台姿态；calibration：标定；state：跨帧状态
    TrackingDiagnostics* diagnostics) {          // diagnostics：诊断输出；nullptr 时完全不记录
  // ===== 实现区 BEGIN =====
  if (diagnostics) {
    *diagnostics = TrackingDiagnostics{};
    diagnostics->phase_before = state.phase;
    diagnostics->detecting_frames_before = state.detecting_frames;
    diagnostics->detecting_misses_before = state.detecting_misses;
    diagnostics->temp_lost_hits_before = state.temp_lost_hits;
    diagnostics->has_last_state_before = state.has_last_state;
    diagnostics->position_history_size_before = state.position_history.size();
    diagnostics->pending_predictions_before = state.pending_predictions.size();
    diagnostics->has_locked_plate_before = state.has_locked_plate;
    diagnostics->last_seen_age_s =
        state.has_last_state
            ? std::chrono::duration<double>(timestamp - state.last_seen_time).count()
            : -1.0;
    diagnostics->candidates.resize(armors.size());
    for (std::size_t i = 0; i < armors.size(); ++i) {
      TrackingCandidateDiagnostics& candidate = diagnostics->candidates[i];
      candidate.armor_index = static_cast<int>(i);
      candidate.confidence = armors[i].confidence;
      candidate.class_id = armors[i].class_id;
      candidate.debug_class_id = armors[i].debug_class_id;
      candidate.large_armor_third = armors[i].large_armor;
      candidate.large_armor_fourth = is_large_armor(armors[i]);
      candidate.center = armor_center_px(armors[i]);
      candidate.corners = armors[i].corners;
      candidate.width_px = armor_width_px(armors[i].corners);
      candidate.height_px = armor_height_px(armors[i].corners);
      candidate.aspect_ratio = candidate.height_px > 1e-6F
                                   ? candidate.width_px / candidate.height_px
                                   : 0.0F;
    }
  }
  auto finalize_diagnostics = [&]() {
    if (diagnostics == nullptr) return;
    diagnostics->phase_after = state.phase;
    diagnostics->detecting_frames_after = state.detecting_frames;
    diagnostics->detecting_misses_after = state.detecting_misses;
    diagnostics->temp_lost_hits_after = state.temp_lost_hits;
    diagnostics->has_last_state_after = state.has_last_state;
    diagnostics->position_history_size_after = state.position_history.size();
    diagnostics->pending_predictions_after = state.pending_predictions.size();
    diagnostics->has_locked_plate_after = state.has_locked_plate;
    if (!state.debug.has_target && !state.debug.has_stale_target &&
        diagnostics->prediction_projection_fail_reason[0] == '\0') {
      diagnostics->prediction_projection_fail_reason = "no_target";
    }
  };

  const auto rotation_observation = find_rotation_observation(
      armors, imu_q, calibration);
  update_rotation_reappearance(state, timestamp, rotation_observation);

  state.debug = TrackingDebug{};                  // debug：清空上一帧的调试数据
  state.debug.phase = state.phase;                // phase：把当前状态写进调试数据

  if (armors.empty() || !calibration.valid()) {   // armors.empty()：本帧没有检测结果
    if (diagnostics) {
      diagnostics->frame_reject_stage =
          armors.empty() ? "no_armors" : "calibration_invalid";
    }
    if (const auto short_target = short_loss_prediction(
            timestamp, imu_q, calibration, state, diagnostics)) {
      finalize_diagnostics();
      return short_target;
    }
    handle_no_observation(state, timestamp, diagnostics);  // 没有观测：按状态机处理丢失
    state.debug.phase = state.phase;              // 更新调试状态
    finalize_diagnostics();
    return std::nullopt;                          // 返回“无目标”
  }

  // 四元数可能带有数值漂移；先检查有限性并归一化，再用于坐标变换和 3D 门控。
  Eigen::Quaterniond imu_q_normalized = imu_q;    // imu_q_normalized：imu_q 的副本，准备归一化
  if (!imu_q_normalized.coeffs().allFinite() ||   // allFinite()：四个分量是否都是有限值
      imu_q_normalized.norm() < 1e-9) {           // norm()：四元数模长是否接近 0
    if (diagnostics) diagnostics->frame_reject_stage = "invalid_quaternion";
    handle_no_observation(state, timestamp, diagnostics);  // 姿态非法：按本帧无有效观测处理
    state.debug.phase = state.phase;              // 更新调试状态
    finalize_diagnostics();
    return std::nullopt;                          // 返回“无目标”
  }
  imu_q_normalized.normalize();                   // 归一化，保证它只表示旋转

  // 3D 时序一致性门控：用上一帧滤波位置和速度外推本帧位置。
  // PnP 位置离预测位置太远的候选直接丢弃，避免跟踪锁到画面里
  // 像素位置接近、但真实距离完全不同的背景目标（岗哨/能量机关）。
  Eigen::Vector3d gate_predicted_position = state.last_position;  // gate_predicted_position：门控用预测位置
  bool position_gate_active = state.has_last_state;  // position_gate_active：是否有可用的上一帧状态
  if (position_gate_active) {                       // 有上一帧状态才做 3D 门控
    const double gate_dt = std::chrono::duration<double>(  // gate_dt：距上次有效观测的时间
        timestamp - state.last_update_time).count();
    if (diagnostics) diagnostics->gate_dt_s = gate_dt;
    if (gate_dt > 1e-3 && gate_dt <= kPositionConsistencyMaxDtSec) {  // dt 可用
      gate_predicted_position += state.last_velocity * gate_dt;  // 匀速外推
    } else {                                        // dt 太旧或异常
      position_gate_active = false;                 // 不做 3D 门控，交给状态机超时处理
    }
  }

  const cv::Point2f image_center(                 // image_center：图像中心像素坐标
      static_cast<float>(calibration.width) * 0.5F,   // calibration.width：图像宽度
      static_cast<float>(calibration.height) * 0.5F);  // calibration.height：图像高度

  // 选板策略：
  // - lost：没有历史目标，选离图像中心最近的一块；
  // - detecting/tracking/temp_lost：优先关联上一帧目标，避免左右横跳。
  // 锁板：跟踪建立后只认上一帧那块板。旧目标被现有丢失超时逻辑清除前，
  // 2D 门限保持 1.5 倍板宽，只尝试关联排序后的首选候选，不提前换板。
  const double lock_age =
      state.has_locked_plate
          ? std::chrono::duration<double>(
                timestamp - state.last_plate_seen_time).count()
          : 0.0;
  const bool lock_active =
      state.has_locked_plate && state.has_last_state &&
      (state.phase == TrackingPhase::kDetecting ||
       state.phase == TrackingPhase::kTracking ||
       state.phase == TrackingPhase::kTempLost);
  // identity_locked：跟踪已经建立（tracking/temp_lost），此时只认首选候选，
  // 不允许回退或提前换板。detecting 仍属于初次确认，保留逐候选尝试流程。
  const bool identity_locked =
      state.has_locked_plate && state.has_last_state &&
      (state.phase == TrackingPhase::kTracking ||
       state.phase == TrackingPhase::kTempLost);
  const bool allow_switch = !identity_locked;   // 跟踪建立后不允许换板
  const float gate_scale =
      lock_active ? kTrackingAssociationGateScale
                  : kAssociationGateScale;

  const bool has_last_target = state.has_last_state &&  // has_last_target：是否有可关联的上一帧目标
      (state.phase == TrackingPhase::kDetecting ||      // detecting 阶段
       state.phase == TrackingPhase::kTracking ||       // tracking 阶段
       state.phase == TrackingPhase::kTempLost);        // temp_lost 阶段
  if (diagnostics) {
    diagnostics->lock_age_s = lock_age;
    diagnostics->lock_active = lock_active;
    diagnostics->allow_switch = allow_switch;
    diagnostics->gate_scale = gate_scale;
    diagnostics->position_gate_active = position_gate_active;
    diagnostics->gate_predicted_position = gate_predicted_position;
    diagnostics->used_association_ranking = has_last_target;
  }
  std::vector<const Armor*> candidates;          // candidates：按优先级排序的候选装甲板
  if (has_last_target) {                         // 有历史目标
    candidates = rank_by_association(armors, state, gate_scale, diagnostics);  // 用二维中心门限关联
  } else {                                       // 没有历史目标
    candidates = rank_by_image_center(armors, image_center, diagnostics);  // 选离图像中心最近的
  }
  if (diagnostics) diagnostics->candidates_after_2d = candidates.size();

  if (candidates.empty()) {                      // 没有通过筛选的候选
    if (diagnostics) diagnostics->frame_reject_stage = "no_candidates_after_2d";
    if (const auto short_target = short_loss_prediction(
            timestamp, imu_q_normalized, calibration, state, diagnostics)) {
      finalize_diagnostics();
      return short_target;
    }
    handle_no_observation(state, timestamp, diagnostics);  // 没有观测：按状态机处理丢失
    state.debug.phase = state.phase;             // 更新调试状态
    finalize_diagnostics();
    return std::nullopt;                         // 返回“无目标”
  }

  // 按候选顺序做 PnP。跟踪建立后（tracking/temp_lost）只尝试关联排序后的
  // 首选候选；首选失败时不尝试后续候选，而是按无观测处理并进入 temp_lost。
  // detecting 阶段仍保留初次确认的逐候选尝试流程。
  const Armor* selected = nullptr;               // selected：最终选中的装甲板
  std::optional<ArmorPose> pose;                 // pose：选中装甲板的 PnP 结果
  std::optional<PoseCoordinates> selected_coordinates;  // selected_coordinates：选中板的坐标变换结果
  bool plate_switched = false;                   // plate_switched：本帧是否换板
  int selection_order = 0;                       // selection_order：选择循环的尝试计数
  for (const Armor* candidate : candidates) {    // candidate：当前尝试的装甲板
    const int armor_index = static_cast<int>(candidate - armors.data());
    TrackingCandidateDiagnostics* candidate_diag =
        candidate_diagnostics(diagnostics, armor_index);
    if (candidate_diag != nullptr) {
      candidate_diag->position_gate_active = position_gate_active;
      candidate_diag->lock_active = lock_active;
      candidate_diag->allow_switch = allow_switch;
      candidate_diag->selection_order = selection_order;
    }
    ++selection_order;
    auto candidate_pose = solve_armor_pose(*candidate, calibration, candidate_diag);  // candidate_pose：当前候选的 PnP 结果
    if (!candidate_pose) {                       // PnP 失败
      if (candidate_diag != nullptr) {
        candidate_diag->final_reject_reason = candidate_diag->pnp_fail_reason;
      }
      if (identity_locked) break;                // 跟踪已建立：不尝试后续候选
      continue;
    }
    const PoseCoordinates candidate_coordinates =  // candidate_coordinates：当前候选的三套坐标
        transform_pose_coordinates(candidate_pose->tvec, imu_q_normalized, calibration);
    const double candidate_gate_error =          // candidate_gate_error：与 3D 门控预测位置的偏差
        (candidate_coordinates.imu - gate_predicted_position).norm();
    if (candidate_diag != nullptr) {
      candidate_diag->imu_position = candidate_coordinates.imu;
      candidate_diag->imu_position_finite = candidate_coordinates.imu.allFinite();
      candidate_diag->position_gate_active = position_gate_active;
      candidate_diag->position_gate_evaluated = true;
      candidate_diag->position_gate_error_m = candidate_gate_error;
      candidate_diag->position_gate_passed =
          !position_gate_active ||
          !(candidate_gate_error > kPositionConsistencyGateM);
    }
    if (position_gate_active &&                  // 有上一帧状态时检查 3D 跳变
        candidate_gate_error > kPositionConsistencyGateM) {  // 位置偏差超过门限
      if (candidate_diag != nullptr) {
        candidate_diag->final_reject_reason = "position_gate";
      }
      if (identity_locked) break;                // 跟踪已建立：不尝试后续候选
      continue;                                  // 初次确认/未锁定时继续尝试下一块
    }
    const double plate_distance =                // plate_distance：与锁定板预测位置的差
        lock_active ? candidate_gate_error : 0.0;
    const bool same_plate =
        !lock_active || plate_distance <= kPlateLockRadiusM;
    if (candidate_diag != nullptr) {
      candidate_diag->lock_active = lock_active;
      candidate_diag->lock_gate_evaluated = true;
      candidate_diag->plate_distance_m = plate_distance;
      candidate_diag->same_plate = same_plate;
      candidate_diag->allow_switch = allow_switch;
      candidate_diag->lock_gate_passed =
          !(lock_active && !same_plate);
    }
    if (lock_active && !same_plate) {
      if (candidate_diag != nullptr) {
        candidate_diag->final_reject_reason = "plate_lock";
      }
      if (identity_locked) break;                // 跟踪已建立：不切换、不尝试后续候选
      continue;                                  // 初次确认：允许继续尝试其他候选
    }
    selected = candidate;                        // 记录选中的板
    pose = candidate_pose;                       // 记录 PnP 结果
    selected_coordinates = candidate_coordinates;  // 记录坐标变换结果
    plate_switched = lock_active && !same_plate; // 记录是否换板
    if (candidate_diag != nullptr) {
      candidate_diag->selected = true;
      candidate_diag->final_reject_reason = "";
    }
    if (diagnostics) {
      diagnostics->selected_armor_index = armor_index;
      diagnostics->selected_rank_2d =
          candidate_diag != nullptr ? candidate_diag->rank_2d : -1;
      diagnostics->selected_pose_ok = true;
      diagnostics->plate_switched = plate_switched;
    }
    break;                                       // 找到第一块有效目标就停止
  }
  if (diagnostics) {
    const char* remaining_reason =
        selected == nullptr ? "not_attempted_after_locked_failure"
                            : "not_attempted_after_selection";
    for (TrackingCandidateDiagnostics& candidate : diagnostics->candidates) {
      if (candidate.passed_2d && !candidate.pnp_attempted &&
          candidate.final_reject_reason[0] == '\0') {
        candidate.final_reject_reason = remaining_reason;
      }
    }
  }

  if (selected == nullptr || !pose || !selected_coordinates) {  // 所有候选都被门控拒绝
    if (diagnostics) diagnostics->frame_reject_stage = "all_candidates_rejected";
    if (const auto short_target = short_loss_prediction(
            timestamp, imu_q_normalized, calibration, state, diagnostics)) {
      finalize_diagnostics();
      return short_target;
    }
    handle_no_observation(state, timestamp, diagnostics);     // 按状态机处理丢失
    state.debug.phase = state.phase;             // 更新调试状态
    finalize_diagnostics();
    return std::nullopt;                         // 返回“无目标”
  }

  // 更新锁板状态：锁定期只有首选候选通过检查时才会走到这里；
  // 初次捕获时这里代表新目标的锁定时间。
  state.has_locked_plate = true;
  state.last_plate_seen_time = timestamp;

  Target target;                                  // target：本帧要返回的目标状态
  // 枪口相对云台原点是固定外参；乘上当前姿态后得到它在 IMU 系中的方向。
  // 第五讲做弹道解算时需要“枪口 -> 目标”，而不是“云台原点 -> 目标”。
  target.muzzle_offset =
      imu_q_normalized * calibration.gimbal_to_muzzle_translation;
  const PoseCoordinates& pose_coordinates = *selected_coordinates;  // pose_coordinates：选中板的坐标链
  const Eigen::Vector3d measured_position =       // measured_position：本帧 PnP 直接测到的 IMU 位置
      pose_coordinates.imu;

  // 只在连续有效观测之间计算原始 IMU y 轴速度。
  // 丢帧、首帧和换板帧都不跨间隔判断反向，避免把陈旧位移当成换向。
  std::optional<double> raw_track_velocity_y;
  if (!state.has_last_state || plate_switched) {
    reset_reverse_state(state);
  } else if (state.has_last_track_coordinate) {
    const double raw_dt = std::chrono::duration<double>(
        timestamp - state.last_update_time).count();
    if (std::isfinite(raw_dt) && raw_dt > 1e-3 &&
        raw_dt <= kPositionConsistencyMaxDtSec) {
      const double raw_velocity_y =
          (measured_position.y() - state.last_track_coordinate) / raw_dt;
      if (std::isfinite(raw_velocity_y)) {
        raw_track_velocity_y = raw_velocity_y;
      }
    }
  }

  // 保留位置历史供诊断和后续对照；当前目标状态改用 α-β 滤波输出。
  // 换板帧必须清空历史，避免把两块板的间距当成目标运动。
  if (plate_switched) {
    state.position_history.clear();
  }
  while (!state.position_history.empty() &&
         std::chrono::duration<double>(
             timestamp - state.position_history.front().time).count() >
             kVelocityFitWindowSec) {
    state.position_history.pop_front();
  }
  state.position_history.push_back({timestamp, measured_position});
  while (state.position_history.size() >
         static_cast<std::size_t>(kVelocityFitSamples)) {
    state.position_history.pop_front();
  }

  // 不调用旧的 RotationModel；旋转靶只使用上方独立的重现时间旁路。
  // 平移靶状态由六维常速度卡尔曼滤波器估计。首帧、换板或异常
  // 时间间隔都重新初始化，避免把不同目标或不可信时间差混入速度状态。
  double measurement_dt = 0.0;
  bool filter_reset = !state.has_last_state || plate_switched ||
                       !state.translation_filter.initialized();
  if (!filter_reset) {
    measurement_dt = std::chrono::duration<double>(
        timestamp - state.last_update_time).count();
    if (!std::isfinite(measurement_dt) || measurement_dt <= 1e-3 ||
        measurement_dt > kPositionConsistencyMaxDtSec) {
      filter_reset = true;
      measurement_dt = 0.0;
    }
  }
  if (filter_reset) {
    state.translation_filter.reset(measured_position, timestamp);
  }

  const bool filter_updated =
      !filter_reset && state.translation_filter.update(
          measured_position, timestamp, kTranslationMeasurementSigmaM,
          kTranslationInnovationGateSquared);
  const TranslationEstimate filter_estimate =
      state.translation_filter.estimate();
  if (!filter_estimate.valid) {
    // 数值异常时只用当前几何观测重新初始化，速度从零开始，避免发散。
    state.translation_filter.reset(measured_position, timestamp);
  }
  const TranslationEstimate safe_estimate = state.translation_filter.estimate();
  target.position = safe_estimate.position;
  target.velocity = safe_estimate.velocity;
  state.translation_filter_prediction_only =
      !filter_reset && !filter_updated;
  target.prediction_only = state.translation_filter_prediction_only;

  // 仅对固定直线的 IMU y 轴做换向确认；卡尔曼速度不再被一帧硬翻号。
  if (raw_track_velocity_y) {
    const double raw_velocity_y = *raw_track_velocity_y;
    if (std::abs(raw_velocity_y) < kReverseMinSpeedMps) {
      // 端点附近速度接近零：不改变已确认方向，也不累积候选反向。
      state.reverse_candidate_sign = 0;
      state.reverse_candidate_frames = 0;
    } else {
      const int raw_sign = raw_velocity_y > 0.0 ? 1 : -1;
      if (state.track_direction_sign == 0) {
        // 首次得到足够大的原始速度，只建立方向基准。
        state.track_direction_sign = raw_sign;
        state.reverse_candidate_sign = 0;
        state.reverse_candidate_frames = 0;
      } else if (raw_sign == state.track_direction_sign) {
        // 仍沿原方向运动，取消尚未确认的反向候选。
        state.reverse_candidate_sign = 0;
        state.reverse_candidate_frames = 0;
      } else {
        // 原始位移方向与已确认方向相反，要求连续两帧确认。
        if (state.reverse_candidate_sign == raw_sign) {
          ++state.reverse_candidate_frames;
        } else {
          state.reverse_candidate_sign = raw_sign;
          state.reverse_candidate_frames = 1;
        }

        if (state.reverse_candidate_frames >= kReverseConfirmFrames) {
          // 反向确认只更新方向并放大不确定度；本帧的速度融合统一交给
          // 端点模型执行一次，避免先 soft-correct 再 blend 造成跳变。
          state.translation_filter.inflate_velocity_uncertainty(2.0);
          state.track_direction_sign = raw_sign;
          if (state.endpoint_correction_active) {
            state.endpoint_phase = EndpointPhase::kInward;
          }
          state.reverse_candidate_sign = 0;
          state.reverse_candidate_frames = 0;
        }
      }
    }
  }

  // 端点相位只生成未来预测专用速度，不修改公开 KF 速度，避免平台在
  // 端点处被相位修正直接拉跳。黄色框、短丢帧和 lesson05 共用该元数据。
  update_endpoint_prediction_state(
      state, raw_track_velocity_y, measurement_dt,
      target.position.y(), target.velocity.y());
  target.endpoint_prediction =
      endpoint_prediction_for(state, target.position.y());

  // 旋转应急旁路只缓存最近一次真实几何目标；它不改变平移链路的
  // position/velocity，只在后续预计重现窗口内供主循环提前发射使用。
  state.rotation_reappearance.fire_target = target;
  state.rotation_reappearance.fire_target.velocity = Eigen::Vector3d::Zero();
  state.rotation_reappearance.fire_target.endpoint_prediction = EndpointPrediction{};
  state.rotation_reappearance.fire_target.prediction_only = false;
  state.rotation_reappearance.has_fire_target = true;
  update_rotation_fire_pending(state.rotation_reappearance, timestamp);

  // 当前帧是有效观测，保存原始 y 坐标供下一帧差分；短暂丢帧不会更新它。
  state.last_track_coordinate = measured_position.y();
  state.has_last_track_coordinate = true;

  // 有效观测：先推进状态机，再计算预测框，最后保存本帧状态。
  update_phase_after_observation(state, diagnostics);  // 按 lost/detecting/tracking/temp_lost 规则迁移
  state.short_loss_frames = 0;                    // 新观测恢复：清零短暂丢观测计数
  state.short_loss_start_time = {};               // 清空短暂丢观测起点
  state.last_rvec = pose->rvec;                   // 保存最近一次有效 PnP 姿态
  state.has_last_rvec = true;                     // 标记姿态可用于短暂预测
  state.last_seen_time = timestamp;               // last_seen_time：最后一次有效观测时刻
  state.last_update_time = timestamp;             // last_update_time：最后一次有效观测时刻，P4 算 dt 用
  state.has_last_state = true;                    // has_last_state：已经有上一帧有效位姿
  state.last_position = target.position;          // last_position：保存 IMU 系位置
  state.last_velocity = target.velocity;          // last_velocity：保存速度
  state.last_center_px = armor_center_px(*selected);  // last_center_px：保存图像中心
  state.last_corners = selected->corners;         // last_corners：保存四角
  state.last_class_id = selected->class_id;       // last_class_id：保存编号（当前 -1）
  state.last_large_armor = is_large_armor(*selected); // last_large_armor：按宽高比重判的大小装甲标记

  // P4：结算已经到期的 250ms 预测，与当前实测位姿比较。
  bool has_prediction_error = false;              // has_prediction_error：本帧是否结算了预测误差
  double prediction_error_m = 0.0;                // prediction_error_m：到期预测的 3D 误差，m
  double prediction_error_px = 0.0;               // prediction_error_px：到期预测的 2D 误差，px
  while (!state.pending_predictions.empty() &&    // 还有待结算的预测
         timestamp >= state.pending_predictions.front().target_time) {  // 队首预测已到期
    const PendingPrediction& prediction = state.pending_predictions.front();  // prediction：到期预测
    prediction_error_m = (target.position - prediction.position).norm();      // 3D 位置误差
    prediction_error_px = cv::norm(state.last_center_px - prediction.center); // 2D 中心误差
    has_prediction_error = true;                  // 标记本帧有预测误差
    state.pending_predictions.pop_front();        // 移除已结算的预测
  }

  // P4：只在 tracking 阶段生成 250ms 预测框。
  if (state.phase == TrackingPhase::kTracking) {  // 跟踪已建立才预测
    const Eigen::Vector3d predicted_position =
        predict_target_position(target, kPredictionHorizonSec);
    const auto predicted_corners =                // predicted_corners：预测框四角
        project_predicted_armor(*selected, pose->rvec, predicted_position,
                                imu_q_normalized, calibration, diagnostics);
    if (predicted_corners) {                      // 投影成功
      const cv::Point2f predicted_center =        // predicted_center：预测框中心
          corners_center_px(*predicted_corners);
      state.debug.predicted_corners = *predicted_corners;  // 保存预测框四角
      state.debug.predicted_center = predicted_center;     // 保存预测框中心
      state.debug.has_prediction = true;                   // 标记本帧有预测框
      const TimePoint target_time =                         // target_time：这条预测对应的未来时刻
          timestamp + std::chrono::duration_cast<Clock::duration>(
                          std::chrono::duration<double>(kPredictionHorizonSec));
      PendingPrediction pending;                            // pending：准备入队的预测记录
      pending.target_time = target_time;                    // 预测对应的未来时刻
      pending.position = predicted_position;                // 预测的 IMU 系位置
      pending.corners = *predicted_corners;                 // 预测框四角
      pending.center = predicted_center;                    // 预测框中心
      state.pending_predictions.push_back(pending);         // 入队，250ms 后结算
      while (state.pending_predictions.size() >             // 队列太长
             static_cast<std::size_t>(kMaxPendingPredictions)) {  // 超过上限
        state.pending_predictions.pop_front();              // 丢掉最旧的预测
      }
    }
  } else if (diagnostics) {
    diagnostics->prediction_projection_attempted = false;
    diagnostics->prediction_projection_ok = false;
    diagnostics->prediction_projection_fail_reason = "not_tracking";
  }

  // 调试信息供 main.cpp 绘制。
  state.debug.phase = state.phase;                // phase：迁移后的状态
  state.debug.has_target = true;                  // has_target：本帧有有效目标
  state.debug.observed_corners = selected->corners;  // observed_corners：选中装甲板四角
  state.debug.observed_center = state.last_center_px;  // observed_center：选中装甲板中心
  state.debug.position = target.position;         // position：滤波后的 IMU 系位置，m
  state.debug.velocity = target.velocity;         // velocity：IMU 系速度，m/s
  state.debug.has_pose = true;                    // has_pose：本帧有有效 PnP 位姿
  state.debug.camera_tvec = pose->tvec;           // camera_tvec：PnP 原始相机系平移，m
  state.debug.camera_rvec = pose->rvec;           // camera_rvec：PnP 原始旋转向量，rad
  state.debug.camera_position = pose_coordinates.camera;  // camera_position：相机系位置，m
  state.debug.gimbal_position = pose_coordinates.gimbal;  // gimbal_position：云台系位置，m
  state.debug.imu_position_raw = measured_position;       // imu_position_raw：未滤波 IMU 系位置，m
  state.debug.distance = pose->distance;          // distance：相机到装甲板中心距离，m
  state.debug.reprojection_error = pose->reprojection_error;  // reprojection_error：重投影误差，px
  state.debug.prediction_error_m = prediction_error_m;        // prediction_error_m：3D 预测误差，m
  state.debug.prediction_error_px = prediction_error_px;      // prediction_error_px：2D 预测误差，px
  state.debug.has_prediction_error = has_prediction_error;    // has_prediction_error：本帧是否有误差

  if (diagnostics) {
    diagnostics->returned_target =
        (state.phase == TrackingPhase::kTracking);
    finalize_diagnostics();
  }

  if (state.phase == TrackingPhase::kTracking) {  // 只有 tracking 才对外输出目标
    return target;                                // 返回本帧目标
  }
  return std::nullopt;                            // detecting 阶段只确认，不输出
  // ===== 实现区 END =====
}
}  // namespace training
