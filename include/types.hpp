#pragma once
#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>

namespace training {
using Clock = std::chrono::steady_clock;
using TimePoint = Clock::time_point;
constexpr double kPi = 3.14159265358979323846;

// IO 提供的算法输入；错误、连接状态和设备模式留在 IO 层。
struct CameraCalibration {
  cv::Mat matrix; // 3x3 CV_64F，相机光学坐标系
  cv::Mat distortion;
  // 相机光学系 -> 教学云台系（x前、y左、z上）：
  //   p_gimbal = camera_to_gimbal * p_camera + camera_to_gimbal_translation
  Eigen::Matrix3d camera_to_gimbal = Eigen::Matrix3d::Identity();
  Eigen::Vector3d camera_to_gimbal_translation = Eigen::Vector3d::Zero();
  // 枪口相对云台原点在教学云台系中的位置，m。
  // 相机和枪口不是同一个点，第五讲做弹道解算时必须把目标换算到枪口。
  Eigen::Vector3d gimbal_to_muzzle_translation = Eigen::Vector3d::Zero();
  unsigned width=0, height=0;
  bool valid() const { return !matrix.empty(); }
};

struct SensorData {
  cv::Mat image;  // CV_8UC3，BGR，独立拥有像素内存
  TimePoint timestamp{};
  Eigen::Quaterniond imu_q = Eigen::Quaterniond::Identity();
  // imu_q 的时间对齐状态。true 表示 imu_q 由图像时刻前后的两条姿态
  // 样本插值得到；false 表示没能在有界等待内拿到图像时刻之后的样本，
  // imu_q 是零阶保持值，具体原因记录在 FrameTiming::align_reason。
  bool imu_interpolated = false;
  double bullet_speed = 0;  // m/s
};

// 第三讲输出：一块装甲板的图像观测。
struct Armor {
  std::array<cv::Point2f, 4> corners{};  // 左上、右上、右下、左下
  bool large_armor = false;
  int class_id = -1;
  int debug_class_id = -1;  // 【调试】网络 argmax 类别（0=B1..13=RS），不参与关联
  double confidence = 0;
};

// 当前平移靶端点的预测元数据。无效时瞄准层退化为常速度外推。
struct EndpointPrediction {
  bool active = false;
  double center_m = 0.0;
  double amplitude_m = 0.0;
  double angular_frequency_radps = 0.0;
  double blend = 0.0;
  // velocity_y：端点未来预测专用速度；无效时回退到 Target.velocity.y().
  double velocity_y = 0.0;
  bool velocity_y_valid = false;
};

// 第四讲输出：当前观测时刻的单目标状态。无目标用 std::nullopt 表示。
struct Target {
  // position：目标中心相对云台原点，IMU 稳定系（x前、y左、z上），m。
  // 云台原点是车体上的固定点，不随云台转动；用它作为跟踪原点，
  // 云台转动不会被平移目标滤波器误判成目标运动。
  Eigen::Vector3d position = Eigen::Vector3d::Zero();
  // velocity：目标在 IMU 稳定系中的速度，m/s。
  Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
  // muzzle_offset：枪口相对云台原点在 IMU 稳定系中的位置，m。
  // 第五讲用 position - muzzle_offset 得到“枪口 -> 目标”的弹道向量。
  Eigen::Vector3d muzzle_offset = Eigen::Vector3d::Zero();
  // endpoint_prediction：只供第五讲计算端点命中时刻位置；无效时退化为常速度。
  EndpointPrediction endpoint_prediction;
  // prediction_only：true 表示本帧没有新的视觉观测，只能用于继续跟随，禁止发弹。
  bool prediction_only = false;
};

// 计算目标在未来 dt 秒的中心位置。端点模型只混合 y 轴；x/z 始终保持
// 原有常速度外推，因此关闭或参数非法时与旧行为完全一致。
inline Eigen::Vector3d predict_target_position(const Target& target,
                                                double dt_seconds) {
  if (!std::isfinite(dt_seconds) || dt_seconds < 0.0 ||
      !target.position.allFinite() || !target.velocity.allFinite()) {
    return Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
  }

  Eigen::Vector3d predicted =
      target.position + target.velocity * dt_seconds;
  const EndpointPrediction& endpoint = target.endpoint_prediction;
  if (!endpoint.active || !std::isfinite(endpoint.center_m) ||
      !std::isfinite(endpoint.amplitude_m) ||
      !std::isfinite(endpoint.angular_frequency_radps) ||
      !std::isfinite(endpoint.blend) || endpoint.amplitude_m <= 0.0 ||
      endpoint.angular_frequency_radps <= 0.0 || endpoint.blend <= 0.0) {
    return predicted;
  }

  const double blend = std::clamp(endpoint.blend, 0.0, 1.0);
  const double omega = endpoint.angular_frequency_radps;
  const double prediction_velocity_y =
      endpoint.velocity_y_valid && std::isfinite(endpoint.velocity_y)
          ? endpoint.velocity_y
          : target.velocity.y();
  const double harmonic_y =
      endpoint.center_m +
      std::cos(omega * dt_seconds) *
          (target.position.y() - endpoint.center_m) +
      std::sin(omega * dt_seconds) / omega * prediction_velocity_y;
  if (!std::isfinite(harmonic_y)) return predicted;
  predicted.y() = (1.0 - blend) * predicted.y() + blend * harmonic_y;
  return predicted;
}

// 第五讲输出：yaw 是教学 IMU 世界系的绝对偏航角；pitch 使用仿真器
// 的俯仰零位（25° 表示枪口水平）。IO 层负责单位转换和命令 yaw 的固定偏移。
struct Command {
  bool control = false;
  bool shoot = false;
  double yaw = 0;    // rad，教学 IMU 世界系绝对偏航角，左转为正
  double pitch = 0;  // rad，仿真器俯仰命令角，25° 为零位水平

  // 目标距离，单位 m。
  //
  // 该字段会在 IO 层映射到 VisionSendData.target_distance。仿真器把
  // -1.0 解释为“清除当前目标”，所以有效控制指令不能再使用 -1.0。
  // 第四阶段完成目标预测后，会把预测位置的距离写入这里；当前默认值
  // 0.0 只用于保证 Command 的默认构造仍然是安全的、不触发清除语义。
  double target_distance = 0.0;
};
}  // namespace training
