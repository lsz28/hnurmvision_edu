#pragma once
#include "types.hpp"
#include <array>
#include <string>
namespace training {
struct Config {
  bool display = true;
  bool allow_fire = false;
  std::array<double, 9> camera_matrix{
      1303.6753236814714, 0, 720, 0, 1303.6753236814714, 540, 0, 0, 1};
  std::array<double, 5> distort_coeffs{0, 0, 0, 0, 0};
  std::array<double, 9> camera_to_gimbal{
      0, 0.4226182617, 0.9063077870, -1, 0, 0,
      0, -0.9063077870, 0.4226182617};
  // CAM_DIRECTION 相对云台原点，教学云台系（x前、y左、z上），m。
  std::array<double, 3> camera_to_gimbal_translation{
      0.060025163, 0.002016812, 0.196342126};
  // SHOT_DIRECTION（枪口）相对云台原点，教学云台系，m。
  std::array<double, 3> gimbal_to_muzzle_translation{
      0.010704, 0.001831, 0.110288};
  // 仿真器 Bevy 世界 yaw 与教学 IMU 世界 yaw 的固定差：
  //   yaw_imu = yaw_bevy + sim_world_yaw_offset_deg
  // 训练车初始朝向为 Bevy +X，而 yaw=0 对应 Bevy -Z，因此差值为 +90°。
  double sim_world_yaw_offset_deg = 90.0;
};
Config load_config(const std::string& path);
CameraCalibration load_calibration(const Config& config);
}
