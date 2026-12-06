#pragma once
#include "rotation_model.hpp"
#include "types.hpp"
#include "translation_filter.hpp"

#include <array>
#include <deque>

#include <opencv2/core.hpp>

namespace training {
// ========================== 命名说明 ==========================
// 下文中每个字段后面的 // 注释就是该字段的中文含义。
// TrackingPhase       跟踪状态机。
//   kLost             没有可跟踪目标。
//   kDetecting        刚选中目标，等待连续确认。
//   kTracking         跟踪已建立。
//   kTempLost         跟踪中短暂丢失，等待重新关联。
// PendingPrediction   一条“预测到未来某时刻”的记录。
// TrackingDebug       只给 main.cpp 画图用的调试数据。
// TrackingState       第四讲跨帧保存的全部状态。
// ==============================================================

// TrackingPhase：第四讲跟踪状态机。
enum class TrackingPhase {
  kLost,       // kLost：当前没有可跟踪目标
  kDetecting,  // kDetecting：刚选中目标，等待连续确认
  kTracking,   // kTracking：跟踪已建立
  kTempLost,   // kTempLost：跟踪中短暂丢失，等待重新关联
};

// 平移靶端点换向相位。相位变化只服务未来预测，不直接硬翻公开速度。
enum class EndpointPhase {
  kInactive,  // 未进入端点区域
  kOutward,   // 继续向当前端点运动
  kTurning,   // 接近端点或刚开始回头，速度连续过零
  kInward,    // 已确认向运动中心返回
};

// PendingPrediction：一条“预测到未来某时刻”的记录，到期后用实测位姿结算误差。
struct PendingPrediction {
  TimePoint target_time{};                              // target_time：预测对应的未来时刻
  Eigen::Vector3d position = Eigen::Vector3d::Zero();   // position：IMU 系预测位置（相对云台原点），m
  std::array<cv::Point2f, 4> corners{};                 // corners：预测框四角，px
  cv::Point2f center{};                                 // center：预测框中心，px
};

// TrackingDebug：只给 main.cpp 绘制使用，不参与控制。
struct TrackingDebug {
  TrackingPhase phase = TrackingPhase::kLost;      // phase：当前跟踪状态
  bool has_target = false;                         // has_target：本帧是否有有效目标
  bool has_stale_target = false;                   // has_stale_target：本帧无新观测但保留上一帧框
  bool prediction_only = false;                    // prediction_only：本帧目标仅来自运动预测
  std::array<cv::Point2f, 4> observed_corners{};   // observed_corners：当前选中装甲板四角
  std::array<cv::Point2f, 4> stale_corners{};      // stale_corners：上一帧真实观测四角
  std::array<cv::Point2f, 4> predicted_corners{};  // predicted_corners：250ms 后预测框四角
  cv::Point2f observed_center{};                   // observed_center：当前选中装甲板中心
  cv::Point2f predicted_center{};                  // predicted_center：预测框中心
  Eigen::Vector3d position = Eigen::Vector3d::Zero();  // position：滤波后的 IMU 系位置（相对云台原点），m
  Eigen::Vector3d velocity = Eigen::Vector3d::Zero();  // velocity：IMU 系速度，m/s
  bool has_pose = false;                              // has_pose：本帧是否有有效 PnP 位姿
  cv::Vec3d camera_tvec{};                            // camera_tvec：装甲板中心在相机系的位置，m
  cv::Vec3d camera_rvec{};                            // camera_rvec：装甲板系到相机系的旋转向量，rad
  Eigen::Vector3d camera_position = Eigen::Vector3d::Zero();  // camera_position：相机系位置，m
  Eigen::Vector3d gimbal_position = Eigen::Vector3d::Zero();  // gimbal_position：云台系位置，m
  Eigen::Vector3d imu_position_raw = Eigen::Vector3d::Zero();  // imu_position_raw：未滤波 IMU 系位置（相对云台原点），m
  double distance = 0.0;                           // distance：相机到装甲板中心距离，m
  double reprojection_error = 0.0;                 // reprojection_error：PnP 四角平均重投影误差，px
  bool has_prediction = false;                      // has_prediction：本帧是否成功生成预测框

  bool has_prediction_error = false;                // has_prediction_error：本帧是否有到期预测的误差
  double prediction_error_m = 0.0;                 // prediction_error_m：250ms 预测的 3D 误差，m
  double prediction_error_px = 0.0;                // prediction_error_px：250ms 预测的 2D 误差，px
};

// PositionSample：一次有效观测的 IMU 系位置，供短窗口速度拟合使用。
struct PositionSample {
  TimePoint time{};                                    // time：观测时刻
  Eigen::Vector3d position = Eigen::Vector3d::Zero();  // position：IMU 系位置，m
};

// RotationReappearanceState：基于不同装甲板“重新出现”时间的应急证据。
// 它不参与平移滤波、目标关联或普通目标状态机，只在主循环中提供
// 旋转靶的提前发射时间提示。
struct RotationReappearanceState {
  bool visible = false;                 // 当前帧是否看到可做 PnP 的装甲板
  bool confirmed = false;               // 是否已用短窗口证据确认旋转靶
  bool has_aim_position = false;        // 是否有可供提前发射使用的最近三维位置
  bool has_fire_target = false;         // 是否保存过可用于提前瞄准的目标
  bool fire_pending = false;            // 是否有一发提前发射等待主循环消费
  bool fire_consumed = true;            // 当前预测窗口是否已经使用过
  bool has_missing_since = false;       // 是否正在经历一次不可见间隔
  TimePoint missing_since{};             // 本次不可见间隔开始时刻
  std::deque<TimePoint> event_times;    // 各次可见事件开始时刻
  std::deque<Eigen::Vector3d> event_positions;  // 各次事件的 PnP 三维位置
  double interval_s = 0.0;              // 相邻可见装甲板的估计间隔
  TimePoint next_event_time{};          // 下一块装甲板预计出现时刻
  Eigen::Vector3d last_position = Eigen::Vector3d::Zero();  // 最近有效 PnP 位置
  Target fire_target{};                 // 最近一次有效目标的静态位置副本
};

// TrackingState：第四讲跨帧保存的全部状态。
struct TrackingState {
  TrackingPhase phase = TrackingPhase::kLost;  // phase：当前状态机状态
  int detecting_frames = 0;                    // detecting_frames：detecting 阶段连续命中次数
  int detecting_misses = 0;                    // detecting_misses：detecting 阶段连续丢失次数（允许短暂丢失）
  int temp_lost_hits = 0;                      // temp_lost_hits：temp_lost 重关联后的连续命中次数
  TimePoint last_seen_time{};                  // last_seen_time：最后一次有效观测时刻，用于 temp_lost 超时
  TimePoint last_update_time{};                // last_update_time：最后一次有效观测时刻，用于计算 dt

  bool has_last_state = false;                 // has_last_state：是否已保存过上一帧有效位姿
  Eigen::Vector3d last_position = Eigen::Vector3d::Zero();  // last_position：IMU 系上一帧位置（相对云台原点），m
  Eigen::Vector3d last_velocity = Eigen::Vector3d::Zero();  // last_velocity：IMU 系上一帧速度，m/s

  // translation_filter：平移靶专用的六维常速度卡尔曼滤波器。
  // 目标关联、状态机和调试字段仍由本结构保留，便于后续增加旋转模型。
  TranslationFilter translation_filter;
  bool translation_filter_prediction_only = false;  // 本帧是否只使用滤波预测

  // rotation_model：旧的整车级圆周状态，保留原字段但本方案不使用。
  RotationModel rotation_model;

  // rotation_reappearance：独立的短窗口装甲板重现证据，不参与平移跟踪。
  RotationReappearanceState rotation_reappearance;

  // 固定直线运动的 y 轴反向检测状态。低速过零时保留已确认方向，
  // 只有相反方向连续出现足够帧数才更新 last_velocity.y()。
  double last_track_coordinate = 0.0;          // last_track_coordinate：上一帧有效 PnP 的 IMU y 坐标，m
  bool has_last_track_coordinate = false;      // has_last_track_coordinate：是否有可用于差分的 y 坐标
  int track_direction_sign = 0;                // track_direction_sign：已确认方向（-1、0、+1）
  int reverse_candidate_sign = 0;              // reverse_candidate_sign：候选反向（-1、0、+1）
  int reverse_candidate_frames = 0;             // reverse_candidate_frames：候选反向连续帧数
  bool endpoint_correction_active = false;      // endpoint_correction_active：端点预测是否激活
  int endpoint_side_sign = 0;                   // endpoint_side_sign：当前端点侧（-1、0、+1）
  EndpointPhase endpoint_phase = EndpointPhase::kInactive;  // endpoint_phase：端点换向相位
  double endpoint_prediction_velocity_y = 0.0;  // endpoint_prediction_velocity_y：独立预测速度
  bool endpoint_prediction_velocity_valid = false;  // endpoint_prediction_velocity_valid：预测速度是否有效
  int short_loss_frames = 0;                   // short_loss_frames：短暂丢观测连续帧数
  TimePoint short_loss_start_time{};            // short_loss_start_time：短暂丢观测开始时刻
  cv::Vec3d last_rvec{};                        // last_rvec：上一帧有效 PnP 姿态
  bool has_last_rvec = false;                  // has_last_rvec：是否保存过有效 PnP 姿态
  cv::Point2f last_center_px{};                // last_center_px：上一帧选中装甲板的图像中心
  std::array<cv::Point2f, 4> last_corners{};   // last_corners：上一帧选中装甲板四角
  int last_class_id = -1;                      // last_class_id：上一帧目标编号；第三讲当前恒为 -1
  bool last_large_armor = false;               // last_large_armor：上一帧目标尺寸类型，用于锁定几何模型

  // 锁板状态：跟踪建立后只认同一块装甲板，旧板丢失超过阈值才允许换板。
  bool has_locked_plate = false;               // has_locked_plate：是否已经锁定某块板
  TimePoint last_plate_seen_time{};            // last_plate_seen_time：锁定板最后一次被观测到的时刻

  // pending_predictions：预测队列；每帧可产生一条，到期后与实测 PnP 结果比较。
  std::deque<PendingPrediction> pending_predictions;

  // position_history：最近几次有效观测的位置，用于短窗口线性拟合速度。
  // 平移靶的速度历史用于离线对照和运动诊断。
  std::deque<PositionSample> position_history;

  TrackingDebug debug;                         // debug：供 main.cpp 绘制的调试数据
};
}  // namespace training
