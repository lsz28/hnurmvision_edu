#include "io_context.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iterator>
#include <thread>
#include <opencv2/opencv.hpp>
#include <cv_bridge/cv_bridge.h>

namespace training::io {

namespace {
// 时间戳比较容差。图像和反馈都由同一个仿真时钟的纳秒整数换算成秒，
// 同一时刻的样本换算结果完全相同，这里只用于容忍浮点舍入。
constexpr double kStampEpsilon = 1e-9;
// 历史容量。60 Hz 反馈下约 3.3 s，足够覆盖任何等待和插值需求。
constexpr std::size_t kGimbalHistoryCapacity = 200;
// 有界等待的上下限：至少要跨过一块调度抖动，但绝不能长时间卡住读图。
constexpr double kMinGimbalWaitS = 0.020;
constexpr double kMaxGimbalWaitS = 0.100;
constexpr double kFallbackGimbalPeriodS = 1.0 / 60.0;
// 反馈流沉默超过该时长（约 15 个反馈周期）时不再等待：
// 继续等也等不到样本，只会让每一帧都白白消耗完预算。
constexpr double kGimbalSilenceLimitS = 0.25;

// 四元数必须是有限值且模长非零，否则不能表示旋转。
// 原地归一化，让后续 slerp 只处理单位四元数。
bool normalize_quaternion(Eigen::Quaterniond& q) {
  if (!q.coeffs().allFinite()) return false;
  const double norm = q.norm();
  if (!std::isfinite(norm) || norm < 1e-9) return false;
  q.coeffs() /= norm;
  return true;
}
}  // namespace

void IoContext::open() {
  // 【调试】TRAIN_GIMBAL_LOG：记录每个云台反馈样本的 ROS 时间戳与姿态。
  if (const char* path = std::getenv("TRAIN_GIMBAL_LOG"); path && *path) {
    gimbal_log = std::make_unique<std::ofstream>(path, std::ios::out | std::ios::trunc);
    if (gimbal_log->is_open()) {
      *gimbal_log << "stamp_s,yaw_deg,pitch_deg,roll_deg,qw,qx,qy,qz,arrival_age_ms\n";
      gimbal_log->flush();
    }
  }

  // 1. 初始化 ROS2 上下文与节点
  wenben = std::make_shared<rclcpp::Context>();
  wenben->init(0, nullptr);

  rclcpp::NodeOptions node_options;
  node_options.context(wenben);
  node_options.arguments({"--ros-args", "-r", "__node:=training_io"});
  node_options.use_intra_process_comms(true); 

  jiedian = std::make_shared<rclcpp::Node>("training_io", node_options);

  // 2. 初始化执行器并将节点加入
  rclcpp::ExecutorOptions exec_opt;
  exec_opt.context = wenben;
  zhixingqi = std::make_unique<rclcpp::executors::SingleThreadedExecutor>(exec_opt);
  zhixingqi->add_node(jiedian);

  // 3. 设置 QoS
  const auto qos = rclcpp::SensorDataQoS().keep_last(5);

  // 4. 订阅相机图像
  tuxiang_shou = jiedian->create_subscription<sensor_msgs::msg::Image>(
      "/image_raw", qos,
      [this](const sensor_msgs::msg::Image::SharedPtr msg) {
        try {
          auto cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
          std::lock_guard<std::mutex> lock(suo);
          zuixin_tuxing = cv_ptr->image.clone();
          zuixin_shijian = msg->header.stamp;
          zuixin_tuxiang_stamp_s = rclcpp::Time(msg->header.stamp).seconds();

          // 记录这张图像进入 IO 回调时的 steady_clock 时间。
          //
          // msg->header.stamp 属于 ROS 时间域，不能直接和算法层的
          // std::chrono::steady_clock::time_point 相减。这里先用同一套
          // steady_clock 记录观测时刻，后续 lesson05 才能计算：
          //   dt1 = Clock::now() - timestamp
          //
          // 注意 timestamp 表示“图像内容的时刻”，不是“收到图像的时刻”。
          // header.stamp 是相机曝光/渲染时刻，消息经过传输和 cv_bridge 才到
          // 回调；如果直接用到达时间，lesson05 会少算这段管线延迟。对移动靶
          // 来说，少算 80 ms 就是少算 6 cm 的提前量。
          //
          // ROS 的 now 与 header.stamp 在同一时间域，两者之差就是图像年龄；
          // 用到达时的 steady 时间减去它，就得到图像内容在 steady 时钟上的时刻。
          const rclcpp::Time image_arrival_ros = jiedian->now();
          const rclcpp::Time image_stamp_ros(msg->header.stamp);
          const double image_age_s =
              (image_arrival_ros - image_stamp_ros).seconds();
          zuixin_tuxiang_age_s = image_age_s;
          // 【调参】TRAIN_IMAGE_AGE_COMP=0 时退回“到达时刻”，用于对比补偿效果。
          const bool compensate_image_age = [] {
            const char* text = std::getenv("TRAIN_IMAGE_AGE_COMP");
            return !(text && std::atoi(text) == 0);
          }();
          if (compensate_image_age &&
              std::isfinite(image_age_s) && image_age_s >= 0.0 &&
              image_age_s < 0.5) {
            zuixin_tuxiang_timestamp =
                Clock::now() - std::chrono::duration_cast<Clock::duration>(
                                   std::chrono::duration<double>(image_age_s));
          } else {
            // 时间域不一致或时间戳异常时退回到达时刻，避免预测出现巨大跳跃。
            zuixin_tuxiang_timestamp = Clock::now();
          }
          if_xintu = true;
        } catch (cv_bridge::Exception& e) {
          RCLCPP_ERROR(jiedian->get_logger(), "cv_bridge exception: %s", e.what());
        }
      });

  // 5. 订阅云台反馈信息
  yuntai_shou = jiedian->create_subscription<hnurm_interfaces::msg::VisionRecvData>(
      "/vision_receive_data", qos,
      [this](const hnurm_interfaces::msg::VisionRecvData::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(suo);

        // 仿真器发布的 yaw/pitch/roll 不是教学系欧拉角，而是 GIMBAL 实体
        // 在 Bevy 世界系中的姿态（EulerRot::YXZ），并且 pitch 已经取负：
        //   G_bevy = R_y(yaw) * R_x(-pitch) * R_z(roll)
        //
        // 教学系约定为 x 前、y 左、z 上。把 GIMBAL 实体的 Bevy 局部轴
        // 换成教学云台轴（x前 = Bevy -Z，y左 = Bevy -X，z上 = Bevy +Y）后：
        //   G_course = R_z(yaw) * R_y(pitch) * R_x(-roll)
        //
        // 最后左乘固定 yaw 偏移，把教学世界系的 x 轴对齐到初始车头方向：
        //   q_gimbal2imu = R_z(offset) * G_course
        // 训练车初始朝向是 Bevy +X，而 G_course 的零位对应 Bevy -Z，
        // 因此 offset = 90°，由 YAML 的 sim_world_yaw_offset_deg 提供。
        //
        // 这个四元数就是第四讲要求的“云台系 -> IMU 稳定系”旋转：
        //   p_imu = q_gimbal2imu * p_gimbal
        double yaw_rad = msg->yaw * kPi / 180.0;
        double pitch_rad = msg->pitch * kPi / 180.0;
        double roll_rad = msg->roll * kPi / 180.0;
        double offset_rad = config.sim_world_yaw_offset_deg * kPi / 180.0;

        const Eigen::Quaterniond gimbal_course =
            Eigen::Quaterniond(Eigen::AngleAxisd(yaw_rad, Eigen::Vector3d::UnitZ())) *
            Eigen::Quaterniond(Eigen::AngleAxisd(pitch_rad, Eigen::Vector3d::UnitY())) *
            Eigen::Quaterniond(Eigen::AngleAxisd(-roll_rad, Eigen::Vector3d::UnitX()));
        Eigen::Quaterniond q_gimbal =
            Eigen::Quaterniond(Eigen::AngleAxisd(offset_rad, Eigen::Vector3d::UnitZ())) *
            gimbal_course;

        // 坏样本（NaN / 零模长）不能进入历史队列，否则插值会把无效值
        // 传播给第四讲。丢弃该样本并保留上一条有效姿态。
        const bool pose_valid = normalize_quaternion(q_gimbal);
        if (pose_valid) {
          zuixin_zitai = q_gimbal;
        } else {
          RCLCPP_WARN_THROTTLE(jiedian->get_logger(), *jiedian->get_clock(), 1000,
                               "云台反馈四元数无效（NaN 或零模长），已丢弃该样本");
        }

        // 图像和反馈的 header.stamp 都来自仿真器的同一个时钟，可直接比较。
        const double feedback_stamp_s =
            rclcpp::Time(msg->header.stamp).seconds();
        if (pose_valid) {
          const GimbalSample sample{feedback_stamp_s, q_gimbal, Clock::now()};
          if (gimbal_history.empty() ||
              feedback_stamp_s > gimbal_history.back().stamp_s + kStampEpsilon) {
            gimbal_history.push_back(sample);
          } else if (std::abs(feedback_stamp_s - gimbal_history.back().stamp_s) <=
                     kStampEpsilon) {
            // 同一时间戳重复发布：替换而不是插入重复样本。
            gimbal_history.back() = sample;
          } else {
            // 时间戳乱序时按时间插入，保证二分查找依赖的有序性。
            auto position = std::upper_bound(
                gimbal_history.begin(), gimbal_history.end(), feedback_stamp_s,
                [](double t, const GimbalSample& entry) {
                  return t < entry.stamp_s;
                });
            gimbal_history.insert(position, sample);
          }
          // 只清理最旧的样本；插值需要的是图像时刻两侧的样本，
          // 它们一定在队列尾部附近，不会被这里删掉。
          while (gimbal_history.size() > kGimbalHistoryCapacity) {
            gimbal_history.pop_front();
          }
        }

        // 【调试】输出反馈样本，供离线分析时间对齐。
        if (gimbal_log && gimbal_log->is_open()) {
          *gimbal_log << std::fixed << std::setprecision(9) << feedback_stamp_s
                      << ',' << yaw_rad * 180.0 / kPi
                      << ',' << pitch_rad * 180.0 / kPi
                      << ',' << roll_rad * 180.0 / kPi
                      << ',' << zuixin_zitai.w()
                      << ',' << zuixin_zitai.x()
                      << ',' << zuixin_zitai.y()
                      << ',' << zuixin_zitai.z()
                      << ',' << (jiedian->now() - msg->header.stamp).seconds() * 1000.0
                      << '\n';
        }

        zuixin_dansu = static_cast<double>(msg->bullet_speed.data);
        
        // 读取工作模式，0 = AUTO_AIM
        zimiao = (msg->work_mode.data == 0); 
      });

  // 6. 创建指令发布器
  mingling_shou = jiedian->create_publisher<hnurm_interfaces::msg::VisionSendData>("/vision_send_data", qos);
}

Eigen::Quaterniond IoContext::gimbal_at(double stamp_s) const {
  return gimbal_at(stamp_s, frame_timing);
}

Eigen::Quaterniond IoContext::gimbal_at(double stamp_s, FrameTiming& timing) const {
  timing = FrameTiming{};
  timing.image_stamp_s = stamp_s;

  // 零阶保持 / 失败回退：明确写入原因，调用方不会误以为完成了插值。
  auto hold = [&timing](const GimbalSample& sample, const char* reason,
                        bool align_ok) -> Eigen::Quaterniond {
    Eigen::Quaterniond q = sample.q;
    if (!normalize_quaternion(q)) q = Eigen::Quaterniond::Identity();
    timing.chosen_stamp_s = sample.stamp_s;
    timing.prev_stamp_s = sample.stamp_s;
    timing.next_stamp_s = sample.stamp_s;
    timing.align_reason = reason;
    timing.interpolated = false;
    timing.align_ok = align_ok;
    return q;
  };

  if (gimbal_history.empty()) {
    // 还没有任何反馈样本，只能给出最近姿态（初始为单位四元数）。
    timing.align_reason = "no_gimbal_sample";
    Eigen::Quaterniond q = zuixin_zitai;
    if (!normalize_quaternion(q)) q = Eigen::Quaterniond::Identity();
    return q;
  }

  const GimbalSample& newest = gimbal_history.back();
  timing.latest_stamp_s = newest.stamp_s;
  timing.image_minus_latest_ms = (stamp_s - newest.stamp_s) * 1000.0;

  // 第一个时间戳 >= 图像时刻的样本，就是插值区间的右端。
  auto upper = std::lower_bound(
      gimbal_history.begin(), gimbal_history.end(), stamp_s,
      [](const GimbalSample& sample, double t) { return sample.stamp_s < t; });

  if (upper == gimbal_history.end()) {
    // 图像时刻之后还没有样本：无法插值。保持最新样本并标记原因，
    // 绝不假装已经完成插值。
    return hold(newest, "no_future_sample", false);
  }
  if (upper->stamp_s <= stamp_s + kStampEpsilon) {
    // 恰好存在同一时刻的样本，不需要插值。
    return hold(*upper, "exact_sample", true);
  }
  if (upper == gimbal_history.begin()) {
    // 图像时刻早于整个历史窗口（例如刚启动或队列被清空），
    // 没有左端样本，向前外推没有依据。
    return hold(*upper, "older_than_history", false);
  }

  const GimbalSample& lower = *std::prev(upper);
  const double span = upper->stamp_s - lower.stamp_s;
  timing.chosen_stamp_s = lower.stamp_s;
  timing.prev_stamp_s = lower.stamp_s;
  timing.next_stamp_s = upper->stamp_s;
  if (!(span > kStampEpsilon)) {
    return hold(*upper, "duplicate_stamp", false);
  }

  // 参与插值的两个四元数都要先校验再归一化。
  Eigen::Quaterniond q0 = lower.q;
  Eigen::Quaterniond q1 = upper->q;
  const bool q0_ok = normalize_quaternion(q0);
  const bool q1_ok = normalize_quaternion(q1);
  if (!q0_ok || !q1_ok) {
    // 端点无效时退到另一个有效端点，而不是单位四元数。
    if (q1_ok) return hold(*upper, "invalid_quaternion", false);
    if (q0_ok) return hold(lower, "invalid_quaternion", false);
    return hold(newest, "invalid_quaternion", false);
  }

  const double alpha =
      std::clamp((stamp_s - lower.stamp_s) / span, 0.0, 1.0);
  // Eigen 的 slerp 内部会处理点积为负的情况（走最短弧），
  // 这里只需要保证输入是单位四元数。
  Eigen::Quaterniond interpolated = q0.slerp(alpha, q1);
  if (!normalize_quaternion(interpolated)) {
    return hold(*upper, "invalid_interpolation", false);
  }

  timing.interp_alpha = alpha;
  timing.interpolated = true;
  timing.align_ok = true;
  timing.align_reason = "slerp";
  return interpolated;
}

bool IoContext::gimbal_has_bracket_locked(double stamp_s) const {
  if (gimbal_history.empty()) return false;
  // 需要区间左端（时间 <= 图像时刻）和右端（时间 >= 图像时刻）各至少一条。
  if (gimbal_history.back().stamp_s < stamp_s - kStampEpsilon) return false;
  if (gimbal_history.front().stamp_s > stamp_s + kStampEpsilon) return false;
  return true;
}

double IoContext::gimbal_arrival_period_s_locked() const {
  constexpr std::size_t kMaxIntervals = 12;
  std::array<double, kMaxIntervals> intervals{};
  std::size_t count = 0;
  for (std::size_t i = gimbal_history.size(); i-- > 1 && count < kMaxIntervals;) {
    const double interval = std::chrono::duration<double>(
                                gimbal_history[i].arrival -
                                gimbal_history[i - 1].arrival)
                                .count();
    if (interval > 1e-4) intervals[count++] = interval;
  }
  if (count == 0) return kFallbackGimbalPeriodS;
  std::sort(intervals.begin(), intervals.begin() + count);
  // 中位数：偶发丢帧或调度抖动不会把预算撑大。
  const double median = intervals[count / 2];
  return std::clamp(median, 0.002, 0.050);
}

bool IoContext::wait_for_gimbal_bracket(double stamp_s, double& waited_ms) {
  const auto start = Clock::now();
  waited_ms = 0.0;

  double period_s = kFallbackGimbalPeriodS;
  {
    std::lock_guard<std::mutex> lock(suo);
    if (gimbal_has_bracket_locked(stamp_s)) return true;
    // 图像时刻早于整个历史窗口：再等也只会等到更晚的样本，没有意义。
    if (!gimbal_history.empty() &&
        gimbal_history.front().stamp_s > stamp_s + kStampEpsilon) {
      return false;
    }
    // 反馈流已经沉默很久，说明云台反馈断了，而不是“这一帧还没到”：
    // 直接返回，避免每帧都卡满等待预算。
    if (!gimbal_history.empty()) {
      const double silent_s = std::chrono::duration<double>(
                                  Clock::now() - gimbal_history.back().arrival)
                                  .count();
      if (silent_s > kGimbalSilenceLimitS) return false;
    }
    period_s = gimbal_arrival_period_s_locked();
  }
  if (!zhixingqi) return false;

  // 需要等的只是“同一仿真帧的反馈”到齐，正常约一个反馈周期；
  // 3 倍周期覆盖调度和传输抖动，再夹在 [20, 100] ms 之间避免卡帧。
  const double budget_s =
      std::clamp(3.0 * period_s, kMinGimbalWaitS, kMaxGimbalWaitS);

  bool ready = false;
  while (std::chrono::duration<double>(Clock::now() - start).count() <
         budget_s) {
    // 不持有 suo 才允许云台回调写入历史队列。
    // 1 ms 超时既避免忙等，又能在回调到达时立刻返回。
    zhixingqi->spin_once(std::chrono::milliseconds(1));
    {
      std::lock_guard<std::mutex> lock(suo);
      ready = gimbal_has_bracket_locked(stamp_s);
    }
    if (ready) break;
  }
  if (!ready) {
    // 超时前再非阻塞地处理一次已经排队的回调。
    zhixingqi->spin_once(std::chrono::milliseconds(0));
    std::lock_guard<std::mutex> lock(suo);
    ready = gimbal_has_bracket_locked(stamp_s);
  }

  waited_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  return ready;
}

std::optional<SensorData> IoContext::read() {
  zhixingqi->spin_some();

  // 先快照当前图像及其时间戳：等待未来姿态样本期间回调可能写入更新的
  // 图像，只有把图像内容和时间戳成对取走，才能保证插值的是同一帧。
  cv::Mat image;
  TimePoint image_steady{};
  double image_stamp_s = 0.0;
  {
    std::lock_guard<std::mutex> lock(suo);
    if (!if_xintu || zuixin_tuxing.empty()) {
      return std::nullopt;
    }
    image = zuixin_tuxing;
    image_steady = zuixin_tuxiang_timestamp;
    image_stamp_s = zuixin_tuxiang_stamp_s;
  }

  // 图像回调可能先于同一仿真帧的云台反馈到达，此时历史里只有图像时刻
  // 之前的样本。做有界等待，期间继续 spin，让反馈回调把未来样本写进来。
  double waited_ms = 0.0;
  const bool bracket_ready = wait_for_gimbal_bracket(image_stamp_s, waited_ms);

  std::lock_guard<std::mutex> lock(suo);
  // 等待期间可能进了新图像：只有缓冲区仍是本帧时才消费，否则留给下一轮，
  // 避免丢帧或让时间戳和图像错配。
  if (if_xintu && zuixin_tuxiang_stamp_s == image_stamp_s) {
    if_xintu = false;
  }

  SensorData data;
  data.image = image;
  // 必须使用图像回调时保存的时间，而不是在这里重新调用 Clock::now()。
  // read() 发生在 spin 之后；如果此处重新取当前时间，就会把
  // 图像到达后的排队、调度和处理等待时间从 dt1 中抹掉。
  data.timestamp = image_steady;
  data.imu_q = gimbal_at(image_stamp_s);
  data.bullet_speed = zuixin_dansu;
  data.imu_interpolated = frame_timing.interpolated;

  frame_timing.wait_ms = waited_ms;
  gimbal_wait_total_ms += waited_ms;
  if (frame_timing.interpolated) {
    ++frames_interpolated;
  } else if (frame_timing.align_ok) {
    ++frames_exact_sample;
  } else {
    ++frames_hold_previous;
    if (!bracket_ready) ++frames_wait_timeout;
    // 不静默：把无法对齐的原因报告出来，便于判断是否需要放宽预算。
    RCLCPP_WARN_THROTTLE(
        jiedian->get_logger(), *jiedian->get_clock(), 1000,
        "云台姿态无法对齐图像时刻: reason=%s bracket_ready=%d image=%.6f "
        "latest=%.6f gap=%.1fms waited=%.1fms（本帧使用零阶保持）",
        frame_timing.align_reason, static_cast<int>(bracket_ready),
        image_stamp_s, frame_timing.latest_stamp_s,
        frame_timing.image_minus_latest_ms, waited_ms);
  }

  return data;
}

void IoContext::write(const Command& command) {
  if (!jiedian || !mingling_shou) return;

  hnurm_interfaces::msg::VisionSendData msg;
  msg.header.stamp = jiedian->now();
  msg.header.frame_id = "gimbal_link";

  // 【安全门控】非自瞄模式或者不控制时，发停止
  if (!command.control || !zimiao) {
    msg.target_state.data = 0;
    msg.pitch = 0.0f;
    msg.yaw = 0.0f;
    msg.target_distance = 0.0f;
  } else {
    // 【安全门控】allow_fire=false 时禁止发射
    bool can_shoot = command.shoot && config.allow_fire;
    msg.target_state.data = can_shoot ? 2 : 1;
    
    // 第五讲输出的是教学 IMU 世界系绝对 yaw；仿真器把接收到的 yaw
    // 当作 Bevy 世界系中的云台 yaw。两者相差一个固定偏移，必须在
    // IO 边界减掉，算法层不需要知道仿真器的零位定义。
    const double yaw_deg =
        command.yaw * 180.0 / kPi - config.sim_world_yaw_offset_deg;
    msg.yaw = static_cast<float>(std::remainder(yaw_deg, 360.0));
    // pitch 已经是仿真器零位（25° = 枪口水平），只做单位转换。
    msg.pitch = static_cast<float>(command.pitch * 180.0 / kPi);

    // 有效控制指令必须发送真实的正距离。
    // 仿真器收到 target_distance == -1.0 时会清除当前云台目标；
    // 因此不能再用 -1.0 表示“普通跟随”。第五讲完成目标预测后，
    // 会将预测位置的距离写入 Command::target_distance。
    msg.target_distance = static_cast<float>(command.target_distance);
  }

  mingling_shou->publish(msg);
}

void IoContext::close() {
  // 汇总云台姿态的时间对齐情况：插值/同刻样本/保持三种结果各多少帧。
  if (jiedian) {
    RCLCPP_INFO(
        jiedian->get_logger(),
        "云台姿态时间对齐: 插值 %zu 帧, 同刻样本 %zu 帧, 零阶保持 %zu 帧"
        "（其中等待超时 %zu 帧）, 等待总时长 %.1f ms",
        frames_interpolated, frames_exact_sample, frames_hold_previous,
        frames_wait_timeout, gimbal_wait_total_ms);
  }

  // 退出前发停止指令
  if (jiedian && mingling_shou) {
    hnurm_interfaces::msg::VisionSendData stop_msg;
    stop_msg.header.stamp = jiedian->now();
    stop_msg.header.frame_id = "gimbal_link";
    stop_msg.target_state.data = 0;
    stop_msg.yaw = 0.0f;
    stop_msg.pitch = 0.0f;
    stop_msg.target_distance = 0.0f;
    mingling_shou->publish(stop_msg);
  }

  if (wenben && wenben->is_valid()) {
    wenben->shutdown("IoContext closed");
  }
}

}  // namespace training::io