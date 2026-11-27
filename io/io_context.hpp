#pragma once
#include "config.hpp"
#include "types.hpp"
#include <deque>
#include <fstream>
#include <optional>
#include <memory>
#include <mutex>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp> 
#include <hnurm_interfaces/msg/vision_recv_data.hpp>
#include <hnurm_interfaces/msg/vision_send_data.hpp>
#include <Eigen/Dense>
#include <opencv2/core.hpp>

namespace training::io
{
  struct IoContext
  {
    Config config;
    void open();
    std::optional<SensorData> read();
    void write(const Command& command);
    void close();

    rclcpp::Context::SharedPtr wenben;
    rclcpp::Node::SharedPtr jiedian;
    std::unique_ptr<rclcpp::executors::SingleThreadedExecutor> zhixingqi; // 【已修正】补全了 rclcpp:: 的双冒号

    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr tuxiang_shou;
    rclcpp::Subscription<hnurm_interfaces::msg::VisionRecvData>::SharedPtr yuntai_shou;
    rclcpp::Publisher<hnurm_interfaces::msg::VisionSendData>::SharedPtr mingling_shou;

    std::mutex suo;
    cv::Mat zuixin_tuxing;
    rclcpp::Time zuixin_shijian;

    // 图像到达 IO 回调时的单调时钟时间。
    //
    // 算法层的 TimePoint 使用 std::chrono::steady_clock，而不是 ROS 时间。
    // 因此这里不能把上面的 rclcpp::Time 直接转换成 TimePoint；单独记录
    // steady_clock::now()，才能和后续 lesson05 中的 Clock::now() 相减，
    // 得到从图像观测到算法处理之间的真实延迟。
    TimePoint zuixin_tuxiang_timestamp{};

    // 【调试】图像到达回调时比 header.stamp 老多少，s。
    double zuixin_tuxiang_age_s = 0.0;

    Eigen::Quaterniond zuixin_zitai= Eigen::Quaterniond::Identity(); // 【已修正】补全了变量名和初始化

    // 云台姿态按反馈消息的 ROS 时间戳保存，read() 时在图像时刻插值。
    struct GimbalSample {
      double stamp_s = 0.0;
      Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
      // 样本进入队列时的 steady_clock 时刻。
      // ROS 时间戳只反映仿真时间，仿真落后于实时时它不能代表真实的
      // 到达节奏；估计“等未来样本”的预算必须用这个字段。
      TimePoint arrival{};
    };
    std::deque<GimbalSample> gimbal_history;
    double zuixin_tuxiang_stamp_s = 0.0;

    // 一帧的时间对齐信息：既用于离线测量，也用于报告无法插值的原因。
    struct FrameTiming {
      double image_stamp_s = 0.0;
      double chosen_stamp_s = 0.0;  // 插值区间左端样本（零阶保持时为选中样本）
      double prev_stamp_s = 0.0;    // 同 chosen_stamp_s
      double next_stamp_s = 0.0;    // 插值区间右端样本；没插值时等于 chosen
      double latest_stamp_s = 0.0;  // 本次取姿态时历史队列里最新的样本
      double interp_alpha = 0.0;    // 图像时刻在 prev -> next 区间的比例，0..1
      bool interpolated = false;    // 是否真正执行了 SLERP
      bool align_ok = false;        // 是否拿到了图像时刻两侧的样本
      double image_minus_latest_ms = 0.0;  // 图像时刻比最新样本新多少，ms
      double wait_ms = 0.0;         // read() 为等未来样本实际花掉的时间
      const char* align_reason = "";  // "slerp" / "exact_sample" / "no_future_sample" ...
    };
    mutable FrameTiming frame_timing;

    // 对齐统计，close() 时汇总输出。
    std::size_t frames_interpolated = 0;
    std::size_t frames_exact_sample = 0;
    std::size_t frames_hold_previous = 0;
    std::size_t frames_wait_timeout = 0;
    double gimbal_wait_total_ms = 0.0;

    // 返回 stamp_s 时刻的云台姿态。
    // 图像时刻两侧都有样本时做四元数球面线性插值（SLERP）；
    // 无法插值时退回零阶保持，并在 FrameTiming 中标记原因。
    // 会读取 gimbal_history 并写入 frame_timing，调用方必须持有 suo。
    Eigen::Quaterniond gimbal_at(double stamp_s) const;
    // 同时带回插值区间和失败原因（调试 / 报告）。
    Eigen::Quaterniond gimbal_at(double stamp_s, FrameTiming& timing) const;

    // 在图像时刻两侧样本到齐前做有界等待，期间继续执行 ROS 回调。
    // 等待预算按实测反馈到达周期估计；返回是否等到，waited_ms 带回耗时。
    // 调用方不得持有 suo，否则云台回调无法写入历史队列。
    bool wait_for_gimbal_bracket(double stamp_s, double& waited_ms);

   private:
    // 以下两个函数要求调用方已经持有 suo。
    bool gimbal_has_bracket_locked(double stamp_s) const;
    // 用最近样本的 steady 到达间隔中位数估计反馈周期；样本太少时按 60 Hz。
    double gimbal_arrival_period_s_locked() const;

   public:

    // 【调试】TRAIN_GIMBAL_LOG 指定路径时，记录所有云台反馈样本。
    std::unique_ptr<std::ofstream> gimbal_log;
    
    double zuixin_dansu = 0.0;
    bool if_xintu = false;
    bool zimiao = false;
  }; 
}