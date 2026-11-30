#include "lessons.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

namespace training {
namespace {
// 阶段 3 的中间结果：它描述的是一根候选灯条，而不是完整装甲板。
// 这些候选会在阶段 4 中按照位置、长度和角度进行两两配对。
struct LightBarCandidate {
  cv::RotatedRect rect;                 // 轮廓的最小外接旋转矩形
  std::array<cv::Point2f, 4> corners{}; // 旋转矩形的四个顶点
  cv::Point2f center{};                 // 灯条中心点，后续用于计算两灯条间距
  float length = 0.0F;                  // 旋转矩形的长边
  float width = 0.0F;                   // 旋转矩形的短边
  float angle_deg = 0.0F;               // 灯条长边方向角，单位为度
  float color_score = 0.0F;             // 灯条区域的颜色响应强度，约为 0 到 1

  // 用轮廓点拟合出的鲁棒中心线几何，只用于生成最终装甲板角点。
  // 旧的 minAreaRect 几何仍用于筛选和配对，便于单独验证这次改动。
  std::array<cv::Point2f, 2> fitted_endpoints{};
  float fitted_width = 0.0F;
  bool fitted_geometry_valid = false;
};

// 根据一个主颜色通道生成候选区域 mask。
// primary 是要检测的颜色通道，例如蓝色检测时传入 B 通道；
// other_a 和 other_b 是另外两个通道，用来判断主颜色是否足够突出。
// bright_threshold: 主颜色通道的最低亮度值（蓝色放宽到80，红色严格到110）
// color_delta_threshold: 主色与其他色差值的最低要求（蓝色放宽到25，红色严格到50）
cv::Mat make_color_mask(const cv::Mat& primary, const cv::Mat& other_a,
                        const cv::Mat& other_b, 
                        int bright_threshold = 100,
                        int color_delta_threshold = 40) {
  cv::Mat other_max;
  cv::Mat color_delta;
  cv::Mat bright_mask;
  cv::Mat color_mask;

  // 取另外两个通道的逐像素最大值，作为”非目标颜色”的参考强度。
  cv::max(other_a, other_b, other_max);
  // 计算主颜色与其他颜色的差值；cv::subtract 会避免 CV_8U 下溢出。
  cv::subtract(primary, other_max, color_delta);

  // 第一层条件：主颜色通道本身足够亮。
  // cv::inRange 输出单通道二值图，满足条件的像素为 255，否则为 0。
  cv::inRange(primary, bright_threshold, 255, bright_mask);
  // 第二层条件：主颜色相对于其他颜色足够突出。
  cv::inRange(color_delta, color_delta_threshold, 255, color_mask);
  // 两个条件同时满足，才保留为颜色候选区域。
  cv::bitwise_and(bright_mask, color_mask, color_mask);

  // 使用 3×3 矩形结构元素做开运算，去除孤立小噪点。
  // 开运算不会负责寻找灯条，只是对 mask 做基础清理。
  const cv::Mat kernel = cv::getStructuringElement(
      cv::MORPH_RECT, cv::Size(3, 3));
  cv::morphologyEx(color_mask, color_mask, cv::MORPH_OPEN, kernel);
  return color_mask;
}

// 计算两条灯条方向线之间的最小夹角。
// 灯条方向是“无方向”的：相差 180 度仍表示同一条直线。
float line_angle_difference(float first_deg, float second_deg);

// 计算排序后样本的线性插值百分位数。
// q 的范围是 [0, 1]；输入为空或包含非有限值时返回 NaN。
float percentile(std::vector<float> values, float q) {
  if (values.empty() || !std::isfinite(q)) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  values.erase(std::remove_if(values.begin(), values.end(),
                              [](float value) {
                                return !std::isfinite(value);
                              }),
               values.end());
  if (values.empty()) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  std::sort(values.begin(), values.end());
  q = std::clamp(q, 0.0F, 1.0F);
  if (values.size() == 1) return values.front();

  const float position = q * static_cast<float>(values.size() - 1);
  const std::size_t lower = static_cast<std::size_t>(position);
  const std::size_t upper = std::min(lower + 1, values.size() - 1);
  const float fraction = position - static_cast<float>(lower);
  return values[lower] + fraction * (values[upper] - values[lower]);
}

// 用轮廓点拟合灯条中心线，并用 5%/95% 投影百分位估计端点。
// 返回 false 时由调用方回退到原有 minAreaRect 几何。
bool fit_light_bar_geometry(
    const std::vector<cv::Point>& contour,
    std::array<cv::Point2f, 2>& endpoints,
    float& fitted_width) {
  if (contour.size() < 2) return false;

  cv::Vec4f line;
  try {
    cv::fitLine(contour, line, cv::DIST_L2, 0.0, 0.01, 0.01);
  } catch (const cv::Exception&) {
    return false;
  }

  cv::Point2f direction(line[0], line[1]);
  const float direction_norm = cv::norm(direction);
  if (!std::isfinite(direction_norm) || direction_norm <= 1e-6F ||
      !std::isfinite(line[2]) || !std::isfinite(line[3])) {
    return false;
  }
  direction *= 1.0F / direction_norm;

  // fitLine 的方向符号不固定；统一成大致由图像上方向指向下方向。
  if (direction.y < -1e-6F ||
      (std::abs(direction.y) <= 1e-6F && direction.x < 0.0F)) {
    direction = -direction;
  }
  const cv::Point2f normal(-direction.y, direction.x);
  const cv::Point2f origin(line[2], line[3]);

  std::vector<float> longitudinal;
  std::vector<float> lateral;
  longitudinal.reserve(contour.size());
  lateral.reserve(contour.size());
  for (const cv::Point& point : contour) {
    const cv::Point2f delta = cv::Point2f(point) - origin;
    const float along = delta.dot(direction);
    const float across = delta.dot(normal);
    if (std::isfinite(along) && std::isfinite(across)) {
      longitudinal.push_back(along);
      lateral.push_back(across);
    }
  }
  if (longitudinal.size() < 2 || lateral.size() < 2) return false;

  constexpr float kLowPercentile = 0.05F;
  constexpr float kHighPercentile = 0.95F;
  const float low = percentile(longitudinal, kLowPercentile);
  const float high = percentile(longitudinal, kHighPercentile);
  const float lateral_low = percentile(lateral, kLowPercentile);
  const float lateral_high = percentile(lateral, kHighPercentile);
  if (!std::isfinite(low) || !std::isfinite(high) ||
      !std::isfinite(lateral_low) || !std::isfinite(lateral_high) ||
      high - low <= 1e-3F || lateral_high - lateral_low <= 1e-3F) {
    return false;
  }

  endpoints = {origin + direction * low, origin + direction * high};
  fitted_width = lateral_high - lateral_low;
  for (const auto& endpoint : endpoints) {
    if (!std::isfinite(endpoint.x) || !std::isfinite(endpoint.y)) {
      return false;
    }
  }
  return std::isfinite(fitted_width) && fitted_width > 1e-3F;
}

// 从单个颜色的二值 mask 中提取候选灯条。
// 本函数只产生候选，不判断两根灯条是否组成装甲板。
std::vector<LightBarCandidate> extract_light_bars(
    const cv::Mat& mask, const cv::Mat& color_delta) {
  std::vector<std::vector<cv::Point>> contours;
  // 只提取最外层轮廓；CHAIN_APPROX_SIMPLE 会压缩连续直线上的冗余点。
  cv::findContours(mask, contours, cv::RETR_EXTERNAL,
                   cv::CHAIN_APPROX_SIMPLE);

  std::vector<LightBarCandidate> candidates;
  for (const auto& contour : contours) {
    // 轮廓面积太小，通常是噪声或无法稳定计算几何特征的区域。
    const double contour_area = cv::contourArea(contour);
    if (contour_area < 8.0) continue;

    // 用最小外接旋转矩形把任意方向的轮廓转换为可比较的几何信息。
    const cv::RotatedRect rect = cv::minAreaRect(contour);
    const float long_side = std::max(rect.size.width, rect.size.height);
    const float short_side = std::min(rect.size.width, rect.size.height);

  // 灯条应当具有明显的细长形状；过短或过宽的轮廓先排除。
    // 灯条长度范围：20.0 ~ 100.0 px（根据仿真场景实际观测）
    if (short_side <= 0.0F || long_side < 20.0F || long_side > 100.0F ||
        long_side / short_side < 2.0F) {
      continue;
    }

    // 轮廓面积与外接矩形面积的比值称为填充率。
    // 填充率过低说明轮廓过于稀疏，不像完整灯条。
    const double rectangle_area =
        static_cast<double>(long_side) * short_side;
    if (rectangle_area <= 0.0 || contour_area / rectangle_area < 0.2) {
      continue;
    }

    // 统一得到灯条长边方向。角度是无方向的，因此后面只比较最小夹角。
    float angle_deg = rect.angle;
    if (rect.size.width < rect.size.height) {
      angle_deg += 90.0F;
    }
    // 装甲板灯条通常接近竖直；明显水平的地板灯带不应进入候选。
    if (line_angle_difference(angle_deg, 90.0F) > 35.0F) {
      continue;
    }

    // 创建只包含当前轮廓的 mask，后面只在该轮廓区域内统计颜色响应。
    cv::Mat contour_mask = cv::Mat::zeros(mask.size(), CV_8UC1);
    cv::drawContours(contour_mask, std::vector<std::vector<cv::Point>>{contour},
                     0, cv::Scalar(255), cv::FILLED);
    const double mean_color_delta =
        cv::mean(color_delta, contour_mask)[0];

    LightBarCandidate candidate;
    candidate.rect = rect;
    candidate.center = rect.center;
    candidate.length = long_side;
    candidate.width = short_side;
    candidate.angle_deg = angle_deg;
    candidate.color_score = static_cast<float>(mean_color_delta / 255.0);
    // 注意：这里保存的是旋转矩形点，最终 Armor 的角点顺序要在后续阶段重新整理。
    rect.points(candidate.corners.data());

    // 仅用拟合线几何生成后续装甲板端点；筛选和配对仍使用上面的旧几何。
    candidate.fitted_geometry_valid = fit_light_bar_geometry(
        contour, candidate.fitted_endpoints, candidate.fitted_width);
    candidates.push_back(candidate);
  }

  return candidates;
}

// 计算两条灯条方向线之间的最小夹角。
// 灯条的方向是“无方向”的：相差 180 度仍然表示同一条直线，
// 因此最后要把角度差压缩到 0 到 90 度之间。
float line_angle_difference(float first_deg, float second_deg) {
  float difference =
      std::fmod(std::abs(first_deg - second_deg), 180.0F);
  if (difference > 90.0F) difference = 180.0F - difference;
  return difference;
}

// 根据拟合中心线得到长边两端的中心点。
// 拟合失败时回退到原有 minAreaRect 几何，避免单根异常灯条导致整块目标消失。
std::array<cv::Point2f, 2> endpoint_centers(
    const LightBarCandidate& candidate) {
  if (candidate.fitted_geometry_valid) {
    return candidate.fitted_endpoints;
  }

  const float angle_rad =
      candidate.angle_deg * static_cast<float>(CV_PI / 180.0);
  const cv::Point2f axis(std::cos(angle_rad), std::sin(angle_rad));
  const cv::Point2f half_length =
      axis * (candidate.length * 0.5F);
  return {candidate.center - half_length,
          candidate.center + half_length};
}

// 计算两根灯条沿平均方向的投影重叠比例。
// 真正的装甲板灯条通常在长边方向上有较大的高度重叠。
float longitudinal_overlap_ratio(const LightBarCandidate& first,
                                 const LightBarCandidate& second) {
  const float angle_rad =
      (first.angle_deg + second.angle_deg) *
      static_cast<float>(CV_PI / 360.0);
  const cv::Point2f axis(std::cos(angle_rad), std::sin(angle_rad));
  const float first_projection =
      first.center.x * axis.x + first.center.y * axis.y;
  const float second_projection =
      second.center.x * axis.x + second.center.y * axis.y;
  const float first_half = first.length * 0.5F;
  const float second_half = second.length * 0.5F;
  const float overlap = std::max(
      0.0F,
      std::min(first_projection + first_half,
               second_projection + second_half) -
          std::max(first_projection - first_half,
                   second_projection - second_half));
  return overlap / std::min(first.length, second.length);
}

// 判断两根同色灯条是否有可能属于同一块装甲板。
// 当前使用的是第一版几何规则，阈值将在真实画面测试后再调整。
bool can_pair_light_bars(const LightBarCandidate& first,
                         const LightBarCandidate& second) {
  const float average_length =
      (first.length + second.length) * 0.5F;
  if (average_length <= 0.0F) return false;

  // 两根灯条长度不能相差过大。
  // 严格要求两灯条长度接近，避免梯形误检
  const float length_ratio =
      std::min(first.length, second.length) /
      std::max(first.length, second.length);
  if (length_ratio < 0.85F) return false;

  // 两根灯条应该大致平行。
  if (line_angle_difference(first.angle_deg, second.angle_deg) > 20.0F) {
    return false;
  }

  // 两根灯条的宽度也应相近，避免把宽色带和细灯条配在一起。
  const float width_ratio =
      std::min(first.width, second.width) /
      std::max(first.width, second.width);
  if (width_ratio < 0.5F) return false;

  const float dx = std::abs(first.center.x - second.center.x);
  const float dy = std::abs(first.center.y - second.center.y);
  // 两根灯条间距应在合理范围内，防止地板长条纹被误检
  if (dx < average_length * 0.8F || dx > average_length * 3.0F) {
    return false;
  }

  // 同一块装甲板的两根灯条中心高度不能相差太大。
  if (dy > average_length * 0.5F) return false;

  // 两根灯条之间的中心连线应大致垂直于灯条长轴。
  const float center_line_angle = static_cast<float>(
      std::atan2(second.center.y - first.center.y,
                 second.center.x - first.center.x) * 180.0 / CV_PI);
  if (line_angle_difference(first.angle_deg, center_line_angle) < 55.0F) {
    return false;
  }

  // 两根灯条沿自身长轴应有足够重叠，避免配对两个上下错开的色带
  // 从0.35提高到0.5，更严格的重叠要求
  if (longitudinal_overlap_ratio(first, second) < 0.5F) {
    return false;
  }

  // 装甲板矩形面积筛选：排除过小和过大的候选
  // 估算装甲板矩形面积 = 灯条间距 × 平均灯条长度
  const float estimated_armor_area = dx * average_length;
  // 面积范围：300 ~ 10000 像素平方（根据灯条长度 20-100 px 和间距 0.8-3.0 倍推导）
  if (estimated_armor_area < 300.0F || estimated_armor_area > 4000.0F) {
    return false;
  }

  return true;
}

// 根据一对通过筛选的灯条计算一个几何置信度。
// 这不是神经网络概率，而是用几何关系构造的 0 到 1 评分。
float pair_confidence(const LightBarCandidate& left,
                      const LightBarCandidate& right) {
  const float average_length =
      (left.length + right.length) * 0.5F;
  const float length_score =
      std::min(left.length, right.length) /
      std::max(left.length, right.length);
  const float angle_score = std::max(
      0.0F, 1.0F - line_angle_difference(left.angle_deg, right.angle_deg) /
                 25.0F);
  const float level_score = std::max(
      0.0F, 1.0F - std::abs(left.center.y - right.center.y) /
                 (average_length * 0.8F));
  const float spacing_ratio =
      std::abs(left.center.x - right.center.x) / average_length;
  const float spacing_score = std::max(
      0.0F, 1.0F - std::abs(spacing_ratio - 2.5F) / 3.5F);
  const float width_score =
      std::min(left.width, right.width) /
      std::max(left.width, right.width);
  const float overlap_score = std::clamp(
      longitudinal_overlap_ratio(left, right), 0.0F, 1.0F);

  return std::clamp(
      (length_score + angle_score + level_score + spacing_score +
       width_score + overlap_score) / 6.0F,
      0.0F, 1.0F);
}

// 将一对灯条转换成一个 Armor。
// 这里先按中心点的 x 坐标确定左右灯条，再按端点的 y 坐标确定上下端点。
Armor make_armor(const LightBarCandidate& first,
                 const LightBarCandidate& second) {
  const LightBarCandidate* left = &first;
  const LightBarCandidate* right = &second;
  if (left->center.x > right->center.x) {
    std::swap(left, right);
  }

  const auto left_endpoints = endpoint_centers(*left);
  const auto right_endpoints = endpoint_centers(*right);
  const cv::Point2f left_top =
      left_endpoints[0].y <= left_endpoints[1].y
          ? left_endpoints[0] : left_endpoints[1];
  const cv::Point2f left_bottom =
      left_endpoints[0].y <= left_endpoints[1].y
          ? left_endpoints[1] : left_endpoints[0];
  const cv::Point2f right_top =
      right_endpoints[0].y <= right_endpoints[1].y
          ? right_endpoints[0] : right_endpoints[1];
  const cv::Point2f right_bottom =
      right_endpoints[0].y <= right_endpoints[1].y
          ? right_endpoints[1] : right_endpoints[0];

  // 沿左右灯条中心连线方向扩展半个灯条宽度，形成检测框的外边界。
  const cv::Point2f between = right->center - left->center;
  const float between_length =
      std::sqrt(between.x * between.x + between.y * between.y);
  const cv::Point2f between_axis = between / between_length;
  const cv::Point2f left_offset = between_axis * (left->width * 0.5F);
  const cv::Point2f right_offset = between_axis * (right->width * 0.5F);

  Armor armor;
  armor.corners = {left_top - left_offset,
                   right_top + right_offset,
                   right_bottom + right_offset,
                   left_bottom - left_offset};
  armor.large_armor =
      between_length / ((left->length + right->length) * 0.5F) > 2.5F;
  armor.class_id = -1;
  armor.confidence = pair_confidence(*left, *right);
  return armor;
}

// 对装甲板候选四边形做透视矫正，并估计中间区域是否存在字符结构。
// 这里只判断“像不像有数字”，不尝试识别具体编号，也不作为硬过滤条件。
float digit_structure_score(const cv::Mat& image, const Armor& armor) {
  const std::vector<cv::Point2f> source_points(
      armor.corners.begin(), armor.corners.end());
  const std::vector<cv::Point2f> target_points = {
      {0.0F, 0.0F}, {95.0F, 0.0F}, {95.0F, 47.0F}, {0.0F, 47.0F}};

  const cv::Mat transform = cv::getPerspectiveTransform(
      source_points, target_points);
  cv::Mat normalized;
  cv::warpPerspective(image, normalized, transform, cv::Size(96, 48),
                       cv::INTER_LINEAR, cv::BORDER_CONSTANT);
  if (normalized.empty()) return 0.0F;

  // 去掉左右灯条，只检查装甲板中间区域，避免灯条本身制造大量边缘。
  const cv::Rect center_region(16, 4, 64, 40);
  const cv::Mat center = normalized(center_region);
  cv::Mat gray;
  cv::cvtColor(center, gray, cv::COLOR_BGR2GRAY);

  // 字符通常会给中间区域带来一定的边缘和灰度变化。
  cv::Mat edges;
  cv::Canny(gray, edges, 40, 120);
  const float edge_density = static_cast<float>(
      cv::countNonZero(edges)) /
      static_cast<float>(edges.total());

  cv::Scalar mean;
  cv::Scalar standard_deviation;
  cv::meanStdDev(gray, mean, standard_deviation);
  const float contrast = static_cast<float>(standard_deviation[0]);

  // 这是一个软评分：边缘太少表示区域平坦，边缘过多可能是噪声。
  // 这里不把低分直接判为非装甲板，避免远处或模糊目标被硬过滤。
  const float edge_score = std::clamp(edge_density / 0.20F, 0.0F, 1.0F);
  const float contrast_score = std::clamp(contrast / 64.0F, 0.0F, 1.0F);
  return 0.6F * edge_score + 0.4F * contrast_score;
}

cv::Point2f armor_center(const Armor& armor) {
  cv::Point2f center{};
  for (const auto& corner : armor.corners) {
    center += corner;
  }
  return center * 0.25F;
}

// 判断两个 Armor 是否几乎位于同一位置。
// 同一位置只保留评分更高的配对，避免一根灯条被重复使用造成多个框。
bool same_armor_position(const Armor& first, const Armor& second) {
  const cv::Point2f first_center = armor_center(first);
  const cv::Point2f second_center = armor_center(second);
  const float dx = first_center.x - second_center.x;
  const float dy = first_center.y - second_center.y;
  const float distance = std::sqrt(dx * dx + dy * dy);

  const float first_width =
      std::sqrt((first.corners[1].x - first.corners[0].x) *
                    (first.corners[1].x - first.corners[0].x) +
                (first.corners[1].y - first.corners[0].y) *
                    (first.corners[1].y - first.corners[0].y));
  const float second_width =
      std::sqrt((second.corners[1].x - second.corners[0].x) *
                    (second.corners[1].x - second.corners[0].x) +
                (second.corners[1].y - second.corners[0].y) *
                    (second.corners[1].y - second.corners[0].y));

  return distance < std::min(first_width, second_width) * 0.5F;
}
}  // namespace

// ============ 当前实现：颜色 + 几何（OpenCV 传统方法） ============
namespace {
// 输入：不可修改的 CV_8UC3 BGR 图像。
// 输出：Armor 列表；角点顺序为左上、右上、右下、左下，单位为像素。
// 图像坐标原点在左上；无法识别编号时 class_id=-1；没有装甲板时返回空列表。
std::vector<Armor> detect_with_opencv(const cv::Mat& image) {
  if (image.empty() || image.type() != CV_8UC3) {
    return {};
  }

  std::array<cv::Mat, 3> channels;
  cv::split(image, channels.data());

  // BGR 通道顺序：0=B，1=G，2=R。
  // 蓝色：特殊处理 Cyan（B和G都高，R低）而不是用通用的 make_color_mask
  cv::Mat b_high, g_high, r_low, blue_mask_cyan;
  cv::inRange(channels[0], 60, 255, b_high);        // B >= 60
  cv::inRange(channels[1], 60, 255, g_high);        // G >= 60（包含纯蓝和青蓝）
  cv::inRange(channels[2], 0, 80, r_low);           // R < 80（排除品红和红色）
  cv::bitwise_and(b_high, g_high, blue_mask_cyan);
  cv::bitwise_and(blue_mask_cyan, r_low, blue_mask_cyan);
  // 开运算清理噪点
  const cv::Mat kernel = cv::getStructuringElement(
      cv::MORPH_RECT, cv::Size(3, 3));
  cv::morphologyEx(blue_mask_cyan, blue_mask_cyan, cv::MORPH_OPEN, kernel);
  const cv::Mat blue_mask = blue_mask_cyan;

  // 红色：保持严格阈值以抑制地板和旋转装置误检
  const cv::Mat red_mask =
      make_color_mask(channels[2], channels[0], channels[1], 110, 50);

  const cv::Mat blue_delta = [&] {
    cv::Mat other_max;
    cv::Mat delta;
    cv::max(channels[1], channels[2], other_max);
    cv::subtract(channels[0], other_max, delta);
    return delta;
  }();
  const cv::Mat red_delta = [&] {
    cv::Mat other_max;
    cv::Mat delta;
    cv::max(channels[0], channels[1], other_max);
    cv::subtract(channels[2], other_max, delta);
    return delta;
  }();

  const auto blue_candidates = extract_light_bars(blue_mask, blue_delta);
  const auto red_candidates = extract_light_bars(red_mask, red_delta);

  std::vector<Armor> armors;
  auto append_armors = [&armors, &image](
      const std::vector<LightBarCandidate>& candidates) {
    // 同一颜色的候选灯条两两组合，检查它们是否可能属于同一块装甲板。
    for (std::size_t first_index = 0;
         first_index < candidates.size(); ++first_index) {
      for (std::size_t second_index = first_index + 1;
           second_index < candidates.size(); ++second_index) {
        const auto& first = candidates[first_index];
        const auto& second = candidates[second_index];
        if (!can_pair_light_bars(first, second)) continue;

        Armor candidate = make_armor(first, second);
        const float geometry_confidence = candidate.confidence;
        const float structure_confidence =
            digit_structure_score(image, candidate);
        candidate.confidence =
            0.85F * geometry_confidence +
            0.15F * structure_confidence;
        if (candidate.confidence < 0.55F) continue;

        bool replaced_existing = false;
        for (auto& existing : armors) {
          if (!same_armor_position(existing, candidate)) continue;
          if (candidate.confidence > existing.confidence) {
            existing = candidate;
          }
          replaced_existing = true;
          break;
        }
        if (!replaced_existing) {
          armors.push_back(candidate);
        }
      }
    }
  };

  append_armors(blue_candidates);
  append_armors(red_candidates);
  return armors;
}
}  // namespace

// ============ 备用实现：YOLO26-pose ONNX（完整保留，当前不被调用） ============
// 与上面的颜色 + 几何方案并存，便于以后切换对比：
// 把 lesson03_detection() 里的 detect_with_opencv(image) 换成
// run_network() + make_armor_from_detection() 即可恢复网络路径。
// 模型输出（已验证）：[1, 26, 8400]
//   row 0..3     cx, cy, w, h，单位是 640 输入图上的像素
//   row 4..17    14 个类别的置信度（导出图里已经做过 sigmoid）
//   row 18..25   4 个关键点 (x, y)，单位是 640 输入图上的像素
// 关键点顺序为 P0 左上、P1 左下、P2 右下、P3 右上；
// Armor::corners 需要 左上、右上、右下、左下，因此映射为 {P0, P3, P2, P1}。
namespace {
constexpr int kNnInputSize = 640;
constexpr float kNnScoreThreshold = 0.15F;
constexpr float kNnNmsIoU = 0.5F;
constexpr int kNnClassCount = 14;
constexpr int kNnKeypointCount = 4;
constexpr float kNnLetterboxFill = 114.0F;

struct NnDetection {
  cv::Rect2d box;  // NMS 用的轴对齐框，640 坐标
  float score = 0.0F;
  int class_id = -1;  // 【调试】argmax 类别，仅用于分析
  std::array<cv::Point2f, 4> keypoints{};  // 已还原到原图坐标，顺序 P0/P1/P2/P3
  std::array<cv::Point2f, 4> keypoints_raw_640{};  // 【诊断】网络原始关键点，640 坐标
};

// 模型只加载一次。static 局部变量在第一次调用时初始化，
// 加载失败也会记住失败状态，不会每帧重复尝试。
struct NnModel {
  cv::dnn::Net net;
  bool ready = false;
};

const char* find_model_path() {
  static const char* candidates[] = {
      "assets/armor_pose.onnx",     // 从仓库根目录运行（scripts/run_training.sh）
      "../assets/armor_pose.onnx",  // 从 build/ 目录直接运行
  };
  for (const char* path : candidates) {
    std::ifstream file(path);
    if (file.good()) return path;
  }
  return nullptr;
}

NnModel& nn_model() {
  static NnModel model = [] {
    NnModel result;
    const char* path = find_model_path();
    if (path == nullptr) {
      std::fprintf(stderr, "lesson03: 找不到 assets/armor_pose.onnx\n");
      return result;
    }
    try {
      result.net = cv::dnn::readNetFromONNX(path);
      result.net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
      result.net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
      result.ready = !result.net.empty();
    } catch (const cv::Exception& error) {
      std::fprintf(stderr, "lesson03: ONNX 加载失败: %s\n", error.what());
    }
    return result;
  }();
  return model;
}

// 等比缩放后补灰边到 640x640。记录缩放比例和左上角偏移，
// 后处理时用它们把 640 坐标还原到原图。
cv::Mat letterbox(const cv::Mat& image, float& scale, int& left, int& top) {
  scale = std::min(static_cast<float>(kNnInputSize) / image.cols,
                   static_cast<float>(kNnInputSize) / image.rows);
  const int resized_width =
      std::max(1, static_cast<int>(std::lround(image.cols * scale)));
  const int resized_height =
      std::max(1, static_cast<int>(std::lround(image.rows * scale)));
  left = (kNnInputSize - resized_width) / 2;
  top = (kNnInputSize - resized_height) / 2;

  cv::Mat canvas(kNnInputSize, kNnInputSize, CV_8UC3,
                 cv::Scalar(kNnLetterboxFill, kNnLetterboxFill,
                            kNnLetterboxFill));
  cv::Mat resized;
  cv::resize(image, resized, cv::Size(resized_width, resized_height), 0, 0,
             cv::INTER_LINEAR);
  resized.copyTo(canvas(cv::Rect(left, top, resized_width, resized_height)));
  return canvas;
}

// 推理并解码为候选框。置信度阈值和 NMS 都在这里完成。
// diagnostics 只记录中间量和拒绝计数，不改变任何筛选条件。
[[maybe_unused]] std::vector<NnDetection> run_network(
    const cv::Mat& image, float& scale, int& left, int& top,
    DetectionDiagnostics* diagnostics) {
  NnModel& model = nn_model();
  if (diagnostics) diagnostics->model_ready = model.ready;
  if (!model.ready) return {};

  const cv::Mat canvas = letterbox(image, scale, left, top);
  if (diagnostics) {
    diagnostics->letterbox_scale = scale;
    diagnostics->letterbox_left = left;
    diagnostics->letterbox_top = top;
  }
  cv::Mat blob;
  // swapRB=true：OpenCV 输入是 BGR，网络训练时用的是 RGB。
  cv::dnn::blobFromImage(canvas, blob, 1.0 / 255.0,
                         cv::Size(kNnInputSize, kNnInputSize), cv::Scalar(),
                         true, false, CV_32F);
  model.net.setInput(blob);
  const cv::Mat output = model.net.forward();

  const int expected_rows = 4 + kNnClassCount + 2 * kNnKeypointCount;
  if (output.dims != 3 || output.size[0] != 1 ||
      output.size[1] != expected_rows || output.size[2] <= 0) {
    if (diagnostics) {
      diagnostics->output_shape_ok = false;
      if (output.dims == 3) diagnostics->anchors = output.size[2];
    }
    return {};
  }
  const int anchors = output.size[2];
  if (diagnostics) {
    diagnostics->output_shape_ok = true;
    diagnostics->anchors = anchors;
  }
  const float* data = output.ptr<float>(0);
  // data 按 [row][anchor] 连续存放。

  std::vector<cv::Rect2d> boxes;
  std::vector<float> scores;
  std::vector<int> class_ids;
  std::vector<std::array<cv::Point2f, 4>> keypoints;
  std::vector<std::array<cv::Point2f, 4>> raw_keypoints;
  for (int index = 0; index < anchors; ++index) {
    float score = 0.0F;
    int best_class = -1;
    for (int class_index = 0; class_index < kNnClassCount; ++class_index) {
      const float class_score = data[(4 + class_index) * anchors + index];
      if (class_score > score) {
        score = class_score;
        best_class = class_index;
      }
    }
    if (score < kNnScoreThreshold) {
      if (diagnostics) ++diagnostics->rejected_score_below_threshold;
      continue;
    }
    if (diagnostics) ++diagnostics->anchors_above_score;

    const float cx = data[0 * anchors + index];
    const float cy = data[1 * anchors + index];
    const float width = data[2 * anchors + index];
    const float height = data[3 * anchors + index];
    if (!std::isfinite(cx) || !std::isfinite(cy) ||
        !std::isfinite(width) || !std::isfinite(height) ||
        width <= 0.0F || height <= 0.0F) {
      if (diagnostics) ++diagnostics->rejected_invalid_bbox;
      continue;
    }

    std::array<cv::Point2f, 4> points;
    std::array<cv::Point2f, 4> raw_points;
    bool valid = true;
    bool keypoint_out_of_image = false;
    for (int k = 0; k < kNnKeypointCount; ++k) {
      const int row = 4 + kNnClassCount + 2 * k;
      const float x = data[row * anchors + index];
      const float y = data[(row + 1) * anchors + index];
      if (!std::isfinite(x) || !std::isfinite(y)) {
        valid = false;
        break;
      }
      raw_points[k] = cv::Point2f(x, y);
      // 640 输入坐标 -> 原图坐标。
      points[k] = cv::Point2f((x - left) / scale, (y - top) / scale);
      if (points[k].x < -2.0F || points[k].y < -2.0F ||
          points[k].x > image.cols + 2.0F || points[k].y > image.rows + 2.0F) {
        valid = false;
        keypoint_out_of_image = true;
        break;
      }
    }
    if (!valid) {
      if (diagnostics) {
        if (keypoint_out_of_image) {
          ++diagnostics->rejected_keypoint_out_of_image;
        } else {
          ++diagnostics->rejected_invalid_keypoint;
        }
      }
      continue;
    }

    boxes.emplace_back(cx - width * 0.5, cy - height * 0.5, width, height);
    scores.push_back(score);
    class_ids.push_back(best_class);
    keypoints.push_back(points);
    raw_keypoints.push_back(raw_points);
  }
  if (boxes.empty()) return {};
  if (diagnostics) diagnostics->nms_input = static_cast<int>(boxes.size());

  // 跨类别 NMS：同一块板经常同时出现 B3/B5 等多个类别，必须一起去重。
  std::vector<int> kept;
  cv::dnn::NMSBoxes(boxes, scores, kNnScoreThreshold, kNnNmsIoU, kept);
  if (diagnostics) diagnostics->nms_kept = static_cast<int>(kept.size());

  std::vector<NnDetection> detections;
  detections.reserve(kept.size());
  for (int index : kept) {
    NnDetection detection;
    detection.box = boxes[index];
    detection.score = scores[index];
    detection.class_id = class_ids[index];
    detection.keypoints = keypoints[index];
    detection.keypoints_raw_640 = raw_keypoints[index];
    detections.push_back(detection);
  }
  std::sort(detections.begin(), detections.end(),
            [](const NnDetection& first, const NnDetection& second) {
              return first.score > second.score;
            });

  if (diagnostics) {
    diagnostics->candidates.clear();
    diagnostics->candidates.reserve(detections.size());
    for (std::size_t i = 0; i < detections.size(); ++i) {
      DetectionCandidateDiagnostics candidate;
      candidate.index = static_cast<int>(i);
      candidate.confidence = detections[i].score;
      candidate.debug_class_id = detections[i].class_id;
      candidate.bbox_cx_640 = static_cast<float>(
          detections[i].box.x + detections[i].box.width * 0.5);
      candidate.bbox_cy_640 = static_cast<float>(
          detections[i].box.y + detections[i].box.height * 0.5);
      candidate.bbox_w_640 = static_cast<float>(detections[i].box.width);
      candidate.bbox_h_640 = static_cast<float>(detections[i].box.height);
      candidate.keypoints_raw_640 = detections[i].keypoints_raw_640;
      candidate.keypoints_image = detections[i].keypoints;
      diagnostics->candidates.push_back(candidate);
    }
  }
  return detections;
}

[[maybe_unused]] Armor make_armor_from_detection(
    const NnDetection& detection) {
  Armor armor;
  // P0 左上、P1 左下、P2 右下、P3 右上 -> 左上、右上、右下、左下。
  armor.corners = {detection.keypoints[0], detection.keypoints[3],
                   detection.keypoints[2], detection.keypoints[1]};

  const float top_width = cv::norm(armor.corners[1] - armor.corners[0]);
  const float bottom_width = cv::norm(armor.corners[2] - armor.corners[3]);
  const float left_height = cv::norm(armor.corners[3] - armor.corners[0]);
  const float right_height = cv::norm(armor.corners[2] - armor.corners[1]);
  const float width = 0.5F * (top_width + bottom_width);
  const float height = 0.5F * (left_height + right_height);

  // 第四讲会用角点宽高比重新判断大小装甲；这里保留同样的几何判断。
  armor.large_armor = height > 1e-3F && width / height > 2.5F;
  // 网络类别在相邻帧会跳动（B3/B4/B5），先关闭编号关联。
  armor.class_id = -1;
  armor.debug_class_id = detection.class_id;
  armor.confidence = detection.score;
  return armor;
}
}  // namespace

// 第三讲：装甲板检测（颜色 + 几何，OpenCV 传统方法）
// 输入：不可修改的 CV_8UC3 BGR 图像。
// 输出：Armor 列表；角点顺序为左上、右上、右下、左下，单位为像素。
// 图像坐标原点在左上；无法识别编号时 class_id=-1；没有装甲板时返回空列表。
std::vector<Armor> lesson03_detection(const cv::Mat& image,
                                      DetectionDiagnostics* diagnostics) {
  if (diagnostics) *diagnostics = DetectionDiagnostics{};
  if (image.empty() || image.type() != CV_8UC3) {
    return {};
  }
  if (diagnostics) {
    diagnostics->image_valid = true;
    diagnostics->image_width = image.cols;
    diagnostics->image_height = image.rows;
  }

  const std::vector<Armor> armors = detect_with_opencv(image);

  if (diagnostics) {
    diagnostics->armor_count = static_cast<int>(armors.size());
    // OpenCV 路径没有网络推理：model_ready / output_shape_ok / anchors /
    // nms_* / letterbox_* 保持结构体默认值，只填写与几何有关的字段。
    // 字段含义与 YOLO 路径一致，main.cpp 的日志列不会因切换而错位。
    diagnostics->candidates.clear();
    diagnostics->candidates.reserve(armors.size());
    for (std::size_t i = 0; i < armors.size(); ++i) {
      const Armor& armor = armors[i];
      DetectionCandidateDiagnostics candidate;
      candidate.index = static_cast<int>(i);
      candidate.confidence = armor.confidence;
      candidate.debug_class_id = armor.debug_class_id;
      candidate.corners = armor.corners;
      candidate.large_armor_third = armor.large_armor;
      candidate.top_width_px = cv::norm(armor.corners[1] - armor.corners[0]);
      candidate.bottom_width_px =
          cv::norm(armor.corners[2] - armor.corners[3]);
      candidate.left_height_px = cv::norm(armor.corners[3] - armor.corners[0]);
      candidate.right_height_px =
          cv::norm(armor.corners[2] - armor.corners[1]);
      candidate.width_px =
          0.5F * (candidate.top_width_px + candidate.bottom_width_px);
      candidate.height_px =
          0.5F * (candidate.left_height_px + candidate.right_height_px);
      candidate.aspect_ratio = candidate.height_px > 1e-6F
                                   ? candidate.width_px / candidate.height_px
                                   : 0.0F;
      diagnostics->candidates.push_back(candidate);
    }
  }
  return armors;
}
}  // namespace training
