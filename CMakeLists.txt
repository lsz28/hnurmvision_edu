cmake_minimum_required(VERSION 3.16)
project(hnurmvision_training LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(hnurm_interfaces REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui calib3d dnn)
find_package(Eigen3 REQUIRED)
find_package(yaml-cpp REQUIRED)

add_library(training_io io/config.cpp)
target_include_directories(training_io PUBLIC include io ${OpenCV_INCLUDE_DIRS})
target_link_libraries(training_io Eigen3::Eigen yaml-cpp ${OpenCV_LIBS})
ament_target_dependencies(training_io rclcpp sensor_msgs hnurm_interfaces)
target_compile_options(training_io PRIVATE -Wall -Wextra -Wpedantic)

add_library(training_lessons 
  lessons/lesson02_io.cpp
  lessons/lesson03_detection.cpp 
  lessons/lesson04_tracking.cpp
  lessons/lesson05_aiming.cpp
  lessons/translation_filter.cpp
  lessons/rotation_model.cpp
)

# 统一使用带有 PUBLIC 关键字的 target_link_libraries 链接所有内部库和 ROS2 依赖
target_link_libraries(training_lessons 
  PUBLIC 
    training_io
    rclcpp::rclcpp
    sensor_msgs::sensor_msgs__rosidl_typesupport_cpp
    cv_bridge::cv_bridge
    hnurm_interfaces::hnurm_interfaces__rosidl_typesupport_cpp
)

add_executable(training src/main.cpp)
target_link_libraries(training PRIVATE training_lessons)

add_executable(translation_filter_tests
  tests/translation_filter_tests.cpp
  lessons/translation_filter.cpp
)
target_include_directories(translation_filter_tests PRIVATE include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(translation_filter_tests PRIVATE Eigen3::Eigen ${OpenCV_LIBS})
target_compile_options(translation_filter_tests PRIVATE -Wall -Wextra -Wpedantic)

enable_testing()
add_test(NAME translation_filter_tests COMMAND translation_filter_tests)

add_executable(rotation_model_tests
  tests/rotation_model_tests.cpp
  lessons/rotation_model.cpp
)
target_include_directories(rotation_model_tests PRIVATE include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(rotation_model_tests PRIVATE Eigen3::Eigen ${OpenCV_LIBS})
target_compile_options(rotation_model_tests PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME rotation_model_tests COMMAND rotation_model_tests)
