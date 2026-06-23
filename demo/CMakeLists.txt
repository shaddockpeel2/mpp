cmake_minimum_required(VERSION 3.10)
project(mask_rknn_image_demo CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(PkgConfig REQUIRED)
pkg_check_modules(OPENCV REQUIRED opencv4)

add_executable(mask_rknn_image_demo mask_rknn_image_demo.cpp)

target_include_directories(mask_rknn_image_demo PRIVATE
  ${OPENCV_INCLUDE_DIRS}
  /home/linaro/safehat/cpp/include
)

target_compile_options(mask_rknn_image_demo PRIVATE
  ${OPENCV_CFLAGS_OTHER}
  -Wall
  -Wextra
)

target_link_libraries(mask_rknn_image_demo PRIVATE
  ${OPENCV_LIBRARIES}
  rknnrt
)