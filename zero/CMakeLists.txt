cmake_minimum_required(VERSION 3.10)
project(zero_rtsp_mpp_decode_test CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(PkgConfig REQUIRED)
pkg_check_modules(DEPS REQUIRED gstreamer-1.0 gstreamer-app-1.0 opencv4 rockchip_mpp)

add_executable(rtsp_mpp_decode_test rtsp_mpp_decode_test.cpp)
target_include_directories(rtsp_mpp_decode_test PRIVATE
  ${DEPS_INCLUDE_DIRS}
  ${CMAKE_CURRENT_SOURCE_DIR}/..
  ${CMAKE_CURRENT_SOURCE_DIR}/../inc
  ${CMAKE_CURRENT_SOURCE_DIR}/../osal/inc
  ${CMAKE_CURRENT_SOURCE_DIR}/../mpp/inc
  ${CMAKE_CURRENT_SOURCE_DIR}/../mpp/base/inc
  /home/linaro/safehat/cpp/include
)
target_compile_options(rtsp_mpp_decode_test PRIVATE ${DEPS_CFLAGS_OTHER} -Wall -Wextra)
target_link_libraries(rtsp_mpp_decode_test PRIVATE ${DEPS_LIBRARIES} rga rknnrt pthread)