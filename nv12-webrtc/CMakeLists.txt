cmake_minimum_required(VERSION 3.10)
project(nv12_mpp_zlm_push CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(PkgConfig REQUIRED)
pkg_check_modules(MPP REQUIRED rockchip_mpp)

add_executable(nv12_mpp_zlm_push nv12_mpp_zlm_push.cpp)

target_include_directories(nv12_mpp_zlm_push PRIVATE
  ${MPP_INCLUDE_DIRS}
  ${CMAKE_CURRENT_SOURCE_DIR}/..
  ${CMAKE_CURRENT_SOURCE_DIR}/../inc
  ${CMAKE_CURRENT_SOURCE_DIR}/../osal/inc
  ${CMAKE_CURRENT_SOURCE_DIR}/../mpp/inc
  ${CMAKE_CURRENT_SOURCE_DIR}/../mpp/base/inc
  /home/linaro/ZLMediaKit/api/include
)

target_compile_options(nv12_mpp_zlm_push PRIVATE ${MPP_CFLAGS_OTHER} -Wall -Wextra)

target_link_directories(nv12_mpp_zlm_push PRIVATE /home/linaro/mpp/Release)
target_link_libraries(nv12_mpp_zlm_push PRIVATE ${MPP_LIBRARIES} mk_api pthread dl)

target_link_options(nv12_mpp_zlm_push PRIVATE "-Wl,-rpath,/home/linaro/mpp/Release")