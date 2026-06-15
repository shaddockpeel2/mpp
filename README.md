# RK3568 RTSP MPP RGA RKNN YOLO11 Demo

这是一个面向 Rockchip RK3568 平台的 RTSP 实时目标检测示例。

项目实现了从 RTSP 视频流到硬件解码、图像预处理、RKNN 推理、检测框显示的完整链路：

```text
RTSP
  -> GStreamer 拉流
  -> MPP 硬件 H.264 解码
  -> RGA 图像转换 / letterbox
  -> RKNN YOLO11 推理
  -> OpenCV 显示检测结果
```

核心目标是：在 RK3568 上保持视频解码链路稳定，同时异步执行 RKNN 推理，避免 AI 推理阻塞 RTSP 解码。

## 使用方法

```text
DISPLAY=:0 ./rtsp_mpp_decode_test 'rtsp://admin:admin@192.168.1.14/live/chn=0' 600 /home/linaro/mpp/models/work_clothes/best_rk3568.rknn --async --show
```

## 功能特性

- 支持 RTSP H.264 视频流输入
- 使用 Rockchip MPP 硬件解码
- 使用 RGA 完成 NV12 到 RGB/BGR 转换
- 支持 RKNN 模型推理
- 支持 YOLO11 检测输出后处理
- 支持 letterbox 输入，避免模型输入拉伸失真
- 检测框自动映射回原始视频坐标
- 支持原始分辨率显示，不强制 resize 画面
- 支持异步推理模式，解码线程不等待 RKNN
- 支持无显示性能测试和带显示实时预览

## 测试平台

当前主要测试环境：

```text
开发板：RK3568
系统：Linux / Debian / Ubuntu 系发行版
架构：aarch64
视频输入：RTSP H.264
模型格式：RKNN
```

实测链路：

```text
RTSP 1024x576 H.264
MPP Decode
RGA letterbox 640x640
RKNN YOLO11
OpenCV Display
```

## 依赖环境

### 系统依赖

```bash
sudo apt update
sudo apt install -y \
  g++ \
  pkg-config \
  libgstreamer1.0-dev \
  libgstreamer-plugins-base1.0-dev \
  libopencv-dev
```

### Rockchip 依赖

设备上需要具备以下 Rockchip 运行库和开发文件：

```text
rockchip_mpp
librga
librknnrt
rknpu2 include
```

本项目使用 RKNN IO Mem 接口：

```text
rknn_create_mem
rknn_set_io_mem
rknn_destroy_mem
```

因此需要使用新版 `rknpu2` 头文件。旧版 `rknn_api.h` 可能没有这些接口。

示例头文件路径：

```text
/home/linaro/YOLO11_RK3588_object_detect-main/3rdparty/rknpu2/include
```

## 项目文件

核心文件：

```text
rtsp_mpp_decode_test.cpp
```

默认模型路径：

```text
/home/linaro/mpp/models/work_clothes/best_rk3568.rknn
```

默认类别：

```text
0: work_clothes
1: casual_clothes
```

如果你使用自己的模型，需要按模型类别修改代码中的类别名称。

## 编译方法

进入项目目录：

```bash
cd /home/linaro/mpp
```

执行编译：

```bash
g++ -std=c++17 -O2 -Wall -Wextra \
  -I"/home/linaro/YOLO11_RK3588_object_detect-main/3rdparty/rknpu2/include" \
  -I"/home/linaro/mpp/inc" \
  -I"/home/linaro/mpp/mpp/inc" \
  -I"/home/linaro/mpp/mpp/base/inc" \
  "rtsp_mpp_decode_test.cpp" \
  -o "rtsp_mpp_decode_test" \
  $(pkg-config --cflags --libs gstreamer-1.0 gstreamer-app-1.0 opencv4 rockchip_mpp) \
  -lrga -lrknnrt -lpthread
```

编译成功后会生成：

```text
rtsp_mpp_decode_test
```

## 运行方法

参数格式：

```bash
./rtsp_mpp_decode_test <RTSP_URL> <运行秒数> <RKNN模型路径> [运行模式] [显示选项]
```

### 无显示异步推理

适合测试性能、稳定性和错误计数：

```bash
./rtsp_mpp_decode_test \
  'rtsp://10.162.27.45:8554/live' \
  60 \
  /home/linaro/mpp/models/work_clothes/best_rk3568.rknn \
  --async
```

### 带显示实时检测

如果开发板已经连接屏幕，并且 `DISPLAY=:0` 可用：

```bash
DISPLAY=:0 ./rtsp_mpp_decode_test \
  'rtsp://10.162.27.45:8554/live' \
  60 \
  /home/linaro/mpp/models/work_clothes/best_rk3568.rknn \
  --async \
  --show
```

### 长时间稳定性测试

例如运行 10 分钟：

```bash
./rtsp_mpp_decode_test \
  'rtsp://10.162.27.45:8554/live' \
  600 \
  /home/linaro/mpp/models/work_clothes/best_rk3568.rknn \
  --async
```

带显示运行 10 分钟：

```bash
DISPLAY=:0 ./rtsp_mpp_decode_test \
  'rtsp://10.162.27.45:8554/live' \
  600 \
  /home/linaro/mpp/models/work_clothes/best_rk3568.rknn \
  --async \
  --show
```

## 运行模式

### `--decode-only`

只做 RTSP 拉流和 MPP 解码，不做 RGA 和 RKNN。

用于验证解码链路是否稳定：

```bash
./rtsp_mpp_decode_test '<RTSP_URL>' 60 '<MODEL_PATH>' --decode-only
```

### `--rga-only`

做解码和 RGA 转换，不做 RKNN 推理。

用于验证 RGA 图像转换性能：

```bash
./rtsp_mpp_decode_test '<RTSP_URL>' 60 '<MODEL_PATH>' --rga-only
```

### `--sync`

同步 RKNN 推理。

该模式会让解码链路等待 RKNN 推理，通常不推荐实时视频流使用：

```bash
./rtsp_mpp_decode_test '<RTSP_URL>' 60 '<MODEL_PATH>' --sync
```

### `--async`

异步 RKNN 推理。

推荐模式。主线程负责拉流、解码和显示；RKNN 在线程中处理最新帧，处理不过时会丢弃旧推理帧，避免阻塞解码：

```bash
./rtsp_mpp_decode_test '<RTSP_URL>' 60 '<MODEL_PATH>' --async
```

### `--show`

打开 OpenCV 显示窗口：

```bash
DISPLAY=:0 ./rtsp_mpp_decode_test '<RTSP_URL>' 60 '<MODEL_PATH>' --async --show
```

## 日志说明

运行过程中会周期性输出类似日志：

```text
[decode] time=7.03945s fps=30.3656 packets=256 frames=123 size=1024x576 stride=1024x576 fmt=NV12/YUV420SP rga_fps=16.9251 rga_avg_ms=2.26075 rknn_frames=69 rknn_avg_ms=54.7707 async_drop=52 err=0 discard=0 rga_err=0 rknn_err=0
```

重点关注：

```text
fps           解码帧率
rga_fps       RGA 处理帧率
rga_avg_ms    RGA 平均耗时
rknn_frames   RKNN 推理帧数
rknn_avg_ms   RKNN 平均耗时
async_drop    异步模式下丢弃的待推理帧
err           解码错误
discard       MPP 丢帧
rga_err       RGA 错误
rknn_err      RKNN 错误
```

正常情况下应重点确认：

```text
err=0
discard=0
rga_err=0
rknn_err=0
```

`async_drop` 增长是正常现象，表示 RKNN 推理速度低于视频帧率时，程序主动丢弃旧帧，只保留最新帧进行推理。

## 架构说明

异步推理架构：

```text
主线程：
  RTSP 拉流
  MPP 解码
  可选显示

RKNN 线程：
  获取最新 MppFrame
  RGA letterbox 到 640x640
  RKNN 推理
  YOLO11 后处理
  写入最新检测结果
```

这样可以避免 RKNN 推理阻塞 RTSP 解码链路。

对于 30fps 输入流，如果 RKNN 单帧推理耗时约 50ms，那么 RKNN 实际只能处理约 15~20fps。异步模式下不会强行处理每一帧，而是优先保证视频链路稳定。

## 图像处理策略

显示路径：

```text
MPP NV12 1024x576
  -> RGA NV12 到 BGR
  -> OpenCV 原始尺寸显示
```

模型路径：

```text
MPP NV12 1024x576
  -> RGA letterbox 到 640x640 RGB
  -> RKNN
```

对于 1024x576 输入，模型 letterbox 过程为：

```text
原始图像：1024x576
等比缩放：640x360
上下 padding：140 + 140
最终输入：640x640
```

检测框会自动从 640x640 模型坐标映射回原始 1024x576 图像坐标。

## 常见问题

### 编译时报 `rknn_create_mem` 不存在

通常是使用了旧版 `rknn_api.h`。

需要使用 `rknpu2` 版本头文件，例如：

```text
/home/linaro/YOLO11_RK3588_object_detect-main/3rdparty/rknpu2/include
```

### RTSP 有画面但帧率很低

如果使用同步推理模式，RKNN 会阻塞解码链路。

推荐使用：

```bash
--async
```

### `async_drop` 一直增长是不是错误？

不是。

这表示 RKNN 推理速度跟不上视频帧率，程序主动丢弃旧的待推理帧，只处理最新帧。

### 显示窗口打不开

确认当前环境有显示服务：

```bash
echo $DISPLAY
```

如果在开发板屏幕上运行，通常可以尝试：

```bash
DISPLAY=:0 ./rtsp_mpp_decode_test '<RTSP_URL>' 60 '<MODEL_PATH>' --async --show
```

### 检测框位置不对

需要确认模型训练和导出时的输入尺寸、类别数量、输出结构是否与当前程序一致。

当前程序按 YOLO11 RKNN 9 输出结构处理：

```text
3 个尺度
每个尺度：
  box
  score
  score_sum
```

## 当前限制

- 当前主要适配 RK3568 + RKNN + YOLO11 检测模型
- 默认输入模型尺寸为 640x640
- 默认处理 H.264 RTSP 流
- 类别名称需要按自己的模型修改
- 不同 YOLO 导出结构可能需要调整后处理逻辑

## 适合用途

- RK3568 边缘 AI 视频检测
- RTSP 视频流实时分析
- MPP / RGA / RKNN 性能验证
- YOLO RKNN 部署验证
- 异步推理架构参考

## License

This project is licensed under the PolyForm Noncommercial License 1.0.0.
You are free to use, modify, and distribute this software for non-commercial purposes. 
For commercial use, please contact the author for a separate license.