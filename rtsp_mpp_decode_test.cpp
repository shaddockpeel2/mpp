#include <gst/app/gstappsink.h>
#include <gst/gst.h>

#include <atomic>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include <opencv2/opencv.hpp>

#include <rga/im2d.h>
#include <rga/rga.h>
#include "rknn_api.h"

extern "C" {
#include "rk_mpi.h"
#include "mpp_buffer.h"
#include "mpp_frame.h"
#include "mpp_packet.h"
}

namespace {

// 进程级运行开关：信号处理、主循环、解码排空和异步线程都会读取它。
std::atomic<bool> g_running{true};

// 默认 RKNN 模型和检测类别。当前后处理逻辑按 YOLO11 的 3 分支输出解析。
const char *kDefaultModelPath = "/home/linaro/mpp/models/work_clothes/best_rk3568.rknn";
const char *kClassLabels[] = {"Hardhat", "NO-Hardhat", "Safety Vest", "NO-Safety Vest"};
constexpr int kClassCount = static_cast<int>(sizeof(kClassLabels) / sizeof(kClassLabels[0]));
constexpr int kMaxDetections = 128;
constexpr float kBoxThreshold = 0.5f;
constexpr float kNmsThreshold = 0.5f;

// 单个检测框，坐标已经映射回原始视频帧。
struct DetectBox {
    cv::Rect rect;
    int cls_id = 0;
    float score = 0.0f;
};

// 用于显示线程读取的最新检测结果。
struct DetectResult {
    std::vector<DetectBox> boxes;
    double rknn_ms = 0.0;
};

std::mutex g_result_mutex;
DetectResult g_latest_result;

// 性能测试模式：从只解码到同步/异步 AI 推理逐级打开链路。
enum class RunMode {
    DecodeOnly,
    RgaOnly,
    SyncRknn,
    AsyncRknn,
};

struct RunOptions {
    RunMode mode = RunMode::SyncRknn;
    bool show = false;
};

struct DisplayState {
    bool enabled = false;
    std::chrono::steady_clock::time_point last_show = std::chrono::steady_clock::now();
    std::vector<uint8_t> bgr;
};

struct RknnStats {
    uint64_t frames = 0;
    uint64_t errors = 0;
    double total_ms = 0.0;
};

// RKNN 运行态：模型输入输出属性、零拷贝输入内存和模型尺寸都集中在这里。
struct RknnRuntime {
    rknn_context ctx = 0;
    rknn_input_output_num io_num{};
    rknn_tensor_attr input_attr{};
    rknn_tensor_attr input_mem_attr{};
    rknn_tensor_mem *input_mem = nullptr;
    std::vector<rknn_tensor_attr> output_attrs;
    int model_width = 640;
    int model_height = 640;
    int model_channel = 3;
    bool is_quant = false;
    bool ready = false;
    bool input_mem_ready = false;
};

// RGA 运行态和统计：负责把 MPP 解码出的 NV12 帧缩放/转色到 RGB/BGR。
// output_fd >= 0 时优先走 fd 路径，否则使用虚拟地址；letterbox 用于保持模型输入比例。
struct RgaStats {
    uint64_t frames = 0;
    uint64_t errors = 0;
    uint64_t fd_input_frames = 0;
    uint64_t fd_input_failures = 0;
    uint64_t virtual_input_frames = 0;
    uint64_t fd_output_frames = 0;
    uint64_t virtual_output_frames = 0;
    uint64_t fd_output_failures = 0;
    std::unordered_set<int> bad_input_fds;
    double total_ms = 0.0;
    int output_width = 640;
    int output_height = 640;
    int rga_output_format = RK_FORMAT_RGB_888;
    bool letterbox = false;
    int letterbox_x = 0;
    int letterbox_y = 0;
    int letterbox_width = 640;
    int letterbox_height = 640;
    double letterbox_scale = 1.0;
    size_t rgb_size = 0;
    int output_fd = -1;
    uint8_t *rgb = nullptr;
    std::vector<uint8_t> owned_rgb;

    RgaStats() {
        rgb_size = static_cast<size_t>(output_width) * output_height * 3;
    }

    RgaStats(const RgaStats &) = delete;
    RgaStats &operator=(const RgaStats &) = delete;
};

// 解码链路统计：记录包、帧、错误、丢帧和周期性日志所需的时间基准。
struct DecodeStats {
    uint64_t frames = 0;
    uint64_t packets = 0;
    uint64_t errors = 0;
    uint64_t discard = 0;
    uint64_t async_drop = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t hor_stride = 0;
    uint32_t ver_stride = 0;
    uint32_t fmt = 0;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point last_log = start;
    uint64_t last_frames = 0;
    uint64_t last_rga_frames = 0;
};

// 异步推理只保留最新一帧：推理来不及时主动丢弃旧帧，避免延迟持续累积。
struct AsyncRknnWorker {
    std::mutex mutex;
    std::condition_variable cv;
    std::thread thread;
    MppFrame pending = nullptr;
    bool stop = false;
    uint64_t dropped = 0;
};

void on_signal(int) {
    g_running = false;
}

const char *mode_name(RunMode mode) {
    switch (mode) {
        case RunMode::DecodeOnly:
            return "decode-only";
        case RunMode::RgaOnly:
            return "rga-only";
        case RunMode::SyncRknn:
            return "sync-rknn";
        case RunMode::AsyncRknn:
            return "async-rknn";
        default:
            return "unknown";
    }
}

const char *format_name(uint32_t fmt) {
    switch (fmt) {
        case MPP_FMT_YUV420SP:
            return "NV12/YUV420SP";
        case MPP_FMT_YUV420SP_VU:
            return "NV21/YUV420SP_VU";
        case MPP_FMT_YUV420P:
            return "YUV420P";
        default:
            return "UNKNOWN";
    }
}

const char *rga_format_name(int fmt) {
    switch (fmt) {
        case RK_FORMAT_RGB_888:
            return "RGB888";
        case RK_FORMAT_BGR_888:
            return "BGR888";
        default:
            return "UNKNOWN";
    }
}

double elapsed_sec(std::chrono::steady_clock::time_point from,
                   std::chrono::steady_clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
}

float dequant_i8_to_f32(int8_t value, int32_t zp, float scale) {
    return (static_cast<float>(value) - static_cast<float>(zp)) * scale;
}

int clamp_int(float value, int min_value, int max_value) {
    if (value < static_cast<float>(min_value))
        return min_value;
    if (value > static_cast<float>(max_value))
        return max_value;
    return static_cast<int>(value);
}

float box_iou(const cv::Rect2f &a, const cv::Rect2f &b) {
    float inter_x1 = std::max(a.x, b.x);
    float inter_y1 = std::max(a.y, b.y);
    float inter_x2 = std::min(a.x + a.width, b.x + b.width);
    float inter_y2 = std::min(a.y + a.height, b.y + b.height);
    float inter_w = std::max(0.0f, inter_x2 - inter_x1);
    float inter_h = std::max(0.0f, inter_y2 - inter_y1);
    float inter_area = inter_w * inter_h;
    float union_area = a.area() + b.area() - inter_area;
    return union_area <= 0.0f ? 0.0f : inter_area / union_area;
}

// YOLO11 DFL 解码：把每条边的离散分布还原成连续距离。
void compute_dfl(const float *tensor, int dfl_len, float *box) {
    for (int b = 0; b < 4; ++b) {
        float exp_sum = 0.0f;
        float acc_sum = 0.0f;
        std::vector<float> exp_values(dfl_len);
        for (int i = 0; i < dfl_len; ++i) {
            exp_values[i] = std::exp(tensor[i + b * dfl_len]);
            exp_sum += exp_values[i];
        }
        if (exp_sum <= 0.0f) {
            box[b] = 0.0f;
            continue;
        }
        for (int i = 0; i < dfl_len; ++i)
            acc_sum += exp_values[i] / exp_sum * static_cast<float>(i);
        box[b] = acc_sum;
    }
}

// RKNN 原始输出中的候选框，坐标仍处在模型输入尺寸内。
struct RawDetection {
    cv::Rect2f box;
    float score = 0.0f;
    int cls_id = 0;
};

int tensor_dim(const rknn_tensor_attr &attr, uint32_t index, int fallback = 1) {
    return index < attr.n_dims ? static_cast<int>(attr.dims[index]) : fallback;
}

// 解析量化模型的单个 YOLO 输出分支：类别分数和 box 分布都需要按 zp/scale 反量化。
void process_yolo_branch_i8(const int8_t *box_tensor,
                            const rknn_tensor_attr &box_attr,
                            const int8_t *score_tensor,
                            const rknn_tensor_attr &score_attr,
                            const int8_t *score_sum_tensor,
                            const rknn_tensor_attr *score_sum_attr,
                            int grid_h,
                            int grid_w,
                            int stride,
                            int dfl_len,
                            int class_count,
                            std::vector<RawDetection> &detections) {
    int grid_len = grid_h * grid_w;
    for (int y = 0; y < grid_h; ++y) {
        for (int x = 0; x < grid_w; ++x) {
            int base = y * grid_w + x;
            if (score_sum_tensor && score_sum_attr) {
                float score_sum = dequant_i8_to_f32(score_sum_tensor[base], score_sum_attr->zp, score_sum_attr->scale);
                if (score_sum < kBoxThreshold)
                    continue;
            }

            int cls_id = -1;
            float best_score = 0.0f;
            for (int c = 0; c < class_count; ++c) {
                float score = dequant_i8_to_f32(score_tensor[base + c * grid_len], score_attr.zp, score_attr.scale);
                if (score > kBoxThreshold && score > best_score) {
                    best_score = score;
                    cls_id = c;
                }
            }
            if (cls_id < 0)
                continue;

            std::vector<float> before_dfl(static_cast<size_t>(dfl_len) * 4);
            for (int k = 0; k < dfl_len * 4; ++k)
                before_dfl[k] = dequant_i8_to_f32(box_tensor[base + k * grid_len], box_attr.zp, box_attr.scale);

            float box[4];
            compute_dfl(before_dfl.data(), dfl_len, box);
            float x1 = (-box[0] + static_cast<float>(x) + 0.5f) * stride;
            float y1 = (-box[1] + static_cast<float>(y) + 0.5f) * stride;
            float x2 = (box[2] + static_cast<float>(x) + 0.5f) * stride;
            float y2 = (box[3] + static_cast<float>(y) + 0.5f) * stride;
            if (x2 > x1 && y2 > y1)
                detections.push_back({cv::Rect2f(x1, y1, x2 - x1, y2 - y1), best_score, cls_id});
        }
    }
}

// 解析浮点模型的单个 YOLO 输出分支，输出候选框统一交给 NMS 阶段筛选。
void process_yolo_branch_fp32(const float *box_tensor,
                              const float *score_tensor,
                              const float *score_sum_tensor,
                              int grid_h,
                              int grid_w,
                              int stride,
                              int dfl_len,
                              int class_count,
                              std::vector<RawDetection> &detections) {
    int grid_len = grid_h * grid_w;
    for (int y = 0; y < grid_h; ++y) {
        for (int x = 0; x < grid_w; ++x) {
            int base = y * grid_w + x;
            if (score_sum_tensor && score_sum_tensor[base] < kBoxThreshold)
                continue;

            int cls_id = -1;
            float best_score = 0.0f;
            for (int c = 0; c < class_count; ++c) {
                float score = score_tensor[base + c * grid_len];
                if (score > kBoxThreshold && score > best_score) {
                    best_score = score;
                    cls_id = c;
                }
            }
            if (cls_id < 0)
                continue;

            std::vector<float> before_dfl(static_cast<size_t>(dfl_len) * 4);
            for (int k = 0; k < dfl_len * 4; ++k)
                before_dfl[k] = box_tensor[base + k * grid_len];

            float box[4];
            compute_dfl(before_dfl.data(), dfl_len, box);
            float x1 = (-box[0] + static_cast<float>(x) + 0.5f) * stride;
            float y1 = (-box[1] + static_cast<float>(y) + 0.5f) * stride;
            float x2 = (box[2] + static_cast<float>(x) + 0.5f) * stride;
            float y2 = (box[3] + static_cast<float>(y) + 0.5f) * stride;
            if (x2 > x1 && y2 > y1)
                detections.push_back({cv::Rect2f(x1, y1, x2 - x1, y2 - y1), best_score, cls_id});
        }
    }
}

// YOLO11 后处理入口：三尺度分支解析 -> 置信度排序 -> 同类 NMS -> 从 letterbox 坐标映射回原图。
std::vector<DetectBox> post_process_yolo11(const RknnRuntime &runtime,
                                           const std::vector<rknn_output> &outputs,
                                           const RgaStats &rga_stats,
                                           int src_width,
                                           int src_height) {
    std::vector<DetectBox> result;
    if (runtime.io_num.n_output == 0 || runtime.io_num.n_output % 3 != 0 || runtime.output_attrs.empty())
        return result;

    int output_per_branch = static_cast<int>(runtime.io_num.n_output / 3);
    int dfl_len = tensor_dim(runtime.output_attrs[0], 1, 64) / 4;
    if (dfl_len <= 0)
        return result;

    std::vector<RawDetection> detections;
    detections.reserve(128);

    for (int i = 0; i < 3; ++i) {
        int box_idx = i * output_per_branch;
        int score_idx = box_idx + 1;
        int score_sum_idx = box_idx + 2;
        if (box_idx >= static_cast<int>(outputs.size()) || score_idx >= static_cast<int>(outputs.size()))
            continue;

        const auto &box_attr = runtime.output_attrs[box_idx];
        const auto &score_attr = runtime.output_attrs[score_idx];
        int grid_h = tensor_dim(box_attr, 2, 1);
        int grid_w = tensor_dim(box_attr, 3, 1);
        int class_count = tensor_dim(score_attr, 1, kClassCount);
        if (grid_h <= 0 || grid_w <= 0 || class_count <= 0)
            continue;
        int stride = runtime.model_height / grid_h;

        const void *score_sum = nullptr;
        const rknn_tensor_attr *score_sum_attr = nullptr;
        if (output_per_branch == 3 && score_sum_idx < static_cast<int>(outputs.size())) {
            score_sum = outputs[score_sum_idx].buf;
            score_sum_attr = &runtime.output_attrs[score_sum_idx];
        }

        if (runtime.is_quant) {
            process_yolo_branch_i8(static_cast<const int8_t *>(outputs[box_idx].buf), box_attr,
                                   static_cast<const int8_t *>(outputs[score_idx].buf), score_attr,
                                   static_cast<const int8_t *>(score_sum), score_sum_attr,
                                   grid_h, grid_w, stride, dfl_len, class_count, detections);
        } else {
            process_yolo_branch_fp32(static_cast<const float *>(outputs[box_idx].buf),
                                     static_cast<const float *>(outputs[score_idx].buf),
                                     static_cast<const float *>(score_sum),
                                     grid_h, grid_w, stride, dfl_len, class_count, detections);
        }
    }

    std::sort(detections.begin(), detections.end(), [](const RawDetection &a, const RawDetection &b) {
        return a.score > b.score;
    });

    std::vector<RawDetection> kept;
    kept.reserve(std::min(static_cast<size_t>(kMaxDetections), detections.size()));
    for (const auto &det : detections) {
        bool suppressed = false;
        for (const auto &chosen : kept) {
            if (det.cls_id == chosen.cls_id && box_iou(det.box, chosen.box) > kNmsThreshold) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            kept.push_back(det);
            if (kept.size() >= kMaxDetections)
                break;
        }
    }

    result.reserve(kept.size());
    for (const auto &det : kept) {
        float model_x1 = det.box.x;
        float model_y1 = det.box.y;
        float model_x2 = det.box.x + det.box.width;
        float model_y2 = det.box.y + det.box.height;

        int x1 = clamp_int((model_x1 - rga_stats.letterbox_x) / rga_stats.letterbox_scale, 0, src_width - 1);
        int y1 = clamp_int((model_y1 - rga_stats.letterbox_y) / rga_stats.letterbox_scale, 0, src_height - 1);
        int x2 = clamp_int((model_x2 - rga_stats.letterbox_x) / rga_stats.letterbox_scale, 0, src_width - 1);
        int y2 = clamp_int((model_y2 - rga_stats.letterbox_y) / rga_stats.letterbox_scale, 0, src_height - 1);
        if (x2 > x1 && y2 > y1)
            result.push_back({cv::Rect(x1, y1, x2 - x1, y2 - y1), det.cls_id, det.score});
    }

    return result;
}

std::vector<uint8_t> read_binary_file(const std::string &path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file)
        return {};

    std::streamsize size = file.tellg();
    if (size <= 0)
        return {};

    std::vector<uint8_t> data(static_cast<size_t>(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char *>(data.data()), size))
        return {};

    return data;
}

// 初始化 RKNN 上下文，并缓存输入输出属性，后续 RGA 和后处理都依赖这些尺寸/量化信息。
bool init_rknn(const std::string &model_path, RknnRuntime &runtime) {
    std::vector<uint8_t> model = read_binary_file(model_path);
    if (model.empty()) {
        std::cerr << "[rknn_error] read model failed: " << model_path << std::endl;
        return false;
    }

    int ret = rknn_init(&runtime.ctx, model.data(), static_cast<uint32_t>(model.size()), 0, nullptr);
    if (ret != RKNN_SUCC) {
        std::cerr << "[rknn_error] rknn_init failed ret=" << ret << std::endl;
        return false;
    }

    ret = rknn_query(runtime.ctx, RKNN_QUERY_IN_OUT_NUM, &runtime.io_num, sizeof(runtime.io_num));
    if (ret != RKNN_SUCC) {
        std::cerr << "[rknn_error] query io num failed ret=" << ret << std::endl;
        rknn_destroy(runtime.ctx);
        runtime.ctx = 0;
        return false;
    }

    runtime.input_attr.index = 0;
    ret = rknn_query(runtime.ctx, RKNN_QUERY_INPUT_ATTR, &runtime.input_attr, sizeof(runtime.input_attr));
    if (ret != RKNN_SUCC) {
        std::cerr << "[rknn_error] query input attr failed ret=" << ret << std::endl;
        rknn_destroy(runtime.ctx);
        runtime.ctx = 0;
        return false;
    }

    runtime.output_attrs.resize(runtime.io_num.n_output);
    for (uint32_t i = 0; i < runtime.io_num.n_output; ++i) {
        runtime.output_attrs[i].index = i;
        ret = rknn_query(runtime.ctx, RKNN_QUERY_OUTPUT_ATTR, &runtime.output_attrs[i], sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            std::cerr << "[rknn_error] query output attr failed index=" << i << " ret=" << ret << std::endl;
            rknn_destroy(runtime.ctx);
            runtime.ctx = 0;
            return false;
        }
    }

    if (runtime.input_attr.fmt == RKNN_TENSOR_NCHW) {
        runtime.model_channel = runtime.input_attr.dims[1];
        runtime.model_height = runtime.input_attr.dims[2];
        runtime.model_width = runtime.input_attr.dims[3];
    } else {
        runtime.model_height = runtime.input_attr.dims[1];
        runtime.model_width = runtime.input_attr.dims[2];
        runtime.model_channel = runtime.input_attr.dims[3];
    }
    runtime.is_quant = !runtime.output_attrs.empty() &&
                       runtime.output_attrs[0].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC &&
                       runtime.output_attrs[0].type == RKNN_TENSOR_INT8;

    std::cout << "[rknn] model=" << model_path
              << " classes=" << kClassCount << ":";
    for (int i = 0; i < kClassCount; ++i)
        std::cout << (i ? "," : "") << i << ":" << kClassLabels[i];
    std::cout << " inputs=" << runtime.io_num.n_input
              << " outputs=" << runtime.io_num.n_output
              << " quant=" << (runtime.is_quant ? "int8" : "float")
              << " input_name=" << runtime.input_attr.name
              << " input_fmt=" << get_format_string(runtime.input_attr.fmt)
              << " input_type=" << get_type_string(runtime.input_attr.type)
              << " input_dims=";
    for (uint32_t i = 0; i < runtime.input_attr.n_dims; ++i)
        std::cout << (i ? "x" : "") << runtime.input_attr.dims[i];
    std::cout << " model=" << runtime.model_width << "x" << runtime.model_height << "x" << runtime.model_channel << std::endl;

    for (uint32_t i = 0; i < runtime.io_num.n_output; ++i) {
        const auto &attr = runtime.output_attrs[i];
        std::cout << "[rknn_output] index=" << i
                  << " name=" << attr.name
                  << " dims=";
        for (uint32_t d = 0; d < attr.n_dims; ++d)
            std::cout << (d ? "x" : "") << attr.dims[d];
        std::cout << " elems=" << attr.n_elems
                  << " size=" << attr.size
                  << " fmt=" << get_format_string(attr.fmt)
                  << " type=" << get_type_string(attr.type)
                  << " qnt=" << get_qnt_type_string(attr.qnt_type)
                  << " zp=" << attr.zp
                  << " scale=" << attr.scale
                  << std::endl;
    }

    runtime.ready = true;
    return true;
}

// 创建普通 CPU 输出缓冲，用于 RGA-only 或显示链路读取 BGR 图像。
bool init_rga_cpu_output(RgaStats &rga_stats) {
    rga_stats.rga_output_format = RK_FORMAT_BGR_888;
    rga_stats.rgb_size = static_cast<size_t>(rga_stats.output_width) * rga_stats.output_height * 3;
    rga_stats.letterbox_width = rga_stats.output_width;
    rga_stats.letterbox_height = rga_stats.output_height;
    rga_stats.owned_rgb.resize(rga_stats.rgb_size);
    rga_stats.rgb = rga_stats.owned_rgb.data();
    rga_stats.output_fd = -1;
    return rga_stats.rgb != nullptr;
}

bool init_display_output(RgaStats &rga_stats, int width, int height) {
    if (width <= 0 || height <= 0)
        return false;
    if (rga_stats.rgb && rga_stats.output_width == width && rga_stats.output_height == height)
        return true;

    rga_stats.output_width = width;
    rga_stats.output_height = height;
    rga_stats.rga_output_format = RK_FORMAT_BGR_888;
    rga_stats.letterbox = false;
    rga_stats.rgb_size = static_cast<size_t>(width) * height * 3;
    rga_stats.letterbox_x = 0;
    rga_stats.letterbox_y = 0;
    rga_stats.letterbox_width = width;
    rga_stats.letterbox_height = height;
    rga_stats.letterbox_scale = 1.0;
    rga_stats.output_fd = -1;
    rga_stats.owned_rgb.assign(rga_stats.rgb_size, 0);
    rga_stats.rgb = rga_stats.owned_rgb.data();
    return rga_stats.rgb != nullptr;
}

// 把 RKNN 输入内存暴露给 RGA 作为输出目标，减少一次 CPU 侧拷贝。
bool bind_rga_output_to_rknn_input(RknnRuntime &runtime, RgaStats &rga_stats) {
    if (!runtime.ready)
        return false;

    runtime.input_mem = rknn_create_mem(runtime.ctx, static_cast<uint32_t>(rga_stats.rgb_size));
    if (!runtime.input_mem || runtime.input_mem->fd < 0 || !runtime.input_mem->virt_addr) {
        std::cerr << "[rknn_error] create input io mem failed" << std::endl;
        return false;
    }

    runtime.input_mem_attr = runtime.input_attr;
    runtime.input_mem_attr.index = 0;
    runtime.input_mem_attr.type = runtime.input_attr.type;
    runtime.input_mem_attr.fmt = RKNN_TENSOR_NHWC;
    runtime.input_mem_attr.pass_through = 0;
    runtime.input_mem_attr.size = static_cast<uint32_t>(rga_stats.rgb_size);
    runtime.input_mem_attr.size_with_stride = static_cast<uint32_t>(rga_stats.rgb_size);
    runtime.input_mem_attr.w_stride = rga_stats.output_width;
    runtime.input_mem_attr.h_stride = rga_stats.output_height;

    int ret = rknn_set_io_mem(runtime.ctx, runtime.input_mem, &runtime.input_mem_attr);
    if (ret != RKNN_SUCC) {
        std::cerr << "[rknn_error] set input io mem failed ret=" << ret << std::endl;
        return false;
    }

    rga_stats.output_fd = runtime.input_mem->fd;
    rga_stats.rgb = static_cast<uint8_t *>(runtime.input_mem->virt_addr);
    runtime.input_mem_ready = true;

    std::cout << "[rknn] input_io_mem fd=" << runtime.input_mem->fd
              << " size=" << runtime.input_mem->size
              << " virt=" << runtime.input_mem->virt_addr << std::endl;
    return true;
}

// 对 RGA 已写好的 RGB 输入执行 RKNN 推理，并把输出转成原图坐标检测框。
bool run_rknn_on_rgb(RknnRuntime &runtime,
                     RgaStats &rga_stats,
                     RknnStats &rknn_stats,
                     int src_width,
                     int src_height,
                     std::vector<DetectBox> *detections) {
    if (!runtime.ready || !runtime.input_mem_ready || !rga_stats.rgb)
        return false;

    auto begin = std::chrono::steady_clock::now();
    int ret = rknn_run(runtime.ctx, nullptr);

    std::vector<rknn_output> outputs(runtime.io_num.n_output);
    if (ret == RKNN_SUCC) {
        for (uint32_t i = 0; i < runtime.io_num.n_output; ++i) {
            outputs[i].index = i;
            outputs[i].want_float = runtime.is_quant ? 0 : 1;
            outputs[i].is_prealloc = 0;
        }
        ret = rknn_outputs_get(runtime.ctx, runtime.io_num.n_output, outputs.data(), nullptr);
    }
    auto end = std::chrono::steady_clock::now();

    if (ret != RKNN_SUCC) {
        rknn_stats.errors++;
        std::cerr << "[rknn_error] run failed ret=" << ret << std::endl;
        return false;
    }

    if (detections)
        *detections = post_process_yolo11(runtime, outputs, rga_stats, src_width, src_height);

    rknn_outputs_release(runtime.ctx, runtime.io_num.n_output, outputs.data());
    rknn_stats.frames++;
    rknn_stats.total_ms += std::chrono::duration<double, std::milli>(end - begin).count();
    return true;
}

// 计算缩放区域：推理链路默认 letterbox，显示链路可直接拉伸到原尺寸。
bool update_letterbox_region(RgaStats &rga_stats, int width, int height) {
    if (!rga_stats.letterbox) {
        rga_stats.letterbox_x = 0;
        rga_stats.letterbox_y = 0;
        rga_stats.letterbox_width = rga_stats.output_width;
        rga_stats.letterbox_height = rga_stats.output_height;
        rga_stats.letterbox_scale = static_cast<double>(rga_stats.output_width) / static_cast<double>(width);
        return true;
    }

    double scale_w = static_cast<double>(rga_stats.output_width) / static_cast<double>(width);
    double scale_h = static_cast<double>(rga_stats.output_height) / static_cast<double>(height);
    double scale = scale_w < scale_h ? scale_w : scale_h;
    int resized_w = static_cast<int>(width * scale + 0.5);
    int resized_h = static_cast<int>(height * scale + 0.5);

    if (resized_w <= 0 || resized_h <= 0)
        return false;

    rga_stats.letterbox_width = resized_w;
    rga_stats.letterbox_height = resized_h;
    rga_stats.letterbox_x = (rga_stats.output_width - resized_w) / 2;
    rga_stats.letterbox_y = (rga_stats.output_height - resized_h) / 2;
    rga_stats.letterbox_scale = scale;
    return true;
}

void fill_letterbox_background(RgaStats &rga_stats) {
    if (!rga_stats.letterbox || !rga_stats.rgb)
        return;
    std::memset(rga_stats.rgb, 114, rga_stats.rgb_size);
}

// 单帧 RGA 处理：MPP 输出 NV12，RGA 负责缩放、转 RGB/BGR，并尽量优先使用 fd 输入。
bool run_rga_on_frame(MppFrame frame, RgaStats &rga_stats) {
    if (mpp_frame_get_fmt(frame) != MPP_FMT_YUV420SP)
        return false;

    MppBuffer buffer = mpp_frame_get_buffer(frame);
    if (!buffer)
        return false;

    int width = static_cast<int>(mpp_frame_get_width(frame));
    int height = static_cast<int>(mpp_frame_get_height(frame));
    int hor_stride = static_cast<int>(mpp_frame_get_hor_stride(frame));
    int ver_stride = static_cast<int>(mpp_frame_get_ver_stride(frame));

    if (width <= 0 || height <= 0 || hor_stride <= 0 || ver_stride <= 0)
        return false;

    if (!rga_stats.rgb && rga_stats.rga_output_format == RK_FORMAT_BGR_888 && !rga_stats.letterbox) {
        if (!init_display_output(rga_stats, width, height))
            return false;
    }

    if (!rga_stats.rgb)
        return false;

    if (!rga_stats.letterbox && rga_stats.rga_output_format == RK_FORMAT_BGR_888 &&
        (rga_stats.output_width != width || rga_stats.output_height != height)) {
        if (!init_display_output(rga_stats, width, height))
            return false;
    }

    if (!update_letterbox_region(rga_stats, width, height))
        return false;
    fill_letterbox_background(rga_stats);

    rga_buffer_t dst{};
    bool dst_is_fd = rga_stats.output_fd >= 0 && !rga_stats.letterbox;
    if (dst_is_fd) {
        dst = wrapbuffer_fd(rga_stats.output_fd,
                            rga_stats.output_width,
                            rga_stats.output_height,
                            rga_stats.rga_output_format);
    } else if (rga_stats.letterbox) {
        size_t dst_offset = (static_cast<size_t>(rga_stats.letterbox_y) * rga_stats.output_width + rga_stats.letterbox_x) * 3;
        dst = wrapbuffer_virtualaddr(rga_stats.rgb + dst_offset,
                                     rga_stats.letterbox_width,
                                     rga_stats.letterbox_height,
                                     rga_stats.rga_output_format,
                                     rga_stats.output_width,
                                     rga_stats.output_height - rga_stats.letterbox_y);
    } else {
        dst = wrapbuffer_virtualaddr(rga_stats.rgb,
                                     rga_stats.output_width,
                                     rga_stats.output_height,
                                     rga_stats.rga_output_format);
    }

    auto run_resize = [&](rga_buffer_t src) {
        auto begin = std::chrono::steady_clock::now();
        IM_STATUS status = imresize(src, dst);
        auto end = std::chrono::steady_clock::now();
        if (status == IM_STATUS_SUCCESS)
            rga_stats.total_ms += std::chrono::duration<double, std::milli>(end - begin).count();
        return status;
    };

    int src_fd = mpp_buffer_get_fd(buffer);
    if (src_fd >= 0 && rga_stats.bad_input_fds.count(src_fd) == 0) {
        rga_buffer_t src = wrapbuffer_fd(src_fd, width, height,
                                         RK_FORMAT_YCbCr_420_SP,
                                         hor_stride, ver_stride);
        IM_STATUS status = run_resize(src);
        if (status == IM_STATUS_SUCCESS) {
            rga_stats.fd_input_frames++;
            if (dst_is_fd)
                rga_stats.fd_output_frames++;
            else
                rga_stats.virtual_output_frames++;
            rga_stats.frames++;
            return true;
        }

        rga_stats.fd_input_failures++;
        rga_stats.bad_input_fds.insert(src_fd);
        std::cerr << "[rga_warn] fd input failed, blacklist fd=" << src_fd
                  << " and fallback to virtual address: "
                  << imStrError(status) << std::endl;
    }

    void *src_ptr = mpp_buffer_get_ptr(buffer);
    if (!src_ptr)
        return false;

    rga_buffer_t src = wrapbuffer_virtualaddr(src_ptr, width, height,
                                             RK_FORMAT_YCbCr_420_SP,
                                             hor_stride, ver_stride);
    IM_STATUS status = run_resize(src);
    if (status != IM_STATUS_SUCCESS) {
        rga_stats.errors++;
        std::cerr << "[rga_error] " << imStrError(status) << std::endl;
        return false;
    }

    rga_stats.virtual_input_frames++;
    if (dst_is_fd)
        rga_stats.fd_output_frames++;
    else
        rga_stats.virtual_output_frames++;
    rga_stats.frames++;
    return true;
}

// 显示链路：叠加最新检测框、性能信息，并处理窗口退出按键。
void show_frame(DisplayState &display, const RgaStats &rga_disp_stats, const DecodeStats &stats) {
    if (!display.enabled || !rga_disp_stats.rgb)
        return;

    const auto now = std::chrono::steady_clock::now();
    if (elapsed_sec(display.last_show, now) < 0.033)
        return;
    display.last_show = now;

    cv::Mat bgr(rga_disp_stats.output_height, rga_disp_stats.output_width, CV_8UC3, rga_disp_stats.rgb);

    std::vector<DetectBox> current_boxes;
    double current_rknn_ms = 0.0;
    {
        std::lock_guard<std::mutex> lock(g_result_mutex);
        current_boxes = g_latest_result.boxes;
        current_rknn_ms = g_latest_result.rknn_ms;
    }

    for (const auto &det : current_boxes) {
        cv::rectangle(bgr, det.rect, cv::Scalar(0, 0, 255), 2);
        const char *label = det.cls_id >= 0 && det.cls_id < kClassCount ? kClassLabels[det.cls_id] : "unknown";
        char text[96];
        std::snprintf(text, sizeof(text), "%s %.2f", label, det.score);
        int base_line = 0;
        cv::Size text_size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &base_line);
        int text_y = std::max(0, det.rect.y - text_size.height - 4);
        cv::rectangle(bgr,
                      cv::Rect(det.rect.x, text_y, std::min(text_size.width + 6, bgr.cols - det.rect.x), text_size.height + base_line + 6),
                      cv::Scalar(0, 0, 255),
                      cv::FILLED);
        cv::putText(bgr, text, cv::Point(det.rect.x + 3, text_y + text_size.height + 2),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
    }

    double total = elapsed_sec(stats.start, now);
    double fps = total > 0 ? static_cast<double>(stats.frames) / total : 0.0;

    char line1[160];
    std::snprintf(line1, sizeof(line1), "Video FPS %.1f  |  RKNN %.1f ms", fps, current_rknn_ms);

    cv::rectangle(bgr, cv::Rect(0, 0, rga_disp_stats.output_width, 40), cv::Scalar(0, 0, 0), cv::FILLED);
    cv::putText(bgr, line1, cv::Point(12, 28), cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(0, 255, 0), 2);

    cv::imshow("rtsp-mpp-rga-rknn", bgr);
    int key = cv::waitKey(1);
    if (key == 27 || key == 'q' || key == 'Q')
        g_running = false;
}

// 异步 RKNN 工作线程：主线程负责解码取帧，后台线程负责 RGA + RKNN，整体以低延迟为优先。
void start_async_worker(AsyncRknnWorker &worker,
                        RgaStats &rga_stats,
                        RknnRuntime &rknn_runtime,
                        RknnStats &rknn_stats) {
    worker.thread = std::thread([&]() {
        while (true) {
            MppFrame frame = nullptr;
            {
                std::unique_lock<std::mutex> lock(worker.mutex);
                worker.cv.wait(lock, [&]() { return worker.stop || worker.pending != nullptr; });
                if (worker.stop && !worker.pending)
                    break;
                frame = worker.pending;
                worker.pending = nullptr;
            }

            if (frame) {
                if (run_rga_on_frame(frame, rga_stats)) {
                    std::vector<DetectBox> detections;
                    run_rknn_on_rgb(rknn_runtime,
                                    rga_stats,
                                    rknn_stats,
                                    mpp_frame_get_width(frame),
                                    mpp_frame_get_height(frame),
                                    &detections);

                    double rknn_ms = rknn_stats.frames > 0 ? rknn_stats.total_ms / static_cast<double>(rknn_stats.frames) : 0.0;
                    {
                        std::lock_guard<std::mutex> res_lock(g_result_mutex);
                        g_latest_result.boxes = std::move(detections);
                        g_latest_result.rknn_ms = rknn_ms;
                    }
                }
                mpp_frame_deinit(&frame);
            }
        }
    });
}

void submit_async_frame(AsyncRknnWorker &worker, MppFrame frame) {
    std::lock_guard<std::mutex> lock(worker.mutex);
    if (worker.pending) {
        mpp_frame_deinit(&worker.pending);
        worker.dropped++;
    }
    worker.pending = frame;
    worker.cv.notify_one();
}

void stop_async_worker(AsyncRknnWorker &worker, DecodeStats &stats) {
    {
        std::lock_guard<std::mutex> lock(worker.mutex);
        worker.stop = true;
        stats.async_drop = worker.dropped;
    }
    worker.cv.notify_one();
    if (worker.thread.joinable())
        worker.thread.join();
}

void log_stats(DecodeStats &stats, const RgaStats &rga_stats, const RknnStats &rknn_stats) {
    auto now = std::chrono::steady_clock::now();
    double log_delta = elapsed_sec(stats.last_log, now);
    if (log_delta < 2.0)
        return;

    double total = elapsed_sec(stats.start, now);
    double fps = static_cast<double>(stats.frames - stats.last_frames) / log_delta;
    double rga_fps = static_cast<double>(rga_stats.frames - stats.last_rga_frames) / log_delta;
    double rga_avg_ms = rga_stats.frames > 0 ? rga_stats.total_ms / static_cast<double>(rga_stats.frames) : 0.0;
    double rknn_avg_ms = rknn_stats.frames > 0 ? rknn_stats.total_ms / static_cast<double>(rknn_stats.frames) : 0.0;

    std::cout << "[decode] time=" << total
              << "s fps=" << fps
              << " packets=" << stats.packets
              << " frames=" << stats.frames
              << " size=" << stats.width << "x" << stats.height
              << " stride=" << stats.hor_stride << "x" << stats.ver_stride
              << " fmt=" << format_name(stats.fmt)
              << " rga_fps=" << rga_fps
              << " rga_avg_ms=" << rga_avg_ms
              << " rga_out=" << rga_stats.output_width << "x" << rga_stats.output_height << " " << rga_format_name(rga_stats.rga_output_format)
              << " rga_fd_in=" << rga_stats.fd_input_frames
              << " rga_fd_out=" << rga_stats.fd_output_frames
              << " rga_virt_out=" << rga_stats.virtual_output_frames
              << " rga_fd_fail=" << rga_stats.fd_input_failures
              << " rga_bad_fd=" << rga_stats.bad_input_fds.size()
              << " rga_virt_in=" << rga_stats.virtual_input_frames
              << " rknn_frames=" << rknn_stats.frames
              << " rknn_avg_ms=" << rknn_avg_ms
              << " async_drop=" << stats.async_drop
              << " err=" << stats.errors
              << " discard=" << stats.discard
              << " rga_err=" << rga_stats.errors
              << " rknn_err=" << rknn_stats.errors
              << std::endl;

    stats.last_log = now;
    stats.last_frames = stats.frames;
    stats.last_rga_frames = rga_stats.frames;
}

// 从 MPP 解码器取出已完成帧，并根据运行模式分发到 RGA、RKNN、显示或异步线程。
void drain_frames(MppCtx ctx,
                  MppApi *mpi,
                  DecodeStats &stats,
                  RgaStats &rga_stats,
                  RgaStats *rga_disp_stats,
                  RknnRuntime &rknn_runtime,
                  RknnStats &rknn_stats,
                  DisplayState &display,
                  const RunOptions &options,
                  AsyncRknnWorker *async_worker,
                  bool final_drain = false) {
    int idle_rounds = 0;

    while (g_running || final_drain) {
        MppFrame frame = nullptr;
        MPP_RET ret = mpi->decode_get_frame(ctx, &frame);

        if (ret == MPP_ERR_TIMEOUT) {
            if (++idle_rounds > 20)
                break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }

        if (ret != MPP_OK) {
            stats.errors++;
            break;
        }

        if (!frame)
            break;

        idle_rounds = 0;

        if (mpp_frame_get_info_change(frame)) {
            stats.width = mpp_frame_get_width(frame);
            stats.height = mpp_frame_get_height(frame);
            stats.hor_stride = mpp_frame_get_hor_stride(frame);
            stats.ver_stride = mpp_frame_get_ver_stride(frame);
            stats.fmt = static_cast<uint32_t>(mpp_frame_get_fmt(frame));
            mpi->control(ctx, MPP_DEC_SET_INFO_CHANGE_READY, nullptr);
            std::cout << "[info_change] size=" << stats.width << "x" << stats.height
                      << " stride=" << stats.hor_stride << "x" << stats.ver_stride
                      << " fmt=" << format_name(stats.fmt) << "(" << stats.fmt << ")"
                      << std::endl;
            mpp_frame_deinit(&frame);
        } else {
            uint32_t err = mpp_frame_get_errinfo(frame);
            uint32_t drop = mpp_frame_get_discard(frame);
            stats.errors += err ? 1 : 0;
            stats.discard += drop ? 1 : 0;

            if (!err && !drop) {
                stats.frames++;
                stats.width = mpp_frame_get_width(frame);
                stats.height = mpp_frame_get_height(frame);
                stats.hor_stride = mpp_frame_get_hor_stride(frame);
                stats.ver_stride = mpp_frame_get_ver_stride(frame);
                stats.fmt = static_cast<uint32_t>(mpp_frame_get_fmt(frame));

                if (options.mode == RunMode::DecodeOnly) {
                    mpp_frame_deinit(&frame);
                } else if (options.mode == RunMode::AsyncRknn && async_worker) {
                    if (display.enabled && rga_disp_stats && run_rga_on_frame(frame, *rga_disp_stats))
                        show_frame(display, *rga_disp_stats, stats);
                    submit_async_frame(*async_worker, frame);
                    frame = nullptr;
                    stats.async_drop = async_worker->dropped;
                } else {
                    if (run_rga_on_frame(frame, rga_stats)) {
                        if (options.mode == RunMode::SyncRknn) {
                            std::vector<DetectBox> detections;
                            run_rknn_on_rgb(rknn_runtime,
                                            rga_stats,
                                            rknn_stats,
                                            mpp_frame_get_width(frame),
                                            mpp_frame_get_height(frame),
                                            &detections);
                            double rknn_ms = rknn_stats.frames > 0 ? rknn_stats.total_ms / static_cast<double>(rknn_stats.frames) : 0.0;
                            {
                                std::lock_guard<std::mutex> res_lock(g_result_mutex);
                                g_latest_result.boxes = std::move(detections);
                                g_latest_result.rknn_ms = rknn_ms;
                            }
                        }
                        show_frame(display, rga_stats, stats);
                    }
                    mpp_frame_deinit(&frame);
                }
            } else {
                mpp_frame_deinit(&frame);
            }
        }

        log_stats(stats, rga_stats, rknn_stats);

        if (!final_drain)
            break;
    }
}

// appsink 拉到的是 H264 码流数据，这里复制成 MPP packet 后送入硬解码器。
bool send_sample_to_mpp(GstSample *sample,
                        MppCtx ctx,
                        MppApi *mpi,
                        DecodeStats &stats,
                        RgaStats &rga_stats,
                        RgaStats *rga_disp_stats,
                        RknnRuntime &rknn_runtime,
                        RknnStats &rknn_stats,
                        DisplayState &display,
                        const RunOptions &options,
                        AsyncRknnWorker *async_worker) {
    GstBuffer *buffer = gst_sample_get_buffer(sample);
    if (!buffer)
        return false;

    GstMapInfo map{};
    if (!gst_buffer_map(buffer, &map, GST_MAP_READ))
        return false;

    MppPacket packet = nullptr;
    MppPacket src_packet = nullptr;
    MPP_RET ret = mpp_packet_init(&src_packet, map.data, map.size);
    if (ret == MPP_OK)
        ret = mpp_packet_copy_init(&packet, src_packet);
    if (src_packet)
        mpp_packet_deinit(&src_packet);
    if (ret != MPP_OK) {
        gst_buffer_unmap(buffer, &map);
        stats.errors++;
        return false;
    }

    bool ok = false;
    for (int i = 0; i < 50 && g_running; ++i) {
        ret = mpi->decode_put_packet(ctx, packet);
        if (ret == MPP_OK) {
            ok = true;
            stats.packets++;
            break;
        }
        drain_frames(ctx, mpi, stats, rga_stats, rga_disp_stats, rknn_runtime, rknn_stats, display, options, async_worker);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    mpp_packet_deinit(&packet);
    gst_buffer_unmap(buffer, &map);

    if (!ok)
        stats.errors++;

    drain_frames(ctx, mpi, stats, rga_stats, rga_disp_stats, rknn_runtime, rknn_stats, display, options, async_worker);
    return ok;
}

// GStreamer 管线只负责 RTSP 拉流和 H264 depay/parse，真正解码交给 Rockchip MPP。
std::string build_pipeline(const std::string &url) {
    return "rtspsrc location=\"" + url +
           "\" protocols=tcp latency=100 name=src "
           "src. ! application/x-rtp,media=video,encoding-name=H264 "
           "! rtph264depay "
           "! h264parse config-interval=-1 "
           "! video/x-h264,stream-format=byte-stream,alignment=au "
           "! appsink name=sink emit-signals=false sync=false max-buffers=64 drop=false";
}

bool needs_rga(RunMode mode) {
    return mode != RunMode::DecodeOnly;
}

bool needs_rknn(RunMode mode) {
    return mode == RunMode::SyncRknn || mode == RunMode::AsyncRknn;
}

}  // namespace

int main(int argc, char **argv) {
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    // 命令行格式：程序 [rtsp_url] [run_seconds] [model_path] [--show] [--decode-only|--rga-only|--sync|--async]
    std::string url = "rtsp://admin:admin@192.168.1.14/live/chn=0";
    int run_seconds = 20;
    std::string model_path = kDefaultModelPath;
    RunOptions options;
    DisplayState display;

    int positional = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--show") == 0) {
            options.show = true;
            display.enabled = true;
        } else if (std::strcmp(argv[i], "--decode-only") == 0) {
            options.mode = RunMode::DecodeOnly;
        } else if (std::strcmp(argv[i], "--rga-only") == 0) {
            options.mode = RunMode::RgaOnly;
        } else if (std::strcmp(argv[i], "--sync") == 0) {
            options.mode = RunMode::SyncRknn;
        } else if (std::strcmp(argv[i], "--async") == 0) {
            options.mode = RunMode::AsyncRknn;
        } else if (positional == 0) {
            url = argv[i];
            positional++;
        } else if (positional == 1) {
            run_seconds = std::atoi(argv[i]);
            positional++;
        } else if (positional == 2) {
            model_path = argv[i];
            positional++;
        }
    }

    gst_init(&argc, &argv);

    MppCtx ctx = nullptr;
    MppApi *mpi = nullptr;
    MPP_RET ret = mpp_create(&ctx, &mpi);
    if (ret != MPP_OK) {
        std::cerr << "mpp_create failed ret=" << ret << std::endl;
        return 1;
    }

    ret = mpp_init(ctx, MPP_CTX_DEC, MPP_VIDEO_CodingAVC);
    if (ret != MPP_OK) {
        std::cerr << "mpp_init H264 decoder failed ret=" << ret << std::endl;
        mpp_destroy(ctx);
        return 1;
    }

    GError *error = nullptr;
    std::string pipeline_desc = build_pipeline(url);
    GstElement *pipeline = gst_parse_launch(pipeline_desc.c_str(), &error);
    if (!pipeline) {
        std::cerr << "gst_parse_launch failed: " << (error ? error->message : "unknown") << std::endl;
        if (error)
            g_error_free(error);
        mpp_destroy(ctx);
        return 1;
    }

    GstElement *sink = gst_bin_get_by_name(GST_BIN(pipeline), "sink");
    if (!sink) {
        std::cerr << "appsink not found" << std::endl;
        gst_object_unref(pipeline);
        mpp_destroy(ctx);
        return 1;
    }

    DecodeStats stats;
    RgaStats rga_stats;
    RgaStats rga_disp_stats;
    RgaStats *rga_disp_stats_ptr = nullptr;
    RknnRuntime rknn_runtime;
    RknnStats rknn_stats;
    AsyncRknnWorker async_worker;
    AsyncRknnWorker *async_worker_ptr = nullptr;

    if (needs_rknn(options.mode)) {
        rga_stats.letterbox = true;
        if (!init_rknn(model_path, rknn_runtime) || !bind_rga_output_to_rknn_input(rknn_runtime, rga_stats)) {
            gst_object_unref(sink);
            gst_object_unref(pipeline);
            if (rknn_runtime.ctx)
                rknn_destroy(rknn_runtime.ctx);
            mpp_destroy(ctx);
            return 1;
        }
    } else if (needs_rga(options.mode)) {
        if (!init_rga_cpu_output(rga_stats)) {
            std::cerr << "[rga_error] create cpu output buffer failed" << std::endl;
            gst_object_unref(sink);
            gst_object_unref(pipeline);
            mpp_destroy(ctx);
            return 1;
        }
    }

    if (options.mode == RunMode::AsyncRknn && display.enabled) {
        if (!init_rga_cpu_output(rga_disp_stats)) {
            std::cerr << "[rga_error] create display output buffer failed" << std::endl;
            gst_object_unref(sink);
            gst_object_unref(pipeline);
            if (rknn_runtime.ctx && rknn_runtime.input_mem)
                rknn_destroy_mem(rknn_runtime.ctx, rknn_runtime.input_mem);
            if (rknn_runtime.ctx)
                rknn_destroy(rknn_runtime.ctx);
            mpp_destroy(ctx);
            return 1;
        }
        rga_disp_stats_ptr = &rga_disp_stats;
    }

    std::cout << "[start] url=" << url << " codec=H264 run_seconds=" << run_seconds
              << " mode=" << mode_name(options.mode)
              << " model=" << (needs_rknn(options.mode) ? model_path : "disabled")
              << " show=" << (display.enabled ? "on" : "off") << std::endl;

    if (display.enabled)
        cv::namedWindow("rtsp-mpp-rga-rknn", cv::WINDOW_NORMAL);

    if (options.mode == RunMode::AsyncRknn) {
        start_async_worker(async_worker, rga_stats, rknn_runtime, rknn_stats);
        async_worker_ptr = &async_worker;
    }

    gst_element_set_state(pipeline, GST_STATE_PLAYING);
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(run_seconds);

    // 主循环：按超时时间从 appsink 取样本，送 MPP 后尽快排空可用解码帧。
    while (g_running && std::chrono::steady_clock::now() < deadline) {
        GstSample *sample = gst_app_sink_try_pull_sample(GST_APP_SINK(sink), GST_SECOND);
        if (!sample) {
            GstBus *bus = gst_element_get_bus(pipeline);
            GstMessage *msg = gst_bus_pop_filtered(bus, static_cast<GstMessageType>(GST_MESSAGE_ERROR | GST_MESSAGE_EOS));
            gst_object_unref(bus);

            if (msg) {
                if (GST_MESSAGE_TYPE(msg) == GST_MESSAGE_ERROR) {
                    GError *err = nullptr;
                    gchar *debug = nullptr;
                    gst_message_parse_error(msg, &err, &debug);
                    std::cerr << "[gst_error] " << (err ? err->message : "unknown") << std::endl;
                    if (debug)
                        std::cerr << "[gst_debug] " << debug << std::endl;
                    if (err)
                        g_error_free(err);
                    if (debug)
                        g_free(debug);
                } else {
                    std::cerr << "[gst_eos] stream ended" << std::endl;
                }
                gst_message_unref(msg);
                break;
            }
            continue;
        }

        send_sample_to_mpp(sample, ctx, mpi, stats, rga_stats, rga_disp_stats_ptr, rknn_runtime, rknn_stats, display, options, async_worker_ptr);
        gst_sample_unref(sample);
    }

    drain_frames(ctx, mpi, stats, rga_stats, rga_disp_stats_ptr, rknn_runtime, rknn_stats, display, options, async_worker_ptr, true);

    if (async_worker_ptr)
        stop_async_worker(*async_worker_ptr, stats);

    auto end = std::chrono::steady_clock::now();
    double total = elapsed_sec(stats.start, end);
    double avg_fps = total > 0 ? static_cast<double>(stats.frames) / total : 0.0;
    double rga_avg_fps = total > 0 ? static_cast<double>(rga_stats.frames) / total : 0.0;
    double rga_avg_ms = rga_stats.frames > 0 ? rga_stats.total_ms / static_cast<double>(rga_stats.frames) : 0.0;
    double rknn_avg_fps = total > 0 ? static_cast<double>(rknn_stats.frames) / total : 0.0;
    double rknn_avg_ms = rknn_stats.frames > 0 ? rknn_stats.total_ms / static_cast<double>(rknn_stats.frames) : 0.0;

    std::cout << "[result] run=" << total
              << "s mode=" << mode_name(options.mode)
              << " packets=" << stats.packets
              << " frames=" << stats.frames
              << " avg_fps=" << avg_fps
              << " size=" << stats.width << "x" << stats.height
              << " stride=" << stats.hor_stride << "x" << stats.ver_stride
              << " fmt=" << format_name(stats.fmt)
              << " rga_frames=" << rga_stats.frames
              << " rga_avg_fps=" << rga_avg_fps
              << " rga_avg_ms=" << rga_avg_ms
              << " rga_out=" << rga_stats.output_width << "x" << rga_stats.output_height << " " << rga_format_name(rga_stats.rga_output_format)
              << " rga_fd_in=" << rga_stats.fd_input_frames
              << " rga_fd_out=" << rga_stats.fd_output_frames
              << " rga_virt_out=" << rga_stats.virtual_output_frames
              << " rga_fd_fail=" << rga_stats.fd_input_failures
              << " rga_bad_fd=" << rga_stats.bad_input_fds.size()
              << " rga_virt_in=" << rga_stats.virtual_input_frames
              << " rknn_frames=" << rknn_stats.frames
              << " rknn_avg_fps=" << rknn_avg_fps
              << " rknn_avg_ms=" << rknn_avg_ms
              << " async_drop=" << stats.async_drop
              << " err=" << stats.errors
              << " discard=" << stats.discard
              << " rga_err=" << rga_stats.errors
              << " rknn_err=" << rknn_stats.errors
              << std::endl;

    std::cout << "[cleanup] stop pipeline" << std::endl;
    if (display.enabled)
        cv::destroyAllWindows();
    gst_element_set_state(pipeline, GST_STATE_NULL);
    std::cout << "[cleanup] unref sink" << std::endl;
    gst_object_unref(sink);
    std::cout << "[cleanup] unref pipeline" << std::endl;
    gst_object_unref(pipeline);
    std::cout << "[cleanup] reset mpp" << std::endl;
    if (mpi)
        mpi->reset(ctx);
    std::cout << "[cleanup] destroy rknn" << std::endl;
    if (rknn_runtime.ctx && rknn_runtime.input_mem)
        rknn_destroy_mem(rknn_runtime.ctx, rknn_runtime.input_mem);
    if (rknn_runtime.ctx)
        rknn_destroy(rknn_runtime.ctx);
    std::cout << "[cleanup] destroy mpp" << std::endl;
    mpp_destroy(ctx);
    std::cout << "[cleanup] done" << std::endl;

    return 0;
}