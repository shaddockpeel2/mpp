#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>
#include "rknn_api.h"

namespace {

constexpr const char *kDefaultModel = "/home/linaro/mpp/models/mask/yolov8_mask.rknn";
constexpr const char *kDefaultOutput = "/home/linaro/mpp/demo/result.jpg";

std::vector<std::string> g_labels = {
    "com mascara",
    "sem mascara",
    "utilizacao incorreta",
};

float g_box_threshold = 0.5f;
float g_nms_threshold = 0.45f;
int g_max_detections = 128;

struct LetterboxInfo {
    int pad_x = 0;
    int pad_y = 0;
    int resized_w = 0;
    int resized_h = 0;
    float scale = 1.0f;
};

struct Detection {
    cv::Rect box;
    int cls_id = 0;
    float score = 0.0f;
};

struct RawDetection {
    cv::Rect2f box;
    int cls_id = 0;
    float score = 0.0f;
};

std::vector<uint8_t> read_binary_file(const std::string &path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        return {};
    }
    std::streamsize size = file.tellg();
    if (size <= 0) {
        return {};
    }
    std::vector<uint8_t> data(static_cast<size_t>(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char *>(data.data()), size)) {
        return {};
    }
    return data;
}

int clamp_int(float value, int min_value, int max_value) {
    if (value < static_cast<float>(min_value)) {
        return min_value;
    }
    if (value > static_cast<float>(max_value)) {
        return max_value;
    }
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

float dequant_i8_to_f32(int8_t value, int32_t zp, float scale) {
    return (static_cast<float>(value) - static_cast<float>(zp)) * scale;
}

int tensor_dim(const rknn_tensor_attr &attr, uint32_t index, int fallback = 1) {
    return index < attr.n_dims ? static_cast<int>(attr.dims[index]) : fallback;
}

int tensor_channels(const rknn_tensor_attr &attr) {
    return tensor_dim(attr, 1, 1);
}

bool is_same_grid(const rknn_tensor_attr &a, const rknn_tensor_attr &b) {
    return tensor_dim(a, 2, 1) == tensor_dim(b, 2, 1) && tensor_dim(a, 3, 1) == tensor_dim(b, 3, 1);
}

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
        for (int i = 0; i < dfl_len; ++i) {
            acc_sum += exp_values[i] / exp_sum * static_cast<float>(i);
        }
        box[b] = acc_sum;
    }
}

cv::Mat letterbox_rgb(const cv::Mat &bgr, int model_w, int model_h, LetterboxInfo &info) {
    info.scale = std::min(static_cast<float>(model_w) / static_cast<float>(bgr.cols),
                          static_cast<float>(model_h) / static_cast<float>(bgr.rows));
    info.resized_w = std::max(1, static_cast<int>(std::round(static_cast<float>(bgr.cols) * info.scale)));
    info.resized_h = std::max(1, static_cast<int>(std::round(static_cast<float>(bgr.rows) * info.scale)));
    info.pad_x = (model_w - info.resized_w) / 2;
    info.pad_y = (model_h - info.resized_h) / 2;

    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(info.resized_w, info.resized_h));

    cv::Mat canvas(model_h, model_w, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(canvas(cv::Rect(info.pad_x, info.pad_y, info.resized_w, info.resized_h)));

    cv::Mat rgb;
    cv::cvtColor(canvas, rgb, cv::COLOR_BGR2RGB);
    return rgb;
}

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
                if (score_sum < g_box_threshold) {
                    continue;
                }
            }

            int cls_id = -1;
            float best_score = 0.0f;
            for (int c = 0; c < class_count; ++c) {
                float score = dequant_i8_to_f32(score_tensor[base + c * grid_len], score_attr.zp, score_attr.scale);
                if (score > g_box_threshold && score > best_score) {
                    best_score = score;
                    cls_id = c;
                }
            }
            if (cls_id < 0) {
                continue;
            }

            std::vector<float> before_dfl(static_cast<size_t>(dfl_len) * 4);
            for (int k = 0; k < dfl_len * 4; ++k) {
                before_dfl[k] = dequant_i8_to_f32(box_tensor[base + k * grid_len], box_attr.zp, box_attr.scale);
            }

            float box[4];
            compute_dfl(before_dfl.data(), dfl_len, box);
            float x1 = (-box[0] + static_cast<float>(x) + 0.5f) * stride;
            float y1 = (-box[1] + static_cast<float>(y) + 0.5f) * stride;
            float x2 = (box[2] + static_cast<float>(x) + 0.5f) * stride;
            float y2 = (box[3] + static_cast<float>(y) + 0.5f) * stride;
            if (x2 > x1 && y2 > y1) {
                detections.push_back({cv::Rect2f(x1, y1, x2 - x1, y2 - y1), cls_id, best_score});
            }
        }
    }
}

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
            if (score_sum_tensor && score_sum_tensor[base] < g_box_threshold) {
                continue;
            }

            int cls_id = -1;
            float best_score = 0.0f;
            for (int c = 0; c < class_count; ++c) {
                float score = score_tensor[base + c * grid_len];
                if (score > g_box_threshold && score > best_score) {
                    best_score = score;
                    cls_id = c;
                }
            }
            if (cls_id < 0) {
                continue;
            }

            std::vector<float> before_dfl(static_cast<size_t>(dfl_len) * 4);
            for (int k = 0; k < dfl_len * 4; ++k) {
                before_dfl[k] = box_tensor[base + k * grid_len];
            }

            float box[4];
            compute_dfl(before_dfl.data(), dfl_len, box);
            float x1 = (-box[0] + static_cast<float>(x) + 0.5f) * stride;
            float y1 = (-box[1] + static_cast<float>(y) + 0.5f) * stride;
            float x2 = (box[2] + static_cast<float>(x) + 0.5f) * stride;
            float y2 = (box[3] + static_cast<float>(y) + 0.5f) * stride;
            if (x2 > x1 && y2 > y1) {
                detections.push_back({cv::Rect2f(x1, y1, x2 - x1, y2 - y1), cls_id, best_score});
            }
        }
    }
}

std::vector<Detection> post_process_yolov8(const std::vector<rknn_output> &outputs,
                                           const std::vector<rknn_tensor_attr> &output_attrs,
                                           bool is_quant,
                                           int model_h,
                                           const LetterboxInfo &letterbox,
                                           int src_w,
                                           int src_h) {
    std::vector<Detection> result;
    if (outputs.size() < 9 || output_attrs.empty()) {
        return result;
    }

    int dfl_len = tensor_dim(output_attrs[0], 1, 64) / 4;
    if (dfl_len <= 0) {
        return result;
    }

    int class_count = static_cast<int>(g_labels.size());
    std::vector<RawDetection> detections;
    detections.reserve(256);

    for (int i = 0; i < 3; ++i) {
        int start_idx = i * 3;
        int box_idx = -1;
        int score_idx = -1;
        int score_sum_idx = -1;
        for (int j = start_idx; j < start_idx + 3; ++j) {
            int channels = tensor_channels(output_attrs[j]);
            if (channels % 4 == 0 && channels >= 16) {
                box_idx = j;
            } else if (channels == class_count) {
                score_idx = j;
            } else if (channels == 1) {
                score_sum_idx = j;
            }
        }
        if (box_idx < 0 || score_idx < 0) {
            continue;
        }

        const auto &box_attr = output_attrs[box_idx];
        const auto &score_attr = output_attrs[score_idx];
        if (!is_same_grid(box_attr, score_attr)) {
            continue;
        }

        int grid_h = tensor_dim(box_attr, 2, 1);
        int grid_w = tensor_dim(box_attr, 3, 1);
        int branch_class_count = tensor_dim(score_attr, 1, class_count);
        int stride = model_h / grid_h;

        const void *score_sum = nullptr;
        const rknn_tensor_attr *score_sum_attr = nullptr;
        if (score_sum_idx >= 0 && is_same_grid(box_attr, output_attrs[score_sum_idx])) {
            score_sum = outputs[score_sum_idx].buf;
            score_sum_attr = &output_attrs[score_sum_idx];
        }

        if (is_quant) {
            process_yolo_branch_i8(static_cast<const int8_t *>(outputs[box_idx].buf), box_attr,
                                   static_cast<const int8_t *>(outputs[score_idx].buf), score_attr,
                                   static_cast<const int8_t *>(score_sum), score_sum_attr,
                                   grid_h, grid_w, stride, dfl_len, branch_class_count, detections);
        } else {
            process_yolo_branch_fp32(static_cast<const float *>(outputs[box_idx].buf),
                                     static_cast<const float *>(outputs[score_idx].buf),
                                     static_cast<const float *>(score_sum),
                                     grid_h, grid_w, stride, dfl_len, branch_class_count, detections);
        }
    }

    std::sort(detections.begin(), detections.end(), [](const RawDetection &a, const RawDetection &b) {
        return a.score > b.score;
    });

    std::vector<RawDetection> kept;
    kept.reserve(std::min(static_cast<size_t>(g_max_detections), detections.size()));
    for (const auto &det : detections) {
        bool suppressed = false;
        for (const auto &chosen : kept) {
            if (det.cls_id == chosen.cls_id && box_iou(det.box, chosen.box) > g_nms_threshold) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            kept.push_back(det);
            if (kept.size() >= static_cast<size_t>(g_max_detections)) {
                break;
            }
        }
    }

    for (const auto &det : kept) {
        float model_x1 = det.box.x;
        float model_y1 = det.box.y;
        float model_x2 = det.box.x + det.box.width;
        float model_y2 = det.box.y + det.box.height;

        int x1 = clamp_int((model_x1 - letterbox.pad_x) / letterbox.scale, 0, src_w - 1);
        int y1 = clamp_int((model_y1 - letterbox.pad_y) / letterbox.scale, 0, src_h - 1);
        int x2 = clamp_int((model_x2 - letterbox.pad_x) / letterbox.scale, 0, src_w - 1);
        int y2 = clamp_int((model_y2 - letterbox.pad_y) / letterbox.scale, 0, src_h - 1);
        if (x2 > x1 && y2 > y1) {
            result.push_back({cv::Rect(x1, y1, x2 - x1, y2 - y1), det.cls_id, det.score});
        }
    }

    return result;
}

void draw_detections(cv::Mat &image, const std::vector<Detection> &detections) {
    for (const auto &det : detections) {
        cv::Scalar color;
        if (det.cls_id == 0) {
            color = cv::Scalar(0, 180, 0);
        } else if (det.cls_id == 1) {
            color = cv::Scalar(0, 0, 220);
        } else {
            color = cv::Scalar(0, 165, 255);
        }

        cv::rectangle(image, det.box, color, 2);
        std::string name = det.cls_id >= 0 && det.cls_id < static_cast<int>(g_labels.size()) ? g_labels[det.cls_id] : std::to_string(det.cls_id);
        std::string text = name + " " + cv::format("%.2f", det.score);
        int baseline = 0;
        cv::Size text_size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.55, 1, &baseline);
        int top = std::max(0, det.box.y - text_size.height - baseline - 4);
        cv::rectangle(image,
                      cv::Rect(det.box.x, top, std::min(text_size.width + 8, image.cols - det.box.x), text_size.height + baseline + 4),
                      color,
                      cv::FILLED);
        cv::putText(image, text, cv::Point(det.box.x + 4, top + text_size.height + 1), cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 255, 255), 1);
    }
}

void print_usage(const char *prog) {
    std::cout << "Usage: " << prog << " --image <test.jpg> [options]\n"
              << "Options:\n"
              << "  --image <path>          测试图片路径，必填\n"
              << "  --model <path>          RKNN 模型路径，默认 " << kDefaultModel << "\n"
              << "  --output <path>         标注结果图片，默认 " << kDefaultOutput << "\n"
              << "  --box-threshold <float> 检测置信度阈值，默认 0.5\n"
              << "  --nms-threshold <float> NMS 阈值，默认 0.45\n"
              << "  --max-detections <n>    最大输出框数量，默认 128\n"
              << "  --help                  显示帮助\n";
}

bool parse_float(const char *name, const char *value, float &out) {
    char *end = nullptr;
    float parsed = std::strtof(value, &end);
    if (!end || *end != '\0') {
        std::cerr << "[args_error] invalid " << name << "=" << value << std::endl;
        return false;
    }
    out = parsed;
    return true;
}

bool parse_int(const char *name, const char *value, int &out) {
    char *end = nullptr;
    long parsed = std::strtol(value, &end, 10);
    if (!end || *end != '\0') {
        std::cerr << "[args_error] invalid " << name << "=" << value << std::endl;
        return false;
    }
    out = static_cast<int>(parsed);
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    std::string image_path;
    std::string model_path = kDefaultModel;
    std::string output_path = kDefaultOutput;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_value = [&](const char *name) -> const char * {
            if (i + 1 >= argc) {
                std::cerr << "[args_error] missing value for " << name << std::endl;
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--image") {
            const char *value = need_value("--image");
            if (!value) return 1;
            image_path = value;
        } else if (arg == "--model") {
            const char *value = need_value("--model");
            if (!value) return 1;
            model_path = value;
        } else if (arg == "--output") {
            const char *value = need_value("--output");
            if (!value) return 1;
            output_path = value;
        } else if (arg == "--box-threshold") {
            const char *value = need_value("--box-threshold");
            if (!value || !parse_float("box-threshold", value, g_box_threshold)) return 1;
        } else if (arg == "--nms-threshold") {
            const char *value = need_value("--nms-threshold");
            if (!value || !parse_float("nms-threshold", value, g_nms_threshold)) return 1;
        } else if (arg == "--max-detections") {
            const char *value = need_value("--max-detections");
            if (!value || !parse_int("max-detections", value, g_max_detections)) return 1;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "[args_error] unknown option: " << arg << std::endl;
            print_usage(argv[0]);
            return 1;
        }
    }

    if (image_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    cv::Mat image = cv::imread(image_path, cv::IMREAD_COLOR);
    if (image.empty()) {
        std::cerr << "[image_error] read failed: " << image_path << std::endl;
        return 1;
    }

    std::vector<uint8_t> model = read_binary_file(model_path);
    if (model.empty()) {
        std::cerr << "[rknn_error] read model failed: " << model_path << std::endl;
        return 1;
    }

    rknn_context ctx = 0;
    int ret = rknn_init(&ctx, model.data(), static_cast<uint32_t>(model.size()), 0, nullptr);
    if (ret != RKNN_SUCC) {
        std::cerr << "[rknn_error] rknn_init failed ret=" << ret << std::endl;
        return 1;
    }

    rknn_input_output_num io_num{};
    ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC) {
        std::cerr << "[rknn_error] query io num failed ret=" << ret << std::endl;
        rknn_destroy(ctx);
        return 1;
    }

    rknn_tensor_attr input_attr{};
    input_attr.index = 0;
    ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &input_attr, sizeof(input_attr));
    if (ret != RKNN_SUCC) {
        std::cerr << "[rknn_error] query input attr failed ret=" << ret << std::endl;
        rknn_destroy(ctx);
        return 1;
    }

    int model_c = 3;
    int model_h = 640;
    int model_w = 640;
    if (input_attr.fmt == RKNN_TENSOR_NCHW) {
        model_c = input_attr.dims[1];
        model_h = input_attr.dims[2];
        model_w = input_attr.dims[3];
    } else {
        model_h = input_attr.dims[1];
        model_w = input_attr.dims[2];
        model_c = input_attr.dims[3];
    }

    std::vector<rknn_tensor_attr> output_attrs(io_num.n_output);
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
        output_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &output_attrs[i], sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            std::cerr << "[rknn_error] query output attr failed index=" << i << " ret=" << ret << std::endl;
            rknn_destroy(ctx);
            return 1;
        }
    }

    bool is_quant = !output_attrs.empty() &&
                    output_attrs[0].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC &&
                    output_attrs[0].type == RKNN_TENSOR_INT8;

    std::cout << "[model] path=" << model_path
              << " input=" << model_w << "x" << model_h << "x" << model_c
              << " outputs=" << io_num.n_output
              << " quant=" << (is_quant ? "int8" : "float")
              << " classes=0:com mascara,1:sem mascara,2:utilizacao incorreta"
              << std::endl;

    LetterboxInfo letterbox;
    cv::Mat input_rgb = letterbox_rgb(image, model_w, model_h, letterbox);
    if (!input_rgb.isContinuous()) {
        input_rgb = input_rgb.clone();
    }

    rknn_input input{};
    input.index = 0;
    input.type = RKNN_TENSOR_UINT8;
    input.size = static_cast<uint32_t>(model_w * model_h * model_c);
    input.fmt = RKNN_TENSOR_NHWC;
    input.buf = input_rgb.data;
    input.pass_through = 0;

    ret = rknn_inputs_set(ctx, 1, &input);
    if (ret != RKNN_SUCC) {
        std::cerr << "[rknn_error] inputs_set failed ret=" << ret << std::endl;
        rknn_destroy(ctx);
        return 1;
    }

    auto run_begin = std::chrono::steady_clock::now();
    ret = rknn_run(ctx, nullptr);
    auto run_end = std::chrono::steady_clock::now();
    if (ret != RKNN_SUCC) {
        std::cerr << "[rknn_error] run failed ret=" << ret << std::endl;
        rknn_destroy(ctx);
        return 1;
    }

    std::vector<rknn_output> outputs(io_num.n_output);
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
        outputs[i].index = i;
        outputs[i].want_float = is_quant ? 0 : 1;
        outputs[i].is_prealloc = 0;
    }

    auto get_begin = std::chrono::steady_clock::now();
    ret = rknn_outputs_get(ctx, io_num.n_output, outputs.data(), nullptr);
    auto get_end = std::chrono::steady_clock::now();
    if (ret != RKNN_SUCC) {
        std::cerr << "[rknn_error] outputs_get failed ret=" << ret << std::endl;
        rknn_destroy(ctx);
        return 1;
    }

    auto post_begin = std::chrono::steady_clock::now();
    std::vector<Detection> detections = post_process_yolov8(outputs, output_attrs, is_quant, model_h, letterbox, image.cols, image.rows);
    auto post_end = std::chrono::steady_clock::now();

    rknn_outputs_release(ctx, io_num.n_output, outputs.data());
    rknn_destroy(ctx);

    std::sort(detections.begin(), detections.end(), [](const Detection &a, const Detection &b) {
        return a.score > b.score;
    });

    double run_ms = std::chrono::duration<double, std::milli>(run_end - run_begin).count();
    double get_ms = std::chrono::duration<double, std::milli>(get_end - get_begin).count();
    double post_ms = std::chrono::duration<double, std::milli>(post_end - post_begin).count();

    std::cout << "[image] path=" << image_path
              << " src=" << image.cols << "x" << image.rows
              << " resized=" << letterbox.resized_w << "x" << letterbox.resized_h
              << " pad=" << letterbox.pad_x << "," << letterbox.pad_y
              << " scale=" << letterbox.scale
              << std::endl;
    std::cout << "[result] detections=" << detections.size()
              << " rknn_run_ms=" << run_ms
              << " outputs_get_ms=" << get_ms
              << " postprocess_ms=" << post_ms
              << " threshold=" << g_box_threshold
              << std::endl;

    for (size_t i = 0; i < detections.size(); ++i) {
        const auto &d = detections[i];
        std::string label = d.cls_id >= 0 && d.cls_id < static_cast<int>(g_labels.size()) ? g_labels[d.cls_id] : std::to_string(d.cls_id);
        std::cout << "[det] index=" << i
                  << " cls=" << d.cls_id
                  << " label=" << label
                  << " score=" << d.score
                  << " box=" << d.box.x << "," << d.box.y << "," << d.box.width << "," << d.box.height
                  << std::endl;
    }

    cv::Mat annotated = image.clone();
    draw_detections(annotated, detections);
    if (!cv::imwrite(output_path, annotated)) {
        std::cerr << "[image_error] write failed: " << output_path << std::endl;
        return 1;
    }
    std::cout << "[output] " << output_path << std::endl;
    return 0;
}