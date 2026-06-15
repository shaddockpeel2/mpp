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
                if (score_sum < g_box_threshold)
                    continue;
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
            if (score_sum_tensor && score_sum_tensor[base] < g_box_threshold)
                continue;

            int cls_id = -1;
            float best_score = 0.0f;
            for (int c = 0; c < class_count; ++c) {
                float score = score_tensor[base + c * grid_len];
                if (score > g_box_threshold && score > best_score) {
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
        int branch_class_count = tensor_dim(score_attr, 1, class_count());
        if (grid_h <= 0 || grid_w <= 0 || branch_class_count <= 0)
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
            if (kept.size() >= static_cast<size_t>(g_max_detections))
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
