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

