// 显示链路：叠加检测框、性能信息，并处理窗口退出按键。
bool should_show_frame(DisplayState &display) {
    if (!display.enabled)
        return false;

    const auto now = std::chrono::steady_clock::now();
    if (elapsed_sec(display.last_show, now) < 0.033)
        return false;
    display.last_show = now;
    return true;
}

void draw_display_overlay(cv::Mat &bgr,
                          const std::vector<DetectBox> &boxes,
                          double rknn_ms,
                          const DecodeStats &stats) {
    for (const auto &det : boxes) {
        cv::rectangle(bgr, det.rect, cv::Scalar(0, 0, 255), 2);
        const char *label = det.cls_id >= 0 && det.cls_id < class_count() ? g_class_labels[det.cls_id].c_str() : "unknown";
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

    const auto now = std::chrono::steady_clock::now();
    double total = elapsed_sec(stats.start, now);
    double fps = total > 0 ? static_cast<double>(stats.frames) / total : 0.0;

    char line1[160];
    std::snprintf(line1, sizeof(line1), "Video FPS %.1f  |  RKNN %.1f ms", fps, rknn_ms);

    cv::rectangle(bgr, cv::Rect(0, 0, bgr.cols, 40), cv::Scalar(0, 0, 0), cv::FILLED);
    cv::putText(bgr, line1, cv::Point(12, 28), cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(0, 255, 0), 2);
}

void present_display_mat(cv::Mat &bgr) {
    cv::imshow("rtsp-mpp-rga-rknn", bgr);
    int key = cv::waitKey(1);
    if (key == 27 || key == 'q' || key == 'Q')
        g_running = false;
}

void show_aligned_frame(DisplayState &display,
                        DisplayFrameBuffer &frame,
                        const std::vector<DetectBox> &boxes,
                        double rknn_ms,
                        const DecodeStats &stats) {
    if (!should_show_frame(display) || frame.bgr.empty())
        return;

    cv::Mat bgr(frame.height, frame.width, CV_8UC3, frame.bgr.data());
    draw_display_overlay(bgr, boxes, rknn_ms, stats);
    present_display_mat(bgr);
}

void show_frame(DisplayState &display, const RgaStats &rga_disp_stats, const DecodeStats &stats) {
    if (!display.enabled || !rga_disp_stats.rgb || !should_show_frame(display))
        return;

    cv::Mat bgr(rga_disp_stats.output_height, rga_disp_stats.output_width, CV_8UC3, rga_disp_stats.rgb);

    std::vector<DetectBox> current_boxes;
    double current_rknn_ms = 0.0;
    {
        std::lock_guard<std::mutex> lock(g_result_mutex);
        current_boxes = g_latest_result.boxes;
        current_rknn_ms = g_latest_result.rknn_ms;
    }

    draw_display_overlay(bgr, current_boxes, current_rknn_ms, stats);
    present_display_mat(bgr);
}
