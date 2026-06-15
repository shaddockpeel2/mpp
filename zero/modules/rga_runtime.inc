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

bool fill_letterbox_background(RgaStats &rga_stats) {
    if (!rga_stats.letterbox || !rga_stats.rgb)
        return true;

    rga_buffer_t dst{};
    if (rga_stats.output_fd >= 0) {
        dst = wrapbuffer_fd(rga_stats.output_fd,
                            rga_stats.output_width,
                            rga_stats.output_height,
                            rga_stats.rga_output_format);
    } else {
        dst = wrapbuffer_virtualaddr(rga_stats.rgb,
                                     rga_stats.output_width,
                                     rga_stats.output_height,
                                     rga_stats.rga_output_format);
    }

    im_rect rect{0, 0, rga_stats.output_width, rga_stats.output_height};
    auto begin = std::chrono::steady_clock::now();
    IM_STATUS status = imfill(dst, rect, 0x727272);
    auto end = std::chrono::steady_clock::now();
    if (status == IM_STATUS_SUCCESS) {
        rga_stats.total_ms += std::chrono::duration<double, std::milli>(end - begin).count();
        return true;
    }

    std::memset(rga_stats.rgb, 114, rga_stats.rgb_size);
    std::cerr << "[rga_warn] letterbox fill failed, fallback to cpu memset: "
              << imStrError(status) << std::endl;
    return false;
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
