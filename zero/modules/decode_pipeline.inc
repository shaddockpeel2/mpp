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
    double rknn_run_avg_ms = rknn_stats.frames > 0 ? rknn_stats.run_ms / static_cast<double>(rknn_stats.frames) : 0.0;
    double rknn_outputs_get_avg_ms = rknn_stats.frames > 0 ? rknn_stats.outputs_get_ms / static_cast<double>(rknn_stats.frames) : 0.0;
    double postprocess_avg_ms = rknn_stats.frames > 0 ? rknn_stats.postprocess_ms / static_cast<double>(rknn_stats.frames) : 0.0;
    double detect_total_avg_ms = rknn_stats.frames > 0 ? rknn_stats.total_detect_ms / static_cast<double>(rknn_stats.frames) : 0.0;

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
              << " rknn_run_ms=" << rknn_run_avg_ms
              << " rknn_outputs_get_ms=" << rknn_outputs_get_avg_ms
              << " postprocess_ms=" << postprocess_avg_ms
              << " detect_total_ms=" << detect_total_avg_ms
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
