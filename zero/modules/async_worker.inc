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
