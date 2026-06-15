// 异步 RKNN 工作线程：主线程负责解码取帧，后台线程负责 RGA + RKNN，整体以低延迟为优先。
void start_async_worker(AsyncRknnWorker &worker,
                        RgaStats &rga_stats,
                        RknnRuntime &rknn_runtime,
                        RknnStats &rknn_stats) {
    worker.thread = std::thread([&]() {
        while (true) {
            AsyncPendingFrame pending;
            {
                std::unique_lock<std::mutex> lock(worker.mutex);
                worker.cv.wait(lock, [&]() { return worker.stop || worker.pending.frame != nullptr; });
                if (worker.stop && !worker.pending.frame)
                    break;
                pending = worker.pending;
                worker.pending = {};
            }

            if (pending.frame) {
                if (run_rga_on_frame(pending.frame, rga_stats)) {
                    std::vector<DetectBox> detections;
                    run_rknn_on_rgb(rknn_runtime,
                                    rga_stats,
                                    rknn_stats,
                                    mpp_frame_get_width(pending.frame),
                                    mpp_frame_get_height(pending.frame),
                                    &detections);

                    double rknn_ms = rknn_stats.frames > 0 ? rknn_stats.total_ms / static_cast<double>(rknn_stats.frames) : 0.0;
                    {
                        std::lock_guard<std::mutex> res_lock(worker.mutex);
                        worker.results.push(AsyncDetectResult{pending.frame_id, std::move(detections), rknn_ms});
                    }
                }
                mpp_frame_deinit(&pending.frame);
            }
        }
    });
}

void submit_async_frame(AsyncRknnWorker &worker, uint64_t frame_id, MppFrame frame) {
    std::lock_guard<std::mutex> lock(worker.mutex);
    if (worker.pending.frame) {
        mpp_frame_deinit(&worker.pending.frame);
        worker.dropped++;
    }
    worker.pending = AsyncPendingFrame{frame_id, frame};
    worker.cv.notify_one();
}

bool pop_async_result(AsyncRknnWorker &worker, AsyncDetectResult &result) {
    std::lock_guard<std::mutex> lock(worker.mutex);
    if (worker.results.empty())
        return false;
    result = std::move(worker.results.front());
    worker.results.pop();
    return true;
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
