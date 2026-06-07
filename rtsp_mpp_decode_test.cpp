#include <gst/app/gstappsink.h>
#include <gst/gst.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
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

std::atomic<bool> g_running{true};
const char *kDefaultModelPath = "/home/linaro/mpp/models/work_clothes/best_rk3568.rknn";
const char *kClassLabels[] = {"work_clothes", "casual_clothes"};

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

struct RknnRuntime {
    rknn_context ctx = 0;
    rknn_input_output_num io_num{};
    rknn_tensor_attr input_attr{};
    rknn_tensor_attr input_mem_attr{};
    rknn_tensor_mem *input_mem = nullptr;
    std::vector<rknn_tensor_attr> output_attrs;
    bool ready = false;
    bool input_mem_ready = false;
};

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

    std::cout << "[rknn] model=" << model_path
              << " classes=0:" << kClassLabels[0] << ",1:" << kClassLabels[1]
              << " inputs=" << runtime.io_num.n_input
              << " outputs=" << runtime.io_num.n_output
              << " input_name=" << runtime.input_attr.name
              << " input_fmt=" << get_format_string(runtime.input_attr.fmt)
              << " input_type=" << get_type_string(runtime.input_attr.type)
              << " input_dims=";
    for (uint32_t i = 0; i < runtime.input_attr.n_dims; ++i)
        std::cout << (i ? "x" : "") << runtime.input_attr.dims[i];
    std::cout << std::endl;

    runtime.ready = true;
    return true;
}

bool init_rga_cpu_output(RgaStats &rga_stats) {
    rga_stats.rga_output_format = RK_FORMAT_BGR_888;
    rga_stats.owned_rgb.resize(rga_stats.rgb_size);
    rga_stats.rgb = rga_stats.owned_rgb.data();
    rga_stats.output_fd = -1;
    return rga_stats.rgb != nullptr;
}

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

bool run_rknn_on_rgb(RknnRuntime &runtime, RgaStats &rga_stats, RknnStats &rknn_stats) {
    if (!runtime.ready || !runtime.input_mem_ready || !rga_stats.rgb)
        return false;

    auto begin = std::chrono::steady_clock::now();
    int ret = rknn_run(runtime.ctx, nullptr);

    std::vector<rknn_output> outputs(runtime.io_num.n_output);
    if (ret == RKNN_SUCC) {
        for (uint32_t i = 0; i < runtime.io_num.n_output; ++i) {
            outputs[i].index = i;
            outputs[i].want_float = 1;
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

    rknn_outputs_release(runtime.ctx, runtime.io_num.n_output, outputs.data());
    rknn_stats.frames++;
    rknn_stats.total_ms += std::chrono::duration<double, std::milli>(end - begin).count();
    return true;
}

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

    if (!rga_stats.rgb)
        return false;

    rga_buffer_t dst{};
    bool dst_is_fd = rga_stats.output_fd >= 0;
    if (dst_is_fd) {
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

void show_frame(DisplayState &display, const RgaStats &rga_stats, const DecodeStats &stats, const RknnStats &rknn_stats) {
    if (!display.enabled || !rga_stats.rgb)
        return;

    const auto now = std::chrono::steady_clock::now();
    if (elapsed_sec(display.last_show, now) < 0.066)
        return;
    display.last_show = now;

    cv::Mat bgr(rga_stats.output_height, rga_stats.output_width, CV_8UC3, rga_stats.rgb);
    if (rga_stats.rga_output_format != RK_FORMAT_BGR_888) {
        if (display.bgr.size() != rga_stats.rgb_size)
            display.bgr.resize(rga_stats.rgb_size);

        cv::Mat rgb(rga_stats.output_height, rga_stats.output_width, CV_8UC3, rga_stats.rgb);
        bgr = cv::Mat(rga_stats.output_height, rga_stats.output_width, CV_8UC3, display.bgr.data());
        cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
    }

    double total = elapsed_sec(stats.start, now);
    double fps = total > 0 ? static_cast<double>(stats.frames) / total : 0.0;
    double rknn_fps = total > 0 ? static_cast<double>(rknn_stats.frames) / total : 0.0;
    double rknn_ms = rknn_stats.frames > 0 ? rknn_stats.total_ms / static_cast<double>(rknn_stats.frames) : 0.0;

    char line1[160];
    char line2[160];
    std::snprintf(line1, sizeof(line1), "FPS %.2f  RKNN FPS %.2f  RKNN %.2f ms", fps, rknn_fps, rknn_ms);
    std::snprintf(line2, sizeof(line2), "classes: 0=%s  1=%s", kClassLabels[0], kClassLabels[1]);

    cv::rectangle(bgr, cv::Rect(0, 0, rga_stats.output_width, 70), cv::Scalar(0, 0, 0), cv::FILLED);
    cv::putText(bgr, line1, cv::Point(12, 28), cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(0, 255, 0), 2);
    cv::putText(bgr, line2, cv::Point(12, 56), cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 255), 1);

    cv::imshow("rtsp-mpp-rga-rknn", bgr);
    int key = cv::waitKey(1);
    if (key == 27 || key == 'q' || key == 'Q')
        g_running = false;
}

void start_async_worker(AsyncRknnWorker &worker,
                        RgaStats &rga_stats,
                        RknnRuntime &rknn_runtime,
                        RknnStats &rknn_stats,
                        DecodeStats &stats,
                        DisplayState &display) {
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
                    run_rknn_on_rgb(rknn_runtime, rga_stats, rknn_stats);
                    show_frame(display, rga_stats, stats, rknn_stats);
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

void drain_frames(MppCtx ctx,
                  MppApi *mpi,
                  DecodeStats &stats,
                  RgaStats &rga_stats,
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
                    submit_async_frame(*async_worker, frame);
                    frame = nullptr;
                    stats.async_drop = async_worker->dropped;
                } else {
                    if (run_rga_on_frame(frame, rga_stats)) {
                        if (options.mode == RunMode::SyncRknn)
                            run_rknn_on_rgb(rknn_runtime, rga_stats, rknn_stats);
                        show_frame(display, rga_stats, stats, rknn_stats);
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

bool send_sample_to_mpp(GstSample *sample,
                        MppCtx ctx,
                        MppApi *mpi,
                        DecodeStats &stats,
                        RgaStats &rga_stats,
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
        drain_frames(ctx, mpi, stats, rga_stats, rknn_runtime, rknn_stats, display, options, async_worker);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    mpp_packet_deinit(&packet);
    gst_buffer_unmap(buffer, &map);

    if (!ok)
        stats.errors++;

    drain_frames(ctx, mpi, stats, rga_stats, rknn_runtime, rknn_stats, display, options, async_worker);
    return ok;
}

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
    RknnRuntime rknn_runtime;
    RknnStats rknn_stats;
    AsyncRknnWorker async_worker;
    AsyncRknnWorker *async_worker_ptr = nullptr;

    if (needs_rknn(options.mode)) {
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

    std::cout << "[start] url=" << url << " codec=H264 run_seconds=" << run_seconds
              << " mode=" << mode_name(options.mode)
              << " model=" << (needs_rknn(options.mode) ? model_path : "disabled")
              << " show=" << (display.enabled ? "on" : "off") << std::endl;

    if (display.enabled)
        cv::namedWindow("rtsp-mpp-rga-rknn", cv::WINDOW_NORMAL);

    if (options.mode == RunMode::AsyncRknn) {
        start_async_worker(async_worker, rga_stats, rknn_runtime, rknn_stats, stats, display);
        async_worker_ptr = &async_worker;
    }

    gst_element_set_state(pipeline, GST_STATE_PLAYING);
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(run_seconds);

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

        send_sample_to_mpp(sample, ctx, mpi, stats, rga_stats, rknn_runtime, rknn_stats, display, options, async_worker_ptr);
        gst_sample_unref(sample);
    }

    drain_frames(ctx, mpi, stats, rga_stats, rknn_runtime, rknn_stats, display, options, async_worker_ptr, true);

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