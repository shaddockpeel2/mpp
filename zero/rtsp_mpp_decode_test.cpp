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
#include <map>
#include <mutex>
#include <queue>
#include <set>
#include <string>
#include <sstream>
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

#include "modules/runtime_state.inc"
#include "modules/utils.inc"
#include "modules/postprocess_yolo11.inc"
#include "modules/rknn_runtime.inc"
#include "modules/rga_runtime.inc"
#include "modules/display_runtime.inc"
#include "modules/async_worker.inc"
#include "modules/decode_pipeline.inc"
#include "modules/cli_args.inc"

}  // namespace

int main(int argc, char **argv) {
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    std::string url = "rtsp://admin:admin@192.168.1.14/live/chn=0";
    int run_seconds = 20;
    std::string model_path = "/home/linaro/mpp/models/work_clothes/best_rk3568.rknn";
    RunOptions options;
    DisplayState display;

    int positional = 0;
    for (int i = 1; i < argc; ++i) {
        auto require_value = [&](const char *name) -> const char * {
            if (i + 1 >= argc) {
                std::cerr << "[args_error] missing value for " << name << std::endl;
                return nullptr;
            }
            return argv[++i];
        };

        if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (std::strcmp(argv[i], "--show") == 0) {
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
        } else if (std::strcmp(argv[i], "--url") == 0) {
            const char *value = require_value("--url");
            if (!value) return 1;
            url = value;
        } else if (std::strcmp(argv[i], "--seconds") == 0) {
            const char *value = require_value("--seconds");
            if (!value || !parse_int_arg("--seconds", value, run_seconds)) return 1;
        } else if (std::strcmp(argv[i], "--model") == 0) {
            const char *value = require_value("--model");
            if (!value) return 1;
            model_path = value;
        } else if (std::strcmp(argv[i], "--model-type") == 0) {
            const char *value = require_value("--model-type");
            if (!value) return 1;
            g_model_type = value;
        } else if (std::strcmp(argv[i], "--labels") == 0) {
            const char *value = require_value("--labels");
            if (!value) return 1;
            auto labels = split_csv(value);
            if (labels.empty()) {
                std::cerr << "[args_error] --labels is empty" << std::endl;
                return 1;
            }
            g_class_labels = std::move(labels);
        } else if (std::strcmp(argv[i], "--labels-file") == 0) {
            const char *value = require_value("--labels-file");
            if (!value || !load_labels_file(value)) return 1;
        } else if (std::strcmp(argv[i], "--box-threshold") == 0) {
            const char *value = require_value("--box-threshold");
            if (!value || !parse_float_arg("--box-threshold", value, g_box_threshold)) return 1;
        } else if (std::strcmp(argv[i], "--nms-threshold") == 0) {
            const char *value = require_value("--nms-threshold");
            if (!value || !parse_float_arg("--nms-threshold", value, g_nms_threshold)) return 1;
        } else if (std::strcmp(argv[i], "--max-detections") == 0) {
            const char *value = require_value("--max-detections");
            if (!value || !parse_int_arg("--max-detections", value, g_max_detections)) return 1;
        } else if (positional == 0) {
            url = argv[i];
            positional++;
        } else if (positional == 1) {
            run_seconds = std::atoi(argv[i]);
            positional++;
        } else if (positional == 2) {
            model_path = argv[i];
            positional++;
        } else {
            std::cerr << "[args_error] unknown argument: " << argv[i] << std::endl;
            print_usage(argv[0]);
            return 1;
        }
    }

    if (g_model_type != "yolo11") {
        std::cerr << "[args_error] unsupported --model-type=" << g_model_type << ", current supported: yolo11" << std::endl;
        return 1;
    }
    if (g_box_threshold < 0.0f || g_box_threshold > 1.0f || g_nms_threshold < 0.0f || g_nms_threshold > 1.0f || g_max_detections <= 0) {
        std::cerr << "[args_error] thresholds must be in [0,1], max detections must be > 0" << std::endl;
        return 1;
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
    DisplayBufferPool display_pool;
    DisplayBufferPool *display_pool_ptr = nullptr;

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
        display_pool_ptr = &display_pool;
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

        send_sample_to_mpp(sample, ctx, mpi, stats, rga_stats, rga_disp_stats_ptr, rknn_runtime, rknn_stats, display, options, async_worker_ptr, display_pool_ptr);
        gst_sample_unref(sample);
    }

    drain_frames(ctx, mpi, stats, rga_stats, rga_disp_stats_ptr, rknn_runtime, rknn_stats, display, options, async_worker_ptr, display_pool_ptr, true);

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