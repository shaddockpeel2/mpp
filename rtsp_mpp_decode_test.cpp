#include <gst/app/gstappsink.h>
#include <gst/gst.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include <rga/im2d.h>
#include <rga/rga.h>

extern "C" {
#include "rk_mpi.h"
#include "mpp_buffer.h"
#include "mpp_frame.h"
#include "mpp_packet.h"
}

namespace {

std::atomic<bool> g_running{true};

struct RgaStats {
    uint64_t frames = 0;
    uint64_t errors = 0;
    double total_ms = 0.0;
    int output_width = 640;
    int output_height = 640;
    std::vector<uint8_t> rgb;

    RgaStats() : rgb(static_cast<size_t>(output_width) * output_height * 3) {}
};

struct DecodeStats {
    uint64_t frames = 0;
    uint64_t packets = 0;
    uint64_t errors = 0;
    uint64_t discard = 0;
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

void on_signal(int) {
    g_running = false;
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

double elapsed_sec(std::chrono::steady_clock::time_point from,
                   std::chrono::steady_clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
}

bool run_rga_on_frame(MppFrame frame, RgaStats &rga_stats) {
    if (mpp_frame_get_fmt(frame) != MPP_FMT_YUV420SP)
        return false;

    MppBuffer buffer = mpp_frame_get_buffer(frame);
    if (!buffer)
        return false;

    void *src_ptr = mpp_buffer_get_ptr(buffer);
    if (!src_ptr)
        return false;

    int width = static_cast<int>(mpp_frame_get_width(frame));
    int height = static_cast<int>(mpp_frame_get_height(frame));
    int hor_stride = static_cast<int>(mpp_frame_get_hor_stride(frame));
    int ver_stride = static_cast<int>(mpp_frame_get_ver_stride(frame));

    if (width <= 0 || height <= 0 || hor_stride <= 0 || ver_stride <= 0)
        return false;

    rga_buffer_t src = wrapbuffer_virtualaddr(src_ptr, width, height,
                                              RK_FORMAT_YCbCr_420_SP,
                                              hor_stride, ver_stride);
    rga_buffer_t dst = wrapbuffer_virtualaddr(rga_stats.rgb.data(),
                                              rga_stats.output_width,
                                              rga_stats.output_height,
                                              RK_FORMAT_RGB_888);

    auto begin = std::chrono::steady_clock::now();
    IM_STATUS status = imresize(src, dst);
    auto end = std::chrono::steady_clock::now();

    if (status != IM_STATUS_SUCCESS) {
        rga_stats.errors++;
        std::cerr << "[rga_error] " << imStrError(status) << std::endl;
        return false;
    }

    rga_stats.frames++;
    rga_stats.total_ms += std::chrono::duration<double, std::milli>(end - begin).count();
    return true;
}

void drain_frames(MppCtx ctx, MppApi *mpi, DecodeStats &stats, RgaStats &rga_stats, bool final_drain = false) {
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
                run_rga_on_frame(frame, rga_stats);
            }
        }

        mpp_frame_deinit(&frame);

        auto now = std::chrono::steady_clock::now();
        double log_delta = elapsed_sec(stats.last_log, now);
        if (log_delta >= 2.0) {
            double total = elapsed_sec(stats.start, now);
            double fps = static_cast<double>(stats.frames - stats.last_frames) / log_delta;
            double rga_fps = static_cast<double>(rga_stats.frames - stats.last_rga_frames) / log_delta;
            double rga_avg_ms = rga_stats.frames > 0 ? rga_stats.total_ms / static_cast<double>(rga_stats.frames) : 0.0;
            std::cout << "[decode] time=" << total
                      << "s fps=" << fps
                      << " packets=" << stats.packets
                      << " frames=" << stats.frames
                      << " size=" << stats.width << "x" << stats.height
                      << " stride=" << stats.hor_stride << "x" << stats.ver_stride
                      << " fmt=" << format_name(stats.fmt)
                      << " rga_fps=" << rga_fps
                      << " rga_avg_ms=" << rga_avg_ms
                      << " rga_out=" << rga_stats.output_width << "x" << rga_stats.output_height << " RGB"
                      << " err=" << stats.errors
                      << " discard=" << stats.discard
                      << " rga_err=" << rga_stats.errors
                      << std::endl;
            stats.last_log = now;
            stats.last_frames = stats.frames;
            stats.last_rga_frames = rga_stats.frames;
        }

        if (!final_drain)
            break;
    }
}

bool send_sample_to_mpp(GstSample *sample, MppCtx ctx, MppApi *mpi, DecodeStats &stats, RgaStats &rga_stats) {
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
        drain_frames(ctx, mpi, stats, rga_stats);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    mpp_packet_deinit(&packet);
    gst_buffer_unmap(buffer, &map);

    if (!ok)
        stats.errors++;

    drain_frames(ctx, mpi, stats, rga_stats);
    return ok;
}

std::string build_pipeline(const std::string &url) {
    return "rtspsrc location=\"" + url +
           "\" protocols=tcp latency=100 name=src "
           "src. ! application/x-rtp,media=video,encoding-name=H264 "
           "! rtph264depay "
           "! h264parse config-interval=-1 "
           "! video/x-h264,stream-format=byte-stream,alignment=au "
           "! appsink name=sink emit-signals=false sync=false max-buffers=8 drop=true";
}

}  // namespace

int main(int argc, char **argv) {
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    std::string url = "rtsp://admin:admin@192.168.1.14/live/chn=0";
    int run_seconds = 20;

    if (argc > 1)
        url = argv[1];
    if (argc > 2)
        run_seconds = std::atoi(argv[2]);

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

    gst_element_set_state(pipeline, GST_STATE_PLAYING);

    DecodeStats stats;
    RgaStats rga_stats;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(run_seconds);

    std::cout << "[start] url=" << url << " codec=H264 run_seconds=" << run_seconds << std::endl;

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

        send_sample_to_mpp(sample, ctx, mpi, stats, rga_stats);
        gst_sample_unref(sample);
    }

    drain_frames(ctx, mpi, stats, rga_stats, true);

    auto end = std::chrono::steady_clock::now();
    double total = elapsed_sec(stats.start, end);
    double avg_fps = total > 0 ? static_cast<double>(stats.frames) / total : 0.0;
    double rga_avg_fps = total > 0 ? static_cast<double>(rga_stats.frames) / total : 0.0;
    double rga_avg_ms = rga_stats.frames > 0 ? rga_stats.total_ms / static_cast<double>(rga_stats.frames) : 0.0;

    std::cout << "[result] run=" << total
              << "s packets=" << stats.packets
              << " frames=" << stats.frames
              << " avg_fps=" << avg_fps
              << " size=" << stats.width << "x" << stats.height
              << " stride=" << stats.hor_stride << "x" << stats.ver_stride
              << " fmt=" << format_name(stats.fmt)
              << " rga_frames=" << rga_stats.frames
              << " rga_avg_fps=" << rga_avg_fps
              << " rga_avg_ms=" << rga_avg_ms
              << " rga_out=" << rga_stats.output_width << "x" << rga_stats.output_height << " RGB"
              << " err=" << stats.errors
              << " discard=" << stats.discard
              << " rga_err=" << rga_stats.errors
              << std::endl;

    std::cout << "[cleanup] stop pipeline" << std::endl;
    gst_element_set_state(pipeline, GST_STATE_NULL);
    std::cout << "[cleanup] unref sink" << std::endl;
    gst_object_unref(sink);
    std::cout << "[cleanup] unref pipeline" << std::endl;
    gst_object_unref(pipeline);
    std::cout << "[cleanup] reset mpp" << std::endl;
    if (mpi)
        mpi->reset(ctx);
    std::cout << "[cleanup] destroy mpp" << std::endl;
    mpp_destroy(ctx);
    std::cout << "[cleanup] done" << std::endl;

    return 0;
}