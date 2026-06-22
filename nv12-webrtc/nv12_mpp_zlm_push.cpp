#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

extern "C" {
#include "rk_mpi.h"
#include "mpp_buffer.h"
#include "mpp_frame.h"
#include "mpp_packet.h"
#include "mk_mediakit.h"
}

namespace {

std::atomic<bool> g_running{true};

int align_up(int value, int alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

int even_down(int value) {
    return value & ~1;
}

void on_signal(int) {
    g_running = false;
}

struct Options {
    std::string input = "input_1080p.nv12";
    std::string dump = "input_1080p.h264";
    std::string push_url = "rtmp://10.162.27.167/live/nv12_1080p";
    std::string app = "live";
    std::string stream = "nv12_1080p";
    int width = 1920;
    int height = 1080;
    int fps = 25;
    int bps = 4000000;
    int frames = 0;
    bool loop = true;
    bool push = true;
};

bool parse_int(const char *value, int &out) {
    if (!value)
        return false;
    char *end = nullptr;
    long parsed = std::strtol(value, &end, 10);
    if (!end || *end != '\0')
        return false;
    out = static_cast<int>(parsed);
    return true;
}

void print_usage(const char *argv0) {
    std::cout << "Usage: " << argv0 << " [options]\n"
              << "  --input PATH       NV12 file path, default input_1080p.nv12\n"
              << "  --width N          frame width, default 1920\n"
              << "  --height N         frame height, default 1080\n"
              << "  --fps N            fps, default 25\n"
              << "  --bps N            bitrate, default 4000000\n"
              << "  --frames N         stop after N frames, default 0 means until signal\n"
              << "  --once             encode one frame and exit\n"
              << "  --no-loop          do not loop input file\n"
              << "  --dump PATH        h264 dump path, default input_1080p.h264\n"
              << "  --no-dump          disable h264 dump\n"
              << "  --push-url URL     external ZLM publish url, default rtmp://10.162.27.167/live/nv12_1080p\n"
              << "  --no-push          disable ZLM pusher\n";
}

bool parse_options(int argc, char **argv, Options &opt) {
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
            return false;
        } else if (std::strcmp(argv[i], "--input") == 0) {
            const char *value = require_value("--input");
            if (!value) return false;
            opt.input = value;
        } else if (std::strcmp(argv[i], "--width") == 0) {
            const char *value = require_value("--width");
            if (!value || !parse_int(value, opt.width)) return false;
        } else if (std::strcmp(argv[i], "--height") == 0) {
            const char *value = require_value("--height");
            if (!value || !parse_int(value, opt.height)) return false;
        } else if (std::strcmp(argv[i], "--fps") == 0) {
            const char *value = require_value("--fps");
            if (!value || !parse_int(value, opt.fps)) return false;
        } else if (std::strcmp(argv[i], "--bps") == 0) {
            const char *value = require_value("--bps");
            if (!value || !parse_int(value, opt.bps)) return false;
        } else if (std::strcmp(argv[i], "--frames") == 0) {
            const char *value = require_value("--frames");
            if (!value || !parse_int(value, opt.frames)) return false;
        } else if (std::strcmp(argv[i], "--once") == 0) {
            opt.frames = 1;
            opt.loop = false;
        } else if (std::strcmp(argv[i], "--no-loop") == 0) {
            opt.loop = false;
        } else if (std::strcmp(argv[i], "--dump") == 0) {
            const char *value = require_value("--dump");
            if (!value) return false;
            opt.dump = value;
        } else if (std::strcmp(argv[i], "--no-dump") == 0) {
            opt.dump.clear();
        } else if (std::strcmp(argv[i], "--push-url") == 0) {
            const char *value = require_value("--push-url");
            if (!value) return false;
            opt.push_url = value;
        } else if (std::strcmp(argv[i], "--no-push") == 0) {
            opt.push = false;
        } else {
            std::cerr << "[args_error] unknown argument: " << argv[i] << std::endl;
            print_usage(argv[0]);
            return false;
        }
    }

    opt.width = even_down(opt.width);
    opt.height = even_down(opt.height);
    if (opt.width <= 0 || opt.height <= 0 || opt.fps <= 0 || opt.bps <= 0) {
        std::cerr << "[args_error] invalid width/height/fps/bps" << std::endl;
        return false;
    }
    return true;
}

struct Nv12Source {
    std::vector<uint8_t> data;
    size_t frame_size = 0;
    size_t frame_count = 0;
};

bool load_nv12(const Options &opt, Nv12Source &source) {
    std::ifstream file(opt.input, std::ios::binary | std::ios::ate);
    if (!file) {
        std::cerr << "[io_error] open input failed: " << opt.input << std::endl;
        return false;
    }

    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    size_t frame_size = static_cast<size_t>(opt.width) * opt.height * 3 / 2;
    if (size < 0 || static_cast<size_t>(size) < frame_size) {
        std::cerr << "[io_error] input too small actual=" << size << " frame_size=" << frame_size << std::endl;
        return false;
    }
    if (static_cast<size_t>(size) % frame_size != 0) {
        std::cerr << "[warn] input size=" << size << " is not aligned to frame_size=" << frame_size
                  << ", tail bytes will be ignored" << std::endl;
    }

    source.frame_size = frame_size;
    source.frame_count = static_cast<size_t>(size) / frame_size;
    source.data.resize(source.frame_count * frame_size);
    if (!file.read(reinterpret_cast<char *>(source.data.data()), static_cast<std::streamsize>(source.data.size()))) {
        std::cerr << "[io_error] read input frames failed" << std::endl;
        return false;
    }

    std::cout << "[input] path=" << opt.input
              << " frame_size=" << source.frame_size
              << " frames=" << source.frame_count
              << " duration_ms=" << (source.frame_count * 1000 / static_cast<size_t>(opt.fps)) << std::endl;
    return true;
}

struct PusherContext {
    mk_pusher pusher = nullptr;
    std::mutex mutex;
    std::string url;
    std::string schema = "rtsp";
    std::string vhost = "__defaultVhost__";
    std::string app;
    std::string stream;
};

void on_push_result(void *user_data, int err_code, const char *err_msg) {
    auto *ctx = static_cast<PusherContext *>(user_data);
    if (err_code == 0) {
        std::cout << "[zlm] publish ok url=" << ctx->url << std::endl;
    } else {
        std::cerr << "[zlm_error] publish failed url=" << ctx->url << " code=" << err_code
                  << " msg=" << (err_msg ? err_msg : "") << std::endl;
    }
}

void on_push_shutdown(void *user_data, int err_code, const char *err_msg) {
    auto *ctx = static_cast<PusherContext *>(user_data);
    std::cerr << "[zlm_error] publish shutdown url=" << ctx->url << " code=" << err_code
              << " msg=" << (err_msg ? err_msg : "") << std::endl;
}

void on_media_regist(void *user_data, mk_media_source sender, int regist) {
    auto *ctx = static_cast<PusherContext *>(user_data);
    const char *schema = sender ? mk_media_source_get_schema(sender) : nullptr;
    const char *app = sender ? mk_media_source_get_app(sender) : nullptr;
    const char *stream = sender ? mk_media_source_get_stream(sender) : nullptr;

    if (!schema || !app || !stream ||
        ctx->schema != schema || ctx->app != app || ctx->stream != stream) {
        return;
    }

    std::lock_guard<std::mutex> lock(ctx->mutex);

    if (!regist) {
        if (ctx->pusher) {
            mk_pusher_release(ctx->pusher);
            ctx->pusher = nullptr;
        }
        return;
    }

    if (!ctx->pusher) {
        ctx->pusher = mk_pusher_create(ctx->schema.c_str(), ctx->vhost.c_str(), ctx->app.c_str(), ctx->stream.c_str());
        if (!ctx->pusher) {
            std::cerr << "[zlm_error] create pusher failed schema=" << ctx->schema
                      << " app=" << ctx->app << " stream=" << ctx->stream << std::endl;
            return;
        }
        mk_pusher_set_on_result(ctx->pusher, on_push_result, ctx);
        mk_pusher_set_on_shutdown(ctx->pusher, on_push_shutdown, ctx);
        mk_pusher_publish(ctx->pusher, ctx->url.c_str());
    }
}

struct H264Packet {
    std::vector<uint8_t> data;
    uint64_t dts = 0;
};

struct ZlmState {
    bool enabled = false;
    mk_media media = nullptr;
    PusherContext pusher;
    std::mutex mutex;
    std::condition_variable cond;
    std::deque<H264Packet> queue;
    std::thread worker;
    bool stopping = false;
    uint64_t next_dts = 0;
    uint64_t frames = 0;
    uint64_t bytes = 0;
    uint64_t dropped = 0;
};

void zlm_worker_loop(ZlmState *zlm) {
    while (true) {
        H264Packet packet;
        {
            std::unique_lock<std::mutex> lock(zlm->mutex);
            zlm->cond.wait(lock, [&] { return zlm->stopping || !zlm->queue.empty(); });
            if (zlm->stopping && zlm->queue.empty())
                break;
            packet = std::move(zlm->queue.front());
            zlm->queue.pop_front();
        }

        if (!zlm->media || packet.data.empty())
            continue;

        int ok = mk_media_input_h264(zlm->media,
                                     packet.data.data(),
                                     static_cast<int>(packet.data.size()),
                                     packet.dts,
                                     packet.dts);
        if (!ok) {
            std::cerr << "[zlm_error] input h264 packet failed" << std::endl;
            continue;
        }

        zlm->frames++;
        zlm->bytes += packet.data.size();
    }
}

bool init_zlm(ZlmState &zlm, const Options &opt) {
    zlm.enabled = opt.push;
    if (!zlm.enabled)
        return true;

    mk_config config{};
    config.ini = "/home/linaro/mpp/Release/config.ini";
    config.ini_is_path = 1;
    config.log_level = 1;
    config.log_mask = LOG_CONSOLE;
    config.ssl = "/home/linaro/mpp/Release/default.pem";
    config.ssl_is_path = 1;
    config.thread_num = 0;
    mk_env_init(&config);

    mk_ini protocol = mk_ini_create();
    if (!protocol) {
        std::cerr << "[zlm_error] create protocol option failed" << std::endl;
        return false;
    }
    mk_ini_set_option_int(protocol, "enable_hls", 0);
    mk_ini_set_option_int(protocol, "enable_mp4", 0);
    mk_ini_set_option_int(protocol, "enable_rtsp", 1);
    mk_ini_set_option_int(protocol, "enable_rtmp", 1);
    mk_ini_set_option_int(protocol, "enable_ts", 1);
    mk_ini_set_option_int(protocol, "enable_fmp4", 1);
    mk_ini_set_option_int(protocol, "modify_stamp", 2);
    mk_ini_set_option_int(protocol, "enable_audio", 0);
    mk_ini_set_option_int(protocol, "add_mute_audio", 0);

    zlm.media = mk_media_create2("__defaultVhost__", opt.app.c_str(), opt.stream.c_str(), 0, protocol);
    mk_ini_release(protocol);
    if (!zlm.media) {
        std::cerr << "[zlm_error] create local media failed" << std::endl;
        return false;
    }

    codec_args args{};
    args.video.width = opt.width;
    args.video.height = opt.height;
    args.video.fps = opt.fps;
    mk_track track = mk_track_create(MKCodecH264, &args);
    if (!track) {
        std::cerr << "[zlm_error] create h264 track failed" << std::endl;
        return false;
    }

    mk_media_init_track(zlm.media, track);
    mk_media_init_complete(zlm.media);
    mk_track_unref(track);

    zlm.pusher.url = opt.push_url;
    zlm.pusher.app = opt.app;
    zlm.pusher.stream = opt.stream;
    mk_media_set_on_regist(zlm.media, on_media_regist, &zlm.pusher);

    std::cout << "[zlm] local media app=" << opt.app << " stream=" << opt.stream << std::endl;
    std::cout << "[zlm] publish url=" << opt.push_url << std::endl;
    std::cout << "[zlm] external MediaServer should be running: /home/linaro/mpp/Release/MediaServer" << std::endl;

    zlm.worker = std::thread(zlm_worker_loop, &zlm);
    return true;
}

bool input_h264(ZlmState &zlm, const void *data, size_t len, int fps) {
    if (!zlm.enabled)
        return true;
    if (!zlm.media || !data || len == 0)
        return false;

    uint64_t step = fps > 0 ? static_cast<uint64_t>((1000 + fps - 1) / fps) : 40;
    if (step == 0)
        step = 1;

    H264Packet packet;
    packet.data.resize(len);
    std::memcpy(packet.data.data(), data, len);

    {
        std::lock_guard<std::mutex> lock(zlm.mutex);
        packet.dts = zlm.next_dts;
        zlm.next_dts += step;

        constexpr size_t max_queue_size = 128;
        if (zlm.queue.size() >= max_queue_size) {
            zlm.queue.pop_front();
            zlm.dropped++;
        }
        zlm.queue.emplace_back(std::move(packet));
    }
    zlm.cond.notify_one();
    return true;
}

void destroy_zlm(ZlmState &zlm) {
    if (zlm.worker.joinable()) {
        {
            std::lock_guard<std::mutex> lock(zlm.mutex);
            zlm.stopping = true;
        }
        zlm.cond.notify_all();
        zlm.worker.join();
    }

    {
        std::lock_guard<std::mutex> lock(zlm.pusher.mutex);
        if (zlm.pusher.pusher) {
            mk_pusher_release(zlm.pusher.pusher);
            zlm.pusher.pusher = nullptr;
        }
    }
    if (zlm.media) {
        mk_media_release(zlm.media);
        zlm.media = nullptr;
    }
}

struct EncoderState {
    MppCtx ctx = nullptr;
    MppApi *mpi = nullptr;
    MppEncCfg cfg = nullptr;
    MppBufferGroup group = nullptr;
    MppBuffer frame_buffer = nullptr;
    MppBuffer packet_buffer = nullptr;
    int width = 0;
    int height = 0;
    int hor_stride = 0;
    int ver_stride = 0;
    int fps = 25;
    int bps = 0;
    size_t frame_size = 0;
    size_t packet_size = 0;
    int dmabuf_fd = -1;
    std::ofstream dump;
    uint64_t frames = 0;
    uint64_t packets = 0;
    uint64_t bytes = 0;
    bool force_idr_next = true;
};

bool init_encoder(EncoderState &enc, const Options &opt) {
    enc.width = opt.width;
    enc.height = opt.height;
    enc.hor_stride = align_up(opt.width, 16);
    enc.ver_stride = align_up(opt.height, 16);
    enc.fps = opt.fps;
    enc.bps = opt.bps;
    enc.frame_size = static_cast<size_t>(enc.hor_stride) * enc.ver_stride * 3 / 2;
    enc.packet_size = static_cast<size_t>(enc.width) * enc.height;

    if (!opt.dump.empty()) {
        enc.dump.open(opt.dump, std::ios::binary | std::ios::trunc);
        if (!enc.dump) {
            std::cerr << "[io_error] open h264 dump failed: " << opt.dump << std::endl;
            return false;
        }
    }

    MPP_RET ret = mpp_create(&enc.ctx, &enc.mpi);
    if (ret != MPP_OK) {
        std::cerr << "[enc_error] mpp_create failed ret=" << ret << std::endl;
        return false;
    }

    MppPollType timeout = MPP_POLL_BLOCK;
    enc.mpi->control(enc.ctx, MPP_SET_INPUT_TIMEOUT, &timeout);
    enc.mpi->control(enc.ctx, MPP_SET_OUTPUT_TIMEOUT, &timeout);

    ret = mpp_init(enc.ctx, MPP_CTX_ENC, MPP_VIDEO_CodingAVC);
    if (ret != MPP_OK) {
        std::cerr << "[enc_error] mpp_init H264 encoder failed ret=" << ret << std::endl;
        return false;
    }

    ret = mpp_enc_cfg_init(&enc.cfg);
    if (ret != MPP_OK || !enc.cfg) {
        std::cerr << "[enc_error] mpp_enc_cfg_init failed ret=" << ret << std::endl;
        return false;
    }

    mpp_enc_cfg_set_s32(enc.cfg, "prep:width", enc.width);
    mpp_enc_cfg_set_s32(enc.cfg, "prep:height", enc.height);
    mpp_enc_cfg_set_s32(enc.cfg, "prep:hor_stride", enc.hor_stride);
    mpp_enc_cfg_set_s32(enc.cfg, "prep:ver_stride", enc.ver_stride);
    mpp_enc_cfg_set_s32(enc.cfg, "prep:format", MPP_FMT_YUV420SP);
    mpp_enc_cfg_set_s32(enc.cfg, "rc:mode", MPP_ENC_RC_MODE_CBR);
    mpp_enc_cfg_set_s32(enc.cfg, "rc:bps_target", enc.bps);
    mpp_enc_cfg_set_s32(enc.cfg, "rc:bps_max", enc.bps * 17 / 16);
    mpp_enc_cfg_set_s32(enc.cfg, "rc:bps_min", enc.bps * 15 / 16);
    mpp_enc_cfg_set_s32(enc.cfg, "rc:fps_in_flex", 0);
    mpp_enc_cfg_set_s32(enc.cfg, "rc:fps_in_num", enc.fps);
    mpp_enc_cfg_set_s32(enc.cfg, "rc:fps_in_denorm", 1);
    mpp_enc_cfg_set_s32(enc.cfg, "rc:fps_in_denom", 1);
    mpp_enc_cfg_set_s32(enc.cfg, "rc:fps_out_flex", 0);
    mpp_enc_cfg_set_s32(enc.cfg, "rc:fps_out_num", enc.fps);
    mpp_enc_cfg_set_s32(enc.cfg, "rc:fps_out_denorm", 1);
    mpp_enc_cfg_set_s32(enc.cfg, "rc:fps_out_denom", 1);
    mpp_enc_cfg_set_s32(enc.cfg, "rc:gop", enc.fps);
    mpp_enc_cfg_set_s32(enc.cfg, "codec:type", MPP_VIDEO_CodingAVC);
    mpp_enc_cfg_set_s32(enc.cfg, "h264:profile", 100);
    mpp_enc_cfg_set_s32(enc.cfg, "h264:level", 40);
    mpp_enc_cfg_set_s32(enc.cfg, "h264:cabac_en", 1);
    mpp_enc_cfg_set_s32(enc.cfg, "h264:cabac_idc", 0);
    mpp_enc_cfg_set_s32(enc.cfg, "h264:trans8x8", 1);
    mpp_enc_cfg_set_s32(enc.cfg, "h264:qp_init", 26);
    mpp_enc_cfg_set_s32(enc.cfg, "h264:qp_max", 51);
    mpp_enc_cfg_set_s32(enc.cfg, "h264:qp_min", 10);
    mpp_enc_cfg_set_s32(enc.cfg, "h264:qp_max_i", 46);
    mpp_enc_cfg_set_s32(enc.cfg, "h264:qp_min_i", 18);

    ret = enc.mpi->control(enc.ctx, MPP_ENC_SET_CFG, enc.cfg);
    if (ret != MPP_OK) {
        std::cerr << "[enc_error] MPP_ENC_SET_CFG failed ret=" << ret << std::endl;
        return false;
    }

    MppEncHeaderMode header_mode = MPP_ENC_HEADER_MODE_EACH_IDR;
    ret = enc.mpi->control(enc.ctx, MPP_ENC_SET_HEADER_MODE, &header_mode);
    if (ret != MPP_OK) {
        std::cerr << "[enc_error] MPP_ENC_SET_HEADER_MODE failed ret=" << ret << std::endl;
        return false;
    }

    ret = mpp_buffer_group_get_internal(&enc.group, MPP_BUFFER_TYPE_DRM | MPP_BUFFER_FLAGS_CACHABLE);
    if (ret != MPP_OK) {
        std::cerr << "[enc_error] create drm buffer group failed ret=" << ret << std::endl;
        return false;
    }

    ret = mpp_buffer_get(enc.group, &enc.frame_buffer, enc.frame_size);
    if (ret != MPP_OK) {
        std::cerr << "[enc_error] create dmabuf frame buffer failed ret=" << ret << std::endl;
        return false;
    }
    enc.dmabuf_fd = mpp_buffer_get_fd(enc.frame_buffer);

    ret = mpp_buffer_get(enc.group, &enc.packet_buffer, enc.packet_size);
    if (ret != MPP_OK) {
        std::cerr << "[enc_error] create packet buffer failed ret=" << ret << std::endl;
        return false;
    }

    std::cout << "[enc] input dmabuf fd=" << enc.dmabuf_fd
              << " size=" << enc.width << "x" << enc.height
              << " stride=" << enc.hor_stride << "x" << enc.ver_stride
              << " fps=" << enc.fps
              << " bps=" << enc.bps << std::endl;
    return true;
}

bool write_nv12_to_dmabuf(EncoderState &enc, const uint8_t *nv12) {
    if (!nv12)
        return false;

    uint8_t *dst = static_cast<uint8_t *>(mpp_buffer_get_ptr(enc.frame_buffer));
    if (!dst)
        return false;

    const uint8_t *src_y = nv12;
    const uint8_t *src_uv = nv12 + static_cast<size_t>(enc.width) * enc.height;
    for (int y = 0; y < enc.height; ++y) {
        std::memcpy(dst + static_cast<size_t>(y) * enc.hor_stride,
                    src_y + static_cast<size_t>(y) * enc.width,
                    enc.width);
    }

    uint8_t *dst_uv = dst + static_cast<size_t>(enc.hor_stride) * enc.ver_stride;
    for (int y = 0; y < enc.height / 2; ++y) {
        std::memcpy(dst_uv + static_cast<size_t>(y) * enc.hor_stride,
                    src_uv + static_cast<size_t>(y) * enc.width,
                    enc.width);
    }

    return true;
}

bool encode_one(EncoderState &enc, ZlmState &zlm) {
    MppFrame frame = nullptr;
    MPP_RET ret = mpp_frame_init(&frame);
    if (ret != MPP_OK || !frame)
        return false;

    mpp_frame_set_width(frame, enc.width);
    mpp_frame_set_height(frame, enc.height);
    mpp_frame_set_hor_stride(frame, enc.hor_stride);
    mpp_frame_set_ver_stride(frame, enc.ver_stride);
    mpp_frame_set_fmt(frame, MPP_FMT_YUV420SP);
    mpp_frame_set_buffer(frame, enc.frame_buffer);
    uint64_t pts_us = enc.frames * (1000000ULL / static_cast<uint64_t>(enc.fps));
    mpp_frame_set_pts(frame, pts_us);

    if (enc.force_idr_next) {
        RK_U32 force_idr = 1;
        ret = enc.mpi->control(enc.ctx, MPP_ENC_SET_IDR_FRAME, &force_idr);
        if (ret != MPP_OK)
            std::cerr << "[enc_warn] MPP_ENC_SET_IDR_FRAME failed ret=" << ret << std::endl;
        enc.force_idr_next = false;
    }

    ret = enc.mpi->encode_put_frame(enc.ctx, frame);
    mpp_frame_deinit(&frame);
    if (ret != MPP_OK) {
        std::cerr << "[enc_error] encode_put_frame failed ret=" << ret << std::endl;
        return false;
    }

    bool got_packet = false;
    while (g_running) {
        MppPacket packet = nullptr;
        ret = enc.mpi->encode_get_packet(enc.ctx, &packet);
        if (ret != MPP_OK) {
            std::cerr << "[enc_error] encode_get_packet failed ret=" << ret << std::endl;
            return false;
        }
        if (!packet)
            continue;

        void *ptr = mpp_packet_get_pos(packet);
        size_t len = mpp_packet_get_length(packet);
        if (ptr && len > 0) {
            if (enc.dump)
                enc.dump.write(reinterpret_cast<const char *>(ptr), static_cast<std::streamsize>(len));
            if (!input_h264(zlm, ptr, len, enc.fps)) {
                std::cerr << "[zlm_error] input h264 packet failed" << std::endl;
            }
            enc.bytes += len;
            enc.packets++;
        }

        bool eoi = mpp_packet_is_eoi(packet) != 0;
        mpp_packet_deinit(&packet);
        got_packet = true;
        if (eoi || (ptr && len > 0))
            break;
    }

    if (!got_packet) {
        std::cerr << "[enc_error] encode_get_packet timeout" << std::endl;
        return false;
    }

    enc.frames++;
    return true;
}

void destroy_encoder(EncoderState &enc) {
    if (enc.dump)
        enc.dump.close();
    if (enc.packet_buffer)
        mpp_buffer_put(enc.packet_buffer);
    if (enc.frame_buffer)
        mpp_buffer_put(enc.frame_buffer);
    if (enc.group)
        mpp_buffer_group_put(enc.group);
    if (enc.cfg)
        mpp_enc_cfg_deinit(enc.cfg);
    if (enc.mpi && enc.ctx)
        enc.mpi->reset(enc.ctx);
    if (enc.ctx)
        mpp_destroy(enc.ctx);
}

}  // namespace

int main(int argc, char **argv) {
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    Options opt;
    if (!parse_options(argc, argv, opt))
        return 1;

    Nv12Source source;
    if (!load_nv12(opt, source))
        return 1;

    ZlmState zlm;
    if (!init_zlm(zlm, opt))
        return 1;

    EncoderState enc;
    if (!init_encoder(enc, opt)) {
        destroy_zlm(zlm);
        destroy_encoder(enc);
        return 1;
    }

    std::cout << "[run] start encode loop input=" << opt.input << std::endl;
    auto frame_interval = std::chrono::milliseconds(1000 / opt.fps);
    int frame_limit = opt.frames;
    size_t source_index = 0;
    while (g_running) {
        auto begin = std::chrono::steady_clock::now();
        const uint8_t *frame_ptr = source.data.data() + source_index * source.frame_size;
        if (!write_nv12_to_dmabuf(enc, frame_ptr)) {
            std::cerr << "[dmabuf_error] copy nv12 frame into dmabuf failed index=" << source_index << std::endl;
            break;
        }
        if (!encode_one(enc, zlm))
            break;

        source_index++;
        if (source_index >= source.frame_count) {
            if (!opt.loop)
                break;
            source_index = 0;
        }

        if (frame_limit > 0 && static_cast<int>(enc.frames) >= frame_limit)
            break;
        auto elapsed = std::chrono::steady_clock::now() - begin;
        if (elapsed < frame_interval)
            std::this_thread::sleep_for(frame_interval - elapsed);
    }

    std::cout << "[done] frames=" << enc.frames
              << " packets=" << enc.packets
              << " bytes=" << enc.bytes
              << " zlm_frames=" << zlm.frames
              << " zlm_bytes=" << zlm.bytes << std::endl;

    destroy_encoder(enc);
    destroy_zlm(zlm);
    return 0;
}