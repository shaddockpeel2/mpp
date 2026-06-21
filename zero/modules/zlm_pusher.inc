struct ZlmPusherState {
    bool enabled = false;
    bool ready = false;
    bool env_ready = false;
    std::string app = "live";
    std::string stream = "mpp_annotated";
    std::string push_url;
    mk_media media = nullptr;
    int width = 0;
    int height = 0;
    int fps = 25;
    uint64_t next_dts = 0;
    uint64_t frames = 0;
    uint64_t bytes = 0;
    uint64_t errors = 0;
};

bool init_zlm_pusher(ZlmPusherState &zlm, int width, int height, int fps) {
    if (!zlm.enabled)
        return true;
    if (zlm.ready)
        return true;

    width = even_down(width);
    height = even_down(height);
    if (width <= 0 || height <= 0 || fps <= 0) {
        zlm.errors++;
        return false;
    }

    if (!zlm.env_ready) {
        mk_config config{};
        config.ini = "/home/linaro/mpp/Release/config.ini";
        config.ini_is_path = 1;
        config.log_level = 1;
        config.log_mask = LOG_CONSOLE;
        config.ssl = "/home/linaro/mpp/Release/default.pem";
        config.ssl_is_path = 1;
        config.thread_num = 0;
        mk_env_init(&config);
        zlm.env_ready = true;
    }

    zlm.media = mk_media_create("__defaultVhost__", zlm.app.c_str(), zlm.stream.c_str(), 0, 1, 0);
    if (!zlm.media) {
        zlm.errors++;
        std::cerr << "[zlm_error] create media failed" << std::endl;
        return false;
    }

    codec_args v_args{};
    v_args.video.width = width;
    v_args.video.height = height;
    v_args.video.fps = fps;
    mk_track track = mk_track_create(MKCodecH264, &v_args);
    if (!track) {
        zlm.errors++;
        std::cerr << "[zlm_error] create h264 track failed" << std::endl;
        return false;
    }

    mk_media_init_track(zlm.media, track);
    mk_media_init_complete(zlm.media);
    mk_track_unref(track);

    zlm.width = width;
    zlm.height = height;
    zlm.fps = fps;
    zlm.ready = true;

    std::cout << "[zlm] push enabled app=" << zlm.app
              << " stream=" << zlm.stream
              << " size=" << zlm.width << "x" << zlm.height
              << " fps=" << zlm.fps << std::endl;
    std::cout << "[zlm] play urls:" << std::endl;
    std::cout << "  rtsp://127.0.0.1:554/" << zlm.app << "/" << zlm.stream << std::endl;
    std::cout << "  rtmp://127.0.0.1:1935/" << zlm.app << "/" << zlm.stream << std::endl;
    std::cout << "  http://127.0.0.1:80/" << zlm.app << "/" << zlm.stream << ".live.flv" << std::endl;
    std::cout << "  http://127.0.0.1:80/index/api/webrtc?app=" << zlm.app << "&stream=" << zlm.stream << "&type=play" << std::endl;
    return true;
}

bool input_h264_to_zlm(ZlmPusherState &zlm, const void *data, size_t len) {
    if (!zlm.enabled)
        return true;
    if (!zlm.ready || !zlm.media || !data || len == 0)
        return false;

    uint64_t dts = zlm.next_dts;
    uint64_t step = zlm.fps > 0 ? static_cast<uint64_t>(1000 / zlm.fps) : 40;
    if (step == 0)
        step = 1;

    int ok = mk_media_input_h264(zlm.media, data, static_cast<int>(len), dts, dts);
    if (!ok) {
        zlm.errors++;
        return false;
    }

    zlm.next_dts += step;
    zlm.frames++;
    zlm.bytes += len;
    return true;
}

void destroy_zlm_pusher(ZlmPusherState &zlm) {
    if (zlm.media)
        mk_media_release(zlm.media);
    zlm.media = nullptr;
    zlm.ready = false;
}