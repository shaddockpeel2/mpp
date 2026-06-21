bool init_h264_encoder(H264EncoderState &encoder,
                       const RunOptions &options,
                       int width,
                       int height) {
    if (options.dump_h264_path.empty() && !options.zlm_push)
        return true;

    width = even_down(width);
    height = even_down(height);
    if (width <= 0 || height <= 0)
        return false;

    encoder.enabled = true;
    encoder.dump_path = options.dump_h264_path;
    encoder.fps = options.encode_fps > 0 ? options.encode_fps : 25;
    encoder.bps = options.encode_bps > 0 ? options.encode_bps : 2000000;
    encoder.width = width;
    encoder.height = height;
    encoder.hor_stride = align_up(width, 16);
    encoder.ver_stride = align_up(height, 16);
    encoder.frame_size = static_cast<size_t>(encoder.hor_stride) * encoder.ver_stride * 3 / 2;
    encoder.packet_size = static_cast<size_t>(encoder.width) * encoder.height;

    if (!encoder.dump_path.empty()) {
        encoder.dump_file.open(encoder.dump_path, std::ios::binary | std::ios::trunc);
        if (!encoder.dump_file) {
            std::cerr << "[enc_error] open h264 dump failed: " << encoder.dump_path << std::endl;
            encoder.enabled = false;
            return false;
        }
    }

    MPP_RET ret = mpp_create(&encoder.ctx, &encoder.mpi);
    if (ret != MPP_OK) {
        std::cerr << "[enc_error] mpp_create failed ret=" << ret << std::endl;
        encoder.errors++;
        return false;
    }

    MppPollType timeout = MPP_POLL_NON_BLOCK;
    encoder.mpi->control(encoder.ctx, MPP_SET_INPUT_TIMEOUT, &timeout);
    encoder.mpi->control(encoder.ctx, MPP_SET_OUTPUT_TIMEOUT, &timeout);

    ret = mpp_init(encoder.ctx, MPP_CTX_ENC, MPP_VIDEO_CodingAVC);
    if (ret != MPP_OK) {
        std::cerr << "[enc_error] mpp_init H264 encoder failed ret=" << ret << std::endl;
        encoder.errors++;
        return false;
    }

    ret = mpp_enc_cfg_init(&encoder.cfg);
    if (ret != MPP_OK || !encoder.cfg) {
        std::cerr << "[enc_error] mpp_enc_cfg_init failed ret=" << ret << std::endl;
        encoder.errors++;
        return false;
    }

    mpp_enc_cfg_set_s32(encoder.cfg, "prep:width", encoder.width);
    mpp_enc_cfg_set_s32(encoder.cfg, "prep:height", encoder.height);
    mpp_enc_cfg_set_s32(encoder.cfg, "prep:hor_stride", encoder.hor_stride);
    mpp_enc_cfg_set_s32(encoder.cfg, "prep:ver_stride", encoder.ver_stride);
    mpp_enc_cfg_set_s32(encoder.cfg, "prep:format", MPP_FMT_YUV420SP);

    mpp_enc_cfg_set_s32(encoder.cfg, "rc:mode", MPP_ENC_RC_MODE_CBR);
    mpp_enc_cfg_set_s32(encoder.cfg, "rc:bps_target", encoder.bps);
    mpp_enc_cfg_set_s32(encoder.cfg, "rc:bps_max", encoder.bps * 17 / 16);
    mpp_enc_cfg_set_s32(encoder.cfg, "rc:bps_min", encoder.bps * 15 / 16);
    mpp_enc_cfg_set_s32(encoder.cfg, "rc:fps_in_flex", 0);
    mpp_enc_cfg_set_s32(encoder.cfg, "rc:fps_in_num", encoder.fps);
    mpp_enc_cfg_set_s32(encoder.cfg, "rc:fps_in_denom", 1);
    mpp_enc_cfg_set_s32(encoder.cfg, "rc:fps_out_flex", 0);
    mpp_enc_cfg_set_s32(encoder.cfg, "rc:fps_out_num", encoder.fps);
    mpp_enc_cfg_set_s32(encoder.cfg, "rc:fps_out_denom", 1);
    mpp_enc_cfg_set_s32(encoder.cfg, "rc:gop", encoder.fps * 2);

    mpp_enc_cfg_set_s32(encoder.cfg, "codec:type", MPP_VIDEO_CodingAVC);
    mpp_enc_cfg_set_s32(encoder.cfg, "h264:profile", 100);
    mpp_enc_cfg_set_s32(encoder.cfg, "h264:level", 40);
    mpp_enc_cfg_set_s32(encoder.cfg, "h264:cabac_en", 1);
    mpp_enc_cfg_set_s32(encoder.cfg, "h264:cabac_idc", 0);
    mpp_enc_cfg_set_s32(encoder.cfg, "h264:trans8x8", 1);
    mpp_enc_cfg_set_s32(encoder.cfg, "h264:qp_init", 26);
    mpp_enc_cfg_set_s32(encoder.cfg, "h264:qp_max", 51);
    mpp_enc_cfg_set_s32(encoder.cfg, "h264:qp_min", 10);
    mpp_enc_cfg_set_s32(encoder.cfg, "h264:qp_max_i", 46);
    mpp_enc_cfg_set_s32(encoder.cfg, "h264:qp_min_i", 18);

    ret = encoder.mpi->control(encoder.ctx, MPP_ENC_SET_CFG, encoder.cfg);
    if (ret != MPP_OK) {
        std::cerr << "[enc_error] MPP_ENC_SET_CFG failed ret=" << ret << std::endl;
        encoder.errors++;
        return false;
    }

    ret = mpp_buffer_group_get_internal(&encoder.buffer_group, MPP_BUFFER_TYPE_DRM | MPP_BUFFER_FLAGS_CACHABLE);
    if (ret != MPP_OK) {
        std::cerr << "[enc_error] create buffer group failed ret=" << ret << std::endl;
        encoder.errors++;
        return false;
    }

    ret = mpp_buffer_get(encoder.buffer_group, &encoder.frame_buffer, encoder.frame_size);
    if (ret != MPP_OK) {
        std::cerr << "[enc_error] create frame buffer failed ret=" << ret << std::endl;
        encoder.errors++;
        return false;
    }

    ret = mpp_buffer_get(encoder.buffer_group, &encoder.packet_buffer, encoder.packet_size);
    if (ret != MPP_OK) {
        std::cerr << "[enc_error] create packet buffer failed ret=" << ret << std::endl;
        encoder.errors++;
        return false;
    }

    if (encoder.zlm && !init_zlm_pusher(*encoder.zlm, encoder.width, encoder.height, encoder.fps)) {
        encoder.errors++;
        return false;
    }

    MppPacket header = nullptr;
    ret = mpp_packet_init_with_buffer(&header, encoder.packet_buffer);
    if (ret == MPP_OK) {
        mpp_packet_set_length(header, 0);
        ret = encoder.mpi->control(encoder.ctx, MPP_ENC_GET_HDR_SYNC, header);
        if (ret == MPP_OK) {
            void *ptr = mpp_packet_get_pos(header);
            size_t len = mpp_packet_get_length(header);
            if (ptr && len > 0) {
                if (encoder.dump_file) {
                    encoder.dump_file.write(reinterpret_cast<const char *>(ptr), static_cast<std::streamsize>(len));
                    if (!encoder.dump_file) {
                        encoder.errors++;
                        mpp_packet_deinit(&header);
                        return false;
                    }
                }
                if (encoder.zlm && !input_h264_to_zlm(*encoder.zlm, ptr, len)) {
                    encoder.errors++;
                    mpp_packet_deinit(&header);
                    return false;
                }
                encoder.bytes += len;
                encoder.packets++;
            }
        }
        mpp_packet_deinit(&header);
    }

    encoder.ready = true;
    std::cout << "[enc] h264 dump enabled path=" << encoder.dump_path
              << " size=" << encoder.width << "x" << encoder.height
              << " stride=" << encoder.hor_stride << "x" << encoder.ver_stride
              << " fps=" << encoder.fps
              << " bps=" << encoder.bps << std::endl;
    return true;
}

bool encode_nv12_to_h264(H264EncoderState &encoder, const uint8_t *nv12, int width, int height) {
    if (!encoder.enabled)
        return true;
    if (!encoder.ready || !nv12)
        return false;

    width = even_down(width);
    height = even_down(height);
    if (width != encoder.width || height != encoder.height) {
        encoder.errors++;
        std::cerr << "[enc_error] dynamic encode size unsupported current=" << encoder.width << "x" << encoder.height
                  << " input=" << width << "x" << height << std::endl;
        return false;
    }

    auto begin = std::chrono::steady_clock::now();

    uint8_t *dst = static_cast<uint8_t *>(mpp_buffer_get_ptr(encoder.frame_buffer));
    if (!dst) {
        encoder.errors++;
        return false;
    }

    for (int y = 0; y < encoder.height; ++y)
        std::memcpy(dst + static_cast<size_t>(y) * encoder.hor_stride,
                    nv12 + static_cast<size_t>(y) * encoder.width,
                    encoder.width);

    uint8_t *dst_uv = dst + static_cast<size_t>(encoder.hor_stride) * encoder.ver_stride;
    const uint8_t *src_uv = nv12 + static_cast<size_t>(encoder.width) * encoder.height;
    for (int y = 0; y < encoder.height / 2; ++y)
        std::memcpy(dst_uv + static_cast<size_t>(y) * encoder.hor_stride,
                    src_uv + static_cast<size_t>(y) * encoder.width,
                    encoder.width);

    MppFrame frame = nullptr;
    MPP_RET ret = mpp_frame_init(&frame);
    if (ret != MPP_OK || !frame) {
        encoder.errors++;
        return false;
    }

    mpp_frame_set_width(frame, encoder.width);
    mpp_frame_set_height(frame, encoder.height);
    mpp_frame_set_hor_stride(frame, encoder.hor_stride);
    mpp_frame_set_ver_stride(frame, encoder.ver_stride);
    mpp_frame_set_fmt(frame, MPP_FMT_YUV420SP);
    mpp_frame_set_buffer(frame, encoder.frame_buffer);

    ret = encoder.mpi->encode_put_frame(encoder.ctx, frame);
    mpp_frame_deinit(&frame);
    if (ret != MPP_OK) {
        encoder.errors++;
        std::cerr << "[enc_error] encode_put_frame failed ret=" << ret << std::endl;
        return false;
    }

    bool got_packet = false;
    for (int i = 0; i < 20; ++i) {
        MppPacket packet = nullptr;
        ret = encoder.mpi->encode_get_packet(encoder.ctx, &packet);
        if (ret == MPP_ERR_TIMEOUT || !packet) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        if (ret != MPP_OK) {
            encoder.errors++;
            std::cerr << "[enc_error] encode_get_packet failed ret=" << ret << std::endl;
            return false;
        }

        void *ptr = mpp_packet_get_pos(packet);
        size_t len = mpp_packet_get_length(packet);
        if (ptr && len > 0) {
            if (encoder.dump_file) {
                encoder.dump_file.write(reinterpret_cast<const char *>(ptr), static_cast<std::streamsize>(len));
                if (!encoder.dump_file) {
                    encoder.errors++;
                    mpp_packet_deinit(&packet);
                    return false;
                }
            }
            if (encoder.zlm && !input_h264_to_zlm(*encoder.zlm, ptr, len)) {
                encoder.errors++;
                mpp_packet_deinit(&packet);
                return false;
            }
            encoder.bytes += len;
            encoder.packets++;
        }

        bool eoi = mpp_packet_is_eoi(packet) != 0;
        mpp_packet_deinit(&packet);
        got_packet = true;
        if (eoi)
            break;
    }

    if (!got_packet) {
        encoder.errors++;
        std::cerr << "[enc_error] encode_get_packet timeout" << std::endl;
        return false;
    }

    auto end = std::chrono::steady_clock::now();
    encoder.total_ms += std::chrono::duration<double, std::milli>(end - begin).count();
    encoder.frames++;
    return true;
}

void destroy_h264_encoder(H264EncoderState &encoder) {
    if (encoder.dump_file)
        encoder.dump_file.close();
    if (encoder.packet_buffer)
        mpp_buffer_put(encoder.packet_buffer);
    if (encoder.frame_buffer)
        mpp_buffer_put(encoder.frame_buffer);
    if (encoder.buffer_group)
        mpp_buffer_group_put(encoder.buffer_group);
    if (encoder.cfg)
        mpp_enc_cfg_deinit(encoder.cfg);
    if (encoder.mpi && encoder.ctx)
        encoder.mpi->reset(encoder.ctx);
    if (encoder.ctx)
        mpp_destroy(encoder.ctx);

    encoder.packet_buffer = nullptr;
    encoder.frame_buffer = nullptr;
    encoder.buffer_group = nullptr;
    encoder.cfg = nullptr;
    encoder.mpi = nullptr;
    encoder.ctx = nullptr;
    encoder.ready = false;
}