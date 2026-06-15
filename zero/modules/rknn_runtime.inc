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

// 初始化 RKNN 上下文，并缓存输入输出属性，后续 RGA 和后处理都依赖这些尺寸/量化信息。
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

    if (runtime.input_attr.fmt == RKNN_TENSOR_NCHW) {
        runtime.model_channel = runtime.input_attr.dims[1];
        runtime.model_height = runtime.input_attr.dims[2];
        runtime.model_width = runtime.input_attr.dims[3];
    } else {
        runtime.model_height = runtime.input_attr.dims[1];
        runtime.model_width = runtime.input_attr.dims[2];
        runtime.model_channel = runtime.input_attr.dims[3];
    }
    runtime.is_quant = !runtime.output_attrs.empty() &&
                       runtime.output_attrs[0].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC &&
                       runtime.output_attrs[0].type == RKNN_TENSOR_INT8;

    std::cout << "[rknn] model=" << model_path
              << " model_type=" << g_model_type
              << " box_threshold=" << g_box_threshold
              << " nms_threshold=" << g_nms_threshold
              << " max_detections=" << g_max_detections
              << " classes=" << class_count() << ":";
    for (int i = 0; i < class_count(); ++i)
        std::cout << (i ? "," : "") << i << ":" << g_class_labels[i];
    std::cout << " inputs=" << runtime.io_num.n_input
              << " outputs=" << runtime.io_num.n_output
              << " quant=" << (runtime.is_quant ? "int8" : "float")
              << " input_name=" << runtime.input_attr.name
              << " input_fmt=" << get_format_string(runtime.input_attr.fmt)
              << " input_type=" << get_type_string(runtime.input_attr.type)
              << " input_dims=";
    for (uint32_t i = 0; i < runtime.input_attr.n_dims; ++i)
        std::cout << (i ? "x" : "") << runtime.input_attr.dims[i];
    std::cout << " model=" << runtime.model_width << "x" << runtime.model_height << "x" << runtime.model_channel << std::endl;

    for (uint32_t i = 0; i < runtime.io_num.n_output; ++i) {
        const auto &attr = runtime.output_attrs[i];
        std::cout << "[rknn_output] index=" << i
                  << " name=" << attr.name
                  << " dims=";
        for (uint32_t d = 0; d < attr.n_dims; ++d)
            std::cout << (d ? "x" : "") << attr.dims[d];
        std::cout << " elems=" << attr.n_elems
                  << " size=" << attr.size
                  << " fmt=" << get_format_string(attr.fmt)
                  << " type=" << get_type_string(attr.type)
                  << " qnt=" << get_qnt_type_string(attr.qnt_type)
                  << " zp=" << attr.zp
                  << " scale=" << attr.scale
                  << std::endl;
    }

    runtime.ready = true;
    return true;
}

// 创建普通 CPU 输出缓冲，用于 RGA-only 或显示链路读取 BGR 图像。
bool init_rga_cpu_output(RgaStats &rga_stats) {
    rga_stats.rga_output_format = RK_FORMAT_BGR_888;
    rga_stats.rgb_size = static_cast<size_t>(rga_stats.output_width) * rga_stats.output_height * 3;
    rga_stats.letterbox_width = rga_stats.output_width;
    rga_stats.letterbox_height = rga_stats.output_height;
    rga_stats.owned_rgb.resize(rga_stats.rgb_size);
    rga_stats.rgb = rga_stats.owned_rgb.data();
    rga_stats.output_fd = -1;
    return rga_stats.rgb != nullptr;
}

bool init_display_output(RgaStats &rga_stats, int width, int height) {
    if (width <= 0 || height <= 0)
        return false;
    if (rga_stats.rgb && rga_stats.output_width == width && rga_stats.output_height == height)
        return true;

    rga_stats.output_width = width;
    rga_stats.output_height = height;
    rga_stats.rga_output_format = RK_FORMAT_BGR_888;
    rga_stats.letterbox = false;
    rga_stats.rgb_size = static_cast<size_t>(width) * height * 3;
    rga_stats.letterbox_x = 0;
    rga_stats.letterbox_y = 0;
    rga_stats.letterbox_width = width;
    rga_stats.letterbox_height = height;
    rga_stats.letterbox_scale = 1.0;
    rga_stats.output_fd = -1;
    rga_stats.owned_rgb.assign(rga_stats.rgb_size, 0);
    rga_stats.rgb = rga_stats.owned_rgb.data();
    return rga_stats.rgb != nullptr;
}

// 把 RKNN 输入内存暴露给 RGA 作为输出目标，减少一次 CPU 侧拷贝。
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

// 对 RGA 已写好的 RGB 输入执行 RKNN 推理，并把输出转成原图坐标检测框。
bool run_rknn_on_rgb(RknnRuntime &runtime,
                     RgaStats &rga_stats,
                     RknnStats &rknn_stats,
                     int src_width,
                     int src_height,
                     std::vector<DetectBox> *detections) {
    if (!runtime.ready || !runtime.input_mem_ready || !rga_stats.rgb)
        return false;

    auto total_begin = std::chrono::steady_clock::now();

    auto run_begin = std::chrono::steady_clock::now();
    int ret = rknn_run(runtime.ctx, nullptr);
    auto run_end = std::chrono::steady_clock::now();

    std::vector<rknn_output> outputs(runtime.io_num.n_output);
    auto get_begin = std::chrono::steady_clock::now();
    if (ret == RKNN_SUCC) {
        for (uint32_t i = 0; i < runtime.io_num.n_output; ++i) {
            outputs[i].index = i;
            outputs[i].want_float = runtime.is_quant ? 0 : 1;
            outputs[i].is_prealloc = 0;
        }
        ret = rknn_outputs_get(runtime.ctx, runtime.io_num.n_output, outputs.data(), nullptr);
    }
    auto get_end = std::chrono::steady_clock::now();

    if (ret != RKNN_SUCC) {
        rknn_stats.errors++;
        std::cerr << "[rknn_error] run failed ret=" << ret << std::endl;
        return false;
    }

    auto post_begin = std::chrono::steady_clock::now();
    if (detections)
        *detections = post_process_yolo11(runtime, outputs, rga_stats, src_width, src_height);
    auto post_end = std::chrono::steady_clock::now();

    rknn_outputs_release(runtime.ctx, runtime.io_num.n_output, outputs.data());
    auto total_end = std::chrono::steady_clock::now();

    rknn_stats.frames++;
    rknn_stats.run_ms += std::chrono::duration<double, std::milli>(run_end - run_begin).count();
    rknn_stats.outputs_get_ms += std::chrono::duration<double, std::milli>(get_end - get_begin).count();
    rknn_stats.postprocess_ms += std::chrono::duration<double, std::milli>(post_end - post_begin).count();
    rknn_stats.total_detect_ms += std::chrono::duration<double, std::milli>(total_end - total_begin).count();
    rknn_stats.total_ms += std::chrono::duration<double, std::milli>(get_end - run_begin).count();
    return true;
}
