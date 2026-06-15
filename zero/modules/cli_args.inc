std::vector<std::string> split_csv(const std::string &value) {
    std::vector<std::string> items;
    std::stringstream ss(value);
    std::string item;
    while (std::getline(ss, item, ',')) {
        size_t begin = item.find_first_not_of(" \t\r\n");
        size_t end = item.find_last_not_of(" \t\r\n");
        if (begin != std::string::npos)
            items.push_back(item.substr(begin, end - begin + 1));
    }
    return items;
}

bool load_labels_file(const std::string &path) {
    std::ifstream file(path);
    if (!file) {
        std::cerr << "[args_error] read labels file failed: " << path << std::endl;
        return false;
    }
    std::vector<std::string> labels;
    std::string line;
    while (std::getline(file, line)) {
        size_t begin = line.find_first_not_of(" \t\r\n");
        size_t end = line.find_last_not_of(" \t\r\n");
        if (begin != std::string::npos)
            labels.push_back(line.substr(begin, end - begin + 1));
    }
    if (labels.empty()) {
        std::cerr << "[args_error] labels file is empty: " << path << std::endl;
        return false;
    }
    g_class_labels = std::move(labels);
    return true;
}

bool parse_float_arg(const char *name, const char *value, float &out) {
    char *end = nullptr;
    float parsed = std::strtof(value, &end);
    if (!end || *end != '\0') {
        std::cerr << "[args_error] invalid " << name << "=" << value << std::endl;
        return false;
    }
    out = parsed;
    return true;
}

bool parse_int_arg(const char *name, const char *value, int &out) {
    char *end = nullptr;
    long parsed = std::strtol(value, &end, 10);
    if (!end || *end != '\0') {
        std::cerr << "[args_error] invalid " << name << "=" << value << std::endl;
        return false;
    }
    out = static_cast<int>(parsed);
    return true;
}

void print_usage(const char *prog) {
    std::cout
        << "Usage: " << prog << " [rtsp_url] [run_seconds] [model_path] [options]\n"
        << "Options:\n"
        << "  --url <rtsp_url>              RTSP 地址\n"
        << "  --seconds <n>                 运行秒数\n"
        << "  --model <path>                RKNN 模型路径\n"
        << "  --model-type <name>           模型后处理类型，当前支持 yolo11\n"
        << "  --labels <a,b,c>              类别名，逗号分隔\n"
        << "  --labels-file <path>          类别文件，每行一个类别\n"
        << "  --box-threshold <float>       检测置信度阈值\n"
        << "  --nms-threshold <float>       NMS 阈值\n"
        << "  --max-detections <n>          最大输出框数量\n"
        << "  --show                        显示画面\n"
        << "  --decode-only|--rga-only|--sync|--async\n"
        << "  --help                        显示帮助\n";
}

