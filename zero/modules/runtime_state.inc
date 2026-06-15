// 进程级运行开关：信号处理、主循环、解码排空和异步线程都会读取它。
std::atomic<bool> g_running{true};

// 模型、类别和阈值从执行参数注入；这里仅保留可运行默认值。
std::vector<std::string> g_class_labels = {"Hardhat", "NO-Hardhat", "Safety Vest", "NO-Safety Vest"};
int g_max_detections = 128;
float g_box_threshold = 0.5f;
float g_nms_threshold = 0.5f;
std::string g_model_type = "yolo11";

int class_count() {
    return static_cast<int>(g_class_labels.size());
}

// 单个检测框，坐标已经映射回原始视频帧。
struct DetectBox {
    cv::Rect rect;
    int cls_id = 0;
    float score = 0.0f;
};

// 用于异步显示对齐的单帧检测结果。
struct AsyncDetectResult {
    uint64_t frame_id = 0;
    std::vector<DetectBox> boxes;
    double rknn_ms = 0.0;
};

// 用于显示线程读取的最新检测结果。
struct DetectResult {
    std::vector<DetectBox> boxes;
    double rknn_ms = 0.0;
};

std::mutex g_result_mutex;
DetectResult g_latest_result;

// 性能测试模式：从只解码到同步/异步 AI 推理逐级打开链路。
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
    double run_ms = 0.0;
    double outputs_get_ms = 0.0;
    double postprocess_ms = 0.0;
    double total_detect_ms = 0.0;
};

// RKNN 运行态：模型输入输出属性、零拷贝输入内存和模型尺寸都集中在这里。
struct RknnRuntime {
    rknn_context ctx = 0;
    rknn_input_output_num io_num{};
    rknn_tensor_attr input_attr{};
    rknn_tensor_attr input_mem_attr{};
    rknn_tensor_mem *input_mem = nullptr;
    std::vector<rknn_tensor_attr> output_attrs;
    int model_width = 640;
    int model_height = 640;
    int model_channel = 3;
    bool is_quant = false;
    bool ready = false;
    bool input_mem_ready = false;
};

// RGA 运行态和统计：负责把 MPP 解码出的 NV12 帧缩放/转色到 RGB/BGR。
// output_fd >= 0 时优先走 fd 路径，否则使用虚拟地址；letterbox 用于保持模型输入比例。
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
    bool letterbox = false;
    int letterbox_x = 0;
    int letterbox_y = 0;
    int letterbox_width = 640;
    int letterbox_height = 640;
    double letterbox_scale = 1.0;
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

// 解码链路统计：记录包、帧、错误、丢帧和周期性日志所需的时间基准。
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

// 异步推理只保留最新一帧：推理来不及时主动丢弃旧帧，避免延迟持续累积。
struct AsyncPendingFrame {
    uint64_t frame_id = 0;
    MppFrame frame = nullptr;
};

struct AsyncRknnWorker {
    std::mutex mutex;
    std::condition_variable cv;
    std::thread thread;
    AsyncPendingFrame pending;
    std::queue<AsyncDetectResult> results;
    bool stop = false;
    uint64_t dropped = 0;
};

struct DisplayFrameBuffer {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> bgr;
};

struct DisplayBufferPool {
    uint64_t next_frame_id = 1;
    size_t max_frames = 8;
    std::map<uint64_t, DisplayFrameBuffer> frames;
};
