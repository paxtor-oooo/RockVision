// 程序入口。每路解码线程发布最新图像，推理和拼图分别读取，拼好的画面由输出线程编码。
// 阅读推理流程时，先看 inferenceScheduler 的三个回调，再看 InferencePool 如何调度它们。
#include <iostream>
#include <memory>
#include "inference_pool.hpp"
#include <array>
#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstring>
#include <cstdlib>
#include <chrono>
#include <thread>
#include <string>
#include "stream_loader.h"
#include "rknnPool.hpp"
#include "streaming_manager.h"
#include "runtime_monitor.h"
#include "detection_fusion_manager.h"

const char *model_person = "../../models/person_relu.rknn";
const char *model_helmet = "../../models/helmet_relu.rknn";
const char *model_callplay = "../../models/callplay_relu.rknn";
StreamLoaderManager &manager = StreamLoaderManager::getInstance();

// 每路保存最近一次成功发布的检测框及其原图尺寸。两者受同一把锁保护。
struct StreamDetectionState {
    std::mutex mutex;
    std::vector<FusedDetection> detections;
    int source_width = 0;
    int source_height = 0;
};

std::array<StreamDetectionState, kMaxMonitoredStreams> detection_states;

StreamingManager streaming_manager;

DetectionFusionManager fusion_manager;

std::atomic<bool> app_stop{false};
std::array<std::string, kMaxMonitoredStreams> configured_stream_urls;

// 信号处理函数只发出退出请求，线程等待和资源释放留给主线程。
void handle_signal(int)
{
    app_stop.store(true, std::memory_order_relaxed);
}

// 获取最新 BGR 帧。转换结果按 frame_sequence 缓存，避免推理和拼图各做一次颜色转换。
// 推理传入上次选中的序号以跳过重复帧，拼图允许重复读取。返回的 Mat 共享缓存，只能读。
bool getLatestBgrFrame(StreamLoader *loader, cv::Mat &bgr,
                       int &frame_width, int &frame_height,
                       uint64_t *sequence = nullptr, uint64_t previous = 0)
{
    if (!loader)
        return false;

    std::lock_guard<std::mutex> lock(loader->buffer.mtx);
    if (loader->buffer.img.empty() || loader->buffer.frame_width <= 0 ||
        loader->buffer.frame_height <= 0)
        return false;

    const uint64_t current_sequence = loader->buffer.frame_sequence;
    if (sequence && current_sequence == previous) return false;
    if (loader->buffer.bgr_sequence != current_sequence ||
        loader->buffer.bgr_img.empty()) {
        StageTimer timer(g_stage_metrics.window.streams[loader->stream_loader_id].nv12_to_bgr);
        // 已交给拼图或推理线程的旧缓存仍可能被读取。
        cv::Mat converted;
        cv::cvtColor(loader->buffer.img, converted,
                     cv::COLOR_YUV2BGR_NV12);
        loader->buffer.bgr_img = std::move(converted);
        loader->buffer.bgr_sequence = current_sequence;
    }

    bgr = loader->buffer.bgr_img;
    frame_width = loader->buffer.frame_width;
    frame_height = loader->buffer.frame_height;
    if (sequence)
        *sequence = current_sequence;
    return !bgr.empty();
}

// 拼图按输出节奏运行，使用各路最新可用的图像和检测结果，两者可能来自不同帧。
void combineImage(StreamLoaderManager &manager)
{
    const int output_height = manager.num_stream > 4 ? 1080 : 720;
    const int target_fps = 24; // 目标帧率
    const int frame_interval_ms = 1000 / target_fps; // 每帧间隔（毫秒）
    auto last_frame_time = std::chrono::steady_clock::now();
    
    while (!app_stop.load(std::memory_order_relaxed))
    {
        auto current_time = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(current_time - last_frame_time).count();
        
        if (elapsed < frame_interval_ms) {
            std::this_thread::sleep_for(std::chrono::milliseconds(frame_interval_ms - elapsed));
            current_time = std::chrono::steady_clock::now();
        }
        last_frame_time = current_time;
        
        cv::Mat combinedImage(output_height, 1280, CV_8UC3, cv::Scalar(0, 0, 0));
        bool has_frame = false;
        const int tile_w = 640, tile_h = 360;

        for (int i = 0; i < manager.num_stream; ++i)
        {
            cv::Mat local_img;
            int source_width = 0;
            int source_height = 0;
            if (!getLatestBgrFrame(manager.stream_loaders[i], local_img,
                                   source_width, source_height))
                continue;

            int row = i / 2, col = i % 2;
            int x = col * tile_w, y = row * tile_h;
            // tile 是拼图的一块视图，在它上面绘制会直接修改整张拼图。
            cv::Mat tile = combinedImage(cv::Rect(x, y, tile_w, tile_h));
            if (local_img.empty() || source_width <= 0 || source_height <= 0)
                continue;
            if (local_img.cols == tile_w && local_img.rows == tile_h) {
                // 常见的 640x360 源无需插值，直接复制到拼图 ROI。
                local_img.copyTo(tile);
            } else {
                cv::resize(local_img, tile, cv::Size(tile_w, tile_h),
                           0.0, 0.0, cv::INTER_LINEAR);
            }

            // 锁内复制结果，锁外按横纵比例缩放。坐标以子画面左上角为原点，无需再加拼图偏移。
            std::vector<FusedDetection> scaled_detections;
            {
                std::lock_guard<std::mutex> lock(detection_states[i].mutex);
                scaled_detections = detection_states[i].detections;
                if (detection_states[i].source_width > 0)
                    source_width = detection_states[i].source_width;
                if (detection_states[i].source_height > 0)
                    source_height = detection_states[i].source_height;
            }
            const float scale_x = source_width > 0 ? tile_w / static_cast<float>(source_width) : 1.0f;
            const float scale_y = source_height > 0 ? tile_h / static_cast<float>(source_height) : 1.0f;
            for (auto &detection : scaled_detections) {
                detection.bbox.x *= scale_x;
                detection.bbox.y *= scale_y;
                detection.bbox.width *= scale_x;
                detection.bbox.height *= scale_y;
            }
            fusion_manager.drawFusedDetections(tile, scaled_detections);
            has_frame = true;
        }

        if (!has_frame)
            continue;

        StreamingData stream_data;
        stream_data.stream_id = 0;
        stream_data.frame = std::move(combinedImage);
        stream_data.timestamp = std::chrono::system_clock::now();
        // 检测框已画入拼图，输出端不再按单路坐标绘制。
        memset(&stream_data.person_results, 0, sizeof(detect_result_group_t));
        memset(&stream_data.helmet_results, 0, sizeof(detect_result_group_t));
        memset(&stream_data.callplay_results, 0, sizeof(detect_result_group_t));
        
        streaming_manager.addStreamingData(std::move(stream_data));
    }
}

// 第一维对应 NPU 核心，第二维依次为人员、安全帽和手机行为。同一核心的模型由一个线程独占。
using ModelBank = std::array<std::array<std::unique_ptr<rknn_lite>, 3>, 3>;

// 启动时加载全部九个上下文，确认输入宽高一致后，三个模型才能复用一次缩放和颜色转换。
void loadModels(ModelBank& models)
{
    const char* paths[] = {model_person, model_helmet, model_callplay};
    const DetectionType types[] = {DetectionType::Person, DetectionType::Helmet,
                                   DetectionType::CallPlay};
    for (int core = 0; core < 3; ++core) {
        for (int m = 0; m < 3; ++m) {
            auto& model = models[core][m];
            model = std::make_unique<rknn_lite>(paths[m], core, m == 0 ? 1 : 2,
                                                static_cast<int>(types[m]));
            if (model->inputWidth() != models[0][0]->inputWidth() ||
                model->inputHeight() != models[0][0]->inputHeight())
                throw std::runtime_error("RKNN model input dimensions differ");
        }
    }
}

// 每个在途帧独占一个槽位。RGB 图像只读，三个结果区分别由对应模型任务写入。
struct InferenceFrame {
    cv::Mat rgb;
    int width = 0, height = 0;
    uint64_t sequence = 0;
    MonitorClock::time_point start, queued, finished;
    std::array<detect_result_group_t, 3> results{};
};

void inferenceScheduler(const ModelBank& models, int capacity)
{
    InferencePool<InferenceFrame> pool(capacity);
    std::array<uint64_t, kMaxMonitoredStreams> last_sequences{};
    cv::Mat resized(models[0][0]->inputHeight(), models[0][0]->inputWidth(), CV_8UC3);
    // 逐帧样本用于离线计算延迟分位数。相对时间便于剔除启动预热和退出阶段。
    const auto epoch = MonitorClock::now();
    std::ofstream samples;
    if (const char* path = std::getenv("INFER_SAMPLES"); path && *path) {
        samples.open(path, std::ios::app | std::ios::ate);
        if (!samples) throw std::runtime_error("Cannot open INFER_SAMPLES");
        if (samples.tellp() == 0)
            samples << "elapsed_ms,stream,sequence,latency_us,success\n";
    }

    // 选中最新帧后立即记下序号。即使后续推理失败，也不会反复处理这一帧。
    auto prepare = [&](int i, InferenceFrame& f) {
        cv::Mat bgr;
        try {
            if (!getLatestBgrFrame(manager.stream_loaders[i], bgr, f.width, f.height,
                                   &f.sequence, last_sequences[i]))
                return false;
            f.start = MonitorClock::now();
            g_stage_metrics.selectFrame(i, last_sequences[i], f.sequence);
            last_sequences[i] = f.sequence;
            auto& stages = g_stage_metrics.window.streams[i];
            {
                StageTimer timer(stages.resize);
                cv::resize(bgr, resized, resized.size(), 0.0, 0.0, cv::INTER_LINEAR);
            }
            StageTimer timer(stages.bgr_to_rgb);
            cv::cvtColor(resized, f.rgb, cv::COLOR_BGR2RGB);
            return true;
        } catch (const cv::Exception& e) {
            g_stage_metrics.finish(i, f.start, false);
            std::cerr << "Preprocessing failed for stream " << i << ": " << e.what() << '\n';
            return false;
        }
    };

    // core 决定使用哪组实例，m 决定模型和结果位置。排队耗时从同帧任务入队时开始计算。
    auto execute = [&](int core, int m, int i, InferenceFrame& f) {
        auto& metrics = g_stage_metrics.window.streams[i].models[m];
        StageTimer(metrics.queue, f.queued).stop();
        StageTimer timer(metrics.execute);
        const int status = models[core][m]->interf(f.rgb, f.width, f.height, f.results[m], metrics);
        if (status < 0)
            std::cerr << "RKNN core=" << core << " model=" << m << " error=" << status << '\n';
        return status >= 0;
    };

    // 三个任务都已返回才会进入这里。任一失败时保留上一份完整结果，整帧只计一次失败。
    auto finish = [&](int i, InferenceFrame& f, bool ok) {
        auto& stages = g_stage_metrics.window.streams[i];
        if (g_stage_metrics.detailed) {
            std::lock_guard<std::mutex> lock(g_stage_metrics.mutex);
            // 计到最后一个任务结束，不包含调度线程取出完成帧之前的等待。
            stages.wait.add(f.finished - f.queued);
        }
        if (ok) {
            StageTimer fusion(stages.fusion);
            auto fused = fusion_manager.fuseDetections(f.results[0], f.results[1], f.results[2]);
            fusion.stop();
            auto& state = detection_states[i];
            std::lock_guard<std::mutex> lock(state.mutex);
            state.detections = std::move(fused);
            state.source_width = f.width;
            state.source_height = f.height;
        } else {
            std::cerr << "RKNN failure: stream=" << i << " sequence=" << f.sequence << '\n';
        }
        // 单帧延迟包含预处理、排队、模型执行和融合发布，不含后续拼图与编码。
        const auto end = MonitorClock::now();
        g_stage_metrics.finish(i, f.start, ok);
        if (samples.is_open()) {
            using namespace std::chrono;
            samples << duration_cast<milliseconds>(end - epoch).count() << ',' << i << ','
                    << f.sequence << ',' << duration_cast<microseconds>(end - f.start).count()
                    << ',' << ok << '\n';
        }
    };
    pool.run(manager.num_stream, app_stop, prepare, execute, finish);
}

int main(int argc, char *argv[])
{
    // 多路场景由应用线程负责并发，避免 OpenCV 再嵌套创建工作线程。
    int opencv_threads = 2;
    const char* detail = std::getenv("MONITOR_DETAIL");
    g_stage_metrics.detailed = detail && std::string(detail) == "1";
    if (const char *value = std::getenv("OPENCV_THREADS")) {
        try { opencv_threads = std::max(1, std::stoi(value)); }
        catch (...) { }
    }
    cv::setNumThreads(opencv_threads);
    std::cout << "OpenCV threads=" << cv::getNumThreads() << std::endl;

    if (argc < 2)
    {
        std::cerr << "Usage: " << argv[0] << " <stream_count> [rtmp_url|off]\n";
        return -1;
    }

    try
    {
        manager.num_stream = std::stoi(argv[1]);
    }
    catch (const std::exception &)
    {
        std::cerr << "stream_count must be an integer\n";
        return -1;
    }
    manager.num_stream = std::clamp(manager.num_stream, 1, 6);
    manager.num_stream = std::min<int>(manager.num_stream, static_cast<int>(manager.urls.size()));
    for (int i = 0; i < manager.num_stream; ++i) {
        const std::string key = "STREAM_URL_" + std::to_string(i);
        if (const char *value = std::getenv(key.c_str()); value && *value) {
            configured_stream_urls[i] = value;
            manager.urls[i] = configured_stream_urls[i].c_str();
        }
    }
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    
    // 初始化推流配置
    StreamingConfig stream_config;
    stream_config.rtmp_url = "rtmp://192.168.137.1/live/livestream";
    if (const char *value = std::getenv("RTMP_URL"); value && *value)
        stream_config.rtmp_url = value;
    stream_config.width = 1280;
    stream_config.height = manager.num_stream > 4 ? 1080 : 720;
    stream_config.fps = 24;
    stream_config.bitrate = 2000000;
    stream_config.enable_rtmp = true;
    // 检测框已在缩放后的子画面中绘制，推流线程只读帧数据。
    stream_config.draw_detections = false;
    if (argc >= 3)
    {
        std::string output_arg(argv[2]);
        if (output_arg == "off")
            stream_config.enable_rtmp = false;
        else
            stream_config.rtmp_url = output_arg;
    }
    
    // 容量限制同时处理的帧数。默认两帧，每路至多一帧，工作线程数始终为三。
    int capacity = 2;
    if (const char* value = std::getenv("INFER_POOL_SIZE")) {
        if (std::strlen(value) != 1 || *value < '1' || *value > '6') {
            std::cerr << "INFER_POOL_SIZE must be 1..6" << std::endl;
            return -1;
        }
        capacity = *value - '0';
    }
    ModelBank models;
    try {
        loadModels(models);
    } catch (const std::exception& e) {
        std::cerr << "Model initialization failed: " << e.what() << std::endl;
        return -1;
    }

    // 初始化推流管理器
    if (!streaming_manager.initialize(stream_config)) {
        std::cerr << "Failed to initialize streaming manager" << std::endl;
        return -1;
    }
    
    streaming_manager.startStreaming();
    
    // 先加载所有解码流。
    int loaded_streams = 0;
    for (int i = 0; i < manager.num_stream; ++i)
    {
        if (!manager.load_stream(i))
        {
            app_stop.store(true);
            break;
        }
        ++loaded_streams;
    }
    manager.num_stream = loaded_streams;
    if (manager.num_stream == 0)
    {
        streaming_manager.stopStreaming();
        return -1;
    }

    // 同一路不能同时占两个槽位，多出的槽位没有用途。
    capacity = std::min(capacity, manager.num_stream);
    std::cout << "Inference pool=" << capacity << " workers=3 contexts=9" << std::endl;
    RuntimeMonitor runtime_monitor(streaming_manager, manager.num_stream);
    runtime_monitor.start();
    bool scheduler_failed = false;
    std::thread inference_thread([&] {
        try {
            inferenceScheduler(models, capacity);
        } catch (const std::exception& e) {
            std::cerr << "Scheduler failed: " << e.what() << std::endl;
            scheduler_failed = true;
            app_stop.store(true);
        }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    std::thread readerThread(combineImage, std::ref(manager));
    readerThread.join();

    // 拼图线程已退出。先通知各路停止读包，再等待推理排空，最后才能销毁解码缓冲区。
    app_stop.store(true);
    for (auto *loader : manager.stream_loaders)
    {
        if (loader)
        {
            loader->stopFlag.store(true);
            loader->buffer.cv.notify_all();
        }
    }

    streaming_manager.stopStreaming();

    if (inference_thread.joinable())
        inference_thread.join();

    for (int i = 0; i < manager.num_stream; ++i)
        manager.unload_stream(i);

    // 所有指标生产线程退出后，再统计最后一个不足完整周期的窗口。
    runtime_monitor.stop();
    return scheduler_failed ? -1 : 0;
}
