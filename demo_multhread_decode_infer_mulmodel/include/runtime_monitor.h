#pragma once

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <mutex>
#include <thread>

class StreamingManager;
using MonitorClock = std::chrono::steady_clock;
constexpr std::size_t kMaxMonitoredStreams = 6;

// 每个阶段独立累计总时长和样本数。有些帧没有候选框，因此 NMS 的样本数可能少于推理次数。
struct StageMetric {
    uint64_t samples = 0;
    MonitorClock::duration total{};
    void add(MonitorClock::duration elapsed) { ++samples; total += elapsed; }
};

// execute 包含输入复制、rknn_run 和后处理，计算整帧耗时时不能把这些子阶段再次相加。
struct ModelMetrics {
    StageMetric queue, execute, rknn_run, parse, nms;
};

struct StreamMetrics {
    uint64_t decoded = 0, failed = 0, skipped = 0, advanced = 0;
    StageMetric inference, publish_interval, infer_interval;
    StageMetric decode, nv12_to_bgr, resize, bgr_to_rgb, wait, fusion;
    std::array<ModelMetrics, 3> models{};
};

struct MonitorWindow {
    std::array<StreamMetrics, kMaxMonitoredStreams> streams{};
    StageMetric bgr_to_i420, mpp_encode, rtmp_send;
};

// 只在提交样本和切换窗口时加锁。计时、硬件读取和文件写入均在锁外。
struct StageMetrics {
    bool detailed = false; // 启动工作线程之前设置
    MonitorWindow window;
    std::mutex mutex;
    std::array<MonitorClock::time_point, kMaxMonitoredStreams> last_publish{}, last_success{};

    // 在同一临界区复制并清零窗口。上次发布和推理成功的时刻保留，用于计算跨窗口间隔。
    MonitorWindow take() {
        std::lock_guard<std::mutex> guard(mutex);
        auto snapshot = window;
        window = {};
        return snapshot;
    }
    void publish(int i) {
        std::lock_guard<std::mutex> guard(mutex);
        auto& s = window.streams[i];
        ++s.decoded;
        if (detailed) interval(s.publish_interval, last_publish[i], MonitorClock::now());
    }
    // 按相邻两次选中的序号计算跳帧。例如从 9 到 12，前进 3 帧，跳过 10 和 11。
    void selectFrame(int i, uint64_t previous, uint64_t current) {
        if (!detailed || !previous || current <= previous) return;
        std::lock_guard<std::mutex> guard(mutex);
        auto& s = window.streams[i];
        s.advanced += current - previous;
        s.skipped += current - previous - 1;
    }
    // 完整结果发布一次才算一次成功推理。失败只累计帧数，不更新成功间隔。
    void finish(int i, MonitorClock::time_point start, bool success) {
        const auto now = MonitorClock::now();
        std::lock_guard<std::mutex> guard(mutex);
        auto& s = window.streams[i];
        if (!success) { ++s.failed; return; }
        s.inference.add(now - start);
        if (detailed) interval(s.infer_interval, last_success[i], now);
    }
private:
    static void interval(StageMetric& metric, MonitorClock::time_point& last,
                         MonitorClock::time_point now) {
        if (last != MonitorClock::time_point{}) metric.add(now - last);
        last = now;
    }
};

inline StageMetrics g_stage_metrics;

// 作用域结束时自动记一次耗时。提前调用 stop 会解除绑定，析构时不会重复记账。
class StageTimer {
public:
    explicit StageTimer(StageMetric& metric, MonitorClock::time_point start = timestamp())
        : metric_(g_stage_metrics.detailed ? &metric : nullptr), start_(start) {}
    StageTimer(const StageTimer&) = delete;
    StageTimer& operator=(const StageTimer&) = delete;
    ~StageTimer() { stop(); }
    static MonitorClock::time_point timestamp() {
        return g_stage_metrics.detailed ? MonitorClock::now() : MonitorClock::time_point{};
    }
    // excluded 用于扣除本地播放限速的休眠时间，避免把休眠算作硬件解码耗时。
    void stop(MonitorClock::duration excluded = {}) {
        if (!metric_) return;
        const auto elapsed = MonitorClock::now() - start_ - excluded;
        std::lock_guard<std::mutex> guard(g_stage_metrics.mutex);
        metric_->add(elapsed);
        metric_ = nullptr;
    }
private:
    StageMetric* metric_;
    MonitorClock::time_point start_;
};

class RuntimeMonitor {
public:
    RuntimeMonitor(StreamingManager& streaming, int stream_count,
                   std::chrono::seconds interval = std::chrono::seconds(2));
    ~RuntimeMonitor();
    void start();
    void stop();
private:
    void run();
    void printSnapshot(double elapsed_seconds, const MonitorWindow& snapshot);
    StreamingManager& streaming_manager_;
    int stream_count_;
    std::chrono::seconds interval_;
    bool stop_requested_ = false;
    std::thread worker_;
    std::mutex wait_mutex_;
    std::condition_variable wait_cv_;
    uint64_t previous_encoded_ = 0, previous_sent_ = 0;
    std::clock_t previous_cpu_time_{};
    MonitorClock::time_point previous_time_{};
    std::ofstream csv_;
};
