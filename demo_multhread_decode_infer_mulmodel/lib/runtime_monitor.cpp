#include "runtime_monitor.h"

#include <cstdlib>
#include <regex>
#include <cmath>
#include "streaming_manager.h"

#include <algorithm>
#include <cctype>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>

namespace {

// 硬件节点可能缺失或无读取权限，空值表示数据不可用，不能按零负载处理。
std::optional<std::string> readText(const std::string& path)
{
    std::ifstream input(path);
    std::string value;
    if (!input || !std::getline(input, value))
        return std::nullopt;
    return value;
}

std::string lower(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

struct Temperatures {
    std::optional<double> cpu;
    std::optional<double> npu;
};

// 按温区类型识别传感器，不依赖不同板卡可能变化的 thermal_zone 编号。
Temperatures readTemperatures()
{
    Temperatures result;
    for (int i = 0; i < 32; ++i) {
        const std::string base = "/sys/class/thermal/thermal_zone" + std::to_string(i) + "/";
        auto type = readText(base + "type");
        auto raw_temp = readText(base + "temp");
        if (!type || !raw_temp)
            continue;
        try {
            std::istringstream input(*raw_temp);
            double temp;
            char extra;
            if (!(input >> temp) || input >> extra || !std::isfinite(temp)) continue;
            temp /= 1000.0; // Linux thermal_zone 使用毫摄氏度
            const std::string name = lower(*type);
            std::optional<double>* target = nullptr;
            if (name.find("npu") != std::string::npos) {
                target = &result.npu;
            } else if (name.find("cpu") != std::string::npos ||
                       name.find("soc") != std::string::npos ||
                       name.find("core") != std::string::npos ||
                       name.find("center") != std::string::npos) {
                target = &result.cpu;
            }
            if (!target)
                continue;
            if (!*target || temp > **target)
                *target = temp;
        } catch (const std::exception&) {
        }
    }
    return result;
}

std::optional<uint64_t> readMemoryKb(const std::string& path, const std::string& key)
{
    std::ifstream input(path);
    std::string line;
    while (std::getline(input, line)) {
        if (line.rfind(key, 0) != 0)
            continue;
        std::istringstream values(line.substr(key.size()));
        uint64_t kb = 0;
        if (values >> kb)
            return kb;
    }
    return std::nullopt;
}

// 按核心编号填入负载，缺少某个核心的数据时保留空值，避免后面的数值错位。
std::array<std::optional<double>, 3> readLoads(std::istream& input)
{
    static const std::regex core(R"(\bcore\s*([0-2])\s*:\s*(\d{1,3})\s*%)", std::regex::icase);
    std::array<std::optional<double>, 3> loads{};
    std::string line;
    while (std::getline(input, line)) {
        for (std::sregex_iterator it(line.begin(), line.end(), core), end; it != end; ++it) {
            const int value = std::stoi((*it)[2]);
            if (value <= 100) loads[std::stoi((*it)[1])] = value;
        }
    }
    return loads;
}

// 同一个格式化值同时用于终端和 CSV。
struct Report {
    std::ofstream& csv;
    std::string prefix;
    std::ostringstream log;
    int stream = -1;
    std::string model = "-";
    void row(const std::string& name, int index = -1, const char* type = "-") {
        stream = index;
        model = type;
        log << "\n[monitor] " << name;
        if (stream >= 0) log << " stream=" << stream;
        if (model != "-") log << " model=" << model;
    }
    void value(const std::string& key, std::optional<double> v, const char* unit,
               uint64_t samples = 1) {
        std::ostringstream out;
        if (v) out << std::fixed << std::setprecision(std::string(unit) == "frames" ? 0 : 3) << *v;
        else out << "n/a";
        log << ' ' << key << '=' << out.str();
        if (v && std::string(unit) != "frames") log << ' ' << unit;
        if (csv.is_open())
            csv << prefix << stream << ',' << model << ',' << key << ',' << out.str()
                << ',' << unit << ',' << (v ? samples : 0) << '\n';
    }
    void avg(const char* key, const StageMetric& m) {
        std::optional<double> ms;
        if (m.samples) ms = std::chrono::duration<double, std::milli>(m.total).count() / m.samples;
        value(key, ms, "ms", m.samples);
    }
};
} // namespace

RuntimeMonitor::RuntimeMonitor(StreamingManager& streaming, int stream_count,
                               std::chrono::seconds interval)
    : streaming_manager_(streaming),
      stream_count_(std::clamp(stream_count, 0, int(kMaxMonitoredStreams))), interval_(interval)
{}

RuntimeMonitor::~RuntimeMonitor() { stop(); }

void RuntimeMonitor::start()
{
    if (worker_.joinable()) return;
    if (g_stage_metrics.detailed) {
        const char* path = std::getenv("MONITOR_CSV");
        if (!path || !*path) path = "monitor.csv";
        csv_.open(path, std::ios::app);
        if (!csv_) std::cerr << "[monitor] cannot open " << path << std::endl;
        else if (csv_.tellp() == 0)
            csv_ << "timestamp_ms,window_s,mode,stream,model,metric,value,unit,samples\n";
    }
    const auto stats = streaming_manager_.getStats();
    previous_encoded_ = stats.frames_encoded;
    previous_sent_ = stats.frames_sent;
    g_stage_metrics.take();
    previous_cpu_time_ = std::clock();
    previous_time_ = MonitorClock::now();
    stop_requested_ = false;
    worker_ = std::thread(&RuntimeMonitor::run, this);
}

void RuntimeMonitor::stop()
{
    if (!worker_.joinable()) return;
    {
        std::lock_guard<std::mutex> lock(wait_mutex_);
        stop_requested_ = true;
    }
    wait_cv_.notify_all();
    worker_.join();
    if (csv_.is_open()) csv_.close();
}

// 按固定周期获取统计快照。收到停止通知时仍输出最后一段数据，帧率使用实际经过的秒数。
void RuntimeMonitor::run()
{
    for (;;) {
        std::unique_lock<std::mutex> lock(wait_mutex_);
        bool done = wait_cv_.wait_until(lock, previous_time_ + interval_,
                                       [this] { return stop_requested_; });
        lock.unlock();
        auto snapshot = g_stage_metrics.take();
        const auto now = MonitorClock::now();
        const double elapsed = std::chrono::duration<double>(now - previous_time_).count();
        previous_time_ = now;
        if (elapsed > 0) printSnapshot(elapsed, snapshot);
        if (done) break;
    }
}

void RuntimeMonitor::printSnapshot(double seconds, const MonitorWindow& w)
{
    const auto cpu = std::clock();
    const auto stats = streaming_manager_.getStats();
    const auto stamp = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    Report r{csv_, std::to_string(stamp) + "," + std::to_string(seconds) + "," + stats.mode + ",", {}};
    r.log << "[monitor] timestamp_ms=" << stamp << " window_s=" << seconds;
    auto fps = [&](const char* key, uint64_t n) { r.value(key, n / seconds, "fps", n); };
    uint64_t total = 0;
    // 成功推理的计数单位是完成融合的帧，每帧的三个模型任务合计一次。
    for (int i = 0; i < stream_count_; ++i) {
        const auto& s = w.streams[i];
        r.row("channel", i);
        fps("decode", s.decoded);
        fps("infer", s.inference.samples);
        total += s.inference.samples;
        r.avg("infer_avg", s.inference);
        r.value("infer_failed", s.failed, "frames", s.failed);
        if (!g_stage_metrics.detailed) continue;
        r.avg("publish_interval", s.publish_interval);
        r.avg("infer_interval", s.infer_interval);
        r.value("skipped", s.skipped, "frames", s.skipped);
        std::optional<double> rate;
        if (s.advanced) rate = 100.0 * s.skipped / s.advanced;
        r.value("skip_rate", rate, "%", s.advanced);
        r.row("stages", i);
        r.avg("decode_call", s.decode);
        r.avg("nv12_bgr", s.nv12_to_bgr);
        r.avg("resize", s.resize);
        r.avg("bgr_rgb", s.bgr_to_rgb);
        // 从同帧任务提交到全部返回的时长，可能与其他帧的执行时间重叠。
        r.avg("group_wait", s.wait);
        r.avg("fusion", s.fusion);
        const char* names[] = {"person", "helmet", "callplay"};
        for (size_t j = 0; j < s.models.size(); ++j) {
            const auto& m = s.models[j];
            r.row("task", i, names[j]);
            r.avg("queue_wait", m.queue);
            r.avg("execute", m.execute);
            r.avg("rknn_run", m.rknn_run);
            r.avg("parse", m.parse);
            r.avg("nms", m.nms);
        }
    }
    r.row(std::string("output mode=") + stats.mode);
    fps("infer_total", total);
    // 输出管理器提供累计值，计算窗口帧率时先减去上一次快照。
    fps("encode", stats.frames_encoded - previous_encoded_);
    fps("output", stats.frames_sent - previous_sent_);
    previous_encoded_ = stats.frames_encoded;
    previous_sent_ = stats.frames_sent;
    r.value("sent", stats.frames_sent, "frames");
    r.value("queue_dropped", stats.frames_dropped, "frames");
    r.value("encode_failed", stats.encode_failed, "frames");
    r.value("no_packet", stats.no_packet, "frames");
    r.value("send_failed", stats.send_failed, "frames");
    r.value("queue", stats.queue_depth, "frames");
    if (g_stage_metrics.detailed) {
        r.avg("bgr_i420", w.bgr_to_i420);
        r.avg("mpp_encode", w.mpp_encode);
        r.avg("rtmp_send", w.rtmp_send);
    }
    r.row("system");
    std::optional<double> usage;
    // 进程 CPU 时间包含各线程消耗，以一个核心满载为 100%，多核并行时可以超过 100%。
    if (cpu != std::clock_t(-1) && previous_cpu_time_ != std::clock_t(-1) && cpu >= previous_cpu_time_)
        usage = 100.0 * (cpu - previous_cpu_time_) / (CLOCKS_PER_SEC * seconds);
    previous_cpu_time_ = cpu;
    r.value("cpu", usage, "%");
    auto memory = [&](const char* name, const char* path, const char* key) {
        auto kb = readMemoryKb(path, key);
        std::optional<double> mib;
        if (kb) mib = *kb / 1024.0;
        r.value(name, mib, "MiB");
    };
    memory("rss", "/proc/self/status", "VmRSS:");
    memory("peak_rss", "/proc/self/status", "VmHWM:");
    memory("mem_available", "/proc/meminfo", "MemAvailable:");
    const auto temps = readTemperatures();
    r.value("cpu_temp", temps.cpu, "C");
    r.value("npu_temp", temps.npu, "C");
    std::ifstream input("/sys/kernel/debug/rknpu/load");
    auto loads = readLoads(input);
    for (size_t i = 0; i < loads.size(); ++i)
        r.value("npu_core" + std::to_string(i), loads[i], "%");
    std::cout << r.log.str() << std::endl;
    if (csv_.is_open() && !csv_.flush()) {
        std::cerr << "[monitor] CSV write failed, continuing with console only\n";
        csv_.close();
    }
}
