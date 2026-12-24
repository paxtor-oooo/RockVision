#include <opencv2/opencv.hpp>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>

// 每路视频只保存最新帧。解码线程写入，推理和拼图线程读取，消费者落后时允许跳帧。
struct Mbuffer{
    // img、宽高、发布序号和 BGR 缓存由 mtx 一起保护，读取时应取得同一帧的完整信息。
    cv::Mat img;
    std::mutex mtx;
    std::condition_variable cv;
    // 每发布一帧递增一次。它是应用内的序号，与压缩包编号、视频时间戳无关。
    uint64_t frame_sequence = 0;
    std::chrono::steady_clock::duration throttle_time{}; // 仅解码线程使用
    int frame_width = 0;
    int frame_height = 0;
    // 本地文件限速：每输出一帧后 sleep，避免倍速（解码可能一包多帧）
    int frame_interval_ms = 0;  // 0 = 不限速
    bool throttle = false;
    // 解码线程在锁外逐行填充，完成后将 Mat 移交给 img，再更新序号。
    cv::Mat nv12_work;
    // 同一帧只做一次 NV12 -> BGR 转换，推理和拼图分支共享结果。
    cv::Mat bgr_img;
    // 仅当该值等于 frame_sequence 且缓存非空时，才可直接复用 BGR 图像。
    uint64_t bgr_sequence = 0;
};
