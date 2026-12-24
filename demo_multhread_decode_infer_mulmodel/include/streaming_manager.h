#pragma once
#include <opencv2/opencv.hpp>
#include <thread>
#include <mutex>
#include <queue>
#include <atomic>
#include <vector>
#include "postprocess.h"
#include <condition_variable>
#include "mpp_encoder.h"
// 输出队列的一项代表一张完整拼图。主流程已在各子画面绘制检测框，三个原始结果字段留空。
struct StreamingData {
    int stream_id;
    cv::Mat frame;
    detect_result_group_t person_results;    // 人员检测结果
    detect_result_group_t helmet_results;   // 安全帽检测结果
    detect_result_group_t callplay_results; // 通话/游戏检测结果
    std::chrono::system_clock::time_point timestamp;
};

// 推流配置
struct StreamingConfig {
    std::string rtmp_url;  // 可填 RTMP 地址或本地 FLV 文件路径
    std::string rtsp_url;  // 预留的 RTSP 输出地址
    int width = 1280;              // 推流分辨率宽度
    int height = 720;               // 推流分辨率高度
    int fps = 25;                   // 推流帧率
    int bitrate = 2000000;          // 推流码率
    bool enable_rtmp = true;         // 是否启用RTMP推流
    bool enable_rtsp = false;        // 是否启用RTSP推流
    bool draw_detections = true;    // 是否在推流中绘制检测框
};

// 拼图线程生产画面，输出线程负责编码和写出，监控线程通过 getStats 读取统计快照。
class StreamingManager {
public:
    StreamingManager();
    ~StreamingManager();
    
    // 初始化推流
    bool initialize(const StreamingConfig& config);
    
    // 移动拼图到有界队列。队列满时优先丢弃旧画面，避免生产者等待网络。
    void addStreamingData(StreamingData data);
    
    // 启动推流线程
    void startStreaming();
    
    // 停止推流
    void stopStreaming();
    
    // 检查推流状态
    bool isStreaming() const { return streaming_active_.load(); }
    
    // 除队列深度外，各帧数为累计值。编码成功后仍可能写出失败，因此分别计数。
    struct StreamingStats {
        uint64_t frames_sent = 0;
        uint64_t frames_dropped = 0;
        uint64_t frames_encoded = 0;
        uint64_t encode_failed = 0;
        uint64_t no_packet = 0;
        uint64_t send_failed = 0;
        const char* mode = "off";
        std::size_t queue_depth = 0;
    };
    StreamingStats getStats() const;

private:
    // 推流线程函数
    void streamingWorker();
    
    // 绘制检测结果到图像上
    void drawDetections(cv::Mat& frame, const StreamingData& data);
    
    // 创建JSON格式的检测结果
    std::string createDetectionJSON(const StreamingData& data);
    
    // RTMP推流相关
    bool initializeRTMP();
    void sendRTMPFrame(const cv::Mat& frame);
    
    // RTSP 输出为预留接口，目前没有建立会话或传输数据。
    bool initializeRTSP();
    bool sendRTSPFrame(const cv::Mat& frame);

private:
    StreamingConfig config_;
    std::atomic<bool> streaming_active_;
    std::atomic<bool> should_stop_;
    
    // 推流队列
    std::queue<StreamingData> streaming_queue_;
    std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    // 监控只需读取最近一次更新的深度，不能据此判断是否可以直接出队。
    std::atomic<std::size_t> queue_depth_{0};
    
    // 推流线程
    std::thread streaming_thread_;
    
    // FFmpeg相关
    void* avformat_context_;
    // 使用 MPP 进行硬编码，不再使用 FFmpeg 软编码
    MppEncoder* mpp_encoder_ = nullptr;
    std::vector<uint8_t> encoded_packet_buffer_;
    int64_t     rtmp_frame_index_ = 0;
    
    // 统计信息
    mutable std::mutex stats_mutex_;
    StreamingStats stats_;
};
