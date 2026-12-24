#include "streaming_manager.h"
#include "runtime_monitor.h"
#include <algorithm>
#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <cstring>
#include <chrono>

extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libavutil/avutil.h>
#include <libavutil/imgutils.h>
}

StreamingManager::StreamingManager() 
    : streaming_active_(false)
    , should_stop_(false)
    , avformat_context_(nullptr)
    , mpp_encoder_(nullptr)
    , rtmp_frame_index_(0)
{
}

StreamingManager::~StreamingManager() {
    stopStreaming();
}

// RTMP 和本地 FLV 共用 H.264 编码和 FLV 封装流程，按目标地址区分监控模式。
bool StreamingManager::initialize(const StreamingConfig& config) {
    config_ = config;
    if (config_.enable_rtmp) {
        const auto& url = config_.rtmp_url;
        stats_.mode = (url.find("rtmp://") == 0 || url.find("rtmps://") == 0) ? "rtmp" : "flv";
    } else {
        stats_.mode = config_.enable_rtsp ? "rtsp_stub" : "off";
    }
    
    if (config_.enable_rtmp) {
        if (!initializeRTMP()) {
            std::cerr << "Failed to initialize RTMP streaming" << std::endl;
            return false;
        }
    }
    
    if (config_.enable_rtsp) {
        if (!initializeRTSP()) {
            std::cerr << "Failed to initialize RTSP streaming" << std::endl;
            return false;
        }
    }
    
    return true;
}

// 这里限制的是等待输出的拼图数量，与推理帧池的容量独立。
void StreamingManager::addStreamingData(StreamingData data) {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    
    // 实时推流只保留少量最新帧，避免网络抖动造成延迟不断累积。
    while (streaming_queue_.size() >= 2) {
        streaming_queue_.pop();
        std::lock_guard<std::mutex> stats_lock(stats_mutex_);
        stats_.frames_dropped++;
    }
    
    streaming_queue_.push(std::move(data));
    queue_depth_.store(streaming_queue_.size(), std::memory_order_relaxed);
    queue_cv_.notify_one();
    
    // 调试信息：每100帧打印一次
    static int frame_count = 0;
    if (++frame_count % 100 == 0) {
        std::cout << "Added frame to streaming queue, queue size: " << streaming_queue_.size() << std::endl;
    }
}

void StreamingManager::startStreaming() {
    if (streaming_active_.load()) {
        return;
    }
    
    streaming_active_ = true;
    should_stop_ = false;
    streaming_thread_ = std::thread(&StreamingManager::streamingWorker, this);
    
    std::cout << "Streaming started" << std::endl;
}

// 先唤醒并等待输出线程退出，再写尾部信息并释放编码器，避免与写包并发。
void StreamingManager::stopStreaming() {
    if (!streaming_active_.load()) {
        return;
    }
    
    should_stop_ = true;
    queue_cv_.notify_all();
    
    if (streaming_thread_.joinable()) {
        streaming_thread_.join();
    }
    
    streaming_active_ = false;
    
    if (avformat_context_) {
        AVFormatContext* fmt_ctx = (AVFormatContext*)avformat_context_;
        av_write_trailer(fmt_ctx);
        if (!(fmt_ctx->oformat->flags & AVFMT_NOFILE) && fmt_ctx->pb) {
            avio_closep(&fmt_ctx->pb);
        }
        avformat_free_context(fmt_ctx);
        avformat_context_ = nullptr;
    }

    if (mpp_encoder_) {
        mpp_encoder_->Release();
        delete mpp_encoder_;
        mpp_encoder_ = nullptr;
    }
    encoded_packet_buffer_.clear();
    
    std::cout << "Streaming stopped" << std::endl;
}

// 输出线程按目标帧率消费拼图。等待超时后可重复上一张画面，因此输出帧数可能高于新拼图数。
void StreamingManager::streamingWorker() {
    cv::Mat last_frame;  // 保存最后一帧，用于超时情况
    bool has_last_frame = false;
    const auto frame_interval = std::chrono::microseconds(1000000 / std::max(config_.fps, 1));
    auto next_send_time = std::chrono::steady_clock::now();
    
    while (!should_stop_.load()) {
        StreamingData data;
        bool got_data = false;
        
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            auto timeout = std::chrono::milliseconds(1000 / config_.fps);  // 按帧率计算超时时间
            if (queue_cv_.wait_for(lock, timeout, [this] { 
                return !streaming_queue_.empty() || should_stop_.load(); 
            })) {
                if (should_stop_.load()) {
                    break;
                }
                
                if (!streaming_queue_.empty()) {
                    data = std::move(streaming_queue_.front());
                    streaming_queue_.pop();
                    queue_depth_.store(streaming_queue_.size(), std::memory_order_relaxed);
                    got_data = true;
                }
            } else {
                if (has_last_frame && !last_frame.empty()) {
                    data.frame = last_frame;
                    data.stream_id = 0;
                    data.timestamp = std::chrono::system_clock::now();
                    memset(&data.person_results, 0, sizeof(detect_result_group_t));
                    memset(&data.helmet_results, 0, sizeof(detect_result_group_t));
                    memset(&data.callplay_results, 0, sizeof(detect_result_group_t));
                    got_data = true;
                } else {
                    continue;
                }
            }
        }
        
        if (!got_data) {
            continue;
        }
        
        // 队列锁只保护取帧操作，编码和网络写入放到锁外，避免影响拼图入队。
        cv::Mat frame = std::move(data.frame);
        
        if (config_.draw_detections) {
            // 绘制会修改像素，仅在显式启用时创建私有帧。
            frame = frame.clone();
            drawDetections(frame, data);
        }
        
        if (frame.cols != config_.width || frame.rows != config_.height) {
            if (frame.empty() || frame.cols <= 0 || frame.rows <= 0)
                continue;
            cv::resize(frame, frame, cv::Size(config_.width, config_.height));
        }
        
        last_frame = frame;
        has_last_frame = true;
        
        if (config_.enable_rtmp) {
            sendRTMPFrame(frame);
        }
        if (config_.enable_rtsp) {
            sendRTSPFrame(frame);
        }

        // 使用绝对时间点限速，编码耗时计入帧周期，避免 24 FPS 被压低到约 19 FPS。
        next_send_time += frame_interval;
        const auto now = std::chrono::steady_clock::now();
        if (next_send_time < now)
            next_send_time = now;
        std::unique_lock<std::mutex> sleep_lock(queue_mutex_);
        queue_cv_.wait_until(sleep_lock, next_send_time, [this] {
            return should_stop_.load();
        });
    }
}

// 备用绘制路径，使用单张图像上的原始检测框。主程序默认关闭，避免对拼图重复绘制。
void StreamingManager::drawDetections(cv::Mat& frame, const StreamingData& data) {
    // 绘制人员检测结果 (绿色)
    for (int i = 0; i < data.person_results.count; i++) {
        const auto& result = data.person_results.results[i];
        cv::rectangle(frame, 
            cv::Point(result.box.left, result.box.top),
            cv::Point(result.box.right, result.box.bottom),
            cv::Scalar(0, 255, 0), 2);
        cv::putText(frame, "Person", 
            cv::Point(result.box.left, result.box.top - 10),
            cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
    }
    
    // 绘制安全帽检测结果 (红色)
    for (int i = 0; i < data.helmet_results.count; i++) {
        const auto& result = data.helmet_results.results[i];
        cv::rectangle(frame, 
            cv::Point(result.box.left, result.box.top),
            cv::Point(result.box.right, result.box.bottom),
            cv::Scalar(0, 0, 255), 2);
        cv::putText(frame, "Helmet", 
            cv::Point(result.box.left, result.box.top - 10),
            cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 255), 1);
    }
    
    // 绘制通话/游戏检测结果 (蓝色)
    for (int i = 0; i < data.callplay_results.count; i++) {
        const auto& result = data.callplay_results.results[i];
        cv::rectangle(frame, 
            cv::Point(result.box.left, result.box.top),
            cv::Point(result.box.right, result.box.bottom),
            cv::Scalar(255, 0, 0), 2);
        cv::putText(frame, "Call/Play", 
            cv::Point(result.box.left, result.box.top - 10),
            cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 0, 0), 1);
    }
    
    // 添加时间戳和统计信息
    auto now = std::chrono::system_clock::now();
    auto time_t = std::chrono::system_clock::to_time_t(now);
    std::stringstream ss;
    ss << std::put_time(std::localtime(&time_t), "%Y-%m-%d %H:%M:%S");
    
    cv::putText(frame, ss.str(), cv::Point(10, 30),
        cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2);
    
    // 添加检测统计
    std::string stats = "P:" + std::to_string(data.person_results.count) +
                       " H:" + std::to_string(data.helmet_results.count) +
                       " C:" + std::to_string(data.callplay_results.count);
    
    cv::putText(frame, stats, cv::Point(10, 60),
        cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2);
}

std::string StreamingManager::createDetectionJSON(const StreamingData& data) {
    std::stringstream json;
    json << "{";
    json << "\"stream_id\":" << data.stream_id << ",";
    json << "\"timestamp\":" << std::chrono::duration_cast<std::chrono::milliseconds>(
        data.timestamp.time_since_epoch()).count() << ",";
    
    json << "\"detections\":{";
    json << "\"person\":" << data.person_results.count << ",";
    json << "\"helmet\":" << data.helmet_results.count << ",";
    json << "\"callplay\":" << data.callplay_results.count;
    json << "}";
    
    json << "}";
    return json.str();
}

bool StreamingManager::initializeRTMP() {
    // 初始化 FFmpeg 网络
    avformat_network_init();

    AVFormatContext* fmt_ctx = nullptr;

    // 指定 FLV 封装格式。实际写到本地文件还是网络连接，由输出地址决定。
    if (avformat_alloc_output_context2(&fmt_ctx, nullptr, "flv", config_.rtmp_url.c_str()) < 0 || !fmt_ctx) {
        std::cerr << "Could not create output context" << std::endl;
        return false;
    }

    // 创建视频流（不再让 FFmpeg 编码，只做封装）
    AVStream* stream = avformat_new_stream(fmt_ctx, nullptr);
    if (!stream) {
        std::cerr << "Could not create stream" << std::endl;
        avformat_free_context(fmt_ctx);
        return false;
    }

    AVCodecParameters* codecpar = stream->codecpar;
    codecpar->codec_type = AVMEDIA_TYPE_VIDEO;
    codecpar->codec_id   = AV_CODEC_ID_H264;           // 我们自己用 MPP 编 H.264
    codecpar->width      = config_.width;
    codecpar->height     = config_.height;
    codecpar->format     = AV_PIX_FMT_YUV420P;         // 编码输出格式

    // 时间基：以 fps 为基准
    stream->time_base = AVRational{1, config_.fps};

    // 初始化 MPP 硬编码器
    mpp_encoder_ = new MppEncoder();
    if (mpp_encoder_->Init(config_.width, config_.height, config_.fps, config_.bitrate, 264) != 0) {
        std::cerr << "Failed to init MPP encoder" << std::endl;
        delete mpp_encoder_;
        mpp_encoder_ = nullptr;
        avformat_free_context(fmt_ctx);
        return false;
    }
    encoded_packet_buffer_.resize(static_cast<size_t>(config_.width) * config_.height * 2);

    // 把 H.264 的 SPS、PPS 等参数写入流头，接收端据此初始化解码器。
    uint8_t header_buf[1024];
    int header_size = sizeof(header_buf);
    if (mpp_encoder_->GetHeader(header_buf, &header_size) == 0 && header_size > 0) {
        codecpar->extradata = (uint8_t*)av_malloc(header_size + AV_INPUT_BUFFER_PADDING_SIZE);
        if (codecpar->extradata) {
            memcpy(codecpar->extradata, header_buf, header_size);
            memset(codecpar->extradata + header_size, 0, AV_INPUT_BUFFER_PADDING_SIZE);
            codecpar->extradata_size = header_size;
            std::cout << "H.264 extradata from MPP, size: " << header_size << " bytes" << std::endl;
        }
    } else {
        std::cerr << "Warning: failed to get H.264 extra info from MPP encoder" << std::endl;
    }

    // 打开目标地址，再写入 FLV 文件头。
    if (!(fmt_ctx->oformat->flags & AVFMT_NOFILE)) {
        if (avio_open(&fmt_ctx->pb, config_.rtmp_url.c_str(), AVIO_FLAG_WRITE) < 0) {
            std::cerr << "Could not open output URL: " << config_.rtmp_url << std::endl;
            avformat_free_context(fmt_ctx);
            return false;
        }
    }

    if (avformat_write_header(fmt_ctx, nullptr) < 0) {
        std::cerr << "Error occurred when writing header to RTMP" << std::endl;
        if (!(fmt_ctx->oformat->flags & AVFMT_NOFILE) && fmt_ctx->pb) {
            avio_closep(&fmt_ctx->pb);
        }
        avformat_free_context(fmt_ctx);
        return false;
    }

    avformat_context_ = fmt_ctx;
    rtmp_frame_index_ = 0;
    return true;
}

void StreamingManager::sendRTMPFrame(const cv::Mat& frame) {
    if (!mpp_encoder_) {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        ++stats_.encode_failed;
        return;
    }

    AVFormatContext* fmt_ctx = (AVFormatContext*)avformat_context_;
    if (!fmt_ctx || fmt_ctx->nb_streams == 0) {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        ++stats_.send_failed;
        return;
    }
    AVStream* stream = fmt_ctx->streams[0];

    // 每次把缓冲区总容量传给编码器，返回后 packet_size 才表示本帧的有效字节数。
    int packet_size = static_cast<int>(encoded_packet_buffer_.size());
    if (!frame.isContinuous()) {
        std::cerr << "Frame is not continuous, skip\n";
        std::lock_guard<std::mutex> lock(stats_mutex_);
        ++stats_.encode_failed;
        return;
    }

    int ret = mpp_encoder_->EncodeFrame(
        frame.data,
        frame.cols,
        frame.rows,
        encoded_packet_buffer_.data(),
        &packet_size,
        (int)frame.step
    );

    {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        if (ret != 0) {
            ++stats_.encode_failed;
            return;
        }
        // 没有取得码包时单独计数，不生成空的 AVPacket。
        if (packet_size <= 0) {
            ++stats_.no_packet;
            return;
        }
        ++stats_.frames_encoded;
    }

    AVPacket pkt;
    av_init_packet(&pkt);
    pkt.data = encoded_packet_buffer_.data();
    pkt.size = packet_size;
    pkt.stream_index = stream->index;

    // 拼图没有统一的输入时间戳，按输出帧序号生成时间戳，再换算到封装器的时间基。
    pkt.pts = rtmp_frame_index_;
    pkt.dts = rtmp_frame_index_;
    rtmp_frame_index_++;

    AVRational src_tb{1, config_.fps};
    av_packet_rescale_ts(&pkt, src_tb, stream->time_base);

    // 写包可能因网络阻塞，单独计时。只有写入成功后才增加 frames_sent。
    StageTimer timer(g_stage_metrics.window.rtmp_send);
    ret = av_interleaved_write_frame(fmt_ctx, &pkt);
    timer.stop();
    if (ret < 0) {
        char errbuf[256];
        av_strerror(ret, errbuf, sizeof(errbuf));
        std::cerr << "Error writing MPP-encoded frame to RTMP: " << errbuf << std::endl;
        std::lock_guard<std::mutex> lock(stats_mutex_);
        ++stats_.send_failed;
        return;
    }

    uint64_t send_count;
    {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        send_count = ++stats_.frames_sent;
    }
    if (send_count % 100 == 0) {
        std::cout << "Sent frame " << send_count
                  << " (MPP encoded, size=" << packet_size << " bytes)" << std::endl;
    }
}

bool StreamingManager::initializeRTSP() {
    // 预留接口，当前直接返回成功，未创建 RTSP 输出会话。
    return true;
}

bool StreamingManager::sendRTSPFrame(const cv::Mat& frame) {
    // 预留接口，当前不会发送视频数据。
    return true;
}

StreamingManager::StreamingStats StreamingManager::getStats() const {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    StreamingStats snapshot = stats_;
    snapshot.queue_depth = queue_depth_.load(std::memory_order_relaxed);
    return snapshot;
}
