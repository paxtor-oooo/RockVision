#include "runtime_monitor.h"
#include "stream_loader.h"
#include <chrono>
#include <string>
#include <thread>

// 用于识别 Annex B 起始码。当前 H.264 路径直接使用 FFmpeg 过滤器。
int is_annexb(const uint8_t *buf, size_t buf_size)
{
    // Annex B 格式以 0x000001 或 0x00000001 开头
    if (buf_size >= 4)
    {
        if ((buf[0] == 0x00 && buf[1] == 0x00 && buf[2] == 0x01) ||
            (buf[0] == 0x00 && buf[1] == 0x00 && buf[2] == 0x00 && buf[3] == 0x01))
        {
            return 1; // 是 Annex B 格式
        }
    }
    return 0; // 不是 Annex B 格式
}


// MPP 在 Decode 内同步调用。data 指向解码器持有的帧，必须在返回前复制需要保留的像素。
void mpp_decoder_frame_callback(void *buffer, int width_stride, int height_stride, int width, int height, int format, int fd, void *data, int id)
{
    Mbuffer *mbuffer = (Mbuffer *)buffer;
    if (!mbuffer || !data || width <= 0 || height <= 0 || width > 8192 || height > 8192 ||
        width_stride < width || height_stride < height || width_stride > 16384 || height_stride > 16384) {
        fprintf(stderr, "Reject invalid MPP frame id=%d size=%dx%d stride=%dx%d\n",
                id, width, height, width_stride, height_stride);
        return;
    }
    mbuffer->nv12_work.create(height + height / 2, width, CV_8UC1);
    if (mbuffer->nv12_work.empty())
        return;
    uint8_t *yuv_data = mbuffer->nv12_work.data;

    // 按 NV12 布局读取。UV 平面从对齐后的 Y 平面末尾开始，偏移量由两个步长相乘得到。
    uint8_t *base_y = (uint8_t *)data;
    uint8_t *base_c = base_y + (size_t)width_stride * height_stride;
    int idx = 0;

    // 每行只复制可见宽度，跳过硬件填充。Y 有 height 行，交错的 UV 有 height / 2 行。
    for (int i = 0; i < height; i++, base_y += width_stride)
    {
        memcpy(yuv_data + idx, base_y, width);
        idx += width;
    }

    for (int i = 0; i < height / 2; i++, base_c += width_stride)
    {
        memcpy(yuv_data + idx, base_c, width);
        idx += width;
    }

    // 复制完成后再加锁发布。读者看到新序号时，图像和宽高已全部更新。
    std::unique_lock<std::mutex> mlock(mbuffer->mtx);
    mbuffer->img = std::move(mbuffer->nv12_work);
    mbuffer->frame_width = width;
    mbuffer->frame_height = height;
    ++mbuffer->frame_sequence;
    g_stage_metrics.publish(id);
    mlock.unlock();
    mbuffer->cv.notify_one();

    // 每输出一帧限速，解决一包多帧导致的倍速
    if (mbuffer->throttle && mbuffer->frame_interval_ms > 0) {
        const auto before = StageTimer::timestamp();
        std::this_thread::sleep_for(std::chrono::milliseconds(mbuffer->frame_interval_ms));
        mbuffer->throttle_time += StageTimer::timestamp() - before;
    }
}

// 首次打开失败、断流重连和析构共用清理路径，已释放的指针可安全跳过。
void StreamLoader::close()
{
    decoder.Reset();
    if (temp_pkt)
    {
        av_packet_free(&temp_pkt); // 释放 temp_pkt 并将指针置为 nullptr
    }

    if (fmtCtx)
    {
        avformat_close_input(&fmtCtx); // 关闭输入流
        fmtCtx = nullptr;              // 确保指针在关闭后被设置为 nullptr
    }

    if (bsf_ctx)
        av_bsf_free(&bsf_ctx);

    if (options)
        av_dict_free(&options);

    isnotAnnexB = false;

    if (codecPar)
    {
        avcodec_parameters_free(&codecPar); // 释放 codecPar 结构
    }
}

// 一次调用可能读取多个压缩包。只有解码器产出了普通视频帧，才返回成功。
bool StreamLoader::read_frame()
{
    using namespace std::chrono_literals;
    int eof_retry = 0;  // 连续读包失败次数，文件结束和网络错误都可能触发重试
    int no_frame_count = 0;      // 已读视频包但解码未出帧的次数，防止异常时死循环
    const int MAX_EOF_RETRY = 10;  // 连续失败达到上限后交由外层处理
    const int MAX_PACKETS_NO_FRAME = 100; // 连续读包未出帧的上限，避免异常流导致死循环

    while (true)
    {
        int x = av_read_frame(fmtCtx, temp_pkt);
        if (x < 0)
        {
            status = x;
            eof_retry++;
            if (eof_retry >= MAX_EOF_RETRY) {
                // 连续读包失败，保留 FFmpeg 错误码，交由外层处理文件结束或网络异常。
                return false;
            }
            std::this_thread::sleep_for(2ms);
            av_packet_unref(temp_pkt);
            continue;
        }

        eof_retry = 0;  // 成功读到包，重置 EOF 计数

        // 一个容器可能同时包含音视频轨。非视频包也要解除引用，才能继续复用 temp_pkt。
        if (temp_pkt->stream_index != videoStreamIndex)
        {
            av_packet_unref(temp_pkt);
            continue;
        }

        // 过滤器处理压缩码流的封装格式，实际像素解码在下面的 Decode 中完成。
        if (isnotAnnexB)
        {
            int ret = av_bsf_send_packet(bsf_ctx, temp_pkt);
            if (ret < 0)
            {
                fprintf(stderr, "Error sending packet to filter\n");
                av_packet_unref(temp_pkt);
                return false;
            }
            ret = av_bsf_receive_packet(bsf_ctx, temp_pkt);
            if (ret < 0)
            {
                fprintf(stderr, "Error receiving packet from filter\n");
                av_packet_unref(temp_pkt);
                return false;
            }
        }

        // Decode 同步回调可能发布多帧，扣除每次本地播放限速的实际休眠。
        buffer.throttle_time = {};
        StageTimer timer(g_stage_metrics.window.streams[stream_loader_id].decode);
        bool decode_success = decoder.Decode(temp_pkt->data, temp_pkt->size, 0);
        timer.stop(buffer.throttle_time);
        av_packet_unref(temp_pkt);

        if (decode_success)
        {
            status = 0;
            return true;
        }

        no_frame_count++;
        if (no_frame_count >= MAX_PACKETS_NO_FRAME)
        {
            // 异常：连续多包无输出，避免死循环
            return false;
        }
        std::this_thread::sleep_for(2ms);
    }
}

StreamLoader::StreamLoader(const char *url, int id)
{
    stream_loader_id = id;
    std::cout << "StreamLoader: " << std::to_string(id) << std::endl;
    callback = mpp_decoder_frame_callback;

    stream_url = url;
    status = 0;
    stopFlag = false;
}

StreamLoader::~StreamLoader()
{
    std::cout << "destory stream loader: " << stream_loader_id << std::endl;
    close();
}

// 首次加载和重连共用此入口，每次按当前输入重新探测视频轨、编码格式和帧率。
int StreamLoader::open()
{
    if (fmtCtx || temp_pkt || codecPar || bsf_ctx || options)
        close();

    temp_pkt = av_packet_alloc();
    codecPar = avcodec_parameters_alloc();
    av_dict_set(&options, "rtbufsize", "8192000", 0);
    av_dict_set(&options, "start_time_realtime", 0, 0);
    av_dict_set(&options, "rtsp_transport", "tcp", 0);
    av_dict_set(&options, "stimeout", "2000000", 0);
    av_dict_set(&options, "max_delay", "500000", 0);

    // 打开本地文件或网络流。
    if (avformat_open_input(&fmtCtx, stream_url, NULL, &options) != 0)
    {
        std::cout << "open rtsp stream failed" << std::endl;
        close();
        return -1;
    }
    if (avformat_find_stream_info(fmtCtx, NULL) < 0)
    {
        close();
        return -1;
    }

    av_dump_format(fmtCtx, 0, stream_url, 0);
    videoStreamIndex = -1;
    for (unsigned int i = 0; i < fmtCtx->nb_streams; i++)
    {
        if (fmtCtx->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO)
        {
            width = fmtCtx->streams[i]->codecpar->width;
            height = fmtCtx->streams[i]->codecpar->height;
            videoStreamIndex = i;
            break;
        }
    }
    std::cout << "videoindex: " << videoStreamIndex << std::endl;
    if (videoStreamIndex < 0)
    {
        close();
        return -2;
    }

    AVCodecID rtsp_format = fmtCtx->streams[videoStreamIndex]->codecpar->codec_id;
    int ret = 0;
    // 把本路缓冲区作为回调参数传给 MPP，各路解码器只更新自己的图像。
    void *src_buffer = &(this->buffer);
    switch (rtsp_format)
    {
        case AV_CODEC_ID_H264:
            ret = decoder.Init(264, 25, src_buffer, stream_loader_id);
            if (ret <= 0)
            {
                close();
                return -3;
            }
            // 查找H.264比特流过滤器
            bsf = av_bsf_get_by_name("h264_mp4toannexb");
            if (!bsf)
            {
                fprintf(stderr, "Could not find h264_mp4toannexb filter\n");
                avformat_close_input(&fmtCtx);
                return -3;
            }

            // 初始化比特流过滤器上下文
            if (av_bsf_alloc(bsf, &bsf_ctx) < 0)
            {
                fprintf(stderr, "Could not allocate bsf context\n");
                avformat_close_input(&fmtCtx);
                return -3;
            }
            // 设置过滤器参数
            avcodec_parameters_copy(bsf_ctx->par_in, fmtCtx->streams[videoStreamIndex]->codecpar);
            bsf_ctx->time_base_in = fmtCtx->streams[videoStreamIndex]->time_base;

            if (av_bsf_init(bsf_ctx) < 0)
            {
                fprintf(stderr, "Could not initialize bsf context\n");
                av_bsf_free(&bsf_ctx);
                avformat_close_input(&fmtCtx);
                return -3;
            }
            isnotAnnexB = true;
            std::cout << "H264 " << ret << std::endl;
            break;
        // 当前 HEVC 分支把解封装后的包直接送给 MPP。
        case AV_CODEC_ID_HEVC:
            ret = decoder.Init(265, 25, src_buffer, stream_loader_id);
            if (ret <= 0)
            {
                close();
                return -3;
            }
            std::cout << "HEVC " << ret << std::endl;
            break;
        default:
            std::cerr << "Unsupported video codec: " << rtsp_format << std::endl;
            close();
            return -4;
    }

    decoder.SetCallback(this->callback);
    avcodec_parameters_copy(codecPar, fmtCtx->streams[videoStreamIndex]->codecpar);

    // 获取源视频帧率，用于本地文件限速
    AVStream *st = fmtCtx->streams[videoStreamIndex];
    double fps = av_q2d(st->avg_frame_rate);
    if (fps <= 0) fps = av_q2d(st->r_frame_rate);
    if (fps <= 0) fps = 25.0;
    source_fps_ = fps;

    is_local_file_ = false;
    if (stream_url) {
        std::string u(stream_url);
        if (u.rfind("rtsp://", 0) != 0 && u.rfind("rtmp://", 0) != 0)
            is_local_file_ = true;
    }

    if (is_local_file_ && source_fps_ > 0) {
        buffer.throttle = true;
        buffer.frame_interval_ms = (int)(1000.0 / source_fps_);
    }

    return 0;
}


// 外层循环根据 status 决定是否重开输入。单次没有解出图像时，仍可继续读包。
void StreamLoader::operator()()
{
    while (stopFlag == false)
    {
        try
        {
            read_frame();
        }
        catch (std::exception &e)
        {
            std::cout << "exception ............" << std::endl;
            std::cout << e.what() << std::endl;
        }
        if (status)
        {
            std::cout << "Stream " << stream_loader_id << " EOF, reconnecting..." << std::endl;

            // 先关闭当前流，清理解码器和 AVFormatContext
            close();

            bool is_network_stream = false;
            if (stream_url)
            {
                std::string url_str(stream_url);
                if (url_str.rfind("rtsp://", 0) == 0 ||
                    url_str.rfind("rtmp://", 0) == 0)
                {
                    is_network_stream = true;
                }
            }

            if (is_network_stream)
            {
                while (!stopFlag && open() != 0)
                {
                    std::cout << "Reconnect (network) failed, retry after 10s, id = "
                              << stream_loader_id << std::endl;
                    // 把十秒等待拆开，每隔一百毫秒检查一次退出请求。
                    for (int i = 0; i < 100 && !stopFlag; ++i)
                        std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
            }
            else
            {
                // 本地文件：立即重新 open，相当于从头开始播放
                // 如果打开失败，短暂等待后快速重试
                while (!stopFlag && open() != 0)
                {
                    std::cout << "Reopen local file failed, retry shortly, id = "
                              << stream_loader_id << std::endl;
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
                std::cout << "Local file reopened, loop playback, id = "
                          << stream_loader_id << std::endl;
            }

            // 重置状态，继续正常读取帧
            status = 0;
        }
    }
}


// 先确认输入已打开，再启动线程。std::ref 让线程操作管理器持有的同一个加载器。
bool StreamLoaderManager::load_stream(int id)
{
    std::cout << "Loading stream id: " << id << std::endl;
    StreamLoader *loader = new StreamLoader(urls[id], id);
    if (loader->open() != 0)
    {
        std::cerr << "Failed to open stream id: " << id << std::endl;
        delete loader;
        return false;
    }
    stream_loaders.push_back(loader);
    threads.emplace_back(std::thread(std::ref(*loader)));
    return true;
}

// 卸载流
void StreamLoaderManager::unload_stream(int id)
{
    std::cout << "Unloading stream id: " << id << std::endl;
    stream_loaders[id]->stopFlag = true;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    // join 返回后，读包线程才不会再访问 loader 或触发它的解码回调。
    if(threads[id].joinable())
        threads[id].join();
    delete stream_loaders[id];
    stream_loaders[id] = nullptr;
}
