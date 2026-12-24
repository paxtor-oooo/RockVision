#pragma once
extern "C"
{
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libavcodec/bsf.h>
#include <libavutil/imgutils.h>
#include <libavutil/rational.h>
#include <libavutil/time.h>
#include <libswscale/swscale.h>
}
#include "mpp_decoder.h"
#include <opencv2/opencv.hpp>
#include <thread>
#include <atomic>
#include <functional>
#include <queue>
#include <vector>
#include <mutex>
#include <condition_variable>
using std::queue;
using std::vector;
#include "m_buffer.hpp"


using MppDecoderFrameCallback = std::function<void(void *userdata, int width_stride, int height_stride, int width, int height, int format, int fd, void *data, int id)>;


// 一路输入对应一个实例和一个读包线程。FFmpeg 负责解封装，MPP 解码后通过回调更新 buffer。
class StreamLoader
{
public:
    MppDecoder decoder;
    // 视频轨在 fmtCtx->streams 中的下标，用于过滤音频等其他轨道。
    int videoStreamIndex;
    AVDictionary *options = NULL;
    AVFormatContext *fmtCtx = NULL;
    AVCodecParameters *codecPar = NULL;

    // H.264 码流过滤器，负责把长度前缀格式转换为带起始码的 Annex B。
    AVBSFContext *bsf_ctx = NULL;
    const AVBitStreamFilter *bsf;

    // 是否已经读取到关键帧
    bool got_key_frame = false;
    // open 分配包结构，读包循环反复解除数据引用，close 释放结构本身。
    AVPacket *temp_pkt = nullptr;
    // 当前包的编号
    int current_pkt_id = 0;
    // 当前对象的唯一标识号
    int stream_loader_id;
    // 借用外部字符串，地址必须在读包和重连期间一直有效。
    const char *stream_url = nullptr;
    int width = 0;
    int height = 0;
    int status = 0;
    bool isnotAnnexB = false;
    MppDecoderFrameCallback callback;

    // 管理图像数据
    Mbuffer buffer;

    std::atomic<bool> stopFlag;

    // 本地文件播放时按源视频帧率限速，避免倍速
    double source_fps_ = 25.0;
    bool is_local_file_ = false;

    void close();
    bool read_frame();
    StreamLoader(const char *url, int id);
    ~StreamLoader();
    int open();
    // 线程入口，负责循环读包，并在读流状态异常时重新打开输入。
    void operator()();
    void update_queue();
};

// 通道编号同时索引输入地址、加载器和线程。主线程按编号顺序加载和回收。
class StreamLoaderManager
{
public:
    // 默认使用本地视频，启动时可用 STREAM_URL_0 等环境变量逐路覆盖。
    const char* url1= "../../media/1.mp4";
    const char* url2= "../../media/2.mp4";
    const char* url3= "../../media/3.mp4";
    const char* url4= "../../media/4.mp4";
    vector<const char *> urls = {url1, url2, url3, url4, url2, url3};
    int num_stream = 4;
    // 禁止拷贝构造和赋值操作
    StreamLoaderManager(const StreamLoaderManager &) = delete;
    StreamLoaderManager &operator=(const StreamLoaderManager &) = delete;

    // 获取单例实例的静态方法
    static StreamLoaderManager &getInstance()
    {
        static StreamLoaderManager instance; // C++11 保证了静态局部变量的线程安全性
        return instance;
    }

    // 加载流
    bool load_stream(int id);
    // 请求停止并等待线程退出后，释放对应的加载器。
    void unload_stream(int id);

    vector<StreamLoader *> stream_loaders;
    vector<std::thread> threads;

private:
    // 私有构造函数，防止从外部创建对象
    StreamLoaderManager()
    {
        std::cout << "StreamLoaderManager created" << std::endl;
    }

    // 私有析构函数，防止外部删除对象
    ~StreamLoaderManager()
    {
        std::cout << "StreamLoaderManager destroyed" << std::endl;
    }
};
