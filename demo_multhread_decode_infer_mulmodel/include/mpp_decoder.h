#pragma once
#include <cstring>
#include "mpp_frame.h"
#include "rk_mpi.h"
#include <functional>
#include <mutex>
#define FRAME_SYNC_TIME 0

// 回调参数中，userdata 指向通道缓冲区，data 指向当前 MPP 帧。步长可能大于有效宽高。
using MppDecoderFrameCallback = std::function<void(void *userdata, int width_stride, int height_stride, int width, int height, int format, int fd, void *data, int id)>;

typedef struct
{
    MppCtx ctx;
    MppApi *mpi;
    RK_U32 eos;
    MppBufferGroup frm_grp;
    MppBufferGroup pkt_grp;
    MppPacket packet;
    MppFrame frame;
    size_t max_usage;
} MpiDecLoopData;

// 每路独立持有一个解码上下文，用它保存跨压缩包的解码状态。
class MppDecoder
{
public:
    MppCtx mpp_ctx = NULL;
    MppApi *mpp_mpi = NULL;
    MppDecoder();
    ~MppDecoder();
    // video_type 取 264 或 265。初始化成功返回正值，调用方据此决定是否启动读包线程。
    int Init(int video_type, int fps, void *userdata, int id);
    int SetCallback(MppDecoderFrameCallback callback);
    // 返回值表示本次是否取到普通图像帧。一个包可能对应零帧、一帧或多帧。
    int Decode(uint8_t *pkt_data, int pkt_size, int pkt_eos);
    int Reset();

private:
    MppParam mpp_param1 = NULL;
    RK_U32 need_split = 1;
    RK_U32 width_mpp;
    RK_U32 height_mpp;
    MppCodingType mpp_type;
    size_t packet_size = 2400 * 1300 * 3 / 2;
    MpiDecLoopData loop_data{};
    MppPacket packet = NULL;
    MppFrame frame = NULL;
    MppDecoderFrameCallback callback;
    int fps = -1;
    unsigned long last_frame_time_ms = 0;
    void *userdata = NULL;
    int id = 0;
    std::mutex mtx;
};
