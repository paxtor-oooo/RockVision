#include <stdio.h>
#include <sys/time.h>
#include <unistd.h>
#include <iostream>
#include "mpp_decoder.h"

MppDecoder::MppDecoder() {}

MppDecoder::~MppDecoder()
{
    if (loop_data.packet)
    {
        mpp_packet_deinit(&loop_data.packet);
        loop_data.packet = NULL;
    }
    if (frame)
    {
        mpp_frame_deinit(&frame);
        frame = NULL;
    }
    if (mpp_ctx)
    {
        mpp_destroy(mpp_ctx);
        mpp_ctx = NULL;
    }
    if (loop_data.frm_grp)
    {
        mpp_buffer_group_put(loop_data.frm_grp);
        loop_data.frm_grp = NULL;
    }
}

// 重新打开输入时，先释放上一次解码留下的句柄，再按新码流的编码类型创建上下文。
int MppDecoder::Init(int video_type, int fps, void *userdata,int id)
{
    if (packet)
        mpp_packet_deinit(&packet);
    if (frame)
        mpp_frame_deinit(&frame);
    if (loop_data.frm_grp)
        mpp_buffer_group_put(loop_data.frm_grp);
    if (mpp_ctx)
        mpp_destroy(mpp_ctx);
    mpp_ctx = NULL;
    mpp_mpi = NULL;
    memset(&loop_data, 0, sizeof(loop_data));

    this->id=id;
    MPP_RET ret = MPP_OK;
    this->userdata = userdata;
    this->fps = fps;
    this->last_frame_time_ms = 0;
    if (video_type == 264)
    {
        mpp_type = MPP_VIDEO_CodingAVC;
    }
    else if (video_type == 265)
    {
        mpp_type = MPP_VIDEO_CodingHEVC;
    }
    else
    {
        return -1;
    }
    MppDecCfg cfg = NULL;
    mpp_mpi = NULL;
    ret = mpp_create(&mpp_ctx, &mpp_mpi);
    if (MPP_OK != ret)
    {
        return -1;
    }
    ret = mpp_init(mpp_ctx, MPP_CTX_DEC, mpp_type);
    if (ret)
    {
        return -1;
    }
    mpp_dec_cfg_init(&cfg);
    // 先读取默认配置，只覆盖本项目需要的选项。
    ret = mpp_mpi->control(mpp_ctx, MPP_DEC_GET_CFG, cfg);
    if (ret)
    {
        return -1;
    }
    // 开启内部拆帧，允许输入压缩包的边界与视频帧的边界不一致。
    ret = mpp_dec_cfg_set_u32(cfg, "base:split_parse", need_split);
    if (ret)
    {
        return -1;
    }
    ret = mpp_mpi->control(mpp_ctx, MPP_DEC_SET_CFG, cfg);
    if (ret)
    {
        return -1;
    }
    mpp_dec_cfg_deinit(cfg);
    loop_data.ctx = mpp_ctx;
    loop_data.mpi = mpp_mpi;
    loop_data.eos = 0;
    loop_data.frame = NULL;
    return 1;
}

int MppDecoder::Reset()
{
    if (mpp_mpi != NULL)
    {
        mpp_mpi->reset(mpp_ctx);
    }
    return 0;
}

int MppDecoder::SetCallback(MppDecoderFrameCallback callback)
{
    this->callback = callback;
    return 0;
}

// 外层尝试送入当前压缩包，内层取出所有可用帧。送包与出帧并非一一对应。
int MppDecoder::Decode(uint8_t *pkt_data, int pkt_size, int pkt_eos)
{
    MpiDecLoopData *data = &loop_data;
    RK_U32 pkt_done = 0;
    RK_U32 err_info = 0;
    MPP_RET ret = MPP_OK;
    MppCtx ctx = data->ctx;
    MppApi *mpi = data->mpi;
    int got_frames = 0;
    if (packet == NULL)
    {
        ret = mpp_packet_init(&packet, NULL, 0);
    }
    // 这里只把压缩数据地址交给 MPP，调用方在 Decode 返回后才能解除对原包的引用。
    mpp_packet_set_data(packet, pkt_data);
    mpp_packet_set_size(packet, pkt_size);
    mpp_packet_set_pos(packet, pkt_data);
    mpp_packet_set_length(packet, pkt_size);
    if (pkt_eos)
        mpp_packet_set_eos(packet);
    do
    {
        RK_S32 times = 5;
        // 一旦送包成功就记录状态，后续等待出帧时避免重复提交同一包。
        if (!pkt_done)
        {
            ret = mpi->decode_put_packet(ctx, packet);
            if (MPP_OK == ret)
                pkt_done = 1;
        }
        // 即使送包暂时失败，也先取走已有输出，给解码器腾出空间。
        do
        {
            RK_S32 get_frm = 0;
            RK_U32 frm_eos = 0;
        try_again:
            ret = mpi->decode_get_frame(ctx, &frame);
            if (MPP_ERR_TIMEOUT == ret)
            {
                if (times > 0)
                {
                    times--;
                    usleep(2000);
                    goto try_again;
                }
            }
            if (MPP_OK != ret)
            {
                break;
            }
            if (frame)
            {
                RK_U32 buf_size = mpp_frame_get_buf_size(frame);
                // 首次获知图像参数或分辨率变化时，MPP 返回配置通知。这一帧不能当作图像处理。
                if (mpp_frame_get_info_change(frame))
                {
                    if (NULL == data->frm_grp)
                    {
                        ret = mpp_buffer_group_get_internal(&data->frm_grp, MPP_BUFFER_TYPE_DRM);
                        if (ret)
                        {
                            break;
                        }
                        ret = mpi->control(ctx, MPP_DEC_SET_EXT_BUF_GROUP, data->frm_grp);
                        if (ret)
                        {
                            break;
                        }
                    }
                    else
                    {
                        // 旧缓冲组的尺寸可能不再适用，先清理再按新的帧大小设置限制。
                        ret = mpp_buffer_group_clear(data->frm_grp);
                        if (ret)
                        {
                            break;
                        }
                    }
                    // 按硬件要求的单帧大小限制缓冲组，最多允许 24 个缓冲区。
                    ret = mpp_buffer_group_limit_config(data->frm_grp, buf_size, 24);
                    if (ret)
                    {
                        break;
                    }
                    // 缓冲组准备完成后通知解码器继续，否则后续图像无法正常输出。
                    ret = mpi->control(ctx, MPP_DEC_SET_INFO_CHANGE_READY, NULL);
                    if (ret)
                    {
                        break;
                    }

                }
                else
                {
                    RK_U32 hor_stride = mpp_frame_get_hor_stride(frame);
                    RK_U32 ver_stride = mpp_frame_get_ver_stride(frame);
                    RK_U32 hor_width = mpp_frame_get_width(frame);
                    RK_U32 ver_height = mpp_frame_get_height(frame);
                    RK_S64 pts = mpp_frame_get_pts(frame);
                    RK_S64 dts = mpp_frame_get_dts(frame);
                    got_frames++;
                    // 在释放 MppFrame 之前同步调用上层，回调只在此期间借用像素地址。
                    if (callback != nullptr)
                    {
                        MppFrameFormat format = mpp_frame_get_fmt(frame);
                        char *data_vir = (char *)mpp_buffer_get_ptr(mpp_frame_get_buffer(frame));
                        callback(this->userdata, hor_stride, ver_stride, hor_width, ver_height, format, 0, data_vir,this->id);
                    }
                }
                frm_eos = mpp_frame_get_eos(frame);
                ret = mpp_frame_deinit(&frame);
                frame = NULL;
                get_frm = 1;
            }
            // 若已送入流结束标记，仍需等待解码器输出剩余的缓存帧。
            if (pkt_eos && pkt_done && !frm_eos)
            {
                usleep(1 * 1000);
                continue;
            }
            if (frm_eos)
            {
                break;
            }
            if (get_frm)
                continue;
            break;
        } while (1);

        if (pkt_done)
            break;
        usleep(3 * 1000);
    } while (1);
    mpp_packet_deinit(&packet);
    return got_frames > 0;
}
