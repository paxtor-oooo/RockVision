#include "mpp_encoder.h"
#include "runtime_monitor.h"
#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <thread>
#include <chrono>

MppEncoder::MppEncoder()
    : mpp_ctx_(NULL), mpp_mpi_(NULL), enc_cfg_(NULL),
      frame_(NULL), packet_(NULL), frm_grp_(NULL), pkt_grp_(NULL), input_buffer_(NULL),
      width_(0), height_(0), fps_(0), bitrate_(0),
      mpp_type_(MPP_VIDEO_CodingAVC), initialized_(false),
      yuv_buffer_(NULL), yuv_buffer_size_(0) {
}

MppEncoder::~MppEncoder() {
    Release();
}

int MppEncoder::Init(int width, int height, int fps, int bitrate, int codec_type) {
    MPP_RET ret = MPP_OK;

    width_ = width;
    height_ = height;
    fps_ = fps;
    bitrate_ = bitrate;

    if (codec_type == 264) {
        mpp_type_ = MPP_VIDEO_CodingAVC;
    } else if (codec_type == 265) {
        mpp_type_ = MPP_VIDEO_CodingHEVC;
    } else {
        fprintf(stderr, "Unsupported codec type: %d\n", codec_type);
        return -1;
    }

    // 创建 MPP 上下文
    ret = mpp_create(&mpp_ctx_, &mpp_mpi_);
    if (ret != MPP_OK) {
        fprintf(stderr, "mpp_create failed ret %d\n", ret);
        return -1;
    }

    // 初始化编码器
    ret = mpp_init(mpp_ctx_, MPP_CTX_ENC, mpp_type_);
    if (ret != MPP_OK) {
        fprintf(stderr, "mpp_init failed ret %d\n", ret);
        mpp_destroy(mpp_ctx_);
        mpp_ctx_ = NULL;
        return -1;
    }

    // 创建编码配置
    ret = mpp_enc_cfg_init(&enc_cfg_);
    if (ret != MPP_OK) {
        fprintf(stderr, "mpp_enc_cfg_init failed ret %d\n", ret);
        goto FAIL;
    }

    // 获取默认配置
    ret = mpp_mpi_->control(mpp_ctx_, MPP_ENC_GET_CFG, enc_cfg_);
    if (ret != MPP_OK) {
        fprintf(stderr, "get enc cfg failed ret %d\n", ret);
        goto FAIL;
    }

    // 这里配置的是编码输入。I420 依次存放 Y、U、V 三个平面，与解码端的 NV12 布局不同。
    mpp_enc_cfg_set_s32(enc_cfg_, "prep:width", width);
    mpp_enc_cfg_set_s32(enc_cfg_, "prep:height", height);
    mpp_enc_cfg_set_s32(enc_cfg_, "prep:hor_stride", width);
    mpp_enc_cfg_set_s32(enc_cfg_, "prep:ver_stride", height);
    mpp_enc_cfg_set_s32(enc_cfg_, "prep:format", MPP_FMT_YUV420P);

    // 采用可变码率，目标码率的二分之一和两倍分别作为下限和上限。
    mpp_enc_cfg_set_s32(enc_cfg_, "rc:mode", MPP_ENC_RC_MODE_VBR);
    mpp_enc_cfg_set_s32(enc_cfg_, "rc:bps_target", bitrate);
    mpp_enc_cfg_set_s32(enc_cfg_, "rc:bps_max", bitrate * 2);
    mpp_enc_cfg_set_s32(enc_cfg_, "rc:bps_min", bitrate / 2);
    mpp_enc_cfg_set_s32(enc_cfg_, "rc:fps_in_flex", 0);
    mpp_enc_cfg_set_s32(enc_cfg_, "rc:fps_in_num", fps);
    mpp_enc_cfg_set_s32(enc_cfg_, "rc:fps_in_denom", 1);
    mpp_enc_cfg_set_s32(enc_cfg_, "rc:fps_out_flex", 0);
    mpp_enc_cfg_set_s32(enc_cfg_, "rc:fps_out_num", fps);
    mpp_enc_cfg_set_s32(enc_cfg_, "rc:fps_out_denom", 1);
    // GOP 长度按帧数设置，按目标帧率输出时约每秒一个图像组。
    mpp_enc_cfg_set_s32(enc_cfg_, "rc:gop", fps);

    if (mpp_type_ == MPP_VIDEO_CodingAVC) {
        mpp_enc_cfg_set_s32(enc_cfg_, "codec:type", MPP_VIDEO_CodingAVC);
        mpp_enc_cfg_set_s32(enc_cfg_, "h264:profile", 66);
        mpp_enc_cfg_set_s32(enc_cfg_, "h264:level", 40);
        mpp_enc_cfg_set_s32(enc_cfg_, "h264:cabac_en", 0);
        mpp_enc_cfg_set_s32(enc_cfg_, "h264:qp_init", 26);
        mpp_enc_cfg_set_s32(enc_cfg_, "h264:qp_min", 20);
        mpp_enc_cfg_set_s32(enc_cfg_, "h264:qp_max", 35);
    } else if (mpp_type_ == MPP_VIDEO_CodingHEVC) {
        mpp_enc_cfg_set_s32(enc_cfg_, "codec:type", MPP_VIDEO_CodingHEVC);
        mpp_enc_cfg_set_s32(enc_cfg_, "h265:profile", 1);
        mpp_enc_cfg_set_s32(enc_cfg_, "h265:level", 120);
    }

    // 应用配置
    ret = mpp_mpi_->control(mpp_ctx_, MPP_ENC_SET_CFG, enc_cfg_);
    if (ret != MPP_OK) {
        fprintf(stderr, "set enc cfg failed ret %d\n", ret);
        goto FAIL;
    }

    // 输入/输出缓冲区组
    ret = mpp_buffer_group_get_internal(&frm_grp_, MPP_BUFFER_TYPE_ION);
    if (ret != MPP_OK) {
        fprintf(stderr, "failed to get buffer group for input frame ret %d\n", ret);
        goto FAIL;
    }

    ret = mpp_buffer_group_get_internal(&pkt_grp_, MPP_BUFFER_TYPE_ION);
    if (ret != MPP_OK) {
        fprintf(stderr, "failed to get buffer group for output packet ret %d\n", ret);
        goto FAIL;
    }

    // 输入 MPP buffer 和 frame 在整个编码生命周期内复用。
    yuv_buffer_size_ = width * height * 3 / 2;
    ret = mpp_buffer_get(frm_grp_, &input_buffer_, yuv_buffer_size_);
    if (ret != MPP_OK || !input_buffer_) {
        fprintf(stderr, "failed to allocate persistent MPP input buffer ret %d\n", ret);
        goto FAIL;
    }
    yuv_buffer_ = static_cast<uint8_t *>(mpp_buffer_get_ptr(input_buffer_));
    if (!yuv_buffer_) {
        fprintf(stderr, "failed to map persistent MPP input buffer\n");
        goto FAIL;
    }
    ret = mpp_frame_init(&frame_);
    if (ret != MPP_OK || !frame_) {
        fprintf(stderr, "failed to initialize persistent MPP frame ret %d\n", ret);
        goto FAIL;
    }
    mpp_frame_set_width(frame_, width_);
    mpp_frame_set_height(frame_, height_);
    mpp_frame_set_hor_stride(frame_, width_);
    mpp_frame_set_ver_stride(frame_, height_);
    mpp_frame_set_fmt(frame_, MPP_FMT_YUV420P);
    mpp_frame_set_buffer(frame_, input_buffer_);
    mpp_frame_set_eos(frame_, 0);

    initialized_ = true;
    return 0;

// 初始化中途失败时，只清理已经取得的资源，避免留下失效的映射地址。
FAIL:
    if (frame_)
        mpp_frame_deinit(&frame_);
    if (input_buffer_)
        mpp_buffer_put(input_buffer_);
    input_buffer_ = NULL;
    yuv_buffer_ = NULL;
    yuv_buffer_size_ = 0;
    if (enc_cfg_) {
        mpp_enc_cfg_deinit(enc_cfg_);
        enc_cfg_ = NULL;
    }
    if (frm_grp_) {
        mpp_buffer_group_put(frm_grp_);
        frm_grp_ = NULL;
    }
    if (pkt_grp_) {
        mpp_buffer_group_put(pkt_grp_);
        pkt_grp_ = NULL;
    }
    if (mpp_ctx_) {
        mpp_destroy(mpp_ctx_);
        mpp_ctx_ = NULL;
    }
    initialized_ = false;
    return -1;
}

int MppEncoder::EncodeFrame(uint8_t* bgr_data, int width, int height,
                            uint8_t* packet_data, int* packet_size, int bgr_stride) {
    if (!initialized_) {
        fprintf(stderr, "Encoder not initialized\n");
        return -1;
    }

    if (width != width_ || height != height_) {
        fprintf(stderr, "Frame size mismatch: %dx%d vs %dx%d\n",
                width, height, width_, height_);
        return -1;
    }

    if (!yuv_buffer_ || yuv_buffer_size_ < width * height * 3 / 2) {
        fprintf(stderr, "YUV buffer not allocated or too small\n");
        return -1;
    }

    // 用 Mat 包装调用方的 BGR 数据和 MPP 的输入内存。颜色转换直接写入编码缓冲区。
    const int row_stride = (bgr_stride > 0) ? bgr_stride : (width * 3);
    cv::Mat bgr(height, width, CV_8UC3, bgr_data, row_stride);
    cv::Mat i420(height * 3 / 2, width, CV_8UC1, yuv_buffer_);
    StageTimer timer(g_stage_metrics.window.bgr_to_i420);
    cv::cvtColor(bgr, i420, cv::COLOR_BGR2YUV_I420);
    timer.stop();
    int yuv_size = width * height * 3 / 2;
    return Encode(yuv_buffer_, yuv_size, packet_data, packet_size);
}

int MppEncoder::Encode(uint8_t* yuv_data, int yuv_size, uint8_t* packet_data, int* packet_size) {
    if (!initialized_) {
        fprintf(stderr, "Encoder not initialized\n");
        return -1;
    }

    MPP_RET ret = MPP_OK;
    MppPacket packet = NULL;
    StageTimer encode(g_stage_metrics.window.mpp_encode);

    int buf_size = width_ * height_ * 3 / 2;
    if (!frame_ || !input_buffer_ || !yuv_buffer_ || yuv_size != buf_size) {
        fprintf(stderr, "invalid I420 input size or persistent encoder state\n");
        return -1;
    }
    // 从 EncodeFrame 进入时数据已在映射区中，只有外部传入的 I420 数据才需要复制。
    if (yuv_data != yuv_buffer_)
        memcpy(yuv_buffer_, yuv_data, yuv_size);

    ret = mpp_mpi_->encode_put_frame(mpp_ctx_, frame_);
    if (ret != MPP_OK) {
        fprintf(stderr, "encode_put_frame failed ret %d\n", ret);
        return -1;
    }

    // 提交图像后尝试取包。暂时没有输出时，调用方通过 packet_size 区分无包和编码错误。
    const int max_retries = 50;
    for (int r = 0; r < max_retries; r++) {
        ret = mpp_mpi_->encode_get_packet(mpp_ctx_, &packet);
        if (ret == MPP_OK && packet) {
            break;
        }
        if (ret != MPP_ERR_TIMEOUT) {
            *packet_size = 0;
            return ret == MPP_OK ? 0 : -1;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (ret != MPP_OK || !packet) {
        *packet_size = 0;
        return 0;
    }

    void* pkt_data = mpp_packet_get_data(packet);
    size_t pkt_size = mpp_packet_get_length(packet);

    // 输出包归 MPP 管理，必须在释放包前把有效字节复制到调用方提供的空间。
    if (pkt_data && pkt_size > 0) {
        if (packet_data && *packet_size >= (int)pkt_size) {
            memcpy(packet_data, pkt_data, pkt_size);
            *packet_size = pkt_size;
        } else {
            *packet_size = 0;
            mpp_packet_deinit(&packet);
            return -1;
        }
    } else {
        *packet_size = 0;
    }

    mpp_packet_deinit(&packet);
    return 0;
}

// 获取编码参数集，封装器在写文件头或开始推流前使用。
int MppEncoder::GetHeader(uint8_t* header_data, int* header_size) {
    if (!initialized_) {
        fprintf(stderr, "Encoder not initialized\n");
        return -1;
    }

    MPP_RET ret = MPP_OK;
    MppPacket packet = NULL;

    ret = mpp_mpi_->control(mpp_ctx_, MPP_ENC_GET_EXTRA_INFO, &packet);
    if (ret != MPP_OK || !packet) {
        fprintf(stderr, "get extra info failed ret %d\n", ret);
        return -1;
    }

    void* pkt_data = mpp_packet_get_data(packet);
    size_t pkt_size = mpp_packet_get_length(packet);

    if (pkt_data && pkt_size > 0) {
        if (header_data && *header_size >= (int)pkt_size) {
            memcpy(header_data, pkt_data, pkt_size);
            *header_size = pkt_size;
            ret = MPP_OK;
        } else {
            fprintf(stderr, "Header buffer too small: %d < %zu\n", *header_size, pkt_size);
            *header_size = 0;
            ret = MPP_NOK;
        }
    } else {
        *header_size = 0;
        ret = MPP_NOK;
    }

    mpp_packet_deinit(&packet);
    return (ret == MPP_OK) ? 0 : -1;
}

// 先释放帧及其引用的缓冲区，再释放缓冲组和编码上下文。
void MppEncoder::Release() {
    if (frame_) {
        mpp_frame_deinit(&frame_);
        frame_ = NULL;
    }

    if (input_buffer_) {
        mpp_buffer_put(input_buffer_);
        input_buffer_ = NULL;
    }

    if (enc_cfg_) {
        mpp_enc_cfg_deinit(enc_cfg_);
        enc_cfg_ = NULL;
    }

    if (frm_grp_) {
        mpp_buffer_group_put(frm_grp_);
        frm_grp_ = NULL;
    }

    if (pkt_grp_) {
        mpp_buffer_group_put(pkt_grp_);
        pkt_grp_ = NULL;
    }

    if (mpp_ctx_) {
        mpp_destroy(mpp_ctx_);
        mpp_ctx_ = NULL;
    }

    yuv_buffer_ = NULL;
    yuv_buffer_size_ = 0;

    initialized_ = false;
}
