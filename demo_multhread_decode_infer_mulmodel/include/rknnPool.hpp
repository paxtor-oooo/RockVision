#ifndef _rknnPool_H
#define _rknnPool_H

#include <queue>
#include <vector>
#include <iostream>
#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>
#include <stdexcept>
#include "rknn_api.h"
#include "postprocess.h"
#include "runtime_monitor.h"
#include "opencv2/core/core.hpp"
#include "opencv2/imgcodecs.hpp"
#include "opencv2/imgproc.hpp"

using cv::Mat;
using std::queue;
using std::vector;

static unsigned char *load_data(FILE *fp, size_t ofst, size_t sz);
static unsigned char *load_model(const char *filename, int *model_size);

// 一个实例封装一个 RKNN 上下文及其输入输出内存。工作线程独占各自的实例，同一实例不能并发执行。
class rknn_lite
{
private:
    rknn_context rkModel = 0;
    unsigned char *model_data = nullptr;
    rknn_sdk_version version;
    rknn_input_output_num io_num;
    rknn_tensor_attr *input_attrs = nullptr;
    rknn_tensor_attr *output_attrs = nullptr;
    rknn_tensor_attr input_mem_attr{};
    rknn_tensor_mem *input_mem = nullptr;
    std::vector<rknn_tensor_attr> output_mem_attrs;
    std::vector<rknn_tensor_mem *> output_mems;
    rknn_lite() = default;
    rknn_lite(const rknn_lite&) = delete;
    rknn_lite& operator=(const rknn_lite&) = delete;
    int ret;
    int channel = 3;
    int width = 0;
    int height = 0;
    int class_num = 0;
    int id;

public:
    int interf(const Mat &rgb_image, int original_width, int original_height,
               detect_result_group_t &detect_result_group, ModelMetrics& metrics);
    int inputWidth() const { return width; }
    int inputHeight() const { return height; }
    rknn_lite(const char *dst, int n, int class_num, int id);
    ~rknn_lite();
};

// 委托默认构造后再申请资源。后续初始化抛异常时，析构函数可清理已成功创建的句柄。
rknn_lite::rknn_lite(const char *model_name, int n, int class_num, int id) : rknn_lite()
{
    this->class_num = class_num;
    this->id = id;
    std::cout << "Loading model id = " << id << " from " << model_name << std::endl;
    int model_data_size = 0;
    model_data = load_model(model_name, &model_data_size);
    if (!model_data || model_data_size <= 0)
        throw std::runtime_error(std::string("Failed to load RKNN model: ") + model_name);
    ret = rknn_init(&rkModel, model_data, model_data_size, 0, NULL);
    if (ret < 0)
    {
        throw std::runtime_error("RKNN init failed: " + std::to_string(ret));
    }
    // 核心编号 n 由模型表的行号决定，业务类别 id 与核心编号相互独立。
    rknn_core_mask core_mask;
    if (n == 0)
        core_mask = RKNN_NPU_CORE_0;
    else if (n == 1)
        core_mask = RKNN_NPU_CORE_1;
    else
        core_mask = RKNN_NPU_CORE_2;
    ret = rknn_set_core_mask(rkModel, core_mask);
    if (ret < 0)
    {
        throw std::runtime_error("RKNN set_core_mask failed: " + std::to_string(ret));
    }

    ret = rknn_query(rkModel, RKNN_QUERY_SDK_VERSION, &version, sizeof(rknn_sdk_version));
    if (ret < 0)
    {
        throw std::runtime_error("RKNN query SDK version failed: " + std::to_string(ret));
    }

    // 后处理读取三个尺度的输出。先核对张量数量，再按索引查询形状和量化参数。
    ret = rknn_query(rkModel, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret < 0)
    {
        throw std::runtime_error("RKNN query IO count failed: " + std::to_string(ret));
    }

    if (io_num.n_input != 1 || io_num.n_output < 3)
        throw std::runtime_error("Unexpected RKNN tensor count");

    input_attrs = new rknn_tensor_attr[io_num.n_input];
    memset(input_attrs, 0, sizeof(*input_attrs) * io_num.n_input);
    for (int i = 0; i < io_num.n_input; i++)
    {
        input_attrs[i].index = i;
        ret = rknn_query(rkModel, RKNN_QUERY_INPUT_ATTR, &(input_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret < 0)
        {
            throw std::runtime_error("RKNN query input failed: " + std::to_string(ret));
        }
    }

    output_attrs = new rknn_tensor_attr[io_num.n_output];
    memset(output_attrs, 0, sizeof(*output_attrs) * io_num.n_output);
    for (int i = 0; i < io_num.n_output; i++)
    {
        output_attrs[i].index = i;
        ret = rknn_query(rkModel, RKNN_QUERY_OUTPUT_ATTR, &(output_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret < 0) throw std::runtime_error("RKNN output query failed");
    }

    // 不同布局下通道维的位置不同，统一提取图像宽高供预处理使用。
    if (input_attrs[0].fmt == RKNN_TENSOR_NCHW)
    {
        channel = input_attrs[0].dims[1];
        height = input_attrs[0].dims[2];
        width = input_attrs[0].dims[3];
    }
    else
    {
        height = input_attrs[0].dims[1];
        width = input_attrs[0].dims[2];
        channel = input_attrs[0].dims[3];
    }

    std::cout << "Model id=" << id << " input fmt=" << input_attrs[0].fmt
              << " dims=";
    for (uint32_t i = 0; i < input_attrs[0].n_dims; ++i)
        std::cout << input_attrs[0].dims[i] << (i + 1 == input_attrs[0].n_dims ? "" : "x");
    std::cout << " parsed=" << width << "x" << height << "x" << channel << std::endl;
    if (width <= 0 || height <= 0 || channel != 3)
        throw std::runtime_error("Invalid RKNN input dimensions");

    // 使用持久化 RKNN tensor memory。输入保持 UINT8/NHWC，由运行时完成模型量化转换。
    memset(&input_mem_attr, 0, sizeof(input_mem_attr));
    input_mem_attr.index = 0;
    ret = rknn_query(rkModel, RKNN_QUERY_NATIVE_INPUT_ATTR,
                     &input_mem_attr, sizeof(input_mem_attr));
    if (ret < 0)
        throw std::runtime_error("Failed to query native RKNN input attributes");
    input_mem_attr.type = RKNN_TENSOR_UINT8;
    input_mem_attr.fmt = RKNN_TENSOR_NHWC;
    input_mem_attr.pass_through = 0;
    const uint32_t input_bytes = static_cast<uint32_t>(width * height * channel);
    // 运行时可能要求行对齐，申请空间要同时满足有效像素大小和硬件步长要求。
    const uint32_t input_allocation = std::max(input_mem_attr.size_with_stride, input_bytes);
    input_mem = rknn_create_mem(rkModel, input_allocation);
    if (!input_mem)
        throw std::runtime_error("Failed to allocate RKNN input tensor memory");
    memset(input_mem->virt_addr, 0, input_mem->size);
    ret = rknn_set_io_mem(rkModel, input_mem, &input_mem_attr);
    if (ret < 0)
        throw std::runtime_error("Failed to bind RKNN input tensor memory");

    output_mem_attrs.assign(output_attrs, output_attrs + io_num.n_output);
    output_mems.resize(io_num.n_output, nullptr);
    for (uint32_t i = 0; i < io_num.n_output; ++i) {
        const uint32_t output_bytes = std::max(output_mem_attrs[i].size_with_stride,
                                               output_mem_attrs[i].size);
        output_mems[i] = rknn_create_mem(rkModel, output_bytes);
        if (!output_mems[i])
            throw std::runtime_error("Failed to allocate RKNN output tensor memory");
        ret = rknn_set_io_mem(rkModel, output_mems[i], &output_mem_attrs[i]);
        if (ret < 0)
            throw std::runtime_error("Failed to bind RKNN output tensor memory");
    }
    std::cout << "Model id=" << id << " persistent RKNN I/O enabled, input="
              << input_mem->size << " bytes" << std::endl;
}

// 张量内存依附于上下文，先释放各个输入输出缓冲区，再销毁上下文。
rknn_lite::~rknn_lite()
{
    for (auto *mem : output_mems) {
        if (mem)
            rknn_destroy_mem(rkModel, mem);
    }
    if (input_mem)
        rknn_destroy_mem(rkModel, input_mem);
    if (rkModel) rknn_destroy(rkModel);
    delete[] input_attrs;
    delete[] output_attrs;
    if (model_data)
        free(model_data);
}

// 将共享 RGB 输入复制到本实例的输入张量，执行推理并把原图坐标下的结果写回调用方。
int rknn_lite::interf(const Mat &rgb_image, int original_width, int original_height,
                      detect_result_group_t &detect_result_group, ModelMetrics& metrics)
{
    detect_result_group.count = 0;
    if (io_num.n_input != 1 || io_num.n_output < 3 || rgb_image.empty() ||
        rgb_image.cols != width || rgb_image.rows != height ||
        original_width <= 0 || original_height <= 0 || !input_mem)
        return -1;

    // OpenCV 的 step 以字节为单位，RKNN 的 w_stride 以像素为单位。逐行复制时分别计算偏移。
    const size_t source_stride = rgb_image.step;
    const size_t row_bytes = static_cast<size_t>(width) * channel;
    const size_t destination_stride = input_mem_attr.w_stride > 0
        ? static_cast<size_t>(input_mem_attr.w_stride) * channel
        : row_bytes;
    if (destination_stride * height > input_mem->size)
        return -1;
    auto *destination = static_cast<uint8_t *>(input_mem->virt_addr);
    for (int row = 0; row < height; ++row) {
        memcpy(destination + row * destination_stride,
               rgb_image.data + row * source_stride, row_bytes);
    }

    // 这里单独统计 rknn_run，外层 execute 还包含输入拷贝和后处理。
    StageTimer run_timer(metrics.rknn_run);
    ret = rknn_run(rkModel, NULL);
    run_timer.stop();
    if (ret < 0)
        return ret;

    const float nms_threshold = NMS_THRESH;
    const float box_conf_threshold = BOX_THRESH;

    // 预处理直接拉伸到模型尺寸，因此还原坐标时横向、纵向要分别除以对应比例。
    float scale_w = (float)width / original_width;
    float scale_h = (float)height / original_height;

    std::vector<float> out_scales;
    std::vector<int32_t> out_zps;
    for (int i = 0; i < io_num.n_output; ++i)
    {
        out_scales.push_back(output_attrs[i].scale);
        out_zps.push_back(output_attrs[i].zp);
    }

    return post_process((int8_t *)output_mems[0]->virt_addr,
                 (int8_t *)output_mems[1]->virt_addr,
                 (int8_t *)output_mems[2]->virt_addr, height, width,
                 box_conf_threshold, nms_threshold, scale_w, scale_h, out_zps, out_scales, &detect_result_group, class_num, metrics);
}

// 读取模型二进制内容。读取不完整时释放缓冲区，避免把截断的数据交给 RKNN。
static unsigned char *load_data(FILE *fp, size_t ofst, size_t sz)
{
    unsigned char *data;
    int ret;

    data = NULL;

    if (NULL == fp)
    {
        return NULL;
    }

    ret = fseek(fp, ofst, SEEK_SET);
    if (ret != 0)
    {
        printf("blob seek failure.\n");
        return NULL;
    }

    data = (unsigned char *)malloc(sz);
    if (data == NULL)
    {
        printf("buffer malloc failure.\n");
        return NULL;
    }
    if (fread(data, 1, sz, fp) != sz) { free(data); return NULL; }
    return data;
}

static unsigned char *load_model(const char *filename, int *model_size)
{
    FILE *fp;
    unsigned char *data;

    fp = fopen(filename, "rb");
    if (NULL == fp)
    {
        printf("Open file %s failed.\n", filename);
        return NULL;
    }

    fseek(fp, 0, SEEK_END);
    int size = ftell(fp);

    data = size > 0 ? load_data(fp, 0, size) : nullptr;

    fclose(fp);

    *model_size = size;
    return data;
}

#endif
