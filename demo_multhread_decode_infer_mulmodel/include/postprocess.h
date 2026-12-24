#ifndef _RKNN_ZERO_COPY_DEMO_POSTPROCESS_H_
#define _RKNN_ZERO_COPY_DEMO_POSTPROCESS_H_

#include <stdint.h>
#include <vector>

#define OBJ_NAME_MAX_SIZE 16
#define OBJ_NUMB_MAX_SIZE 64
// 单模型后处理阈值。跨模型融合另有自己的置信度和重叠率配置。
#define NMS_THRESH        0.45
#define BOX_THRESH        0.25

// 输出框采用原图像素坐标，记录左上角和右下角。
typedef struct _BOX_RECT
{
    int left;
    int right;
    int top;
    int bottom;
} BOX_RECT;

typedef struct __detect_result_t
{
    char name[OBJ_NAME_MAX_SIZE];
    BOX_RECT box;
    float prop;
} detect_result_t;

// 一帧中一个模型的输出。槽位会被复用，调用方只能读取 results 的前 count 项。
typedef struct _detect_result_group_t
{
    int id;
    int count;
    detect_result_t results[OBJ_NUMB_MAX_SIZE];
} detect_result_group_t;

struct ModelMetrics;
// 三个输入对应步长 8、16、32 的检测头，量化参数也按此顺序传入。成功时返回 0，允许没有检测框。
int post_process(int8_t *input0, int8_t *input1, int8_t *input2, int model_in_h, int model_in_w,
                 float conf_threshold, float nms_threshold, float scale_w, float scale_h,
                 std::vector<int32_t> &qnt_zps, std::vector<float> &qnt_scales,
                 detect_result_group_t *group, int class_num, ModelMetrics& metrics);

void deinitPostProcess(int class_num);
#endif //_RKNN_ZERO_COPY_DEMO_POSTPROCESS_H_
