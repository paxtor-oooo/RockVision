#pragma once
#include <opencv2/opencv.hpp>
#include <vector>
#include <map>
#include <chrono>
#include <mutex>
#include <string>
#include <algorithm>
#include "postprocess.h"

// 业务编号保留历史取值，手机行为编号为 3，不能直接用作三元素数组的下标。
enum class DetectionType : int { Person = 0, Helmet = 1, CallPlay = 3 };

// 融合后的检测结果
struct FusedDetection {
    DetectionType class_id;                    // 融合后的类别ID
    std::string class_name;          // 类别名称
    cv::Rect2f bbox;                // 融合后的边界框
    float confidence;                // 融合后的置信度
    std::vector<DetectionType> source_models; // 来源模型ID列表
    std::vector<float> model_confidences; // 各模型置信度
    std::chrono::system_clock::time_point timestamp;
};

// 融合配置
struct FusionConfig {
    float iou_threshold = 0.5;       // IoU阈值
    float iom_threshold = 0.3f;  // 预留参数，当前融合流程未使用 IoM
    float confidence_threshold = 0.3; // 置信度阈值
    bool enable_weighted_fusion = true;  // 预留开关，当前匹配成功后直接加权
    bool enable_nms = true;          // 启用NMS
    std::map<DetectionType, float> model_weights = { // 模型权重
        {DetectionType::Person, 1.0},  // 人员检测
        {DetectionType::Helmet, 0.9},  // 安全帽检测
        {DetectionType::CallPlay, 0.7}  // 手机行为检测
    };
};

class DetectionFusionManager {
public:
    DetectionFusionManager();
    ~DetectionFusionManager();
    
    // 设置融合配置
    void setConfig(const FusionConfig& config);
    
    // 输入为同一帧的三个模型结果，坐标均已还原到原视频尺寸。
    std::vector<FusedDetection> fuseDetections(
        const detect_result_group_t& person_results,
        const detect_result_group_t& helmet_results,
        const detect_result_group_t& callplay_results
    );
    
    // 绘制融合后的检测结果
    void drawFusedDetections(cv::Mat& frame, const std::vector<FusedDetection>& detections);
    
    // 获取融合统计信息
    struct FusionStats {
        int total_detections = 0;
        int fused_detections = 0;
        int suppressed_detections = 0;
        double fusion_time_ms = 0.0;
    };
    FusionStats getStats() const;

private:
    // 计算两个检测框的IoU
    float calculateIoU(const cv::Rect2f& box1, const cv::Rect2f& box2);
    // 预留的重叠率计算，分母取较小框的面积。当前匹配流程只使用 IoU。
    float calculateIoM(const cv::Rect2f& box1, const cv::Rect2f& box2);
    
    // 加权融合检测框
    cv::Rect2f weightedFusion(const std::vector<cv::Rect2f>& boxes, 
                             const std::vector<float>& weights);
    
    // 置信度融合
    float confidenceFusion(const std::vector<float>& confidences,
                          const std::vector<float>& weights);
    
    // 非极大值抑制
    std::vector<int> applyNMS(const std::vector<FusedDetection>& detections);
    
    // 类别名称映射
    std::map<DetectionType, std::string> class_names_;

private:
    FusionConfig config_;
    mutable std::mutex stats_mutex_;
    FusionStats stats_;
};

