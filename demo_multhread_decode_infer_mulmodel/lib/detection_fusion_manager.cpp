#include "detection_fusion_manager.h"
#include <array>
#include <chrono>

DetectionFusionManager::DetectionFusionManager() {
    // 初始化类别名称映射
    class_names_[DetectionType::Person] = "Person";
    class_names_[DetectionType::Helmet] = "Helmet";
    class_names_[DetectionType::CallPlay] = "Call/Play";
    
    // 初始化统计信息
    stats_ = FusionStats{};
}

DetectionFusionManager::~DetectionFusionManager() {
}

void DetectionFusionManager::setConfig(const FusionConfig& config) {
    config_ = config;
}

std::vector<FusedDetection> DetectionFusionManager::fuseDetections(
    const detect_result_group_t& person_results,
    const detect_result_group_t& helmet_results,
    const detect_result_group_t& callplay_results) {
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    std::vector<FusedDetection> fused_detections;
    // 按模型来源赋予业务类别。数组下标依次为 0、1、2，对应的业务编号为 0、1、3。
    constexpr std::array types{DetectionType::Person, DetectionType::Helmet, DetectionType::CallPlay};
    const std::array<const detect_result_group_t*, types.size()> groups{
        &person_results, &helmet_results, &callplay_results
    };
    std::array<std::vector<FusedDetection>, types.size()> model_detections;
    for (size_t i = 0; i < types.size(); ++i) {
        const auto& group = *groups[i];
        for (int j = 0; j < group.count; ++j) {
            const auto& det = group.results[j];
            FusedDetection fused;
            fused.class_id = types[i];
            fused.class_name = class_names_.at(types[i]);
            fused.bbox = cv::Rect2f(det.box.left, det.box.top,
                                    det.box.right - det.box.left,
                                    det.box.bottom - det.box.top);
            fused.confidence = det.prop;
            fused.source_models = {types[i]};
            fused.model_confidences = {det.prop};
            fused.timestamp = std::chrono::system_clock::now();
            model_detections[i].push_back(std::move(fused));
        }
    }

    // 跨模型配对。已匹配的框不能再与其他框组合。
    std::array<std::vector<bool>, types.size()> used;
    for (size_t i = 0; i < types.size(); i++) {
        used[i].resize(model_detections[i].size(), false);
    }

    for (size_t model1 = 0; model1 < types.size(); model1++) {
        for (size_t model2 = model1 + 1; model2 < types.size(); model2++) {
            // 人体框和安全帽框覆盖不同区域，不能加权平均坐标。
            if (types[model1] == DetectionType::Person && types[model2] == DetectionType::Helmet) continue;

            for (size_t idx1 = 0; idx1 < model_detections[model1].size(); idx1++) {
                if (used[model1][idx1]) continue;

                const auto& det1 = model_detections[model1][idx1];
                for (size_t idx2 = 0; idx2 < model_detections[model2].size(); idx2++) {
                    if (used[model2][idx2]) continue;

                    const auto& det2 = model_detections[model2][idx2];
                    if (calculateIoU(det1.bbox, det2.bbox) > config_.iou_threshold) {
                        // 按遍历顺序取第一个满足 IoU 阈值的配对，保留前一个模型的类别，用权重合并框和分数。
                        FusedDetection fused;
                        fused.class_id = det1.class_id;
                        fused.class_name = det1.class_name;

                        std::vector<cv::Rect2f> boxes = {det1.bbox, det2.bbox};
                        std::vector<float> weights = {
                            config_.model_weights[types[model1]],
                            config_.model_weights[types[model2]]
                        };
                        fused.bbox = weightedFusion(boxes, weights);

                        std::vector<float> confidences = {det1.confidence, det2.confidence};
                        fused.confidence = confidenceFusion(confidences, weights);

                        fused.source_models = {types[model1], types[model2]};
                        fused.model_confidences = {det1.confidence, det2.confidence};
                        fused.timestamp = std::chrono::system_clock::now();

                        fused_detections.push_back(fused);
                        used[model1][idx1] = true;
                        used[model2][idx2] = true;
                        break;
                    }
                }
            }
        }
    }

    // 未参与配对的检测框通过置信度筛选后，仍可独立输出。
    for (size_t i = 0; i < types.size(); i++) {
        for (size_t j = 0; j < model_detections[i].size(); j++) {
            if (!used[i][j] && model_detections[i][j].confidence > config_.confidence_threshold) {
                fused_detections.push_back(model_detections[i][j]);
            }
        }
    }
    
    // 最后在融合结果中去重。这里的 NMS 会比较不同类别的框，区别于单模型的分类别 NMS。
    if (config_.enable_nms) {
        std::vector<int> keep_indices = applyNMS(fused_detections);
        std::vector<FusedDetection> nms_detections;
        for (int idx : keep_indices) {
            nms_detections.push_back(fused_detections[idx]);
        }
        fused_detections = nms_detections;
    }
    
    // 统计本次融合后的输出数量和耗时。
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
    
    {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        stats_.total_detections = person_results.count + helmet_results.count + 
                                 callplay_results.count;
        stats_.fused_detections = fused_detections.size();
        stats_.fusion_time_ms = duration.count() / 1000.0;
    }
    
    return fused_detections;
}

void DetectionFusionManager::drawFusedDetections(cv::Mat& frame, 
                                                const std::vector<FusedDetection>& detections) {
    for (const auto& detection : detections) {
        // 根据类别选择颜色
        cv::Scalar color;
        int thickness = 2;
        
        switch (detection.class_id) {
            case DetectionType::Person:
                color = cv::Scalar(0, 255, 0); // 绿色
                thickness = 3;
                break;
            case DetectionType::Helmet:
                color = cv::Scalar(0, 0, 255); // 红色
                thickness = 2;
                break;
            case DetectionType::CallPlay:
                color = cv::Scalar(255, 0, 0); // 蓝色
                thickness = 2;
                break;
            default:
                color = cv::Scalar(128, 128, 128); // 灰色
                thickness = 1;
                break;
        }
        
        // 绘制边界框
        cv::Rect rect(detection.bbox.x, detection.bbox.y, 
                     detection.bbox.width, detection.bbox.height);
        cv::rectangle(frame, rect, color, thickness);
        
        // 绘制置信度条
        int bar_width = detection.bbox.width;
        int bar_height = 4;
        cv::Rect confidence_bar(detection.bbox.x, detection.bbox.y + detection.bbox.height,
                               bar_width * detection.confidence, bar_height);
        cv::rectangle(frame, confidence_bar, color, -1);
    }
}

// 交并比取交集面积除以并集面积，两个框完全重合时为 1。
float DetectionFusionManager::calculateIoU(const cv::Rect2f& box1, const cv::Rect2f& box2) {
    float x1 = std::max(box1.x, box2.x);
    float y1 = std::max(box1.y, box2.y);
    float x2 = std::min(box1.x + box1.width, box2.x + box2.width);
    float y2 = std::min(box1.y + box1.height, box2.y + box2.height);
    
    if (x2 <= x1 || y2 <= y1) {
        return 0.0f;
    }
    
    float intersection = (x2 - x1) * (y2 - y1);
    float area1 = box1.width * box1.height;
    float area2 = box2.width * box2.height;
    float union_area = area1 + area2 - intersection;
    
    return intersection / union_area;
}

// 保留用于分析大框包含小框的情况。当前配对路径不调用此函数。
float DetectionFusionManager::calculateIoM(const cv::Rect2f& box1, const cv::Rect2f& box2) {
    float x1 = std::max(box1.x, box2.x);
    float y1 = std::max(box1.y, box2.y);
    float x2 = std::min(box1.x + box1.width, box2.x + box2.width);
    float y2 = std::min(box1.y + box1.height, box2.y + box2.height);
    
    if (x2 <= x1 || y2 <= y1) {
        return 0.0f;
    }
    
    float intersection = (x2 - x1) * (y2 - y1);
    float area1 = box1.width * box1.height;
    float area2 = box2.width * box2.height;
    float min_area = std::min(area1, area2);
    
    return (min_area > 0) ? (intersection / min_area) : 0.0f;
}

// 分别对左上角坐标、宽和高做加权平均，调用方需保证权重之和大于零。
cv::Rect2f DetectionFusionManager::weightedFusion(const std::vector<cv::Rect2f>& boxes,
                                                 const std::vector<float>& weights) {
    if (boxes.empty()) return cv::Rect2f();
    
    float total_weight = 0.0f;
    float weighted_x = 0.0f, weighted_y = 0.0f;
    float weighted_width = 0.0f, weighted_height = 0.0f;
    
    for (size_t i = 0; i < boxes.size(); i++) {
        float weight = weights[i];
        total_weight += weight;
        
        weighted_x += boxes[i].x * weight;
        weighted_y += boxes[i].y * weight;
        weighted_width += boxes[i].width * weight;
        weighted_height += boxes[i].height * weight;
    }
    
    return cv::Rect2f(weighted_x / total_weight,
                     weighted_y / total_weight,
                     weighted_width / total_weight,
                     weighted_height / total_weight);
}

float DetectionFusionManager::confidenceFusion(const std::vector<float>& confidences,
                                              const std::vector<float>& weights) {
    if (confidences.empty()) return 0.0f;
    
    float total_weight = 0.0f;
    float weighted_confidence = 0.0f;
    
    for (size_t i = 0; i < confidences.size(); i++) {
        float weight = weights[i];
        total_weight += weight;
        weighted_confidence += confidences[i] * weight;
    }
    
    return weighted_confidence / total_weight;
}

std::vector<int> DetectionFusionManager::applyNMS(const std::vector<FusedDetection>& detections) {
    if (detections.empty()) return {};
    
    // 按置信度排序
    std::vector<std::pair<float, int>> confidences_with_indices;
    for (size_t i = 0; i < detections.size(); i++) {
        confidences_with_indices.push_back({detections[i].confidence, i});
    }
    
    std::sort(confidences_with_indices.begin(), confidences_with_indices.end(),
              [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                  return a.first > b.first;
              });
    
    std::vector<int> keep_indices;
    std::vector<bool> suppressed(detections.size(), false);
    
    for (const auto& conf_idx : confidences_with_indices) {
        int idx = conf_idx.second;
        if (suppressed[idx]) continue;
        
        keep_indices.push_back(idx);
        
        // 抑制与当前检测框IoU过高的其他检测框
        for (size_t i = 0; i < detections.size(); i++) {
            if (i == idx || suppressed[i]) continue;
            
            float iou = calculateIoU(detections[idx].bbox, detections[i].bbox);
            if (iou > config_.iou_threshold) {
                suppressed[i] = true;
            }
        }
    }
    
    return keep_indices;
}

DetectionFusionManager::FusionStats DetectionFusionManager::getStats() const {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    return stats_;
}

