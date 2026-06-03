#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include <opencv2/opencv.hpp>

namespace ppocr {

struct Tensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

using TensorMap = std::unordered_map<std::string, Tensor>;

struct OCRBox {
    std::array<cv::Point2f, 4> points{};
    float score = 0.0f;
};

struct OCRResult {
    OCRBox box;
    std::string text;
    float rec_score = 0.0f;
    int angle = 0;
};

struct LatencyInfo {
    double det = 0.0;
    double cls = 0.0;
    double rec = 0.0;
    double total = 0.0;
};

struct PipelineRunResult {
    std::vector<OCRResult> ocr_results;
    LatencyInfo latency_ms;
};

struct DetConfig {
    int limit_side_len = 960;
    std::string limit_type = "max";
    float thresh = 0.3f;
    float box_thresh = 0.6f;
    float unclip_ratio = 1.5f;
    int min_size = 3;
};

struct RecConfig {
    int channels = 3;
    int height = 48;
    int width = 320;
    int batch_size = 8;
    float score_thresh = 0.5f;
    int blank_at = 0;
};

struct PipelineConfig {
    std::string backend = "onnxruntime";
    bool use_angle_cls = false;
    std::string det_model;
    std::string cls_model;
    std::string rec_model;
    std::string rec_dict;
    std::string det_input_name = "x";
    std::string det_output_name;
    std::string rec_input_name = "x";
    std::string rec_output_name;
    DetConfig det;
    RecConfig rec;
};

} // namespace ppocr
