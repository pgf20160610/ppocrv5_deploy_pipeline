#pragma once

#include <array>
#include <opencv2/opencv.hpp>

#include "ppocr/types.hpp"

namespace ppocr {

struct DetPreprocessResult {
    Tensor tensor;
    float ratio_h = 1.0f;
    float ratio_w = 1.0f;
    int resized_h = 0;
    int resized_w = 0;
};

DetPreprocessResult preprocessDet(const cv::Mat& bgr, const DetConfig& cfg, const std::string& input_name);
Tensor preprocessRecCrop(const cv::Mat& crop_bgr, const RecConfig& cfg);
cv::Mat getRotateCropImage(const cv::Mat& src, const std::array<cv::Point2f, 4>& points);
std::vector<OCRBox> sortBoxes(std::vector<OCRBox> boxes);

} // namespace ppocr
