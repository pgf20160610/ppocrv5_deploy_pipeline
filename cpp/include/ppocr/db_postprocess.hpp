

/********************************************************** 
 * creater      : PGF
 * since        : 2026-06-02 13:53:19
 * lastTime     : 2026-06-03 10:42:41
 * LastAuthor   : PGF
 * message      : The function of this file is 
 * 文件相对于项目的路径   : /ppocr_lite_onnx_mnn/cpp/include/ppocr/db_postprocess.hpp
 * Copyright (c) 2026 by pgf email: nchu_pgf@163.com, All Rights Reserved.
 **********************************************************/

#pragma once

#include <vector>
#include <opencv2/opencv.hpp>

#include "ppocr/types.hpp"


namespace ppocr {

class DBPostProcessor {
public:
    std::vector<OCRBox> run(const Tensor& pred, int src_h, int src_w, float ratio_h, float ratio_w, const DetConfig& cfg) const;

private:
    float boxScoreFast(const cv::Mat& pred, const std::vector<cv::Point>& contour) const;
    std::array<cv::Point2f, 4> orderPoints(const cv::RotatedRect& rect) const;
};

} // namespace ppocr
