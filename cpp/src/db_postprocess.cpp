

/********************************************************** 
 * creater      : PGF
 * since        : 2026-06-02 13:53:19
 * lastTime     : 2026-06-03 10:42:32
 * LastAuthor   : PGF
 * message      : The function of this file is 
 * 文件相对于项目的路径   : /ppocr_lite_onnx_mnn/cpp/src/db_postprocess.cpp
 * Copyright (c) 2026 by pgf email: nchu_pgf@163.com, All Rights Reserved.
 **********************************************************/

#include "ppocr/db_postprocess.hpp"

#include <algorithm>
#include <numeric>


namespace ppocr {

float DBPostProcessor::boxScoreFast(const cv::Mat& pred, const std::vector<cv::Point>& contour) const {
    cv::Rect rect = cv::boundingRect(contour);
    rect &= cv::Rect(0, 0, pred.cols, pred.rows);
    if (rect.empty()) return 0.0f;

    cv::Mat mask = cv::Mat::zeros(rect.height, rect.width, CV_8UC1);
    std::vector<std::vector<cv::Point>> shifted(1);
    shifted[0].reserve(contour.size());
    for (const auto& p : contour) shifted[0].push_back(cv::Point(p.x - rect.x, p.y - rect.y));
    cv::fillPoly(mask, shifted, cv::Scalar(255));
    return static_cast<float>(cv::mean(pred(rect), mask)[0]);
}

std::array<cv::Point2f, 4> DBPostProcessor::orderPoints(const cv::RotatedRect& rect) const {
    cv::Point2f pts[4];
    rect.points(pts);
    std::vector<cv::Point2f> v(pts, pts + 4);

    std::sort(v.begin(), v.end(), [](const cv::Point2f& a, const cv::Point2f& b) {
        return a.x + a.y < b.x + b.y;
    });

    cv::Point2f tl = v[0];
    cv::Point2f br = v[3];
    cv::Point2f tr = (v[1].x - v[1].y > v[2].x - v[2].y) ? v[1] : v[2];
    cv::Point2f bl = (v[1].x - v[1].y > v[2].x - v[2].y) ? v[2] : v[1];
    return {tl, tr, br, bl};
}

std::vector<OCRBox> DBPostProcessor::run(const Tensor& pred, int src_h, int src_w, float ratio_h, float ratio_w, const DetConfig& cfg) const {
    std::vector<OCRBox> boxes;
    if (pred.shape.size() < 4) return boxes;

    // Accept [1,1,H,W] or [1,H,W,1]-like outputs by using the last two large dims.
    int h = static_cast<int>(pred.shape[pred.shape.size() - 2]);
    int w = static_cast<int>(pred.shape[pred.shape.size() - 1]);
    if (h <= 0 || w <= 0 || static_cast<int>(pred.data.size()) < h * w) return boxes;

    cv::Mat prob(h, w, CV_32FC1, const_cast<float*>(pred.data.data()));
    cv::Mat bitmap;
    cv::threshold(prob, bitmap, cfg.thresh, 255, cv::THRESH_BINARY);
    bitmap.convertTo(bitmap, CV_8UC1);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(bitmap, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);

    for (const auto& contour : contours) {
        if (contour.size() < 3) continue;
        float score = boxScoreFast(prob, contour);
        if (score < cfg.box_thresh) continue;

        cv::RotatedRect rr = cv::minAreaRect(contour);
        if (std::min(rr.size.width, rr.size.height) < cfg.min_size) continue;

        // Lightweight approximation of unclip: scale rectangle around center.
        rr.size.width *= cfg.unclip_ratio;
        rr.size.height *= cfg.unclip_ratio;

        OCRBox box;
        box.score = score;
        box.points = orderPoints(rr);
        for (auto& p : box.points) {
            p.x = std::clamp(p.x / std::max(1e-6f, ratio_w), 0.0f, static_cast<float>(src_w - 1));
            p.y = std::clamp(p.y / std::max(1e-6f, ratio_h), 0.0f, static_cast<float>(src_h - 1));
        }
        boxes.push_back(box);
    }
    return boxes;
}

} // namespace ppocr
