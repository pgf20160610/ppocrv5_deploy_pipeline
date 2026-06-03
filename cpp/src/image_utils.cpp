

/********************************************************** 
 * creater      : PGF
 * since        : 2026-06-02 13:53:19
 * lastTime     : 2026-06-03 10:43:21
 * LastAuthor   : PGF
 * message      : The function of this file is 
 * 文件相对于项目的路径   : /ppocr_lite_onnx_mnn/cpp/src/image_utils.cpp
 * Copyright (c) 2026 by pgf email: nchu_pgf@163.com, All Rights Reserved.
 **********************************************************/

#include "ppocr/image_utils.hpp"

#include <algorithm>
#include <cmath>


namespace ppocr {
namespace {

int roundTo32(int v) {
    return std::max(32, static_cast<int>(std::round(v / 32.0f)) * 32);
}

} // namespace

DetPreprocessResult preprocessDet(const cv::Mat& bgr, const DetConfig& cfg, const std::string&) {
    DetPreprocessResult out;
    const int h = bgr.rows;
    const int w = bgr.cols;

    float ratio = 1.0f;
    if (cfg.limit_type == "max") {
        ratio = std::min(1.0f, static_cast<float>(cfg.limit_side_len) / static_cast<float>(std::max(h, w)));
    } else if (cfg.limit_type == "min") {
        ratio = static_cast<float>(cfg.limit_side_len) / static_cast<float>(std::min(h, w));
    }

    int resize_h = roundTo32(static_cast<int>(std::round(h * ratio)));
    int resize_w = roundTo32(static_cast<int>(std::round(w * ratio)));

    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(resize_w, resize_h));
    cv::cvtColor(resized, resized, cv::COLOR_BGR2RGB);
    resized.convertTo(resized, CV_32FC3, 1.0 / 255.0);

    const float mean[3] = {0.485f, 0.456f, 0.406f};
    const float stdv[3] = {0.229f, 0.224f, 0.225f};

    out.tensor.shape = {1, 3, resize_h, resize_w};
    out.tensor.data.resize(1 * 3 * resize_h * resize_w);

    for (int y = 0; y < resize_h; ++y) {
        const cv::Vec3f* row = resized.ptr<cv::Vec3f>(y);
        for (int x = 0; x < resize_w; ++x) {
            for (int c = 0; c < 3; ++c) {
                out.tensor.data[c * resize_h * resize_w + y * resize_w + x] = (row[x][c] - mean[c]) / stdv[c];
            }
        }
    }

    out.ratio_h = static_cast<float>(resize_h) / static_cast<float>(h);
    out.ratio_w = static_cast<float>(resize_w) / static_cast<float>(w);
    out.resized_h = resize_h;
    out.resized_w = resize_w;
    return out;
}

Tensor preprocessRecCrop(const cv::Mat& crop_bgr, const RecConfig& cfg) {
    cv::Mat rgb;
    cv::cvtColor(crop_bgr, rgb, cv::COLOR_BGR2RGB);

    const int img_h = cfg.height;
    const int img_w = cfg.width;
    const float ratio = static_cast<float>(crop_bgr.cols) / static_cast<float>(std::max(1, crop_bgr.rows));
    int resized_w = std::min(img_w, std::max(1, static_cast<int>(std::ceil(img_h * ratio))));

    cv::Mat resized;
    cv::resize(rgb, resized, cv::Size(resized_w, img_h));
    resized.convertTo(resized, CV_32FC3, 1.0 / 255.0);

    Tensor t;
    t.shape = {1, cfg.channels, img_h, img_w};
    t.data.assign(1 * cfg.channels * img_h * img_w, 0.0f);

    // Common PP-OCR rec normalize: x = (x - 0.5) / 0.5.
    for (int y = 0; y < img_h; ++y) {
        const cv::Vec3f* row = resized.ptr<cv::Vec3f>(y);
        for (int x = 0; x < resized_w; ++x) {
            for (int c = 0; c < 3; ++c) {
                t.data[c * img_h * img_w + y * img_w + x] = (row[x][c] - 0.5f) / 0.5f;
            }
        }
    }
    return t;
}

cv::Mat getRotateCropImage(const cv::Mat& src, const std::array<cv::Point2f, 4>& points) {
    const float w1 = cv::norm(points[0] - points[1]);
    const float w2 = cv::norm(points[2] - points[3]);
    const float h1 = cv::norm(points[0] - points[3]);
    const float h2 = cv::norm(points[1] - points[2]);
    const int dst_w = std::max(1, static_cast<int>(std::round(std::max(w1, w2))));
    const int dst_h = std::max(1, static_cast<int>(std::round(std::max(h1, h2))));

    std::vector<cv::Point2f> src_pts(points.begin(), points.end());
    std::vector<cv::Point2f> dst_pts = {
        {0.0f, 0.0f},
        {static_cast<float>(dst_w - 1), 0.0f},
        {static_cast<float>(dst_w - 1), static_cast<float>(dst_h - 1)},
        {0.0f, static_cast<float>(dst_h - 1)}
    };
    cv::Mat m = cv::getPerspectiveTransform(src_pts, dst_pts);
    cv::Mat dst;
    cv::warpPerspective(src, dst, m, cv::Size(dst_w, dst_h), cv::BORDER_REPLICATE);

    if (dst.rows >= dst.cols * 1.5) {
        cv::rotate(dst, dst, cv::ROTATE_90_CLOCKWISE);
    }
    return dst;
}

std::vector<OCRBox> sortBoxes(std::vector<OCRBox> boxes) {
    std::sort(boxes.begin(), boxes.end(), [](const OCRBox& a, const OCRBox& b) {
        float ay = (a.points[0].y + a.points[1].y + a.points[2].y + a.points[3].y) / 4.0f;
        float by = (b.points[0].y + b.points[1].y + b.points[2].y + b.points[3].y) / 4.0f;
        if (std::abs(ay - by) > 10.0f) return ay < by;
        float ax = (a.points[0].x + a.points[1].x + a.points[2].x + a.points[3].x) / 4.0f;
        float bx = (b.points[0].x + b.points[1].x + b.points[2].x + b.points[3].x) / 4.0f;
        return ax < bx;
    });
    return boxes;
}

} // namespace ppocr
