#pragma once

#include <memory>
#include <vector>

#include <opencv2/opencv.hpp>

#include "ppocr/backend/inference_engine.hpp"
#include "ppocr/ctc_decoder.hpp"
#include "ppocr/db_postprocess.hpp"
#include "ppocr/image_utils.hpp"
#include "ppocr/types.hpp"

namespace ppocr {

class PPOCRPipeline {
public:
    bool init(const PipelineConfig& cfg);
    std::vector<OCRResult> run(const cv::Mat& bgr);
    PipelineRunResult runWithLatency(const cv::Mat& bgr);

private:
    PipelineConfig cfg_;
    std::unique_ptr<IInferSession> det_session_;
    std::unique_ptr<IInferSession> rec_session_;
    DBPostProcessor db_post_;
    CTCDecoder ctc_;
};

} // namespace ppocr
