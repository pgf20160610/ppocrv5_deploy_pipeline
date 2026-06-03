

/********************************************************** 
 * creater      : PGF
 * since        : 2026-06-02 13:53:19
 * lastTime     : 2026-06-02 17:32:31
 * LastAuthor   : PGF
 * message      : The function of this file is 
 * 文件相对于项目的路径   : /ppocr_lite_onnx_mnn/cpp/src/ppocr_pipeline.cpp
 * Copyright (c) 2026 by pgf email: nchu_pgf@163.com, All Rights Reserved.
 **********************************************************/

#include "ppocr/ppocr_pipeline.hpp"

#include <chrono>
#include <iostream>
#include <set>
#include <string>

namespace ppocr {

namespace {

const Tensor* selectOutputTensor(const TensorMap& outputs,
                                const std::string& preferred_name,
                                const std::string& stage) {
    if (outputs.empty()) return nullptr;
    if (!preferred_name.empty()) {
        auto it = outputs.find(preferred_name);
        if (it != outputs.end()) return &it->second;

        static std::set<std::string> warned_missing_outputs;
        const std::string warn_key = stage + ":" + preferred_name + "->" + outputs.begin()->first;
        if (warned_missing_outputs.insert(warn_key).second) {
            std::cerr << "[WARN] " << stage << " output not found: " << preferred_name
                      << "; fallback to first output: " << outputs.begin()->first << std::endl;
        }
    }
    return &outputs.begin()->second;
}

} // namespace

bool PPOCRPipeline::init(const PipelineConfig& cfg) {
    cfg_ = cfg;

    det_session_ = createInferSession(cfg.backend);
    rec_session_ = createInferSession(cfg.backend);
    if (!det_session_ || !rec_session_) {
        std::cerr << "[ERROR] failed to create backend: " << cfg.backend << std::endl;
        return false;
    }
    if (!det_session_->load(cfg.det_model)) {
        std::cerr << "[ERROR] failed to load det model: " << cfg.det_model << std::endl;
        return false;
    }
    if (!rec_session_->load(cfg.rec_model)) {
        std::cerr << "[ERROR] failed to load rec model: " << cfg.rec_model << std::endl;
        return false;
    }
    if (!ctc_.loadDict(cfg.rec_dict, cfg.rec.blank_at)) {
        std::cerr << "[ERROR] failed to load rec dict: " << cfg.rec_dict << std::endl;
        return false;
    }
    return true;
}

std::vector<OCRResult> PPOCRPipeline::run(const cv::Mat& bgr) {
    return runWithLatency(bgr).ocr_results;
}

PipelineRunResult PPOCRPipeline::runWithLatency(const cv::Mat& bgr) {
    PipelineRunResult run_result;
    auto total_begin = std::chrono::steady_clock::now();

    std::vector<OCRResult> results;
    if (bgr.empty()) return run_result;

    auto det_begin = std::chrono::steady_clock::now();
    DetPreprocessResult det_in = preprocessDet(bgr, cfg_.det, cfg_.det_input_name);
    TensorMap det_inputs;
    det_inputs[cfg_.det_input_name] = det_in.tensor;
    TensorMap det_outputs = det_session_->infer(det_inputs);
    auto det_infer_end = std::chrono::steady_clock::now();
    if (det_outputs.empty()) {
        run_result.latency_ms.det = std::chrono::duration<double, std::milli>(det_infer_end - det_begin).count();
        run_result.latency_ms.total = std::chrono::duration<double, std::milli>(det_infer_end - total_begin).count();
        return run_result;
    }

    const Tensor* det_pred = selectOutputTensor(det_outputs, cfg_.det_output_name, "det");
    if (!det_pred) {
        run_result.latency_ms.det = std::chrono::duration<double, std::milli>(det_infer_end - det_begin).count();
        run_result.latency_ms.total = std::chrono::duration<double, std::milli>(det_infer_end - total_begin).count();
        return run_result;
    }
    auto boxes = db_post_.run(*det_pred, bgr.rows, bgr.cols, det_in.ratio_h, det_in.ratio_w, cfg_.det);
    boxes = sortBoxes(std::move(boxes));
    auto det_end = std::chrono::steady_clock::now();
    run_result.latency_ms.det = std::chrono::duration<double, std::milli>(det_end - det_begin).count();

    auto rec_begin = std::chrono::steady_clock::now();
    for (const auto& box : boxes) {
        cv::Mat crop = getRotateCropImage(bgr, box.points);
        if (crop.empty()) continue;

        Tensor rec_tensor = preprocessRecCrop(crop, cfg_.rec);
        TensorMap rec_inputs;
        rec_inputs[cfg_.rec_input_name] = std::move(rec_tensor);
        TensorMap rec_outputs = rec_session_->infer(rec_inputs);
        if (rec_outputs.empty()) continue;

        const Tensor* rec_pred = selectOutputTensor(rec_outputs, cfg_.rec_output_name, "rec");
        if (!rec_pred || rec_pred->shape.size() < 3) continue;
        int t = static_cast<int>(rec_pred->shape[rec_pred->shape.size() - 2]);
        int c = static_cast<int>(rec_pred->shape[rec_pred->shape.size() - 1]);
        auto [text, score] = ctc_.decode(rec_pred->data, t, c);
        if (score < cfg_.rec.score_thresh || text.empty()) continue;

        OCRResult r;
        r.box = box;
        r.text = text;
        r.rec_score = score;
        r.angle = 0;
        results.push_back(std::move(r));
    }

    auto total_end = std::chrono::steady_clock::now();
    run_result.latency_ms.rec = std::chrono::duration<double, std::milli>(total_end - rec_begin).count();
    run_result.latency_ms.cls = 0.0; // Angle classifier is optional and currently disabled in this scaffold.
    run_result.latency_ms.total = std::chrono::duration<double, std::milli>(total_end - total_begin).count();
    run_result.ocr_results = std::move(results);
    return run_result;
}

} // namespace ppocr
