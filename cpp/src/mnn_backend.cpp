/********************************************************** 
 * creater      : PGF
 * since        : 2026-06-02 13:53:19
 * lastTime     : 2026-06-03 10:45:39
 * LastAuthor   : PGF
 * message      : The function of this file is 
 * 文件相对于项目的路径   : /ppocr_lite_onnx_mnn/cpp/src/mnn_backend.cpp
 * Copyright (c) 2026 by pgf email: nchu_pgf@163.com, All Rights Reserved.
 **********************************************************/
#ifdef USE_MNN
#include "ppocr/backend/inference_engine.hpp"

#include <MNN/Interpreter.hpp>
#include <MNN/Tensor.hpp>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <vector>



namespace ppocr {
namespace {

class MnnSession final : public IInferSession {
public:
    bool load(const std::string& model_path) override {
        if (!std::filesystem::exists(model_path)) {
            std::cerr << "[ERROR] MNN model file not found: " << model_path << std::endl;
            return false;
        }
        net_.reset(MNN::Interpreter::createFromFile(model_path.c_str()));
        if (!net_) {
            std::cerr << "[ERROR] failed to create MNN interpreter: " << model_path << std::endl;
            return false;
        }

        // Defer resize until each dynamic input shape is known at infer() time.
        net_->setSessionMode(MNN::Interpreter::Session_Resize_Defer);

        MNN::ScheduleConfig config;
        config.type = MNN_FORWARD_CPU;
        config.numThread = 4;
        session_ = net_->createSession(config);
        if (!session_) {
            std::cerr << "[ERROR] failed to create MNN session: " << model_path << std::endl;
            return false;
        }

        const auto& input_map = net_->getSessionInputAll(session_);
        const auto& output_map = net_->getSessionOutputAll(session_);
        std::cerr << "[MNN] loaded: " << model_path
                  << ", inputs=" << input_map.size()
                  << ", outputs=" << output_map.size() << std::endl;
        return true;
    }

    TensorMap infer(const TensorMap& inputs) override {
        TensorMap outputs;
        if (!net_ || !session_ || inputs.empty()) return outputs;

        bool resized = false;
        for (const auto& kv : inputs) {
            auto* input = net_->getSessionInput(session_, kv.first.c_str());
            if (!input) {
                input = net_->getSessionInput(session_, nullptr);
            }
            if (!input) {
                std::cerr << "[ERROR] MNN input tensor not found: " << kv.first << std::endl;
                return outputs;
            }

            const Tensor& t = kv.second;
            if (t.shape.empty() || t.data.empty()) {
                std::cerr << "[ERROR] MNN input tensor is empty: " << kv.first << std::endl;
                return outputs;
            }

            std::vector<int> dims;
            dims.reserve(t.shape.size());
            for (auto s : t.shape) dims.push_back(static_cast<int>(s));
            net_->resizeTensor(input, dims);
            resized = true;
        }

        if (resized) {
            net_->resizeSession(session_);
        }

        for (const auto& kv : inputs) {
            auto* input = net_->getSessionInput(session_, kv.first.c_str());
            if (!input) input = net_->getSessionInput(session_, nullptr);
            if (!input) return outputs;

            const Tensor& t = kv.second;
            MNN::Tensor input_host(input, MNN::Tensor::CAFFE);
            const int element_count = input_host.elementSize();
            if (element_count != static_cast<int>(t.data.size())) {
                std::cerr << "[ERROR] MNN input element count mismatch for " << kv.first
                          << ": model expects " << element_count
                          << ", provided " << t.data.size() << std::endl;
                return outputs;
            }
            std::memcpy(input_host.host<float>(), t.data.data(), t.data.size() * sizeof(float));
            if (!input->copyFromHostTensor(&input_host)) {
                std::cerr << "[ERROR] failed to copy input tensor to MNN backend: " << kv.first << std::endl;
                return outputs;
            }
        }

        const auto code = net_->runSession(session_);
        if (code != MNN::NO_ERROR) {
            std::cerr << "[ERROR] MNN runSession failed, code=" << static_cast<int>(code) << std::endl;
            return outputs;
        }

        const auto& output_map = net_->getSessionOutputAll(session_);
        for (const auto& kv : output_map) {
            MNN::Tensor* out = kv.second;
            if (!out) continue;

            MNN::Tensor out_host(out, MNN::Tensor::CAFFE);
            if (!out->copyToHostTensor(&out_host)) {
                std::cerr << "[WARN] failed to copy MNN output tensor: " << kv.first << std::endl;
                continue;
            }

            Tensor t;
            for (int i = 0; i < out_host.dimensions(); ++i) {
                t.shape.push_back(out_host.length(i));
            }
            const int n = out_host.elementSize();
            float* p = out_host.host<float>();
            if (!p || n <= 0) continue;
            t.data.assign(p, p + n);
            outputs[kv.first] = std::move(t);
        }
        return outputs;
    }

private:
    std::shared_ptr<MNN::Interpreter> net_;
    MNN::Session* session_ = nullptr;
};

} // namespace

std::unique_ptr<IInferSession> createMnnSession() {
    return std::make_unique<MnnSession>();
}

} // namespace ppocr
#endif
