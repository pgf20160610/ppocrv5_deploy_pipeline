

/********************************************************** 
 * creater      : PGF
 * since        : 2026-06-02 13:53:19
 * lastTime     : 2026-06-03 10:46:13
 * LastAuthor   : PGF
 * message      : The function of this file is to provide ONNX Runtime backend implementation for inference
 * 文件相对于项目的路径   : /ppocr_lite_onnx_mnn/cpp/src/onnxruntime_backend.cpp
 * Copyright (c) 2026 by pgf email: nchu_pgf@163.com, All Rights Reserved.
 **********************************************************/


#ifdef USE_ONNXRUNTIME
#include "ppocr/backend/inference_engine.hpp"

#include <cstring>
#include <iostream>
#include <memory>
#include <onnxruntime_cxx_api.h>

namespace ppocr {
namespace {

class OnnxRuntimeSession final : public IInferSession {
public:
    bool load(const std::string& model_path) override {
        env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "ppocr");
        Ort::SessionOptions opt;
        opt.SetIntraOpNumThreads(4);
        opt.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session_ = std::make_unique<Ort::Session>(*env_, model_path.c_str(), opt);
        allocator_ = std::make_unique<Ort::AllocatorWithDefaultOptions>();
        return true;
    }

    TensorMap infer(const TensorMap& inputs) override {
        TensorMap outputs;
        if (!session_ || inputs.empty()) return outputs;

        std::vector<const char*> input_names;
        std::vector<Ort::Value> input_values;
        std::vector<std::string> input_name_holder;
        Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);

        for (const auto& kv : inputs) {
            input_name_holder.push_back(kv.first);
            input_names.push_back(input_name_holder.back().c_str());
            const Tensor& t = kv.second;
            input_values.emplace_back(Ort::Value::CreateTensor<float>(
                mem,
                const_cast<float*>(t.data.data()),
                t.data.size(),
                const_cast<int64_t*>(t.shape.data()),
                t.shape.size()));
        }

        size_t out_count = session_->GetOutputCount();
        std::vector<std::string> output_name_holder;
        std::vector<const char*> output_names;
        for (size_t i = 0; i < out_count; ++i) {
            auto name = session_->GetOutputNameAllocated(i, *allocator_);
            output_name_holder.emplace_back(name.get());
            output_names.push_back(output_name_holder.back().c_str());
        }

        auto ort_outputs = session_->Run(
            Ort::RunOptions{nullptr},
            input_names.data(), input_values.data(), input_values.size(),
            output_names.data(), output_names.size());

        for (size_t i = 0; i < ort_outputs.size(); ++i) {
            auto info = ort_outputs[i].GetTensorTypeAndShapeInfo();
            Tensor t;
            t.shape = info.GetShape();
            size_t n = info.GetElementCount();
            float* ptr = ort_outputs[i].GetTensorMutableData<float>();
            t.data.assign(ptr, ptr + n);
            outputs[output_name_holder[i]] = std::move(t);
        }
        return outputs;
    }

private:
    std::unique_ptr<Ort::Env> env_;
    std::unique_ptr<Ort::Session> session_;
    std::unique_ptr<Ort::AllocatorWithDefaultOptions> allocator_;
};

} // namespace

std::unique_ptr<IInferSession> createOnnxRuntimeSession() {
    return std::make_unique<OnnxRuntimeSession>();
}

} // namespace ppocr
#endif
