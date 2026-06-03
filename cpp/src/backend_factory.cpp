#include "ppocr/backend/inference_engine.hpp"

#include <iostream>

namespace ppocr {

#ifdef USE_ONNXRUNTIME
std::unique_ptr<IInferSession> createOnnxRuntimeSession();
#endif
#ifdef USE_MNN
std::unique_ptr<IInferSession> createMnnSession();
#endif

std::unique_ptr<IInferSession> createInferSession(const std::string& backend) {
#ifdef USE_ONNXRUNTIME
    if (backend == "onnxruntime" || backend == "onnx") {
        return createOnnxRuntimeSession();
    }
#endif
#ifdef USE_MNN
    if (backend == "mnn") {
        return createMnnSession();
    }
#endif
    std::cerr << "[ERROR] backend not compiled or unsupported: " << backend << std::endl;
    return nullptr;
}

} // namespace ppocr
