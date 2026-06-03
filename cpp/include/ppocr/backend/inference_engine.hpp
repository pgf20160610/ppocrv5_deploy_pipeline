

/********************************************************** 
 * creater      : PGF
 * since        : 2026-06-02 13:53:19
 * lastTime     : 2026-06-03 10:42:52
 * LastAuthor   : PGF
 * message      : The function of this file is 
 * 文件相对于项目的路径   : /ppocr_lite_onnx_mnn/cpp/include/ppocr/backend/inference_engine.hpp
 * Copyright (c) 2026 by pgf email: nchu_pgf@163.com, All Rights Reserved.
 **********************************************************/

#pragma once

#include <memory>
#include <string>

#include "ppocr/types.hpp"


namespace ppocr {

class IInferSession {
public:
    virtual ~IInferSession() = default;
    virtual bool load(const std::string& model_path) = 0;
    virtual TensorMap infer(const TensorMap& inputs) = 0;
};

std::unique_ptr<IInferSession> createInferSession(const std::string& backend);

} // namespace ppocr
