

/********************************************************** 
 * creater      : PGF
 * since        : 2026-06-02 13:53:19
 * lastTime     : 2026-06-02 15:49:46
 * LastAuthor   : PGF
 * message      : The function of this file is 
 * 文件相对于项目的路径   : /ppocr_lite_onnx_mnn/cpp/src/ctc_decoder.cpp
 * Copyright (c) 2026 by pgf email: nchu_pgf@163.com, All Rights Reserved.
 **********************************************************/

#include "ppocr/ctc_decoder.hpp"

#include <algorithm>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace ppocr {

bool CTCDecoder::loadDict(const std::string& dict_path, int blank_at) {
    blank_at_ = blank_at;
    labels_.clear();

    std::ifstream fin(dict_path);
    if (!fin.is_open()) {
        return false;
    }

    std::string line;
    if (blank_at_ == 0) {
        labels_.push_back("<blank>");
    }
    bool first_line = true;
    while (std::getline(fin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (first_line && line.size() >= 3 &&
            static_cast<unsigned char>(line[0]) == 0xEF &&
            static_cast<unsigned char>(line[1]) == 0xBB &&
            static_cast<unsigned char>(line[2]) == 0xBF) {
            line.erase(0, 3);
        }
        first_line = false;
        labels_.push_back(line);
    }
    if (blank_at_ != 0) {
        labels_.push_back("<blank>");
        blank_at_ = static_cast<int>(labels_.size()) - 1;
    }
    return !labels_.empty();
}

std::pair<std::string, float> CTCDecoder::decode(const std::vector<float>& probs, int time_steps, int num_classes) const {
    if (time_steps <= 0 || num_classes <= 0) return {"", 0.0f};
    if (static_cast<int>(probs.size()) != time_steps * num_classes) return {"", 0.0f};

    std::string text;
    float conf_sum = 0.0f;
    int conf_count = 0;
    int last_idx = -1;

    for (int t = 0; t < time_steps; ++t) {
        const float* row = probs.data() + t * num_classes;
        int best_idx = 0;
        float best_prob = row[0];
        for (int c = 1; c < num_classes; ++c) {
            if (row[c] > best_prob) {
                best_prob = row[c];
                best_idx = c;
            }
        }

        if (best_idx != blank_at_ && best_idx != last_idx && best_idx >= 0 && best_idx < static_cast<int>(labels_.size())) {
            text += labels_[best_idx];
            conf_sum += best_prob;
            conf_count += 1;
        }
        last_idx = best_idx;
    }

    const float score = conf_count > 0 ? conf_sum / static_cast<float>(conf_count) : 0.0f;
    return {text, score};
}

} // namespace ppocr
