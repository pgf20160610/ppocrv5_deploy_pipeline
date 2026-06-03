#pragma once

#include <string>
#include <utility>
#include <vector>

namespace ppocr {

class CTCDecoder {
public:
    bool loadDict(const std::string& dict_path, int blank_at = 0);

    // probs shape: [T, C], row-major
    std::pair<std::string, float> decode(const std::vector<float>& probs, int time_steps, int num_classes) const;

private:
    std::vector<std::string> labels_;
    int blank_at_ = 0;
};

} // namespace ppocr
