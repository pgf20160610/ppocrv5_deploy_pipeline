

/********************************************************** 
 * creater      : PGF
 * since        : 2026-06-02 13:53:19
 * lastTime     : 2026-06-03 10:22:44
 * LastAuthor   : PGF
 * message      : The function of this file is 
 * 文件相对于项目的路径   : /ppocr_lite_onnx_mnn/cpp/src/main.cpp
 * Copyright (c) 2026 by pgf email: nchu_pgf@163.com, All Rights Reserved.
 **********************************************************/

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <algorithm>
#include <clocale>
#include <cstdlib>
#include <iomanip>
#include <locale>
#include <filesystem>
#include <opencv2/opencv.hpp>
#include <opencv2/freetype.hpp>

#include "ppocr/ppocr_pipeline.hpp"

namespace {

std::string trim(const std::string& s) {
    const auto b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    const auto e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

std::string stripComment(std::string s) {
    const auto pos = s.find('#');
    if (pos != std::string::npos) s.resize(pos);
    return trim(s);
}

std::string scalarValue(const std::string& line) {
    const auto pos = line.find(':');
    if (pos == std::string::npos) return "";
    std::string v = trim(line.substr(pos + 1));
    if (v.size() >= 2 && ((v.front() == '"' && v.back() == '"') || (v.front() == '\'' && v.back() == '\''))) {
        v = v.substr(1, v.size() - 2);
    }
    return v;
}

std::vector<int> parseIntList(std::string v) {
    std::vector<int> out;
    v.erase(std::remove(v.begin(), v.end(), '['), v.end());
    v.erase(std::remove(v.begin(), v.end(), ']'), v.end());
    std::stringstream ss(v);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item = trim(item);
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

bool parseBool(const std::string& v) {
    return v == "true" || v == "True" || v == "1" || v == "yes";
}

bool loadConfigYaml(const std::string& path, ppocr::PipelineConfig& cfg) {
    std::ifstream fin(path);
    if (!fin.is_open()) return false;

    std::string section;
    std::string raw;
    while (std::getline(fin, raw)) {
        std::string line = stripComment(raw);
        if (line.empty()) continue;

        const bool nested = !raw.empty() && (raw[0] == ' ' || raw[0] == '\t');
        if (!nested && line.back() == ':') {
            section = trim(line.substr(0, line.size() - 1));
            continue;
        }

        if (!nested) {
            section.clear();
            if (line.rfind("backend:", 0) == 0) cfg.backend = scalarValue(line);
            else if (line.rfind("use_angle_cls:", 0) == 0) cfg.use_angle_cls = parseBool(scalarValue(line));
            continue;
        }

        if (section == "models") {
            if (line.rfind("det:", 0) == 0) cfg.det_model = scalarValue(line);
            else if (line.rfind("cls:", 0) == 0) cfg.cls_model = scalarValue(line);
            else if (line.rfind("rec:", 0) == 0) cfg.rec_model = scalarValue(line);
            else if (line.rfind("rec_dict:", 0) == 0) cfg.rec_dict = scalarValue(line);
        } else if (section == "det") {
            if (line.rfind("input_name:", 0) == 0) cfg.det_input_name = scalarValue(line);
            else if (line.rfind("output_name:", 0) == 0) cfg.det_output_name = scalarValue(line);
            else if (line.rfind("limit_type:", 0) == 0) cfg.det.limit_type = scalarValue(line);
            else if (line.rfind("limit_side_len:", 0) == 0) cfg.det.limit_side_len = std::stoi(scalarValue(line));
            else if (line.rfind("thresh:", 0) == 0) cfg.det.thresh = std::stof(scalarValue(line));
            else if (line.rfind("box_thresh:", 0) == 0) cfg.det.box_thresh = std::stof(scalarValue(line));
            else if (line.rfind("unclip_ratio:", 0) == 0) cfg.det.unclip_ratio = std::stof(scalarValue(line));
            else if (line.rfind("min_size:", 0) == 0) cfg.det.min_size = std::stoi(scalarValue(line));
        } else if (section == "rec") {
            if (line.rfind("input_name:", 0) == 0) cfg.rec_input_name = scalarValue(line);
            else if (line.rfind("output_name:", 0) == 0) cfg.rec_output_name = scalarValue(line);
            else if (line.rfind("image_shape:", 0) == 0) {
                auto shape = parseIntList(scalarValue(line));
                if (shape.size() == 3) {
                    cfg.rec.channels = shape[0];
                    cfg.rec.height = shape[1];
                    cfg.rec.width = shape[2];
                }
            } else if (line.rfind("batch_size:", 0) == 0) cfg.rec.batch_size = std::stoi(scalarValue(line));
            else if (line.rfind("score_thresh:", 0) == 0) cfg.rec.score_thresh = std::stof(scalarValue(line));
            else if (line.rfind("blank_at:", 0) == 0) cfg.rec.blank_at = std::stoi(scalarValue(line));
        }
    }
    return true;
}

std::string jsonEscape(const std::string& s) {
    std::string out;
    for (unsigned char ch : s) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch < 0x20) {
                    std::ostringstream oss;
                    oss << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(ch);
                    out += oss.str();
                } else {
                    // Keep UTF-8 bytes unchanged so Chinese text remains readable in JSON.
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

std::string makeJson(const std::string& image_id, const ppocr::PipelineRunResult& result) {
    std::ostringstream os;
    os << "{\n  \"image_id\": \"" << jsonEscape(image_id) << "\",\n  \"ocr_results\": [\n";
    for (size_t i = 0; i < result.ocr_results.size(); ++i) {
        const auto& r = result.ocr_results[i];
        os << "    {\n      \"box\": [";
        for (int j = 0; j < 4; ++j) {
            os << "[" << r.box.points[j].x << ", " << r.box.points[j].y << "]";
            if (j + 1 < 4) os << ", ";
        }
        os << "],\n      \"text\": \"" << jsonEscape(r.text) << "\",\n"
           << "      \"det_score\": " << r.box.score << ",\n"
           << "      \"rec_score\": " << r.rec_score << ",\n"
           << "      \"angle\": " << r.angle << "\n    }";
        if (i + 1 < result.ocr_results.size()) os << ",";
        os << "\n";
    }
    os << "  ],\n  \"latency_ms\": {\n"
       << "    \"det\": " << result.latency_ms.det << ",\n"
       << "    \"cls\": " << result.latency_ms.cls << ",\n"
       << "    \"rec\": " << result.latency_ms.rec << ",\n"
       << "    \"total\": " << result.latency_ms.total << "\n"
       << "  }\n}\n";
    return os.str();
}

bool writeTextFile(const std::string& path, const std::string& content) {
    if (path.empty()) return false;
    const std::filesystem::path out_path(path);
    if (!out_path.parent_path().empty()) {
        std::filesystem::create_directories(out_path.parent_path());
    }
    std::ofstream fout(path);
    if (!fout.is_open()) return false;
    fout << content;
    return true;
}

std::string findDefaultCjkFont() {
    const std::vector<std::string> candidates = {
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
    };
    for (const auto& path : candidates) {
        if (std::filesystem::exists(path)) return path;
    }
    return "";
}


cv::Rect clampRect(const cv::Rect& rect, int Width, int Height) {
    int x1 = std::max(0, rect.x);
    int y1 = std::max(0, rect.y);
    int x2 = std::min(Width, rect.x + rect.width);
    int y2 = std::min(Height, rect.y + rect.height);

    cv::Rect out;
    out.x = x1;
    out.y = y1;
    out.width = std::max(0, x2 - x1);
    out.height = std::max(0, y2 - y1);

    return out;
}

// cv::Rect clampRect(const cv::Rect& rect, int width, int height) {
//     return rect & cv::Rect(0, 0, width, height);
// }

void drawVisualization(const cv::Mat& image,
                       const ppocr::PipelineRunResult& result,
                       const std::string& output_path,
                       const std::string& font_path,
                       int font_size) {
    if (output_path.empty()) return;

    const std::filesystem::path out_path(output_path);
    if (!out_path.parent_path().empty()) {
        std::filesystem::create_directories(out_path.parent_path());
    }

    std::string font_file = font_path;
    if (font_file.empty() || !std::filesystem::exists(font_file)) {
        font_file = findDefaultCjkFont();
    }

    cv::Ptr<cv::freetype::FreeType2> ft2;
    if (!font_file.empty()) {
        try {
            ft2 = cv::freetype::createFreeType2();
            ft2->loadFontData(font_file, 0);
        } catch (const cv::Exception& e) {
            std::cerr << "[WARN] failed to load font for UTF-8 text visualization: "
                      << font_file << ", error: " << e.what() << "\n";
            ft2.release();
        }
    }
    if (ft2.empty()) {
        std::cerr << "[WARN] no available CJK font/freetype renderer; fallback to ASCII labels only. "
                  << "Pass --font-path /path/to/font.ttf to render recognized text.\n";
    }

    cv::Mat vis = image.clone();
    font_size = std::max(8, font_size);
    for (size_t i = 0; i < result.ocr_results.size(); ++i) {
        const auto& r = result.ocr_results[i];
        std::vector<cv::Point> pts;
        pts.reserve(4);
        for (const auto& p : r.box.points) {
            pts.emplace_back(static_cast<int>(std::round(p.x)), static_cast<int>(std::round(p.y)));
        }

        cv::polylines(vis, pts, true, cv::Scalar(0, 255, 0), 2, cv::LINE_AA);

        int min_x = vis.cols;
        int min_y = vis.rows;
        for (const auto& p : pts) {
            min_x = std::min(min_x, p.x);
            min_y = std::min(min_y, p.y);
        }
        cv::Point label_pos(std::max(0, min_x), std::max(font_size + 4, min_y - 8));

        std::ostringstream label;
        label << (i + 1) << ". " << r.text << " (" << std::fixed << std::setprecision(2) << r.rec_score << ")";

        if (!ft2.empty()) {
            int baseline = 0;
            const cv::Size text_size = ft2->getTextSize(label.str(), font_size, -1, &baseline);
            cv::Rect bg(label_pos.x - 3, label_pos.y - text_size.height - 3,
                        text_size.width + 6, text_size.height + baseline + 6);
            bg = clampRect(bg, vis.cols, vis.rows);
            if (!bg.empty()) {
                cv::rectangle(vis, bg, cv::Scalar(255, 255, 255), cv::FILLED);
                cv::rectangle(vis, bg, cv::Scalar(0, 180, 0), 1, cv::LINE_AA);
            }
            ft2->putText(vis, label.str(), label_pos, font_size, cv::Scalar(0, 0, 220), -1, cv::LINE_AA, true);
        } else {
            std::ostringstream ascii_label;
            ascii_label << "#" << (i + 1) << " rec=" << std::fixed << std::setprecision(2) << r.rec_score;
            int baseline = 0;
            cv::Size text_size = cv::getTextSize(ascii_label.str(), cv::FONT_HERSHEY_SIMPLEX, 0.55, 2, &baseline);
            cv::Rect bg(label_pos.x, label_pos.y - text_size.height - baseline,
                        text_size.width + 6, text_size.height + baseline + 6);
            bg = clampRect(bg, vis.cols, vis.rows);
            if (!bg.empty()) cv::rectangle(vis, bg, cv::Scalar(255, 255, 255), cv::FILLED);
            cv::putText(vis, ascii_label.str(), label_pos, cv::FONT_HERSHEY_SIMPLEX, 0.55,
                        cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
        }
    }

    if (!cv::imwrite(output_path, vis)) {
        std::cerr << "[ERROR] failed to write visualization: " << output_path << "\n";
    } else {
        std::cerr << "[VIS] saved: " << output_path << "\n";
    }
}

} // namespace

int main(int argc, char** argv) {

    std::setlocale(LC_ALL, "");
    
    try {
        std::locale utf8_locale("");
        std::cout.imbue(utf8_locale);
        std::cerr.imbue(utf8_locale);
    } catch (const std::exception&) {
        // Keep default C locale if the environment locale is unavailable.
    }

    ppocr::PipelineConfig cfg;
    std::string image_path;
    std::string vis_output;
    std::string json_output;
    std::string font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc";
    int font_size = 20;

    auto parseExtraArgs = [&](int start) -> bool {
        for (int i = start; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--vis-output" && i + 1 < argc) {
                vis_output = argv[++i];
            } else if (arg == "--json-output" && i + 1 < argc) {
                json_output = argv[++i];
            } else if (arg == "--font-path" && i + 1 < argc) {
                font_path = argv[++i];
            } else if (arg == "--font-size" && i + 1 < argc) {
                font_size = std::stoi(argv[++i]);
            } else {
                std::cerr << "[ERROR] unknown or incomplete option: " << arg << "\n";
                return false;
            }
        }
        return true;
    };

    if (argc >= 5 && std::string(argv[1]) == "--config") {
        if (!loadConfigYaml(argv[2], cfg)) {
            std::cerr << "[ERROR] failed to load config: " << argv[2] << "\n";
            return 1;
        }
        if (std::string(argv[3]) != "--image") {
            std::cerr << "Usage: " << argv[0] << " --config <yaml> --image <image>\n";
            return 1;
        }
        image_path = argv[4];
        if (!parseExtraArgs(5)) return 1;
    } else if (argc >= 6) {
        cfg.backend = argv[1];
        cfg.det_model = argv[2];
        cfg.rec_model = argv[3];
        cfg.rec_dict = argv[4];
        cfg.det_input_name = "x";
        cfg.rec_input_name = "x";
        cfg.det_output_name.clear();
        cfg.rec_output_name.clear();
        image_path = argv[5];
        if (!parseExtraArgs(6)) return 1;
    } else {
        std::cerr << "Usage: " << argv[0]
                  << " --config <yaml> --image <image> [--json-output <json>] [--vis-output <image>] [--font-path <font>] [--font-size <n>]\n"
                  << "   or: " << argv[0] << " <backend:onnxruntime|mnn> <det_model> <rec_model> <dict_path> <image> [--json-output <json>] [--vis-output <image>] [--font-path <font>] [--font-size <n>]\n";
        return 1;
    }

    if (!vis_output.empty() && json_output.empty()) {
        json_output = "output/cpp_ocr_result.json";
    }

    cv::Mat img = cv::imread(image_path);
    if (img.empty()) {
        std::cerr << "[ERROR] failed to read image: " << image_path << "\n";
        return 2;
    }

    ppocr::PPOCRPipeline pipeline;
    if (!pipeline.init(cfg)) {
        return 3;
    }

    auto result = pipeline.runWithLatency(img);
    const std::string json = makeJson(image_path, result);
    if (!json_output.empty()) {
        if (!writeTextFile(json_output, json)) {
            std::cerr << "[ERROR] failed to write json: " << json_output << "\n";
            return 4;
        }
        std::cerr << "[JSON] saved: " << json_output << "\n";
    }
    if (!vis_output.empty()) {
        drawVisualization(img, result, vis_output, font_path, font_size);
    }
    std::cout << json;
    return 0;
}
