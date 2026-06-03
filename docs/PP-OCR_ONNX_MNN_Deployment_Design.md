# PP-OCR 系列 ONNX/MNN 推理架构设计文档

## 1. 背景与目标

PP-OCR 系列通常由 **文本检测 Det + 方向分类 Cls + 文本识别 Rec** 三段组成。工程部署时，建议将 PaddleOCR 的 Python/Paddle 运行时剥离，转换为 ONNX 或 MNN，再用 C++ 统一推理接口封装。

本文档目标：

1. 建立 PP-OCRv5 优先的模型选型策略。
2. 打通 Paddle inference model → ONNX → MNN 的转换链路。
3. 搭建 C++ 端统一推理架构，支持 ONNX Runtime 和 MNN 后端切换。
4. 给出检测后处理、透视裁剪、识别解码、结果输出和误差验证流程。

## 2. 模型选型

### 2.1 检测模型

| 场景 | 推荐模型 | 特点 |
|---|---|---|
| 移动端 / CPU / 嵌入式 | PP-OCRv5_mobile_det | 模型小，推理快，适合端侧部署 |
| 服务端 / 高算力 / 高精度 | PP-OCRv5_server_det | 精度更高，模型更大 |
| 旧工程兼容 | PP-OCRv3/v4 det | 转换资料更多，但精度/鲁棒性弱于 v5 |

### 2.2 识别模型

| 语言场景 | 推荐 |
|---|---|
| 中文 + 英文 | ch_PP-OCR / PP-OCRv5 默认中文识别 |
| 英文 | en_PP-OCRv5_mobile_rec |
| 韩文、法文、德文、俄文等 | 对应 PP-OCRv5 multilingual rec |
| HUD / 游戏比分 / 数字文本 | 可定制数字字典或微调轻量 rec 模型 |

### 2.3 是否启用方向分类 cls

建议默认关闭，以下情况再启用：

- 输入文本可能有 180° 旋转。
- 摄像头采集角度不稳定。
- 多语言文档或票据方向混乱。

对于 NBA 2K HUD、固定 ROI、固定字体位置类场景，通常关闭 cls，直接进行 ROI 裁剪 + rec 更稳定。

## 3. 整体架构

```mermaid
flowchart TB
    subgraph Input
        A1[Image]
        A2[Video Frame]
        A3[ROI Crop]
    end

    subgraph OCRPipeline
        B1[Det Preprocess]
        B2[Det Infer]
        B3[DB Postprocess]
        B4[Box Sort]
        B5[Perspective Crop]
        B6[Cls Infer Optional]
        B7[Rec Preprocess]
        B8[Rec Infer]
        B9[CTC Decode]
    end

    subgraph Backend
        C1[ONNX Runtime]
        C2[MNN]
    end

    subgraph Output
        D1[OCRResult JSON]
        D2[Visualization]
        D3[Temporal Smoothing Optional]
    end

    A1 --> B1
    A2 --> B1
    A3 --> B7
    B1 --> B2
    B2 --> C1
    B2 --> C2
    C1 --> B3
    C2 --> B3
    B3 --> B4 --> B5 --> B6 --> B7 --> B8 --> B9 --> D1
    D1 --> D2
    D1 --> D3
```

## 4. 模块设计

### 4.1 Backend 抽象

```cpp
struct Tensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};
using TensorMap = std::unordered_map<std::string, Tensor>;

class IInferSession {
public:
    virtual bool load(const std::string& model_path) = 0;
    virtual TensorMap infer(const TensorMap& inputs) = 0;
    virtual ~IInferSession() = default;
};
```

### 4.2 DetPreprocessor

输入：BGR `cv::Mat`。

处理：

1. BGR → RGB。
2. 按 `limit_side_len` resize，长宽对齐到 32 倍数。
3. `float32 / 255.0`。
4. `normalize = (x - mean) / std`。
5. HWC → NCHW。

输出：

```cpp
struct DetInput {
    Tensor tensor;
    float ratio_h;
    float ratio_w;
    int resized_h;
    int resized_w;
};
```

### 4.3 DB Postprocess

输入：检测模型概率图。

步骤：

1. `pred > thresh` 二值化。
2. `findContours` 找候选区域。
3. `minAreaRect` 得到旋转框。
4. 计算框内平均得分，低于 `box_thresh` 丢弃。
5. 按 `unclip_ratio` 外扩。
6. 映射回原图坐标。

关键参数：

```yaml
thresh: 0.3
box_thresh: 0.6
unclip_ratio: 1.5
min_size: 3
```

### 4.4 Cropper

对四点框执行透视变换，输出横向文本图：

```cpp
cv::Mat crop = getRotateCropImage(src, box.points);
```

如果 `height / width > 1.5`，可旋转 90° 作为兜底。

### 4.5 RecPreprocessor

识别输入通常固定高度，例如 `[3, 48, 320]`：

1. 等比例 resize 到目标高度。
2. 宽度不足则 pad 到 `rec_width`。
3. 归一化到模型期望范围。
4. HWC → NCHW。

### 4.6 CTCDecoder

CTC 解码逻辑：

1. 每个时间步取最大概率字符索引。
2. 跳过 blank。
3. 跳过连续重复字符。
4. 计算平均置信度。
5. 根据 `score_thresh` 过滤低置信结果。

## 5. 模型转换

### 5.1 Paddle → ONNX

```bash
bash scripts/export_paddle_to_onnx.sh
```

转换后的目录：

```text
models/onnx/
├── det.onnx
├── cls.onnx
└── rec.onnx
```

注意：

- PaddleOCR 2.x 常见文件是 `inference.pdmodel + inference.pdiparams`。
- PaddleOCR 3.x 可能导出 `inference.json + inference.pdiparams`。
- OCR 模型建议保留动态 shape，尤其 rec 阶段，否则容易出现与 Paddle 原始结果轻微不一致。

### 5.2 ONNX → MNN

```bash
MNN_CONVERT=/path/to/MNNConvert bash scripts/convert_onnx_to_mnn.sh
```

转换后的目录：

```text
models/mnn/
├── det.mnn
├── cls.mnn
└── rec.mnn
```

## 6. C++ 编译策略

### 6.1 ONNX Runtime

```bash
cd cpp
cmake -S . -B build \
  -DUSE_ONNXRUNTIME=ON \
  -DORT_ROOT=/path/to/onnxruntime
cmake --build build -j
```

### 6.2 MNN

```bash
cd cpp
cmake -S . -B build \
  -DUSE_MNN=ON \
  -DMNN_ROOT=/path/to/MNN
cmake --build build -j
```

### 6.3 双后端

```bash
cmake -S . -B build \
  -DUSE_ONNXRUNTIME=ON -DORT_ROOT=/path/to/onnxruntime \
  -DUSE_MNN=ON -DMNN_ROOT=/path/to/MNN
```

## 7. 验证方案

### 7.1 三阶段验证

| 阶段 | 验证目标 | 方法 |
|---|---|---|
| Paddle → ONNX | 输出 shape 和数值近似一致 | ONNX Runtime 与 Paddle dump 对比 |
| ONNX → MNN | 模型转换无 unsupported op | MNN dump 输出，与 ONNX 对比 |
| Pipeline 级 | OCR box/text 一致 | JSON diff 与可视化比对 |

### 7.2 指标

```text
det_box_count_diff <= 1~2
rec_text_exact_match_rate >= 95%   # 以业务数据为准
average_rec_score_diff <= 0.03
latency_target: 根据设备设定
```

### 7.3 视频 OCR 稳定策略

对于视频帧 HUD/OCR：

1. 先做固定 ROI 裁剪，减少 det 误检。
2. 数字类区域可跳过 det，直接 rec。
3. 对同一字段做滑动窗口投票。
4. 分数、时间、shot clock 加入合法状态机。
5. 对异常跳变使用冻结/回退策略。

## 8. 与 NBA 2K OCR 场景结合

建议拆成两条链：

### 8.1 通用 OCR 链

用于未固定位置文本、右上评分面板、动态 UI：

```text
frame -> ROI -> det -> crop -> rec -> field parser
```

### 8.2 固定字段识别链

用于比分、时间、24 秒、固定 HUD：

```text
frame -> fixed ROI -> direct rec / digit classifier -> temporal guard
```

字段级逻辑：

```text
LEFT_SCORE / RIGHT_SCORE:
  - 只允许非负整数
  - 正常加分为 +1/+2/+3
  - 大幅下降需要触发 re-lock

GAME_CLOCK:
  - 单调递减
  - 节间切换允许重置

SHOT_CLOCK:
  - 0~24
  - 进攻转换允许重置
```

## 9. 部署路线图

### M1：ONNX 单图验证

- 下载 PP-OCRv5 det/rec inference 模型。
- 转 ONNX。
- Python ONNX Runtime 验证 shape。
- 对齐 PaddleOCR JSON。

### M2：C++ ONNX Runtime Pipeline

- 实现 det preprocess/postprocess。
- 实现 crop + rec preprocess + CTC decode。
- 输出 JSON 和可视化图。

### M3：MNN 后端

- ONNX 转 MNN。
- 实现 MNN Session。
- 与 ONNX 输出对齐。

### M4：业务集成

- 接入视频帧队列。
- 接入 ROI 管理。
- 接入时序稳定和字段状态机。
- 输出到业务 JSON 或事件系统。

## 10. 交付检查

- [ ] `SKILL.md` 完成。
- [ ] `configs/ppocr_v5_mobile.yaml` 可配置后端和模型路径。
- [ ] Paddle → ONNX 脚本可运行。
- [ ] ONNX → MNN 脚本可运行。
- [ ] C++ 后端接口稳定。
- [ ] DB postprocess 与 PaddleOCR 基本对齐。
- [ ] CTC 字典解码正确。
- [ ] 可视化结果便于排错。
- [ ] 文档记录模型版本、输入 shape、字典文件和阈值。
