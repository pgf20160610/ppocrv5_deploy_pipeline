#!/usr/bin/env python
# coding=utf-8
from __future__ import annotations

'''
creater      : PGF
since        : 2026-06-02 13:53:19
lastTime     : 2026-06-02 15:18:01
LastAuthor   : PGF
message      : The function of this file is 
文件相对于项目的路径   : /ppocr_lite_onnx_mnn/tools/verify_onnx.py
Copyright (c) 2026 by pgf email: nchu_pgf@163.com, All Rights Reserved.
'''

"""Verify PP-OCR ONNX model inputs/outputs and optionally visualize OCR results."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import yaml

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover - optional visualization dependency
    Image = None
    ImageDraw = None
    ImageFont = None


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resize_det(img: np.ndarray, limit_side_len: int, limit_type: str) -> Tuple[np.ndarray, float, float]:
    h, w = img.shape[:2]
    if limit_type == "max":
        ratio = min(1.0, float(limit_side_len) / max(h, w))
    elif limit_type == "min":
        ratio = float(limit_side_len) / min(h, w)
    else:
        ratio = 1.0

    resize_h = int(round(h * ratio))
    resize_w = int(round(w * ratio))
    resize_h = max(32, int(round(resize_h / 32) * 32))
    resize_w = max(32, int(round(resize_w / 32) * 32))
    resized = cv2.resize(img, (resize_w, resize_h))
    return resized, resize_h / float(h), resize_w / float(w)


def det_preprocess(img_bgr: np.ndarray, cfg: Dict[str, Any]) -> Tuple[np.ndarray, float, float]:
    det_cfg = cfg["det"]
    img, ratio_h, ratio_w = resize_det(img_bgr, det_cfg["limit_side_len"], det_cfg.get("limit_type", "max"))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype("float32") / 255.0
    mean = np.array(det_cfg.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
    std = np.array(det_cfg.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)
    img = (img - mean) / std
    img = img.transpose(2, 0, 1)[None, :, :, :]
    return img.astype("float32"), ratio_h, ratio_w


def session_info(model_path: str) -> Dict[str, Any]:
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    info = {
        "inputs": [{"name": i.name, "shape": i.shape, "type": i.type} for i in sess.get_inputs()],
        "outputs": [{"name": o.name, "shape": o.shape, "type": o.type} for o in sess.get_outputs()],
    }
    return info


def first_output(sess: ort.InferenceSession, output_name: str | None, outputs: Sequence[np.ndarray]) -> np.ndarray:
    if output_name:
        for idx, out in enumerate(sess.get_outputs()):
            if out.name == output_name:
                return outputs[idx]
    return outputs[0]


def normalize_det_pred(pred: np.ndarray) -> np.ndarray:
    arr = np.asarray(pred)
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"Unsupported det output shape after squeeze: {arr.shape}")
    return arr.astype("float32")


def order_points(points: np.ndarray) -> np.ndarray:
    pts = points.astype("float32")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    ordered = np.zeros((4, 2), dtype="float32")
    ordered[0] = pts[np.argmin(s)]      # top-left
    ordered[2] = pts[np.argmax(s)]      # bottom-right
    ordered[1] = pts[np.argmin(diff)]   # top-right
    ordered[3] = pts[np.argmax(diff)]   # bottom-left
    return ordered


def box_score_fast(pred: np.ndarray, contour: np.ndarray) -> float:
    h, w = pred.shape[:2]
    contour = contour.reshape(-1, 2)
    x, y, bw, bh = cv2.boundingRect(contour.astype("int32"))
    x = max(0, min(x, w - 1))
    y = max(0, min(y, h - 1))
    bw = max(1, min(bw, w - x))
    bh = max(1, min(bh, h - y))
    mask = np.zeros((bh, bw), dtype=np.uint8)
    shifted = contour.copy().astype("int32")
    shifted[:, 0] -= x
    shifted[:, 1] -= y
    cv2.fillPoly(mask, [shifted], 1)
    return float(cv2.mean(pred[y : y + bh, x : x + bw], mask)[0])


def unclip_box(points: np.ndarray, ratio: float) -> np.ndarray:
    center = points.mean(axis=0, keepdims=True)
    return (points - center) * ratio + center


def db_postprocess(pred: np.ndarray, src_h: int, src_w: int, ratio_h: float, ratio_w: float, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    det_cfg = cfg["det"]
    thresh = float(det_cfg.get("thresh", 0.3))
    box_thresh = float(det_cfg.get("box_thresh", 0.6))
    unclip_ratio = float(det_cfg.get("unclip_ratio", 1.5))
    min_size = int(det_cfg.get("min_size", 3))

    prob = normalize_det_pred(pred)
    bitmap = (prob > thresh).astype("uint8") * 255
    contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    boxes: List[Dict[str, Any]] = []
    for contour in contours:
        if contour.shape[0] < 3:
            continue
        score = box_score_fast(prob, contour)
        if score < box_thresh:
            continue
        rect = cv2.minAreaRect(contour)
        if min(rect[1]) < min_size:
            continue
        points = cv2.boxPoints(rect)
        points = unclip_box(points, unclip_ratio)
        points = order_points(points)
        points[:, 0] = np.clip(points[:, 0] / max(ratio_w, 1e-6), 0, src_w - 1)
        points[:, 1] = np.clip(points[:, 1] / max(ratio_h, 1e-6), 0, src_h - 1)
        boxes.append({"box": points, "det_score": score})

    boxes.sort(key=lambda item: (float(item["box"][:, 1].mean()) // 10, float(item["box"][:, 0].mean())))
    return boxes


def get_rotate_crop_image(img: np.ndarray, points: np.ndarray) -> np.ndarray:
    points = order_points(points)
    w = int(round(max(np.linalg.norm(points[0] - points[1]), np.linalg.norm(points[2] - points[3]))))
    h = int(round(max(np.linalg.norm(points[0] - points[3]), np.linalg.norm(points[1] - points[2]))))
    w = max(w, 1)
    h = max(h, 1)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    mat = cv2.getPerspectiveTransform(points.astype("float32"), dst)
    crop = cv2.warpPerspective(img, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if crop.shape[0] >= crop.shape[1] * 1.5:
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    return crop


def rec_preprocess(crop_bgr: np.ndarray, cfg: Dict[str, Any]) -> np.ndarray:
    rec_cfg = cfg["rec"]
    c, img_h, img_w = [int(x) for x in rec_cfg.get("image_shape", [3, 48, 320])]
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    ratio = crop_bgr.shape[1] / float(max(1, crop_bgr.shape[0]))
    resized_w = min(img_w, max(1, int(np.ceil(img_h * ratio))))
    resized = cv2.resize(rgb, (resized_w, img_h)).astype("float32") / 255.0
    resized = (resized - 0.5) / 0.5
    canvas = np.zeros((img_h, img_w, c), dtype="float32")
    canvas[:, :resized_w, :] = resized[:, :, :c]
    return canvas.transpose(2, 0, 1)[None, :, :, :].astype("float32")


def extract_character_dict_from_yml(path: str) -> List[str]:
    yml_path = Path(path)
    if not yml_path.exists():
        return []
    data = yaml.safe_load(yml_path.read_text(encoding="utf-8")) or {}
    postprocess = data.get("PostProcess", {}) if isinstance(data, dict) else {}
    chars = postprocess.get("character_dict", []) if isinstance(postprocess, dict) else []
    return [str(ch) for ch in chars]


def load_rec_dict(path: str, blank_at: int = 0, fallback_yml: str | None = None) -> Tuple[List[str], int]:
    labels: List[str] = []
    if blank_at == 0:
        labels.append("<blank>")
    dict_path = Path(path)
    if dict_path.exists():
        with open(dict_path, "r", encoding="utf-8") as f:
            for line in f:
                labels.append(line.rstrip("\r\n"))
    else:
        chars = extract_character_dict_from_yml(fallback_yml or "")
        if not chars:
            raise FileNotFoundError(
                f"Recognition dict not found: {path}\n"
                f"Tried fallback inference.yml: {fallback_yml or '<none>'}\n"
                "Fix options:\n"
                "  1) Generate dict from Paddle rec inference.yml:\n"
                "     python tools/verify_onnx.py --config configs/ppocr_v5_mobile.yaml --dump-dict\n"
                "  2) Or set models.rec_dict in config to a valid dictionary txt."
            )
        labels.extend(chars)
        print(f"[WARN] rec_dict not found: {path}; loaded {len(chars)} chars from {fallback_yml}")
    if blank_at != 0:
        labels.append("<blank>")
        blank_at = len(labels) - 1
    return labels, blank_at


def dump_rec_dict_from_inference_yml(cfg: Dict[str, Any], output: str | None = None) -> Path:
    rec_yml = Path(cfg.get("models", {}).get("rec_inference_yml", "models/paddle/rec/inference.yml"))
    chars = extract_character_dict_from_yml(str(rec_yml))
    if not chars:
        raise FileNotFoundError(f"No PostProcess.character_dict found in {rec_yml}")
    out_path = Path(output or cfg["models"].get("rec_dict", "models/dict/ppocr_keys_v1.txt"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(chars) + "\n", encoding="utf-8")
    return out_path


def ctc_decode(pred: np.ndarray, labels: Sequence[str], blank_at: int) -> Tuple[str, float]:
    arr = np.asarray(pred)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Unsupported rec output shape after batch squeeze: {arr.shape}")
    best_idx = arr.argmax(axis=1)
    best_prob = arr.max(axis=1)
    text_parts: List[str] = []
    conf: List[float] = []
    last = -1
    for idx, prob in zip(best_idx.tolist(), best_prob.tolist()):
        if idx != blank_at and idx != last and 0 <= idx < len(labels):
            text_parts.append(str(labels[idx]))
            conf.append(float(prob))
        last = idx
    return "".join(text_parts), float(np.mean(conf)) if conf else 0.0


def find_default_cjk_font() -> str | None:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    return None


def draw_text_pil(img_bgr: np.ndarray, labels: Sequence[Tuple[str, Tuple[int, int]]], font_path: str | None, font_size: int) -> np.ndarray:
    if Image is None or ImageDraw is None or ImageFont is None:
        raise RuntimeError("Pillow is not installed")
    font_file = font_path or find_default_cjk_font()
    if not font_file:
        raise FileNotFoundError("No CJK font found")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_img)
    font = ImageFont.truetype(font_file, font_size)

    for text, (x, y) in labels:
        x = max(0, int(x))
        y = max(0, int(y))
        bbox = draw.textbbox((x, y), text, font=font)
        pad = 2
        draw.rectangle((bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad), fill=(255, 255, 255))
        draw.text((x, y), text, font=font, fill=(220, 0, 0))

    return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)


def draw_ocr(img: np.ndarray, results: Sequence[Dict[str, Any]], font_path: str | None = None, font_size: int = 20) -> np.ndarray:
    vis = img.copy()
    labels: List[Tuple[str, Tuple[int, int]]] = []
    for item in results:
        pts = np.asarray(item["box"], dtype=np.int32)
        cv2.polylines(vis, [pts], True, (0, 255, 0), 2)
        text = str(item.get("text", ""))
        score = float(item.get("rec_score", 0.0))
        label = f"{text} {score:.2f}" if text else f"det {float(item.get('det_score', 0.0)):.2f}"
        x, y = pts[0]
        y = max(0, int(y) - 5)
        labels.append((label, (int(x), y)))

    try:
        return draw_text_pil(vis, labels, font_path, font_size)
    except Exception as exc:
        print(f"[WARN] PIL CJK text drawing failed ({exc}); fallback to cv2.putText, Chinese may be garbled.")
        for label, (x, y) in labels:
            cv2.putText(vis, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    return vis


def run_ocr(
    cfg: Dict[str, Any],
    image_path: str,
    vis_output: str | None,
    json_output: str | None,
    font_path: str | None,
    font_size: int,
) -> Dict[str, Any]:
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)

    det_sess = ort.InferenceSession(cfg["models"]["det"], providers=["CPUExecutionProvider"])
    rec_sess = ort.InferenceSession(cfg["models"]["rec"], providers=["CPUExecutionProvider"])
    labels, blank_at = load_rec_dict(
        cfg["models"]["rec_dict"],
        int(cfg.get("rec", {}).get("blank_at", 0)),
        cfg.get("models", {}).get("rec_inference_yml", "models/paddle/rec/inference.yml"),
    )

    det_x, ratio_h, ratio_w = det_preprocess(img, cfg)
    det_input = cfg.get("det", {}).get("input_name") or det_sess.get_inputs()[0].name
    det_outs = det_sess.run(None, {det_input: det_x})
    det_pred = first_output(det_sess, cfg.get("det", {}).get("output_name"), det_outs)
    boxes = db_postprocess(det_pred, img.shape[0], img.shape[1], ratio_h, ratio_w, cfg)

    rec_input = cfg.get("rec", {}).get("input_name") or rec_sess.get_inputs()[0].name
    rec_output_name = cfg.get("rec", {}).get("output_name")
    drop_score = float(cfg.get("postprocess", {}).get("drop_score", cfg.get("rec", {}).get("score_thresh", 0.5)))

    results: List[Dict[str, Any]] = []
    for item in boxes:
        crop = get_rotate_crop_image(img, item["box"])
        if crop.size == 0:
            continue
        rec_x = rec_preprocess(crop, cfg)
        rec_outs = rec_sess.run(None, {rec_input: rec_x})
        rec_pred = first_output(rec_sess, rec_output_name, rec_outs)
        text, rec_score = ctc_decode(rec_pred, labels, blank_at)
        if rec_score < drop_score or not text:
            continue
        results.append({
            "box": item["box"].round(2).tolist(),
            "text": text,
            "det_score": round(float(item["det_score"]), 6),
            "rec_score": round(float(rec_score), 6),
            "angle": 0,
        })

    data = {"image_id": image_path, "ocr_results": results}
    if vis_output:
        out_path = Path(vis_output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        vis = draw_ocr(img, results, font_path, font_size)
        cv2.imwrite(str(out_path), vis)
        print(f"[VIS] saved: {out_path}")
    if json_output:
        json_path = Path(json_output)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[JSON] saved: {json_path}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--image", default=None)
    parser.add_argument("--model", choices=["det", "cls", "rec"], default="det")
    parser.add_argument("--ocr", action="store_true", help="Run det+rec OCR pipeline and print JSON results")
    parser.add_argument("--vis-output", default=None, help="Save OCR visualization image, e.g. output/ocr_vis.jpg")
    parser.add_argument("--json-output", default=None, help="Save OCR JSON result, e.g. output/ocr_result.json")
    parser.add_argument("--dump-dict", action="store_true", help="Generate rec_dict txt from models/paddle/rec/inference.yml")
    parser.add_argument("--dict-output", default=None, help="Output path for --dump-dict. Default: models.rec_dict in config")
    parser.add_argument("--font-path", default=None, help="CJK font path for OCR visualization text")
    parser.add_argument("--font-size", type=int, default=20, help="Font size for OCR visualization text. Default: 20")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    if args.dump_dict:
        out_path = dump_rec_dict_from_inference_yml(cfg, args.dict_output)
        print(f"[DICT] saved: {out_path}")
        return

    if args.ocr:
        if not args.image:
            raise ValueError("--ocr requires --image")
        data = run_ocr(cfg, args.image, args.vis_output, args.json_output, args.font_path, args.font_size)
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return

    model_path = cfg["models"][args.model]
    print(json.dumps(session_info(model_path), ensure_ascii=False, indent=2))

    if args.image and args.model == "det":
        img = cv2.imread(args.image)
        if img is None:
            raise FileNotFoundError(args.image)
        x, _, _ = det_preprocess(img, cfg)
        sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name
        outs = sess.run(None, {input_name: x})
        print("[RUN] det input:", x.shape)
        for idx, out in enumerate(outs):
            print(f"[RUN] output[{idx}]: shape={out.shape}, dtype={out.dtype}, min={out.min():.6f}, max={out.max():.6f}")


if __name__ == "__main__":
    main()
