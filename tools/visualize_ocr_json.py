#!/usr/bin/env python3
"""Visualize OCR JSON results with CJK/Chinese text support via Pillow."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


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


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_box(box: Sequence[Sequence[float]]) -> np.ndarray:
    pts = np.asarray(box, dtype=np.float32)
    if pts.shape != (4, 2):
        raise ValueError(f"Unsupported box shape: {pts.shape}, expected [4,2]")
    return pts


def draw_texts_with_pillow(
    image_bgr: np.ndarray,
    labels: Sequence[Tuple[str, Tuple[int, int]]],
    font_path: str | None,
    font_size: int,
) -> np.ndarray:
    font_file = font_path or find_default_cjk_font()
    if not font_file:
        raise FileNotFoundError(
            "No CJK font found. Please pass --font-path /path/to/chinese_font.ttf"
        )

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(image_rgb)
    draw = ImageDraw.Draw(pil_img)
    font = ImageFont.truetype(font_file, font_size)

    for text, (x, y) in labels:
        x = max(0, int(x))
        y = max(0, int(y))
        bbox = draw.textbbox((x, y), text, font=font)
        pad = 3
        draw.rectangle(
            (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad),
            fill=(255, 255, 255),
            outline=(0, 180, 0),
        )
        draw.text((x, y), text, font=font, fill=(220, 0, 0))

    return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)


def visualize(
    image_path: str,
    json_path: str,
    output_path: str,
    font_path: str | None,
    font_size: int,
    draw_score: bool,
) -> None:
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(image_path)
    data = load_json(json_path)

    labels: List[Tuple[str, Tuple[int, int]]] = []
    vis = image.copy()
    for idx, item in enumerate(data.get("ocr_results", []), start=1):
        box = normalize_box(item.get("box", []))
        pts = box.round().astype(np.int32)
        cv2.polylines(vis, [pts], True, (0, 255, 0), 2, cv2.LINE_AA)

        text = str(item.get("text", ""))
        if draw_score:
            rec_score = float(item.get("rec_score", 0.0))
            label = f"{idx}. {text} ({rec_score:.2f})"
        else:
            label = f"{idx}. {text}"

        x = int(max(0, pts[:, 0].min()))
        y = int(max(0, pts[:, 1].min() - font_size - 8))
        labels.append((label, (x, y)))

    vis = draw_texts_with_pillow(vis, labels, font_path, font_size)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), vis):
        raise RuntimeError(f"Failed to write visualization: {out}")
    print(f"[VIS] saved: {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Input image path")
    parser.add_argument("--json", required=True, help="OCR JSON result path")
    parser.add_argument("--output", required=True, help="Visualization output image path")
    parser.add_argument("--font-path", default=None, help="Chinese/CJK font path")
    parser.add_argument("--font-size", type=int, default=20, help="Text font size. Default: 20")
    parser.add_argument("--no-score", action="store_true", help="Do not draw rec_score")
    args = parser.parse_args()

    visualize(
        image_path=args.image,
        json_path=args.json,
        output_path=args.output,
        font_path=args.font_path,
        font_size=args.font_size,
        draw_score=not args.no_score,
    )


if __name__ == "__main__":
    main()