#!/usr/bin/env python3
"""Compare two OCR JSON files at a coarse pipeline level."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def load(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def texts(data: Dict[str, Any]) -> List[str]:
    return [str(x.get("text", "")) for x in data.get("ocr_results", [])]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True, help="Reference OCR JSON, e.g. Paddle result")
    parser.add_argument("--test", required=True, help="Test OCR JSON, e.g. ONNX/MNN result")
    args = parser.parse_args()

    ref = load(args.ref)
    test = load(args.test)
    rt = texts(ref)
    tt = texts(test)

    n = max(len(rt), len(tt))
    exact = sum(1 for a, b in zip(rt, tt) if a == b)
    print(json.dumps({
        "ref_count": len(rt),
        "test_count": len(tt),
        "exact_prefix_matches": exact,
        "prefix_match_rate": exact / max(1, min(len(rt), len(tt))),
        "ref_texts": rt,
        "test_texts": tt,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
