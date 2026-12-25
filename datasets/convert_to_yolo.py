"""把 BDD 索引 + split manifest 转成 YOLO 检测格式（Ultralytics 目录规范）。

输入:
  data/processed/bdd_index.jsonl     (datasets/parse_annotations.py 产物)
  data/processed/split_manifest.csv  (datasets/make_split.py 产物)
  data/raw/bdd100k/images/{train,val}/  (datasets/fetch_bdd100k.py 取回的图像)
输出:
  data/processed/yolo/
    images/{train,val,test}/xxx.jpg
    labels/{train,val,test}/xxx.txt   # 每行: cls cx cy w h（归一化 0-1）
    data.yaml
"""

from __future__ import annotations

import csv
import shutil
from collections import Counter

import cv2
import numpy as np

from datasets.write_data_yaml import write_data_yaml
from utils.common import (
    DATA_PROCESSED,
    IMAGE_DIR,
    IMG_H,
    IMG_W,
    INDEX_PATH,
    YOLO_DIR,
    read_jsonl,
)


def load_manifest() -> list[dict]:
    with open(DATA_PROCESSED / "split_manifest.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def boxes_to_yolo_lines(boxes: list[list[float]]) -> tuple[list[str], Counter]:
    """xyxy(像素) -> YOLO 归一化 cx cy w h（并裁剪到图像范围内）。"""
    lines: list[str] = []
    dropped = Counter()
    for cls_id, x1, y1, x2, y2, *_ in boxes:
        x1, x2 = max(0.0, min(float(x1), IMG_W)), max(0.0, min(float(x2), IMG_W))
        y1, y2 = max(0.0, min(float(y1), IMG_H)), max(0.0, min(float(y2), IMG_H))
        w, h = x2 - x1, y2 - y1
        if w <= 1.0 or h <= 1.0:  # 裁剪后不足 1 像素的框没有意义
            dropped["too_small_after_clip"] += 1
            continue
        cx, cy = (x1 + x2) / 2 / IMG_W, (y1 + y2) / 2 / IMG_H
        lines.append(f"{int(cls_id)} {cx:.6f} {cy:.6f} {w / IMG_W:.6f} {h / IMG_H:.6f}")
    return lines, dropped


def main() -> None:
    manifest = load_manifest()
    needed = {r["name"]: r for r in manifest}

    records = {r["name"]: r for r in read_jsonl(INDEX_PATH) if r["name"] in needed}
    missing = set(needed) - set(records)
    if missing:
        raise RuntimeError(f"manifest 中有 {len(missing)} 帧在索引里找不到: {list(missing)[:3]}")

    for split in ("train", "val", "test"):
        (YOLO_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (YOLO_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    n_boxes_written = 0
    total_dropped = Counter()
    dim_mismatch = 0
    n_missing_img = 0

    for name, m in needed.items():
        split = m["split"]
        src = IMAGE_DIR / m["source_split"] / name
        if not src.exists():
            n_missing_img += 1
            continue
        img = cv2.imread(str(src))
        if img is None:
            n_missing_img += 1
            continue
        h, w = img.shape[:2]
        if (w, h) != (IMG_W, IMG_H):
            dim_mismatch += 1
        shutil.copy2(src, YOLO_DIR / "images" / split / name)

        lines, dropped = boxes_to_yolo_lines(records[name]["boxes"])
        total_dropped.update(dropped)
        n_boxes_written += len(lines)
        (YOLO_DIR / "labels" / split / f"{src.stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    # Ultralytics 数据集描述文件
    write_data_yaml()

    print(f"样本框写入: {n_boxes_written}")
    print(f"裁剪后丢弃: {dict(total_dropped)}")
    print(f"图像缺失: {n_missing_img}, 尺寸不是 {IMG_W}x{IMG_H}: {dim_mismatch}")
    for split in ("train", "val", "test"):
        n_img = len(list((YOLO_DIR / "images" / split).glob("*.jpg")))
        n_lbl = len(list((YOLO_DIR / "labels" / split).glob("*.txt")))
        print(f"[{split}] images={n_img} labels={n_lbl}")
    print("data.yaml ->", YOLO_DIR / "data.yaml")


if __name__ == "__main__":
    main()
