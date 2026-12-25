"""GT 标注可视化：直接读 YOLO 标签文件解码后画到图像上，用于人工核查转换正确性。

用法:
  python -m datasets.visualize_labels --split val --n 16 --seed 0
  python -m datasets.visualize_labels --split val --n 8 --by-condition
输出: outputs/gt_vis/{split}_grid.jpg 以及 outputs/gt_vis/{split}_*.jpg
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict

import cv2
import numpy as np

from utils.common import CLASSES, DATA_PROCESSED, FIGURES_DIR, OUTPUTS_DIR, YOLO_DIR

PALETTE = [
    (255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29), (207, 210, 49),
    (72, 249, 10), (146, 204, 23), (61, 219, 134), (26, 147, 52), (0, 212, 187),
]


def load_manifest(split: str) -> list[dict]:
    with open(DATA_PROCESSED / "split_manifest.csv", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split]


def draw_gt(img_path, label_path, out_size=(640, 360)):
    """按 YOLO 格式解码并绘制 GT：类名 + 置信度不适用（GT 无分数），occluded 用虚线框。"""
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(img_path)
    h, w = img.shape[:2]
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        c, cx, cy, bw, bh = line.split()
        c = int(c); cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
        x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        color = PALETTE[c % len(PALETTE)]
        thickness = 2 if (x2 - x1) * (y2 - y1) > 32 * 32 else 1
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(img, CLASSES[c], (x1, max(10, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return cv2.resize(img, out_size)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--by-condition", action="store_true", help="分别挑夜间/雨天/密集/小目标样例")
    args = ap.parse_args()

    out_dir = OUTPUTS_DIR / "gt_vis"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_manifest(args.split)
    rng = random.Random(args.seed)

    picks: list[dict] = []
    if args.by_condition:
        groups = defaultdict(list)
        for r in rows:
            nb = int(r["n_boxes"])
            if r["timeofday"] == "night":
                groups["night"].append(r)
            if r["weather"] == "rainy":
                groups["rainy"].append(r)
            if r["weather"] == "snowy":
                groups["snowy"].append(r)
            if nb >= 25:
                groups["dense(>=25 boxes)"].append(r)
        for name, lst in groups.items():
            for r in rng.sample(lst, min(2, len(lst))):
                r = dict(r); r["group"] = name
                picks.append(r)
    else:
        picks = rng.sample(rows, min(args.n, len(rows)))

    tiles, saved = [], []
    for r in picks:
        stem = r["name"].rsplit(".", 1)[0]
        img_path = YOLO_DIR / "images" / args.split / r["name"]
        lbl_path = YOLO_DIR / "labels" / args.split / f"{stem}.txt"
        tile = draw_gt(img_path, lbl_path)
        tag = f"{r['timeofday']}_{r['weather']}_{int(r['n_boxes'])}box"
        cv2.imwrite(str(out_dir / f"{args.split}_{len(saved):02d}_{tag}.jpg"), tile)
        tiles.append(tile)
        saved.append(r)

    if args.by_condition:
        cols = 2
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
    else:
        cols = 4
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    suffix = "condition_grid" if args.by_condition else "grid"
    grid_path = out_dir / f"{args.split}_{suffix}.jpg"
    cv2.imwrite(str(grid_path), grid)
    print(f"保存 {len(saved)} 张单图 + 拼图: {grid_path}")


if __name__ == "__main__":
    main()
