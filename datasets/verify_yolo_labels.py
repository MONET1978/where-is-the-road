"""独立校验 YOLO 标签：把 labels/*.txt 解码回像素坐标，与 BDD 原始索引逐框比对。

这一步专门用于抓"坐标归一化写错"的问题：
  YOLO txt 只能从文件本身解码，不从生成它的函数复用代码，避免自证。
用法: python -m datasets.verify_yolo_labels
"""

from __future__ import annotations

import csv
from collections import Counter

from utils.common import (
    CLASSES,
    DATA_PROCESSED,
    IMG_H,
    IMG_W,
    INDEX_PATH,
    YOLO_DIR,
    read_jsonl,
)


def decode_yolo_lines(path) -> list[tuple[int, float, float, float, float]]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{path}: 非 5 列: {line!r}")
        c, cx, cy, w, h = int(parts[0]), *map(float, parts[1:])
        out.append((c, cx, cy, w, h))
    return out


def main() -> None:
    manifest = list(csv.DictReader(open(DATA_PROCESSED / "split_manifest.csv", encoding="utf-8")))
    index = {r["name"]: r for r in read_jsonl(INDEX_PATH)}

    bad = Counter()
    max_err = 0.0
    checked_boxes = 0

    for m in manifest:
        name, split = m["name"], m["split"]
        stem = name.rsplit(".", 1)[0]
        lbl_path = YOLO_DIR / "labels" / split / f"{stem}.txt"
        if not lbl_path.exists():
            bad["missing_label_file"] += 1
            continue
        got = decode_yolo_lines(lbl_path)

        # 期望：与 convert 时相同的裁剪规则，但比对用的是解码后的像素坐标
        exp = []
        for cls_id, x1, y1, x2, y2, *_ in index[name]["boxes"]:
            x1, x2 = max(0.0, min(float(x1), IMG_W)), max(0.0, min(float(x2), IMG_W))
            y1, y2 = max(0.0, min(float(y1), IMG_H)), max(0.0, min(float(y2), IMG_H))
            if x2 - x1 <= 1.0 or y2 - y1 <= 1.0:
                continue
            exp.append((int(cls_id), x1, y1, x2, y2))

        if len(got) != len(exp):
            bad["count_mismatch"] += 1
            continue

        for (c, cx, cy, w, h), (ec, ex1, ey1, ex2, ey2) in zip(got, exp):
            px1, px2 = (cx - w / 2) * IMG_W, (cx + w / 2) * IMG_W
            py1, py2 = (cy - h / 2) * IMG_H, (cy + h / 2) * IMG_H
            err = max(abs(px1 - ex1), abs(py1 - ey1), abs(px2 - ex2), abs(py2 - ey2))
            max_err = max(max_err, err)
            if c != ec or err > 0.05:
                bad["box_mismatch"] += 1
            checked_boxes += 1

    print(f"检查帧数: {len(manifest)}, 检查框数: {checked_boxes}, 最大像素误差: {max_err:.5f}")
    print("异常统计:", dict(bad) or "无")
    if bad:
        raise SystemExit(1)
    print("校验通过：所有 YOLO 标签与 BDD 原始框一致（误差 < 0.05 px）")


if __name__ == "__main__":
    main()
