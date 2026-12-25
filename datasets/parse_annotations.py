"""把 BDD100K 标注 JSON 解析为紧凑的帧级索引（JSONL）。

原始 JSON 每帧同时包含检测框（box2d）和车道线/可行驶区域（poly2d）。
本项目只做目标检测，因此：
  * 只保留带 box2d 且类别属于 10 个检测类别的标签；
  * 丢弃退化框（x2<=x1 或 y2<=y1）；
  * 每帧记录 weather / scene / timeofday（实验一与实验三分组依据）；
  * 每个框记录 [cls_id, x1, y1, x2, y2, occluded, truncated]（实验三需要遮挡属性）。

输出: data/processed/bdd_index.jsonl，每行一帧。
"""

from __future__ import annotations

import time
from collections import Counter

import ijson

from utils.common import (
    ANNO_DIR,
    CLASS_TO_ID,
    INDEX_PATH,
    write_jsonl,
)

SPLITS = {
    "train": ANNO_DIR / "bdd100k_labels_images_train.json",
    "val": ANNO_DIR / "bdd100k_labels_images_val.json",
}


def parse_split(split: str, json_path: Path) -> tuple[list[dict], Counter]:
    records: list[dict] = []
    drop = Counter()

    with open(json_path, "rb") as f:
        for frame in ijson.items(f, "item"):
            attrs = frame.get("attributes") or {}
            boxes = []
            for label in frame.get("labels") or []:
                b = label.get("box2d")
                if b is None:
                    drop["non_box_label"] += 1
                    continue
                cat = label.get("category")
                if cat not in CLASS_TO_ID:
                    drop[f"unknown_category:{cat}"] += 1
                    continue
                x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
                if x2 <= x1 or y2 <= y1:
                    drop["degenerate"] += 1
                    continue
                la = label.get("attributes") or {}
                boxes.append([
                    CLASS_TO_ID[cat],
                    round(float(x1), 2), round(float(y1), 2),
                    round(float(x2), 2), round(float(y2), 2),
                    int(bool(la.get("occluded", False))),
                    int(bool(la.get("truncated", False))),
                ])
            records.append({
                "name": frame["name"],
                "split": split,
                "weather": attrs.get("weather", "undefined"),
                "scene": attrs.get("scene", "undefined"),
                "timeofday": attrs.get("timeofday", "undefined"),
                "boxes": boxes,
            })
    return records, drop


def main() -> None:
    t0 = time.time()
    all_records: list[dict] = []
    total_drop = Counter()
    for split, path in SPLITS.items():
        t1 = time.time()
        recs, drop = parse_split(split, path)
        all_records.extend(recs)
        total_drop.update(drop)
        n_boxes = sum(len(r["boxes"]) for r in recs)
        print(f"{split}: {len(recs)} 帧, {n_boxes} 个框, 丢弃 {sum(drop.values())} 条, {time.time() - t1:.1f}s")

    write_jsonl(INDEX_PATH, all_records)
    print(f"索引已写入 {INDEX_PATH}（{len(all_records)} 帧, {time.time() - t0:.1f}s, "
          f"{INDEX_PATH.stat().st_size / 1e6:.1f} MB）")
    print("丢弃明细:", dict(total_drop))


if __name__ == "__main__":
    main()
