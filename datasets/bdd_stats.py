"""Stage 1 数据集统计：类别分布、框尺寸分布、环境属性分布、遮挡比例。

输入: data/processed/bdd_index.jsonl
输出:
  reports/stage1_stats.json        结构化统计（供后续报告与抽样使用）
  reports/stage1_dataset_stats.md  可读统计报告
  outputs/figures/*.png            图表
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utils.common import (
    CLASSES,
    FIGURES_DIR,
    INDEX_PATH,
    REPORTS_DIR,
    read_jsonl,
)

SPLITS = ["train", "val"]
COCO_SMALL, COCO_MEDIUM = 32 ** 2, 96 ** 2  # 1024 / 9216 px^2


def area_bucket(a: float) -> str:
    if a < COCO_SMALL:
        return "small(<32^2)"
    if a < COCO_MEDIUM:
        return "medium(32^2-96^2)"
    return "large(>96^2)"


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 逐条流式读取，避免把全部框留在内存里
    stats = {s: {
        "frames": 0,
        "boxes": 0,
        "cls_instances": Counter(),
        "cls_images": Counter(),
        "boxes_per_image": [],
        "areas": [],
        "widths": [],
        "heights": [],
        "weather": Counter(),
        "timeofday": Counter(),
        "scene": Counter(),
        "occluded": 0,
        "truncated": 0,
        "cls_occluded": Counter(),
        "area_by_class": defaultdict(list),
        "cells": Counter(),  # (timeofday, weather) 交叉计数
    } for s in SPLITS}

    for rec in read_jsonl(INDEX_PATH):
        st = stats[rec["split"]]
        st["frames"] += 1
        st["weather"][rec["weather"]] += 1
        st["timeofday"][rec["timeofday"]] += 1
        st["scene"][rec["scene"]] += 1
        st["cells"][f"{rec['timeofday']}|{rec['weather']}"] += 1
        st["boxes_per_image"].append(len(rec["boxes"]))
        seen = set()
        for cls_id, x1, y1, x2, y2, occ, trunc in rec["boxes"]:
            w, h = x2 - x1, y2 - y1
            a = w * h
            st["boxes"] += 1
            st["cls_instances"][cls_id] += 1
            st["cls_occluded"][cls_id] += occ
            st["occluded"] += occ
            st["truncated"] += trunc
            st["areas"].append(a)
            st["widths"].append(w)
            st["heights"].append(h)
            st["area_by_class"][cls_id].append(a)
            if cls_id not in seen:
                st["cls_images"][cls_id] += 1
                seen.add(cls_id)

    # ---------- 结构化结果 ----------
    out = {}
    for s in SPLITS:
        st = stats[s]
        areas = np.array(st["areas"])
        bpi = np.array(st["boxes_per_image"])
        out[s] = {
            "frames": st["frames"],
            "boxes": st["boxes"],
            "class_instances": {CLASSES[i]: int(st["cls_instances"][i]) for i in range(len(CLASSES))},
            "class_images": {CLASSES[i]: int(st["cls_images"][i]) for i in range(len(CLASSES))},
            "boxes_per_image": {
                "mean": float(bpi.mean()), "median": float(np.median(bpi)),
                "p90": float(np.percentile(bpi, 90)), "max": int(bpi.max()),
                "empty_images": int((bpi == 0).sum()),
            },
            "area_px2": {
                "p10": float(np.percentile(areas, 10)), "median": float(np.median(areas)),
                "p90": float(np.percentile(areas, 90)),
                "small_ratio": float((areas < COCO_SMALL).mean()),
                "medium_ratio": float(((areas >= COCO_SMALL) & (areas < COCO_MEDIUM)).mean()),
                "large_ratio": float((areas >= COCO_MEDIUM).mean()),
            },
            "weather": dict(st["weather"]),
            "timeofday": dict(st["timeofday"]),
            "scene": dict(st["scene"]),
            "occluded_ratio": float(st["occluded"] / max(st["boxes"], 1)),
            "truncated_ratio": float(st["truncated"] / max(st["boxes"], 1)),
            "occluded_ratio_by_class": {
                CLASSES[i]: float(st["cls_occluded"][i] / max(st["cls_instances"][i], 1))
                for i in range(len(CLASSES))
            },
            "cells_timeofday_weather": dict(st["cells"]),
        }
    (REPORTS_DIR / "stage1_stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 图表 ----------
    train = stats["train"]
    val = stats["val"]

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(CLASSES))
    tr = [train["cls_instances"][i] for i in range(len(CLASSES))]
    va = [val["cls_instances"][i] for i in range(len(CLASSES))]
    ax.bar(x - 0.2, tr, 0.4, label="train")
    ax.bar(x + 0.2, va, 0.4, label="val")
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(CLASSES, rotation=30, ha="right")
    ax.set_ylabel("instances (log)"); ax.set_title("Class distribution")
    ax.legend(); fig.tight_layout()
    fig.savefig(FIGURES_DIR / "class_distribution.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    a_val = np.array(val["areas"])
    ax.hist(np.log10(a_val), bins=60)
    for t, name in [(COCO_SMALL, "small 32^2"), (COCO_MEDIUM, "medium 96^2")]:
        ax.axvline(np.log10(t), color="r", ls="--", lw=1)
        ax.text(np.log10(t), ax.get_ylim()[1] * 0.9, name, color="r", fontsize=8)
    ax.set_xlabel("log10(box area px^2)"); ax.set_ylabel("count")
    ax.set_title("Box area distribution (val)")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "box_area_hist.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(val["boxes_per_image"], bins=range(0, 40), align="left")
    ax.set_xlabel("boxes per image"); ax.set_ylabel("frames")
    ax.set_title("Boxes per image (val)")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "boxes_per_image.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key in zip(axes, ["timeofday", "weather"]):
        items = sorted(val[key].items(), key=lambda kv: -kv[1])
        ax.bar([k for k, _ in items], [v for _, v in items])
        ax.set_title(f"{key} (val)"); ax.tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "environment_distribution.png", dpi=150); plt.close(fig)

    # ---------- 可读报告 ----------
    lines = ["# Stage 1 数据集统计报告", "", "由 `datasets/bdd_stats.py` 自动生成。", ""]
    for s in SPLITS:
        o = out[s]
        lines += [
            f"## {s}", "",
            f"- 帧数：{o['frames']}，框数：{o['boxes']}",
            f"- 每图框数：均值 {o['boxes_per_image']['mean']:.1f}，中位数 {o['boxes_per_image']['median']:.0f}，"
            f"P90 {o['boxes_per_image']['p90']:.0f}，最大 {o['boxes_per_image']['max']}，无框图 {o['boxes_per_image']['empty_images']} 帧",
            f"- 框面积（px²）：中位数 {o['area_px2']['median']:.0f}，P10 {o['area_px2']['p10']:.0f}，"
            f"P90 {o['area_px2']['p90']:.0f}；小目标 {o['area_px2']['small_ratio']:.1%}，"
            f"中目标 {o['area_px2']['medium_ratio']:.1%}，大目标 {o['area_px2']['large_ratio']:.1%}",
            f"- 遮挡比例 {o['occluded_ratio']:.1%}，截断比例 {o['truncated_ratio']:.1%}",
            "", "| 类别 | 实例数 | 出现帧数 | 遮挡比例 |", "|---|---|---|---|",
        ]
        for c in CLASSES:
            lines.append(f"| {c} | {o['class_instances'][c]} | {o['class_images'][c]} | "
                         f"{o['occluded_ratio_by_class'][c]:.1%} |")
        lines += ["", "| timeofday | 帧数 |", "|---|---|"]
        for k, v in sorted(o["timeofday"].items(), key=lambda kv: -kv[1]):
            lines.append(f"| {k} | {v} |")
        lines += ["", "| weather | 帧数 |", "|---|---|"]
        for k, v in sorted(o["weather"].items(), key=lambda kv: -kv[1]):
            lines.append(f"| {k} | {v} |")
        lines += ["", "| scene | 帧数 |", "|---|---|"]
        for k, v in sorted(o["scene"].items(), key=lambda kv: -kv[1]):
            lines.append(f"| {k} | {v} |")
        lines += ["", "`timeofday | weather` 交叉计数：", "", "| 单元 | 帧数 |", "|---|---|"]
        for k, v in sorted(o["cells_timeofday_weather"].items(), key=lambda kv: -kv[1]):
            lines.append(f"| {k} | {v} |")
        lines.append("")

    (REPORTS_DIR / "stage1_dataset_stats.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"统计完成：{REPORTS_DIR / 'stage1_dataset_stats.md'}")
    print(f"图表：{FIGURES_DIR}")
    for s in SPLITS:
        o = out[s]
        print(f"[{s}] frames={o['frames']} boxes={o['boxes']} "
              f"small={o['area_px2']['small_ratio']:.1%} occluded={o['occluded_ratio']:.1%}")


if __name__ == "__main__":
    main()
