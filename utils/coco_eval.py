"""COCO 口径的检测评测工具：GT 构建、整体/子集指标、图像级 bootstrap 置信区间。

为什么自己跑 COCOeval：
  * Ultralytics 的 val 只能给整体指标，实验一需要按 timeofday / weather / scene 分组；
  * 后续实验三需要按遮挡属性、目标尺寸分层，同样需要"指定图像子集/子集标注"的评测能力。
口径与 Ultralytics 一致：IoU 阈值 0.5:0.95（步长 0.05）、101 点插值、maxDets=300。

实现要点：
  * 指标直接从 COCOeval 的 precision 数组按类别汇总，不调用 E.summarize()——
    它内部 stats[0] 固定按 maxDets=100 取索引，与 maxDets=[1, 10, 300] 不匹配会得到 -1。
  * bootstrap 时图像会重复采样，单图匹配结果（evalImgs）与不重采样时完全相同，
    因此只需复制 evalImgs 再跑 accumulate，省掉最耗时的 IoU 计算（约 8 倍加速）。
"""

from __future__ import annotations

import contextlib
import copy
import csv
import io
from collections import defaultdict

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from utils.common import CLASSES, DATA_PROCESSED, IMG_H, IMG_W, YOLO_DIR

IMAGE_H, IMAGE_W = IMG_H, IMG_W  # BDD100K 固定 1280x720
MAX_DETS = [1, 10, 300]


def load_manifest(split: str) -> list[dict]:
    with open(DATA_PROCESSED / "split_manifest.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    rows.sort(key=lambda r: r["name"])
    return rows


def build_gt(split: str) -> tuple[dict, dict[int, dict]]:
    """从 YOLO 标签文件构建 COCO 格式 GT（与 Ultralytics 验证用的是同一份标签）。"""
    rows = load_manifest(split)
    images, annotations = [], []
    attrs: dict[int, dict] = {}
    ann_id = 1
    for img_id, r in enumerate(rows, start=1):
        images.append({"id": img_id, "file_name": r["name"], "width": IMAGE_W, "height": IMAGE_H})
        attrs[img_id] = r
        stem = r["name"].rsplit(".", 1)[0]
        lbl = YOLO_DIR / "labels" / split / f"{stem}.txt"
        for line in lbl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            c, cx, cy, bw, bh = line.split()
            cx, cy, bw, bh = float(cx), float(cy), float(bw), float(bh)
            w_px, h_px = bw * IMAGE_W, bh * IMAGE_H
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": int(c) + 1,
                "bbox": [(cx - bw / 2) * IMAGE_W, (cy - bh / 2) * IMAGE_H, w_px, h_px],
                "area": w_px * h_px,
                "iscrowd": 0,
            })
            ann_id += 1
    categories = [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)]
    return {"images": images, "annotations": annotations, "categories": categories,
            "info": {}, "licenses": []}, attrs


def _empty_metrics(n_gt: int) -> dict:
    return {"n_gt": n_gt, "mAP50-95": 0.0, "mAP50": 0.0, "mAP75": 0.0,
            "AP_small": 0.0, "AP_medium": 0.0, "AP_large": 0.0,
            "per_class_AP50": {c: 0.0 for c in CLASSES},
            "per_class_AP": {c: 0.0 for c in CLASSES}}


def _metrics_from_eval(E, n_gt: int) -> dict:
    """从 COCOeval.eval['precision'] 汇总整体与各类指标。

    precision 形状 (T, R, K, A, M)，-1 表示该格无有效样本（如子集中无该类 GT）。
    与 COCO 的池化口径一致：只对有效类别求平均，全空时记 0。
    """
    prec = E.eval["precision"]
    iou_thrs = E.params.iouThrs
    area_lbl = list(E.params.areaRngLbl)  # ['all', 'small', 'medium', 'large']
    m_idx = len(E.params.maxDets) - 1     # 最后一档 = maxDets=300

    def per_class_ap(area: str, t_idx: list[int]) -> np.ndarray:
        arr = prec[t_idx][:, :, :, area_lbl.index(area), m_idx].copy()
        arr[arr < 0] = np.nan
        out = np.full(arr.shape[2], np.nan)
        for k in range(arr.shape[2]):
            if np.isfinite(arr[:, :, k]).any():
                out[k] = float(np.nanmean(arr[:, :, k]))
        return out

    def mean(x: np.ndarray) -> float:
        return float(np.nanmean(x)) if np.isfinite(x).any() else 0.0

    def to_dict(arr: np.ndarray) -> dict:
        return {c: (float(arr[k]) if np.isfinite(arr[k]) else 0.0) for k, c in enumerate(CLASSES)}

    all_t = list(range(len(iou_thrs)))
    t50 = [int(np.where(np.isclose(iou_thrs, 0.5))[0][0])]
    t75 = [int(np.where(np.isclose(iou_thrs, 0.75))[0][0])]

    per_cls_ap = per_class_ap("all", all_t)
    per_cls_ap50 = per_class_ap("all", t50)
    return {
        "n_gt": n_gt,
        "mAP50-95": mean(per_cls_ap),
        "mAP50": mean(per_cls_ap50),
        "mAP75": mean(per_class_ap("all", t75)),
        "AP_small": mean(per_class_ap("small", all_t)),
        "AP_medium": mean(per_class_ap("medium", all_t)),
        "AP_large": mean(per_class_ap("large", all_t)),
        "per_class_AP50": to_dict(per_cls_ap50),
        "per_class_AP": to_dict(per_cls_ap),
    }


def eval_subset(gt: dict, predictions: list[dict], img_ids: list[int] | None = None) -> tuple[dict, dict | None]:
    """在给定图像子集上跑一次 COCOeval。返回 (指标, cache)；cache 供 bootstrap 复用。"""
    n_gt = len(gt["annotations"]) if img_ids is None else sum(
        1 for a in gt["annotations"] if a["image_id"] in set(img_ids))
    if not predictions:
        return _empty_metrics(n_gt), None

    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = gt
        coco.createIndex()
        dt = coco.loadRes(predictions)
        E = COCOeval(coco, dt, iouType="bbox")
        E.params.maxDets = list(MAX_DETS)
        if img_ids is not None:
            E.params.imgIds = list(img_ids)
        E.evaluate()
        E.accumulate()

    cache = {"evalImgs": E.evalImgs, "paramsEval": E._paramsEval, "params": E.params}
    return _metrics_from_eval(E, n_gt), cache


def coco_metrics(gt: dict, predictions: list[dict], img_ids: list[int] | None = None) -> dict:
    """在给定图像子集上计算 COCO 指标（不需要 bootstrap 时的便捷入口）。"""
    return eval_subset(gt, predictions, img_ids)[0]


# ---------------- 图像级 bootstrap 置信区间 ----------------
_BOOT: dict = {}


def _init_boot_state(cache: dict) -> None:
    _BOOT["evalImgs"] = cache["evalImgs"]
    _BOOT["paramsEval"] = cache["paramsEval"]
    _BOOT["params"] = cache["params"]


def _boot_once(sample_idx: np.ndarray) -> dict:
    """有放回重采样：按采样到的图像位置复制各 (类别, 面积档) 块内的 evalImgs，再跑 accumulate。"""
    eval_imgs = _BOOT["evalImgs"]
    pe = _BOOT["paramsEval"]
    k0_n = len(pe.catIds) if pe.useCats else 1
    a0_n = len(pe.areaRng)
    i0_n = len(pe.imgIds)

    reordered = []
    for k0 in range(k0_n):
        for a0 in range(a0_n):
            base = (k0 * a0_n + a0) * i0_n
            reordered.extend(eval_imgs[base + int(i)] for i in sample_idx)

    E = COCOeval.__new__(COCOeval)
    E.evalImgs = reordered
    E._paramsEval = pe
    E.params = copy.deepcopy(_BOOT["params"])
    with contextlib.redirect_stdout(io.StringIO()):
        E.accumulate()
    m = _metrics_from_eval(E, n_gt=0)
    return {"mAP50": m["mAP50"], "mAP50-95": m["mAP50-95"]}


def bootstrap_ci(
    cache: dict | None,
    n_boot: int = 200,
    seed: int = 0,
    workers: int = 1,
) -> dict:
    """基于 eval_subset 返回的 cache 做图像级 bootstrap，返回 mAP50 / mAP50-95 的 95% 置信区间。"""
    if cache is None:  # 没有任何预测时没有不确定性可言
        return {k: {"mean": 0.0, "lo": 0.0, "hi": 0.0} for k in ("mAP50", "mAP50-95")} | {"n_boot": n_boot}

    i0_n = len(cache["paramsEval"].imgIds)
    rng = np.random.default_rng(seed)
    samples = [rng.choice(i0_n, size=i0_n, replace=True) for _ in range(n_boot)]

    if workers > 1:
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        with ctx.Pool(workers, initializer=_init_boot_state, initargs=(cache,)) as pool:
            reps = pool.map(_boot_once, samples, chunksize=max(1, n_boot // (workers * 4)))
    else:
        _init_boot_state(cache)
        reps = [_boot_once(s) for s in samples]

    out = {}
    for key in ("mAP50", "mAP50-95"):
        vals = np.array([r[key] for r in reps], dtype=float)
        out[key] = {
            "mean": float(vals.mean()),
            "lo": float(np.percentile(vals, 2.5)),
            "hi": float(np.percentile(vals, 97.5)),
        }
    out["n_boot"] = n_boot
    return out
