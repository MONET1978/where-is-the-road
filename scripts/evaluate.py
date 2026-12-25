"""分组评测（实验一 / 后续实验）：整体指标 + 按 timeofday / weather / scene 分组的 mAP 与 bootstrap 置信区间。

用法:
  python scripts/predict.py --weights experiments/baseline/weights/best.pt --split val --run baseline
  python scripts/evaluate.py --run baseline --split val --boot 200 --workers 12
输出:
  reports/<run>_<split>_eval.json   全部指标（含各类 AP、分组样本量、置信区间）
  reports/<run>_<split>_eval.md     可读表格
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.coco_eval import bootstrap_ci, build_gt, eval_subset  # noqa: E402
from utils.common import OUTPUTS_DIR, REPORTS_DIR  # noqa: E402


def fmt(v: float, ci: dict | None = None) -> str:
    if ci is None:
        return f"{v:.3f}"
    return f"{v:.3f} [{ci['lo']:.3f}, {ci['hi']:.3f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--preds", default=None)
    ap.add_argument("--boot", type=int, default=200, help="bootstrap 重采样次数，0 表示不算置信区间")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--group-keys", default="timeofday,weather,scene")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    preds_path = Path(args.preds) if args.preds else OUTPUTS_DIR / "preds" / f"{args.run}_{args.split}.json"
    pred_data = json.loads(preds_path.read_text(encoding="utf-8"))
    pred_images = [im["file_name"] for im in pred_data["images"]]
    predictions = pred_data["predictions"]

    t0 = time.time()
    gt, attrs = build_gt(args.split)
    gt_names = [im["file_name"] for im in gt["images"]]
    if pred_images != gt_names:
        raise RuntimeError("预测文件与 GT 的图像清单不一致，请重新运行 scripts/predict.py")

    overall, _ = eval_subset(gt, predictions)
    print(f"[all] n_img={len(gt_names)} n_gt={overall['n_gt']} "
          f"mAP50={overall['mAP50']:.4f} mAP50-95={overall['mAP50-95']:.4f} "
          f"({time.time() - t0:.1f}s)")

    result: dict = {"run": args.run, "split": args.split, "preds": str(preds_path),
                    "overall": overall, "groups": {}}

    lines = [f"# {args.run} — {args.split} 分组评测", "",
             f"预测文件：`{preds_path.name}`；指标口径：COCO（IoU 0.5:0.95，maxDets=300）；"
             f"置信区间：图像级 bootstrap {args.boot} 次。", "",
             "## 整体（all）", "",
             f"- 图像 {len(gt_names)} 帧，GT 框 {overall['n_gt']} 个",
             f"- P/R/mAP 见 Ultralytics val；COCO 复算：mAP50 = {overall['mAP50']:.3f}，"
             f"mAP50-95 = {overall['mAP50-95']:.3f}，AP_small = {overall['AP_small']:.3f}，"
             f"AP_medium = {overall['AP_medium']:.3f}，AP_large = {overall['AP_large']:.3f}",
             "",
             "| 类别 | AP50 | AP50-95 |", "|---|---|---|"]
    for c in overall["per_class_AP50"]:
        lines.append(f"| {c} | {overall['per_class_AP50'][c]:.3f} | {overall['per_class_AP'][c]:.3f} |")
    lines.append("")

    for key in [k.strip() for k in args.group_keys.split(",") if k.strip()]:
        values = sorted({r[key] for r in attrs.values()})
        lines += [f"## 按 {key} 分组", "",
                  "| 组 | 帧数 | GT 框 | mAP50 (95% CI) | mAP50-95 (95% CI) |",
                  "|---|---|---|---|---|"]
        result["groups"][key] = {}
        for val in values:
            ids = [i for i, r in attrs.items() if r[key] == val]
            m, cache = eval_subset(gt, predictions, img_ids=ids)
            ci = None
            if args.boot > 0:
                ci = bootstrap_ci(cache, n_boot=args.boot, seed=args.seed, workers=args.workers)
            result["groups"][key][val] = {"n_images": len(ids), "metrics": m, "ci": ci}
            ci50 = ci["mAP50"] if ci else None
            ci95 = ci["mAP50-95"] if ci else None
            lines.append(f"| {val} | {len(ids)} | {m['n_gt']} | {fmt(m['mAP50'], ci50)} | "
                         f"{fmt(m['mAP50-95'], ci95)} |")
            print(f"  [{key}={val}] n={len(ids)} mAP50={m['mAP50']:.4f} mAP50-95={m['mAP50-95']:.4f}"
                  + (f"  CI50=[{ci50['lo']:.3f},{ci50['hi']:.3f}]" if ci50 else ""))
        lines.append("")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / f"{args.run}_{args.split}_eval.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (REPORTS_DIR / f"{args.run}_{args.split}_eval.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"完成，用时 {time.time() - t0:.0f}s -> reports/{args.run}_{args.split}_eval.md")


if __name__ == "__main__":
    main()
