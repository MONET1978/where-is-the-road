"""用训练好的权重对某个 split 推理，保存 COCO 格式的检测结果，供分组评测与误差分析使用。

用法:
  python scripts/predict.py --weights experiments/baseline/weights/best.pt --split val --run baseline
输出:
  outputs/preds/<run>_<split>.json
    {"images": [...], "predictions": [{"image_id","category_id","bbox":[x,y,w,h],"score"}]}

推理参数与 Ultralytics 验证时一致（conf=0.001, iou=0.7, max_det=300），保证与 val 口径可比。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.common import CLASSES, DATA_PROCESSED, OUTPUTS_DIR, YOLO_DIR  # noqa: E402


def load_image_records(split: str) -> list[dict]:
    with open(DATA_PROCESSED / "split_manifest.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    rows.sort(key=lambda r: r["name"])
    return [{"id": i, "file_name": r["name"], "width": 1280, "height": 720} for i, r in enumerate(rows, start=1)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--run", required=True, help="实验名，用于输出文件名")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    from ultralytics import YOLO

    images = load_image_records(args.split)
    name_to_id = {im["file_name"]: im["id"] for im in images}
    img_dir = YOLO_DIR / "images" / args.split

    model = YOLO(args.weights)
    results = model.predict(
        source=str(img_dir), imgsz=args.imgsz, conf=args.conf, iou=args.iou,
        max_det=args.max_det, device=args.device, batch=args.batch, stream=True, verbose=False,
    )

    predictions: list[dict] = []
    n_seen = 0
    for r in results:
        n_seen += 1
        fname = Path(r.path).name
        if fname not in name_to_id:
            continue
        img_id = name_to_id[fname]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), s, c in zip(xyxy, conf, cls):
            predictions.append({
                "image_id": img_id,
                "category_id": int(c) + 1,  # COCO 类别 id 从 1 开始
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(s),
            })

    out_dir = OUTPUTS_DIR / "preds"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.run}_{args.split}.json"
    out_path.write_text(json.dumps({"images": images, "predictions": predictions}), encoding="utf-8")
    print(f"推理图像 {n_seen}/{len(images)}，检测框 {len(predictions)} 个，已保存 {out_path}")


if __name__ == "__main__":
    main()
