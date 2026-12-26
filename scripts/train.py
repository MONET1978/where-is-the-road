"""按配置启动一次 YOLO 训练，并把这次实验登记到 experiments/registry.jsonl。

登记内容：配置快照、配置哈希、split manifest 哈希、环境版本、耗时、最终验证指标。
这样每次训练都可追溯到：用了什么配置、什么数据划分、什么环境、结果如何。

用法:
  python scripts/train.py --config configs/baseline.yaml
  python scripts/train.py --config configs/experiments.yaml --experiment aug_none
  python scripts/train.py --config configs/baseline.yaml --set epochs=2 --set fraction=0.03 --set name=smoke --set device=mps
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

# 允许用 `python scripts/train.py` 直接运行（把项目根目录加入模块搜索路径）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.common import (  # noqa: E402
    EXPERIMENTS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    file_sha256,
)

# 传给 Ultralytics 的训练参数（config 中其余键仅用于本地记录）
TRAIN_KEYS = [
    "epochs", "imgsz", "batch", "workers", "device", "seed", "deterministic", "amp", "cache",
    "optimizer", "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs", "cos_lr",
    "close_mosaic", "patience", "fraction",
    "hsv_h", "hsv_s", "hsv_v", "translate", "scale", "fliplr", "mosaic", "mixup",
    "copy_paste", "degrees", "shear", "flipud", "plots",
]


def load_config(path: Path, overrides: list[str], experiment: str | None = None) -> dict:
    """读配置；若 path 是实验清单（含 experiments 键），用 base 配置叠加所选实验的覆盖项。"""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "experiments" in raw:
        if not experiment:
            raise ValueError(f"{path.name} 是实验清单，请用 --experiment 指定其一: {sorted(raw['experiments'])}")
        if experiment not in raw["experiments"]:
            raise KeyError(f"实验清单中没有 {experiment!r}，可选: {sorted(raw['experiments'])}")
        base = Path(raw.get("base", "configs/baseline.yaml"))
        if not base.is_absolute():
            base = PROJECT_ROOT / base
        cfg = yaml.safe_load(base.read_text(encoding="utf-8"))
        cfg.update(raw["experiments"][experiment] or {})
        cfg["name"] = experiment
    else:
        if experiment:
            raise ValueError(f"--experiment 只能用于实验清单（含 experiments 键），{path.name} 是普通配置")
        cfg = raw
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--set 需要 key=value 形式: {item!r}")
        k, v = item.split("=", 1)
        try:
            v = yaml.safe_load(v)  # 把 "2"/"true"/"0.5" 解析成对应类型
        except Exception:
            pass
        cfg[k] = v
    return cfg


def resolve_paths(cfg: dict) -> dict:
    cfg = dict(cfg)
    for key in ("model", "data"):
        if key in cfg and not Path(str(cfg[key])).is_absolute():
            cfg[key] = str(PROJECT_ROOT / cfg[key])
    return cfg


def read_last_metrics(save_dir: Path) -> dict:
    """从 Ultralytics 的 results.csv 读取最后一个 epoch 的验证指标。"""
    f = save_dir / "results.csv"
    if not f.exists():
        return {}
    with open(f, newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    if not rows:
        return {}
    return {k.strip(): v for k, v in rows[-1].items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--experiment", default=None, help="实验清单（如 configs/experiments.yaml）中的实验名")
    ap.add_argument("--set", action="append", default=[], help="覆盖配置项，可多次使用")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    cfg = resolve_paths(load_config(cfg_path, args.set, args.experiment))

    data_yaml = Path(cfg["data"])
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml 不存在: {data_yaml}")
    if not Path(cfg["model"]).exists() and "://" not in str(cfg["model"]):
        print(f"[warn] 本地未找到模型权重 {cfg['model']}，Ultralytics 将尝试按文件名下载")

    name = str(cfg.get("name", "run"))
    save_dir = EXPERIMENTS_DIR / name
    if save_dir.exists():
        raise FileExistsError(
            f"实验目录已存在: {save_dir}\n为避免覆盖历史结果，请换一个 name（--set name=...）或先手动归档旧目录。"
        )

    # ---- 训练前登记（配置快照 + 环境）----
    import torch
    import ultralytics

    save_dir.mkdir(parents=True, exist_ok=False)
    cfg_snapshot = save_dir / "config_used.yaml"
    cfg_snapshot.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=True), encoding="utf-8")
    manifest_meta = json.loads((REPORTS_DIR / "stage1_split_manifest.json").read_text(encoding="utf-8"))
    env = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu/mps",
        "ultralytics": ultralytics.__version__,
        "config_sha256": file_sha256(cfg_snapshot),
        "split_manifest_sha256": manifest_meta["manifest_sha256"],
    }

    train_kwargs = {k: cfg[k] for k in TRAIN_KEYS if k in cfg}
    print(f"[train] name={name} -> {save_dir}")
    print(f"[train] kwargs={train_kwargs}")

    from ultralytics import YOLO

    t0 = time.time()
    model = YOLO(cfg["model"])
    model.train(
        data=str(data_yaml),
        project=str(EXPERIMENTS_DIR),
        name=name,
        exist_ok=True,  # 目录已由本脚本创建并判重
        verbose=True,
        **train_kwargs,
    )
    elapsed = time.time() - t0

    record = {
        **env,
        "name": name,
        "elapsed_sec": round(elapsed, 1),
        "epochs": cfg.get("epochs"),
        "fraction": cfg.get("fraction", 1.0),
        "save_dir": str(save_dir),
        "final_val": read_last_metrics(save_dir),
    }
    with open(EXPERIMENTS_DIR / "registry.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\n[train] 完成: {elapsed / 60:.1f} min，权重: {save_dir / 'weights' / 'best.pt'}")
    print("[train] 最终验证指标:", {k: record["final_val"].get(k) for k in (
        "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)")})


if __name__ == "__main__":
    main()
