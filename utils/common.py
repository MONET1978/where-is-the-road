"""项目公共常量与工具：路径、类别体系、随机种子、JSONL 读写。"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Iterator

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
ANNO_DIR = DATA_RAW / "annotations"
IMAGE_DIR = DATA_RAW / "bdd100k" / "images"
META_DIR = DATA_RAW / "meta"
INDEX_PATH = DATA_PROCESSED / "bdd_index.jsonl"
YOLO_DIR = DATA_PROCESSED / "yolo"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
MODELS_DIR = PROJECT_ROOT / "models"

# BDD100K 检测类别（与官方标注 JSON 中的 category 字段完全一致）
CLASSES = [
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "bike",   # 官方检测评测中对应 bicycle
    "motor",  # 官方检测评测中对应 motorcycle
    "traffic light",
    "traffic sign",
]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

# BDD100K 图像统一分辨率（Stage 1 会对取回的真实图像做校验）
IMG_W, IMG_H = 1280, 720


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def read_jsonl(path: Path) -> Iterator[dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]
