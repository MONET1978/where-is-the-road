"""按当前机器的真实路径生成 Ultralytics data.yaml。

项目在 Mac（开发）和 Windows（训练）之间迁移时，目录前缀不同，
在目标机器上重跑本脚本即可，不需要手改路径。
用法: python -m datasets.write_data_yaml
"""

from __future__ import annotations

from utils.common import CLASSES, YOLO_DIR


def write_data_yaml() -> None:
    lines = [
        f"path: {YOLO_DIR}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
    ] + [f"  {i}: {c}" for i, c in enumerate(CLASSES)]
    (YOLO_DIR / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_data_yaml()
    print("data.yaml ->", YOLO_DIR / "data.yaml")
