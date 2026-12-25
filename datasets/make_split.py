"""按 (timeofday × weather) 分层抽样生成 train/val/test 划分，并冻结为 manifest。

设计原则：
  * train 只从官方 train 抽，val/test 只从官方 val 抽且互不重叠（官方 test 无标注，不能用）；
  * 分层槽位按总体比例分配（最大余数法），保证各环境单元比例与官方一致；
  * 同一 seed 结果完全可复现；manifest 的 sha256 记录到 meta 文件，后续所有实验共用这一份。

用法: python -m datasets.make_split
输出: data/processed/split_manifest.csv, reports/stage1_split_manifest.json
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict

import yaml

from utils.common import (
    CONFIGS_DIR,
    DATA_PROCESSED,
    INDEX_PATH,
    REPORTS_DIR,
    file_sha256,
    read_jsonl,
)


def largest_remainder(total: int, sizes: dict[str, int], n: int) -> dict[str, int]:
    """按总体比例把 n 个名额分配到各层（每层至少 0，不超过该层可用数）。"""
    total_all = sum(sizes.values())
    quotas = {k: n * v / total_all for k, v in sizes.items()}
    alloc = {k: int(q) for k, q in quotas.items()}
    # 不能超过该层实际可用数量
    alloc = {k: min(alloc[k], sizes[k]) for k in alloc}
    rem = n - sum(alloc.values())
    order = sorted(quotas, key=lambda k: quotas[k] - alloc[k], reverse=True)
    i = 0
    while rem > 0 and i < len(order) * 3:
        k = order[i % len(order)]
        if alloc[k] < sizes[k]:
            alloc[k] += 1
            rem -= 1
        i += 1
    return alloc


def stratify_sample(records: list[dict], n: int, keys: list[str], rng: random.Random) -> list[dict]:
    cells: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        cells["|".join(str(r[k]) for k in keys)].append(r)
    sizes = {k: len(v) for k, v in cells.items()}
    alloc = largest_remainder(len(records), sizes, n)
    picked: list[dict] = []
    for k, lst in cells.items():
        k_n = alloc.get(k, 0)
        if k_n:
            picked.extend(rng.sample(lst, k_n))
    return picked


def main() -> None:
    cfg = yaml.safe_load((CONFIGS_DIR / "split.yaml").read_text(encoding="utf-8"))
    seed = cfg["seed"]
    keys = cfg["stratify_by"]
    rng = random.Random(seed)

    by_split = defaultdict(list)
    for rec in read_jsonl(INDEX_PATH):
        by_split[rec["split"]].append(rec)

    # val 与 test 来自同一份官方 val，先打乱再切，避免两个桶偏向不同片段
    val_pool = list(by_split[cfg["val"]["source_split"]])
    rng.shuffle(val_pool)
    picked_val = stratify_sample(val_pool, cfg["val"]["n"], keys, rng)
    used = {r["name"] for r in picked_val}
    pool_for_test = [r for r in val_pool if r["name"] not in used]
    picked_test = stratify_sample(pool_for_test, cfg["test"]["n"], keys, rng)
    picked_train = stratify_sample(by_split[cfg["train"]["source_split"]], cfg["train"]["n"], keys, rng)

    assigned = {"train": picked_train, "val": picked_val, "test": picked_test}
    all_names = [r["name"] for lst in assigned.values() for r in lst]
    assert len(all_names) == len(set(all_names)), "划分出现重复图像"

    rows = []
    for split, lst in assigned.items():
        for r in lst:
            rows.append({
                "name": r["name"],
                "split": split,
                "source_split": r["split"],
                "timeofday": r["timeofday"],
                "weather": r["weather"],
                "scene": r["scene"],
                "n_boxes": len(r["boxes"]),
            })
    rows.sort(key=lambda x: (x["split"], x["name"]))

    manifest = DATA_PROCESSED / "split_manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    meta = {
        "seed": seed,
        "stratify_by": keys,
        "sizes": {k: len(v) for k, v in assigned.items()},
        "manifest_sha256": file_sha256(manifest),
        "cell_counts": {
            split: dict(Counter(f"{r['timeofday']}|{r['weather']}" for r in lst))
            for split, lst in assigned.items()
        },
    }
    (REPORTS_DIR / "stage1_split_manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("manifest:", manifest, "sha256:", meta["manifest_sha256"])
    print("sizes:", meta["sizes"], "total:", sum(meta["sizes"].values()))
    for split in ("train", "val", "test"):
        print(f"\n[{split}] timeofday: {dict(Counter(r['timeofday'] for r in assigned[split]))}")
        print(f"[{split}] weather: {dict(Counter(r['weather'] for r in assigned[split]))}")


if __name__ == "__main__":
    main()
