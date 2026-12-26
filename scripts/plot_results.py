"""结果可视化：训练曲线与评测指标图（报告用；图中文字全部英文，避免中文字体缺失）。

输入:
  reports/<run>_<split>_eval.json    scripts/evaluate.py 的分组评测结果
  experiments/<run>/results.csv      Ultralytics 训练日志（可选，画训练曲线）
输出（默认 outputs/figures/）:
  <run>_train_curves.png        训练/验证损失 + mAP 曲线（标注 best epoch 与 close_mosaic）
  <run>_class_ap.png            每类 AP50 / AP50-95（按 AP50 降序）
  <run>_group_<key>.png         分组 mAP + bootstrap 95% CI 误差棒（n < min_n 的组标灰）
  <run>_group_<key>_heatmap.png 分组 × 类别 AP50 热图（仅 n >= min_n 的组）

用法:
  python scripts/plot_results.py --run baseline --split val
  python scripts/plot_results.py --run baseline --split val --results experiments/baseline/results.csv
  python scripts/plot_results.py --run smoke_mac --split val --results experiments/smoke_mac/results.csv --out /tmp/fig_test
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.common import CLASSES, EXPERIMENTS_DIR, FIGURES_DIR, REPORTS_DIR  # noqa: E402

plt.rcParams.update({
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})

C_MAP50 = "#1f77b4"
C_MAP95 = "#d62728"
C_SMALL_N = "0.55"  # n < min_n 的组统一灰色


def read_results_csv(path: Path) -> dict[str, np.ndarray]:
    """读 Ultralytics 的 results.csv（列名与数值两侧可能带空格）。"""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"results.csv 为空: {path}")
    out: dict[str, list[float]] = {}
    for row in rows:
        for k, v in row.items():
            k = k.strip()
            try:
                out.setdefault(k, []).append(float(v))
            except (TypeError, ValueError):
                pass
    return {k: np.asarray(v) for k, v in out.items()}


def read_close_mosaic(results_csv: Path) -> int | None:
    """从同目录 args.yaml 读取 close_mosaic（没有则返回 None）。"""
    args_yaml = results_csv.parent / "args.yaml"
    if not args_yaml.exists():
        return None
    import yaml

    cfg = yaml.safe_load(args_yaml.read_text(encoding="utf-8")) or {}
    v = cfg.get("close_mosaic")
    return int(v) if v is not None else None


def plot_train_curves(results_csv: Path, out_png: Path) -> None:
    d = read_results_csv(results_csv)
    epochs = d["epoch"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))

    # (a) 损失：box 与 cls 各画 train（实线）/val（虚线）；l1_loss 量纲不同（~0.005）不放在同一轴上
    for name, color in (("box_loss", "#1f77b4"), ("cls_loss", "#ff7f0e")):
        ax1.plot(epochs, d[f"train/{name}"], color=color, label=f"train {name}")
        ax1.plot(epochs, d[f"val/{name}"], color=color, ls="--", label=f"val {name}")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("(a) Training / validation losses")
    ax1.legend(fontsize=8, ncol=2)

    # (b) mAP：best epoch 按 Ultralytics 的 fitness = 0.1*mAP50 + 0.9*mAP50-95 选取
    m50 = d["metrics/mAP50(B)"]
    m95 = d["metrics/mAP50-95(B)"]
    best = int(np.argmax(0.1 * m50 + 0.9 * m95))
    ax2.plot(epochs, m50, color=C_MAP50, label=f"mAP50 (best {m50[best]:.3f} @ ep {int(epochs[best])})")
    ax2.plot(epochs, m95, color=C_MAP95, label=f"mAP50-95 (best {m95[best]:.3f} @ ep {int(epochs[best])})")
    for ax in (ax1, ax2):
        ax.axvline(epochs[best], color="0.4", ls=":", lw=1)
        cm = read_close_mosaic(results_csv)
        if cm and cm > 0 and len(epochs) > cm:
            ax.axvline(epochs[-1] - cm + 0.5, color="green", ls="--", lw=1, alpha=0.8)
            ax.text(epochs[-1] - cm + 0.5, ax.get_ylim()[1], " close_mosaic", color="green",
                    fontsize=8, va="top", ha="left")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("mAP (val)")
    ax2.set_title("(b) Validation mAP")
    ax2.legend(fontsize=8, loc="lower right")

    fig.suptitle(f"Training curves — {results_csv.parent.name}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    print(f"  saved {out_png}")


def plot_class_ap(overall: dict, run: str, out_png: Path) -> None:
    ap50 = overall["per_class_AP50"]
    ap95 = overall["per_class_AP"]
    order = sorted(CLASSES, key=lambda c: ap50[c], reverse=True)
    x = np.arange(len(order))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    b1 = ax.bar(x - w / 2, [ap50[c] for c in order], w, color=C_MAP50, label="AP50")
    b2 = ax.bar(x + w / 2, [ap95[c] for c in order], w, color=C_MAP95, label="AP50-95")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.006, f"{b.get_height():.2f}",
                    ha="center", va="bottom", fontsize=7)
    ax.axhline(float(np.mean(list(ap50.values()))), color=C_MAP50, ls="--", lw=1, alpha=0.7,
               label=f"mAP50 (10-class mean) = {np.mean(list(ap50.values())):.3f}")
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=20, ha="right")
    ax.set_ylabel("AP")
    ax.set_ylim(0, max(ap50.values()) * 1.18)
    ax.set_title(f"Per-class AP — {run} (val, COCO)")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    print(f"  saved {out_png}")


def plot_group_ci(key: str, groups: dict, run: str, out_png: Path, min_n: int) -> None:
    """横向误差棒：每行一个组，上点 mAP50、下点 mAP50-95，n < min_n 的组标灰。"""
    names = sorted(groups, key=lambda g: groups[g]["n_images"], reverse=True)
    y = np.arange(len(names))[::-1]  # 样本量最大的组画在最上面
    fig, ax = plt.subplots(figsize=(8.5, 0.5 * len(names) + 1.8))
    for metric, dy, color in (("mAP50", 0.16, C_MAP50), ("mAP50-95", -0.16, C_MAP95)):
        xs, lo, hi, ys, colors = [], [], [], [], []
        for name, yi in zip(names, y):
            g = groups[name]
            m = g["metrics"][metric]
            ci = (g.get("ci") or {}).get(metric)
            xs.append(m)
            lo.append(m - ci["lo"] if ci else 0.0)
            hi.append(ci["hi"] - m if ci else 0.0)
            ys.append(yi + dy)
            colors.append(C_SMALL_N if g["n_images"] < min_n else color)
        for xi, yi, l, h, c in zip(xs, ys, lo, hi, colors):
            ax.errorbar(xi, yi, xerr=[[l], [h]], fmt="o", color=c, ecolor=c, capsize=2.5, ms=5)
    # 图例：误差棒点统一用代理元素，避免因首点标灰或 n 不足而缺图例
    ax.plot([], [], "o", color=C_MAP50, label="mAP50")
    ax.plot([], [], "o", color=C_MAP95, label="mAP50-95")
    ax.plot([], [], "o", color=C_SMALL_N, label=f"n < {min_n} (qualitative only)")

    xmax = 0.0
    for g in groups.values():
        for metric in ("mAP50", "mAP50-95"):
            ci = (g.get("ci") or {}).get(metric)
            xmax = max(xmax, ci["hi"] if ci else g["metrics"][metric])
    ax.set_yticks(y)
    ax.set_yticklabels([f"{n} (n={groups[n]['n_images']})" for n in names])
    ax.set_xlabel("mAP (COCO, 95% image-level bootstrap CI)")
    ax.set_xlim(0, min(1.0, xmax * 1.1 + 0.03))
    ax.set_title(f"Grouped mAP by {key} — {run} (val)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    print(f"  saved {out_png}")


def plot_group_heatmap(key: str, groups: dict, overall: dict, run: str, out_png: Path, min_n: int) -> None:
    """分组 × 类别 AP50 热图（只画 n >= min_n 的组）。子集中无 GT 的类按 0 显示。"""
    names = sorted((g for g in groups if groups[g]["n_images"] >= min_n),
                   key=lambda g: groups[g]["n_images"], reverse=True)
    if not names:
        return
    cls_order = sorted(CLASSES, key=lambda c: overall["per_class_AP50"][c], reverse=True)
    mat = np.array([[groups[g]["metrics"]["per_class_AP50"][c] for c in cls_order] for g in names])
    fig, ax = plt.subplots(figsize=(1.0 * len(cls_order) + 2.4, 0.45 * len(names) + 1.8))
    im = ax.imshow(mat, cmap="viridis", vmin=0.0, vmax=0.8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if mat[i, j] < 0.45 else "black")
    ax.set_xticks(range(len(cls_order)))
    ax.set_xticklabels(cls_order, rotation=30, ha="right")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([f"{n} (n={groups[n]['n_images']})" for n in names])
    ax.set_title(f"Per-class AP50 by {key} — {run} (val; 0 = absent/no detections in subgroup)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="AP50")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    print(f"  saved {out_png}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--eval-json", default=None, help="默认 reports/<run>_<split>_eval.json")
    ap.add_argument("--results", default=None, help="训练 results.csv，默认 experiments/<run>/results.csv（存在才画）")
    ap.add_argument("--out", default=str(FIGURES_DIR))
    ap.add_argument("--only", default="all", choices=["all", "train_curves", "class_ap", "groups"])
    ap.add_argument("--min-n", type=int, default=30, help="分组图与热图中视为定量可比的最小组帧数")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.only in ("all", "train_curves"):
        results = Path(args.results) if args.results else EXPERIMENTS_DIR / args.run / "results.csv"
        if results.exists():
            plot_train_curves(results, out_dir / f"{args.run}_train_curves.png")
        else:
            print(f"[skip] 未找到训练日志 {results}，跳过训练曲线")

    if args.only == "train_curves":
        return

    eval_json = Path(args.eval_json) if args.eval_json else REPORTS_DIR / f"{args.run}_{args.split}_eval.json"
    data = json.loads(eval_json.read_text(encoding="utf-8"))
    overall = data["overall"]

    if args.only in ("all", "class_ap"):
        plot_class_ap(overall, args.run, out_dir / f"{args.run}_class_ap.png")

    if args.only in ("all", "groups"):
        for key, groups in data["groups"].items():
            plot_group_ci(key, groups, args.run, out_dir / f"{args.run}_group_{key}.png", args.min_n)
            plot_group_heatmap(key, groups, overall, args.run,
                               out_dir / f"{args.run}_group_{key}_heatmap.png", args.min_n)


if __name__ == "__main__":
    main()
