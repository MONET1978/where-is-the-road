# 复杂道路场景下的深度学习目标检测与视觉感知研究

Deep Learning-Based Object Detection and Visual Perception in Complex Driving Scenarios

面向车载感知场景：在 BDD100K 上以 YOLO 系列模型建立 Baseline，并系统研究
（1）复杂天气/光照条件对检测性能的影响，（2）数据增强策略对泛化能力的影响，
（3）小目标、遮挡、夜间等条件下的检测误差结构。

## 当前状态

- [x] Stage 0：环境检查、目录骨架、数据源确认（见 `reports/stage0_report.md`）
- [x] Stage 1：计算机视觉基础与数据集构建（见 `reports/stage1_report.md`）
- [x] Stage 2：YOLO Baseline
- [x] Stage 3：复杂环境对比实验（见 `reports/stage3_report.md`）
- [ ] Stage 4：数据增强实验
- [ ] Stage 5：误差分析与改进
- [ ] Stage 6：总结与交付

## 环境

```bash
conda activate cv_det          # Python 3.11.16
pip install -r requirements.txt
python scripts/00_env_check.py # 环境自检，输出 reports/stage0_env_report.json
```

已验证：torch 2.16.0 / torchvision 0.29.2 / ultralytics 8.4.255，Apple M5 + MPS，无 CUDA。

## 数据

- 来源：BDD100K，经 Kaggle 镜像 `marquis03/bdd100k` 获取（官方站点在本地网络不可达）。
- 许可：BDD100K 仅限非商业研究与教育用途，不得再分发；本项目只保存派生统计与实验产物。
- 取数工具：`datasets/fetch_bdd100k.py`（远程读取 zip 条目，按需下载，不拉全量包）。

```bash
python datasets/fetch_bdd100k.py --index           # 生成 zip 条目索引
python datasets/fetch_bdd100k.py --extract-labels  # 取回 train/val 标注 JSON
python datasets/fetch_bdd100k.py --fetch-images <清单.txt> --split train --workers 12
```

## 数据流水线（Stage 1 产物）

```bash
python -m datasets.parse_annotations   # 原始 JSON -> data/processed/bdd_index.jsonl
python -m datasets.bdd_stats           # 统计报告 + 图表
python -m datasets.make_split          # 分层抽样 -> data/processed/split_manifest.csv (seed=42)
python -m datasets.convert_to_yolo     # YOLO 格式数据集 + data.yaml
python -m datasets.verify_yolo_labels  # 独立解码校验
python -m datasets.visualize_labels --split val --n 16 --seed 0
```

数据集：train 8000 / val 2000 / test 2000 帧（1280×720，10 类），YOLO 标签 221,453 个框。
`data/processed/yolo/data.yaml` 为 Ultralytics 数据集入口。

## 训练与评测（Stage 2–3）

```bash
# 训练（配置见 configs/baseline.yaml；每次运行登记到 experiments/registry.jsonl）
python scripts/train.py --config configs/baseline.yaml

# Stage 4 增强消融（4 组定义见 configs/experiments.yaml，逐个只差增强这一个因素）
#   --experiment 取 aug_none / aug_mosaic / aug_hsv / aug_geom；baseline 即 aug_combo 参照组
python scripts/train.py --config configs/experiments.yaml --experiment aug_none
# 组内训练完成后与 baseline 同流程评测（--run / --weights 换成对应组名）：
#   python scripts/predict.py --weights experiments/aug_none/weights/best.pt --split val --run aug_none
#   python scripts/evaluate.py --run aug_none --split val --boot 200 --workers 12
#   python scripts/plot_results.py --run aug_none --split val --results experiments/aug_none/results.csv
# 注意：train.py 会拒绝覆盖已存在的 experiments/<name>，重跑请先归档旧目录或换 name（--set name=...）

# 推理：保存 COCO 格式预测框 outputs/preds/<run>_<split>.json
python scripts/predict.py --weights experiments/baseline/weights/best.pt --split val --run baseline

# 分组评测：整体 + timeofday/weather/scene 分组 mAP 与图像级 bootstrap 95% 置信区间
python scripts/evaluate.py --run baseline --split val --boot 200 --workers 12

# 报告用图：训练曲线 + 每类 AP + 分组 CI 图 + 分组×类别热图，输出到 outputs/figures/
python scripts/plot_results.py --run baseline --split val --results experiments/baseline/results.csv
```

输出：`reports/<run>_<split>_eval.json`（全部指标）与 `.md`（可读表格）；图在 `outputs/figures/<run>_*.png`。
`plot_results.py` 不传 `--results` 时如果找不到 `experiments/<run>/results.csv` 会跳过训练曲线（其余图只依赖 eval json，可在 Mac 上生成）。
指标口径：COCO（IoU 0.5:0.95、101 点插值、maxDets=300），与 Ultralytics val 同源标注、同一预测参数
（conf 0.001 / NMS IoU 0.7 / max_det 300）；`evaluate.py` 依赖 `pycocotools`。

## 目录结构

```text
configs/     YAML 配置
datasets/    取数、格式转换、统计、划分、标注可视化
scripts/     入口脚本（环境检查 / 训练 / 评估 / 推理 / 误差分析）
utils/       种子、配置加载、实验登记、统计工具
data/        原始数据与转换后的 YOLO 数据集（不入库）
experiments/ 每次运行的配置快照、日志、指标、权重
outputs/     可视化与案例集
reports/     阶段报告
```
