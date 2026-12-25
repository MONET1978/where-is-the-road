# 复杂道路场景下的深度学习目标检测与视觉感知研究

Deep Learning-Based Object Detection and Visual Perception in Complex Driving Scenarios

面向车载感知场景：在 BDD100K 上以 YOLO 系列模型建立 Baseline，并系统研究
（1）复杂天气/光照条件对检测性能的影响，（2）数据增强策略对泛化能力的影响，
（3）小目标、遮挡、夜间等条件下的检测误差结构。

## 当前状态

- [x] Stage 0：环境检查、目录骨架、数据源确认（见 `reports/stage0_report.md`）
- [x] Stage 1：计算机视觉基础与数据集构建（见 `reports/stage1_report.md`）
- [ ] Stage 2：YOLO Baseline
- [ ] Stage 3：复杂环境对比实验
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
