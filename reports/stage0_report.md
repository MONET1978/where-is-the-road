# Stage 0 报告：环境检查与项目规划

生成时间：2026-12-25

## 1. 环境检查结论

由 `scripts/00_env_check.py` 自动采集，原始结果见 `reports/stage0_env_report.json`。

| 项目 | 结果 |
|---|---|
| 系统 | macOS 26.6.2 (arm64) |
| CPU / GPU | Apple M5，10 核 CPU / 8 核 GPU（Metal 4），无 CUDA |
| 内存 | 16 GB 统一内存 |
| 磁盘 | 460 GB 总容量，165.9 GB 可用 |
| 训练后端 | `torch.backends.mps.is_available() = True`，矩阵乘测试通过 |
| 专用环境 | `conda env: cv_det`（Python 3.11.16） |
| 关键依赖 | torch 2.16.0 / torchvision 0.29.2 / ultralytics 8.4.255 / opencv-python 5.1.0.95 / numpy 2.4.6 |

说明：
- conda base（Python 3.14.6）中 `import torch` 会触发 OpenMP `libomp` 重复加载错误，不可用于本项目。
- 未复用已有的 `grassland_*` 环境，避免污染原科研环境。
- 依赖锁版本见 `requirements.txt`（`pip freeze` 导出）。

## 2. 网络与数据获取

| 站点 | 可达性 |
|---|---|
| PyPI 官方 | 可达但限速严重（~36 KB/s） |
| 阿里云 PyPI 镜像 | 可达，~3–13 MB/s（安装用此源） |
| Kaggle | 可达，单连接 ~64 KB/s，多连接并行 ~0.6 MB/s |
| bdd-data.berkeley.edu / doc.bdd100k.com | **不可达** |

数据来源：Kaggle 镜像 `marquis03/bdd100k`（5.78 GB zip，支持 HTTP Range）。
`datasets/fetch_bdd100k.py` 通过远程读取 zip 中央目录，只取回需要的文件，避免下载全量压缩包。

已取回并验证：
- `data/raw/annotations/bdd100k_labels_images_train.json`（70,000 帧标注，1451 MB）
- `data/raw/annotations/bdd100k_labels_images_val.json`（10,000 帧标注，208 MB）
- 标注字段核实：帧级 `attributes.{weather, scene, timeofday}`；目标级 `category`、`box2d.{x1,y1,x2,y2}`、`attributes.{occluded, truncated, trafficLightColor}`。
- 10 个检测类别（官方名称）：car, truck, bus, train, person, rider, bike, motor, traffic light, traffic sign。
- 图像尚未下载，将在 Stage 1 完成分层抽样后按清单按需取回。

### val（10,000 帧 / 185,526 个框）分布统计

| timeofday | 帧数 | | weather | 帧数 | | scene | 帧数 |
|---|---|---|---|---|---|---|---|
| daytime | 5,258 | | clear | 5,346 | | city street | 6,112 |
| night | 3,929 | | overcast | 1,239 | | highway | 2,499 |
| dawn/dusk | 778 | | undefined | 1,157 | | residential | 1,253 |
| undefined | 35 | | snowy | 769 | | parking lot | 49 |
| | | | partly cloudy | 738 | | tunnel | 27 |
| | | | rainy | 738 | | gas stations | 7 |
| | | | foggy | 13 | | undefined | 53 |

类别实例数（val，box2d）：

| 类别 | 实例数 | 类别 | 实例数 |
|---|---|---|---|
| car | 102,506 | bus | 1,597 |
| traffic sign | 34,908 | bike | 1,007 |
| traffic light | 26,885 | rider | 649 |
| person | 13,262 | motor | 452 |
| truck | 4,245 | train | 15 |

其他事实：`occluded=true` 的框 87,658 个（47.2%）。

### 对实验设计的直接影响

1. `foggy` 仅 13 帧（val），无法支撑定量对比 → 实验一只比较 clear / overcast / partly cloudy / rainy / snowy，foggy 只做案例展示或合并处理，并在报告中说明。
2. `dawn/dusk` 778 帧、`night` 3,929 帧，样本量足够做定量分组。
3. 类别长尾明显：`train` 仅 15 个实例，其 AP 不可靠，需报告实例数并谨慎解读。
4. 遮挡比例高（47%），为实验三"遮挡目标检测性能"提供了充足的定量样本。

## 3. 项目目录结构

```text
road_detection/
├── configs/        # YAML 配置：数据集、baseline、实验差异项
├── datasets/       # 数据层：远程取数、格式转换、统计、划分、可视化
├── scripts/        # 入口脚本：环境检查、训练、评估、推理、误差分析
├── utils/          # 种子、配置加载、实验登记、指标与统计工具
├── data/
│   ├── raw/        # 原始标注、zip 索引、按需取回的图像
│   └── processed/  # YOLO 格式数据集与 split manifest
├── experiments/    # 每次运行的配置快照、日志、指标、权重
├── outputs/        # 可视化结果、案例集
├── models/         # 预训练与自训练权重
├── reports/        # 阶段报告与图表
├── requirements.txt
└── README.md
```

## 4. 阶段性任务安排

| 日 | 阶段 | 任务 | 验收标准 |
|---|---|---|---|
| D1 | Stage 0 | 环境搭建、目录骨架、数据源确认（已完成） | 环境检查通过、标注取回 |
| D2 | Stage 1 | 检测基础理论（框/IoU/NMS/PR/AP/mAP）+ 配置加载与种子工具 | 能口述 mAP@0.5 与 mAP@0.5:0.95 的区别 |
| D3 | Stage 1 | `bdd_convert.py`，200 张 smoke test | 转换数量与类别映射一致 |
| D4 | Stage 1 | 数据集统计（类别/面积/环境/遮挡） | 统计报告 + 图表 |
| D5 | Stage 1 | GT 叠加可视化抽查 | 框对齐无误 |
| D6 | Stage 1 | `make_split.py` 分层抽样，生成并冻结 manifest | manifest 记录哈希 |
| D7 | 复盘 | Stage 1 小结，确定实验一分组与最小样本量 | 分组表 + 每组 n |
| D8 | Stage 2 | 预训练权重零样本评估 | pretrained reference 指标 |
| D9 | Stage 2 | smoke 训练 + MPS 吞吐基准 | 测得 img/s，据此定 epochs/batch |
| D10–11 | Stage 2 | 正式 Baseline 训练 | 权重、日志、指标齐全 |
| D12 | Stage 3 | 分组评测脚本 + bootstrap 置信区间 | 分环境对比表 |
| D13 | Stage 3 | 解读实验一；定实验二对照组 | 实验一结论 + 实验二配置草案 |
| D14 | 复盘 | 更新 README 与实验登记表 | 可复现 baseline + 下一步排期 |
