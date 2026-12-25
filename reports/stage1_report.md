# Stage 1 报告：数据集构建

## 1. 要解决的问题

把 BDD100K 的原始标注（JSON + 图像）变成 Ultralytics 可直接训练的数据集，同时产出
后续实验一（环境分组）和实验三（遮挡/小目标）需要的元数据，并对转换结果做可验证的检查。

## 2. 处理的流程与脚本

| 步骤 | 脚本 | 输入 → 输出 |
|---|---|---|
| 1. 解析标注 | `datasets/parse_annotations.py` | 原始 JSON（1.66 GB）→ `data/processed/bdd_index.jsonl`（73 MB，79,863 帧） |
| 2. 统计 | `datasets/bdd_stats.py` | 索引 → `reports/stage1_dataset_stats.md`、`outputs/figures/*.png` |
| 3. 分层抽样 | `datasets/make_split.py` | 索引 + `configs/split.yaml` → `data/processed/split_manifest.csv` |
| 4. 取图像 | `datasets/fetch_bdd100k.py` | 12,000 张图像（8000 train / 4000 val） |
| 5. 格式转换 | `datasets/convert_to_yolo.py` | 图像 + 索引 → `data/processed/yolo/{images,labels}/{train,val,test}` + `data.yaml` |
| 6. 校验 | `datasets/verify_yolo_labels.py` | 把 YOLO txt 解码回像素框，与原始标注逐框比对 |
| 7. 可视化 | `datasets/visualize_labels.py` | `outputs/gt_vis/*.jpg` |

运行方式（项目根目录，`cv_det` 环境）：
```bash
python -m datasets.parse_annotations
python -m datasets.bdd_stats
python -m datasets.make_split
python datasets/fetch_bdd100k.py --fetch-images data/processed/lists/images_train.txt --split train --workers 24
python datasets/fetch_bdd100k.py --fetch-images data/processed/lists/images_val.txt  --split val  --workers 24
python -m datasets.convert_to_yolo
python -m datasets.verify_yolo_labels
python -m datasets.visualize_labels --split val --n 16 --seed 0
python -m datasets.visualize_labels --split val --by-condition
```

## 3. 关键事实

- 原始标注：train 69,863 帧（官方宣称 70k，标注 JSON 少 137 帧，以 JSON 为准）、val 10,000 帧；共 1,472,397 个检测框。
- 解析后过滤掉 748,077 条 `poly2d` 标签（`lane` / `drivable area`，非检测任务）；无未知类别、无退化框被丢弃。
- 图像全部为 1280×720（12,000/12,000 校验通过）。
- 10 个类别（官方 JSON 名称）：person, rider, car, truck, bus, train, bike, motor, traffic light, traffic sign。
- 小目标（面积 < 32² = 1024 px²）占 **55.2%（train）/ 55.4%（val）**，中目标 32.2%，大目标 12.7%。
- 遮挡（`occluded=true`）占 47.3%（train）/ 47.2%（val）；按类别差异极大：rider 89%、bike 84%、car 68%，traffic light 仅 3%。说明 BDD 的 occluded 标注口径偏宽松，实验三做遮挡对比时要按类别分层看。
- 类别长尾：car 69.1 万、traffic sign 24 万、traffic light 18.6 万、person 9.1 万，而 train 类全库仅 136 个实例。

完整分表见 `reports/stage1_dataset_stats.md`。

## 4. 划分方案与冻结结果

- 规则：train 仅来自官方 train；val / test 从官方 val 中不重叠切出；test 冻结，只在最终报告使用。
- 分层键：`(timeofday, weather)`，按总体比例用最大余数法分配。
- seed = 42；manifest sha256 前 16 位 = `d7e82fb5a5714a79`，记录在 `reports/stage1_split_manifest.json`。

| split | 帧数 | daytime | night | dawn/dusk | clear | overcast | partly cloudy | rainy | snowy | foggy | undefined |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 8000 | 4206 | 3204 | 575 | 4275 | 1004 | 559 | 581 | 636 | 15 | 930 |
| val | 2000 | 1052 | 786 | 155 | 1069 | 248 | 148 | 147 | 154 | 2 | 232 |
| test | 2000 | 1052 | 784 | 157 | 1070 | 248 | 148 | 147 | 153 | 2 | 232 |

（timeofday 另有 undefined：train 15 / val 7 / test 7）

分组评测的可比性：val 中每组样本量最小的是 foggy（2 帧），其次 rainy 147、snowy 154、dawn/dusk 155。
结论：foggy 不做定量结论；其余环境组报告 AP 时同时给出样本量与 bootstrap 置信区间。

## 5. 转换校验结果

- 写入框数 221,453；裁剪到图像范围内后丢弃 9 个不足 1 像素的框；缺失图像 0；图像尺寸异常 0。
- `verify_yolo_labels.py` 独立解码全部 12,000 个标签文件：与原始标注最大像素误差 0.00096 px，0 个异常。
- 可视化人工抽查 16 张随机帧 + 8 张条件样例（night / rainy / snowy / 密集 ≥25 框）：框与车辆、行人、交通标志、交通灯对齐。

## 6. 本阶段结论与局限

结论：数据集已就绪，格式为 Ultralytics 标准布局，`data.yaml` 指向 `data/processed/yolo`。

局限（写进最终报告时要说明）：
1. 训练集为 8k 子集（官方 train 的 11.5%），绝对精度不能和论文里的全量结果直接比较；实验结论是"子集内的相对比较"。
2. val/test 各 2k（官方 val 的 20%），稀有环境组（foggy）无法定量评估。
3. 类别 `train` 在子集中几乎没有样本，其 AP 无统计意义。

## 7. 下一阶段（Stage 2）

1. Windows 3070 Ti 环境搭建（CUDA 版 torch + ultralytics，见 Stage 2 说明）；
2. 预训练权重零样本评估（不训练），建立 reference；
3. 吞吐基准 → 确定 batch / imgsz / epochs；
4. 正式 Baseline 训练并登记实验。
