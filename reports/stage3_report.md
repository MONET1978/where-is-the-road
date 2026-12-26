# Stage 3 报告：Baseline 训练与复杂环境分组评测（实验一）

## 1. 要解决的问题

1. 在 BDD100K 8k/2k 子集上训练 YOLO26n 正式 Baseline（`configs/baseline.yaml`），建立 Stage 4 增强消融的参照点；
2. 用统一、可复现的 COCO 口径评测，并给出**图像级 bootstrap 95% 置信区间**；
3. 回答实验一的问题：模型在 timeofday / weather / scene 分组上的性能是否真的有差异，差异多大、是否超出采样噪声。

## 2. 训练与评测配置

### 2.1 训练（Windows 3070 Ti 8GB）

| 项 | 值 |
|---|---|
| 配置 | `configs/baseline.yaml`（weight: `models/yolo26n.pt`） |
| epochs / imgsz / batch | 40 / 640 / 16，`close_mosaic: 10`（最后 10 epoch 关闭 mosaic） |
| 复现性 | `seed: 0`、`deterministic: true`、`amp: true`；优化器与增强全部取 Ultralytics 默认值 |
| 训练数据 | `data/processed/yolo` train 8000 帧，split manifest sha256 `d7e82fb5a5714a79` |
| 耗时 | 52.0 min（40 epoch 全部跑完，未触发早停） |
| best epoch（fitness） | 第 30 个 epoch（mAP50 0.385 / mAP50-95 0.206） |
| 训练末尾 val（Ultralytics 口径） | P 0.6177 / R 0.3643 / mAP50 0.383 / mAP50-95 0.204 |
| 权重 | `experiments/baseline/weights/best.pt`（按 val fitness 选出，未入库） |

![训练曲线](../outputs/figures/baseline_train_curves.png)

训练过程观察：

- **第 30 epoch 恰是 `close_mosaic` 关闭 mosaic 的第一个 epoch**，best epoch 落在这里：最后 10 个 epoch（31–40）mAP50 在 0.38 上下、mAP50-95 在 0.205 左右横盘，没有继续提升，说明 40 epoch 已收敛；若想靠加 epoch 提升 baseline，收益基本为零。
- 训练/验证损失同步下降，全程没有 val 回升的过拟合迹象；`close_mosaic` 后 train box_loss 出现台阶式下降（mosaic 关闭、训练样本变“简单”的预期现象）。
- `train/l1_loss`（量纲 ~0.005）与 box/cls 损失不同量级，未画在同一张图上。

### 2.2 推理与评测

```bash
python scripts/predict.py --weights experiments/baseline/weights/best.pt --split val --run baseline
python scripts/evaluate.py --run baseline --split val --boot 200 --workers 12
```

- 推理参数与 Ultralytics 验证一致：conf 0.001、NMS IoU 0.7、max_det 300、imgsz 640，输出 `outputs/preds/baseline_val.json`（不入库）；
- 评测口径：COCO（IoU 0.5:0.95、101 点插值、maxDets=300），GT 由 YOLO 标签重建（与训练同一份标注）；
- 置信区间：**图像级**有放回重采样 200 次（重采样图像而非框，因为同一张图内检测结果高度相关），取 2.5%/97.5% 分位；
- 指标直接从 `COCOeval.eval["precision"]` 按类别汇总，不调用 `summarize()`（它按 maxDets=100 取索引，与本项目 maxDets=[1,10,300] 不匹配会得到 -1）。

**口径说明**：本报告全部数字为 pycocotools 复算结果，与 Ultralytics 训练表格有约 0.01 的整体差异（mAP50 0.371 vs 0.383，mAP50-95 0.199 vs 0.204），主要来自 rider/truck/bus/bike 这四类（差 0.02–0.045）。Stage 4 起的所有实验对比一律用同一套 `predict.py + evaluate.py` 口径。

## 3. 整体结果

**表 1　整体指标（val 2000 帧，GT 37,041 框）**

| 口径 | mAP50 | mAP50-95 | mAP75 | AP_small | AP_medium | AP_large |
|---|---|---|---|---|---|---|
| 10 类均值（含 train） | 0.371 | 0.199 | 0.181 | 0.054 | 0.230 | 0.457 |
| 9 类均值（排除 train） | 0.413 | 0.221 | — | — | — | — |

**表 2　每类 AP（按 AP50 降序）**

| 类别 | AP50 | AP50-95 | 类别 | AP50 | AP50-95 |
|---|---|---|---|---|---|
| car | 0.693 | 0.411 | bus | 0.378 | 0.291 |
| traffic sign | 0.474 | 0.233 | motor | 0.342 | 0.157 |
| person | 0.453 | 0.212 | bike | 0.272 | 0.121 |
| traffic light | 0.453 | 0.155 | rider | 0.248 | 0.124 |
| truck | 0.399 | 0.282 | train | 0.000 | 0.000 |

![每类 AP](../outputs/figures/baseline_class_ap.png)

读法：

1. **train 类不可用**：val 只有 8 帧、9 个框，AP50=0 不代表模型学不会，而是统计上无意义；它进入 10 类均值后固定拉低约 0.04（10 类 0.371 → 9 类 0.413）。后续报告统一以 10 类口径为主并标注，必要时并列 9 类。
2. **尺度是主要瓶颈**：AP_small 0.054、AP_medium 0.230、AP_large 0.457，小/大目标差 8.5 倍。BDD100K 小目标占 55.2%（Stage 1），car 的 AP50 虽高，但带框最小的 traffic light/bike/rider 类在 640 输入下只有十几像素。
3. **两轮车类最弱**：rider 0.248、bike 0.272、motor 0.342，均明显低于 person（0.453）和 car（0.693）。合理假设是“骑行者=小目标+遮挡+与人/车重叠”，Stage 5 用 occluded 属性和尺寸分桶检验。
4. traffic light 的 AP50 0.453 与 AP50-95 0.155 落差最大（比值 34%），说明框定位精度差（本身小框对 IoU 敏感），而不是分类问题。

## 4. 分组结果（实验一）

### 4.1 timeofday

| 组 | 帧数 | GT 框 | mAP50 (95% CI) | mAP50-95 (95% CI) |
|---|---|---|---|---|
| daytime | 1052 | 21169 | 0.371 [0.352, 0.419] | 0.203 [0.193, 0.229] |
| night | 786 | 12914 | 0.379 [0.339, 0.426] | 0.201 [0.181, 0.228] |
| dawn/dusk | 155 | 2924 | 0.381 [0.330, 0.457] | 0.194 [0.168, 0.236] |
| undefined | 7 | 34 | 0.768 [0.416, 0.969] | 0.480 [0.260, 0.671] |

![timeofday](../outputs/figures/baseline_group_timeofday.png)
![timeofday heatmap](../outputs/figures/baseline_group_timeofday_heatmap.png)

- 三组 CI 大幅重叠，**未观察到光照条件造成的显著差异**。这与 Mac 上 2 epoch smoke（daytime 0.128 vs night 0.095，CI 不重叠）不同：训练 40 epoch 后模型对夜间已基本不敏感。
- 逐类看差异是双向的：night 的 traffic sign 0.54 vs daytime 0.44、bike 0.34 vs 0.25 更高；motor 0.29 vs 0.37、car 0.67 vs 0.71 更低；person 两组都是 0.46。
- undefined 仅 7 帧，只做定性记录。

### 4.2 weather

| 组 | 帧数 | GT 框 | mAP50 (95% CI) | mAP50-95 (95% CI) |
|---|---|---|---|---|
| clear | 1069 | 19069 | 0.361 [0.336, 0.399] | 0.191 [0.178, 0.214] |
| overcast | 248 | 5149 | 0.397 [0.354, 0.473] | 0.213 [0.191, 0.259] |
| partly cloudy | 148 | 2855 | 0.420 [0.366, 0.504] | 0.224 [0.195, 0.274] |
| rainy | 147 | 2506 | 0.356 [0.309, 0.477] | 0.198 [0.165, 0.273] |
| snowy | 154 | 2899 | 0.424 [0.345, 0.507] | 0.239 [0.183, 0.299] |
| undefined | 232 | 4519 | 0.432 [0.388, 0.487] | 0.249 [0.223, 0.286] |
| foggy | 2 | 44 | 0.390 [0.322, 0.993] | 0.148 [0.088, 0.598] |

![weather](../outputs/figures/baseline_group_weather.png)
![weather heatmap](../outputs/figures/baseline_group_weather_heatmap.png)

- clear、rainy 的点估计略低（0.361 / 0.356），snowy、partly cloudy 略高（0.424 / 0.420），但**所有主要组的 CI 都互相重叠**，不足以主张天气差异。snowy 高于 clear 更可能是场景构成差异（雪天多为住宅/郊区道路、车速低），而不是“雪天更容易”。
- rainy 组 AP_large 只有 0.292（其他组 0.44–0.68），大框（近处目标）在雨中反而差：可能是雨刷、水雾、镜头遮挡导致的个例，n=147 下 CI 很宽（mAP50-95 [0.165, 0.273]），只作为 Stage 5 案例筛选线索。
- foggy 仅 2 帧，**不做任何定量结论**（图中标灰）。

### 4.3 scene

| 组 | 帧数 | GT 框 | mAP50 (95% CI) | mAP50-95 (95% CI) |
|---|---|---|---|---|
| city street | 1245 | 25474 | 0.379 [0.358, 0.416] | 0.202 [0.189, 0.223] |
| highway | 476 | 6987 | 0.276 [0.240, 0.319] | 0.156 [0.135, 0.180] |
| residential | 250 | 4270 | 0.441 [0.379, 0.509] | 0.241 [0.204, 0.298] |
| parking lot | 11 | 143 | 0.514 [0.298, 0.643] | 0.294 [0.161, 0.456] |
| tunnel | 6 | 49 | 0.522 [0.310, 0.914] | 0.330 [0.168, 0.604] |
| undefined | 10 | 83 | 0.502 [0.405, 0.779] | 0.244 [0.159, 0.377] |
| gas stations | 2 | 35 | 0.353 [0.329, 0.930] | 0.176 [0.155, 0.550] |

![scene](../outputs/figures/baseline_group_scene.png)
![scene heatmap](../outputs/figures/baseline_group_scene_heatmap.png)

- **highway 0.276 [0.240, 0.319] 与 city street 0.379 [0.358, 0.416] 的 CI 不重叠**，是本阶段唯一稳定的分组差异（mAP50-95 同理 0.156 vs 0.202）。
- highway 低的机制需要拆开看，不能直接归因为“高速目标更小”：
  - 组内尺度 AP 与城市街景几乎相同（AP_small 0.055 vs 0.054，AP_medium 0.228 vs 0.232，AP_large 0.535 vs 0.502）；
  - 差距集中在**样本极少的类**：person 0.21 vs 0.47、rider 0.09 vs 0.27、bike 0.16 vs 0.29、motor 0.00 vs 0.34；车辆类差距小得多（car 0.64 vs 0.70、truck 0.36 vs 0.42、bus 0.35 vs 0.40、traffic sign 0.54 vs 0.45）。
  - 这些类在 highway 组的 GT 数量：person 89、rider 13、bike 10、motor 7（city street 分别为 2325/100/162/80）。COCO mAP 是**类等权平均**，10 框级别的类 AP 方差极大（漏一个就接近 0），把组均值放大了拖低。
  - 结论表述：highway 组 mAP 显著更低是真实存在的（CI 不重叠），但其构成是"高速场景以车为主、路上少量远处行人/骑行者极难且统计极不稳定 + 车辆类本身小幅走低"，而非尺度 AP 意义上的"小目标更难"。
- residential 0.441 是主要场景里最高的（低速、目标大），与上述解释自洽；parking lot / tunnel / gas stations / undefined 均 n<30，只做定性记录（图中标灰）。
- 注意组间分母不完全一致：city street、highway 各有 train GT（4 / 5 框）按 0 计入 10 类均值，residential 无 train GT 被 COCO 自动排除（9 类均值）。这也是跨组比较的一个口径细节。

## 5. 结论

1. Baseline（40 epoch / 640 / 8k train）在 val 上的 COCO 成绩：**mAP50 0.371、mAP50-95 0.199**（9 类口径 0.413 / 0.221）；car 最好（0.693），rider/bike/motor 最弱（0.25–0.34），train 无统计意义。
2. **尺度是最大矛盾**：AP_small 0.054 vs AP_large 0.457，差 8.5 倍。
3. **时间、天气没有显著差异**：timeofday 三组、主要天气组的 CI 全部重叠；foggy 只有 2 帧。
4. **场景有显著差异**：highway < city street（CI 不重叠），差距来自样本极少的弱势类和车辆类的小幅下滑；residential 最高。
5. 这套 `predict.py → evaluate.py → plot_results.py` 流程已定型，Stage 4 四组增强实验按完全相同的参数与流程跑即可横向比较。

## 6. 局限（写进最终报告时要说明）

1. **选择偏差**：`best.pt` 在 val 上按 fitness 选出，同一份 val 又用来报告指标，结论偏乐观；正式最终结论应看冻结的 test（Stage 6 才用）。
2. **类等权 + 小样本类**：COCO mAP 为类等权平均，train（9 框）、highway 的 rider/bike/motor（7–13 框）等类对均值影响大且不稳定；这也是 highway 结论必须配合逐类 GT 数量解读的原因。
3. **稀有组仅定性**：foggy n=2、gas stations n=2、tunnel n=6、parking lot n=11、undefined（timeofday n=7 / scene n=10）置信区间跨度可达 0.3–0.99，不能用于比较。
4. **多重比较**：19 个分组逐个看 CI，约 5% 概率出现假阳性；只有 highway vs city street 同时具备 CI 不重叠 + 逐类组成证据。
5. **子集规模**：8k train / 2k val 是官方 train 的 11.5%、val 的 20%，绝对精度不能与论文全量结果直接比较，结论只在子集内做相对比较。
6. **口径差异**：pycocotools（本报告）与 Ultralytics 内部 val 的整体差约 0.01，类别最多差 0.045；跨报告引用时不要混用。
7. **bootstrap 设定**：200 次、seed 0、percentile CI；CI 未做多重比较校正。

## 7. 复现命令（含图）

```bash
python scripts/predict.py --weights experiments/baseline/weights/best.pt --split val --run baseline
python scripts/evaluate.py --run baseline --split val --boot 200 --workers 12
python scripts/plot_results.py --run baseline --split val --results experiments/baseline/results.csv
```

图输出到 `outputs/figures/`：`baseline_class_ap.png`、`baseline_group_{timeofday,weather,scene}.png`、`baseline_group_{...}_heatmap.png`、`baseline_train_curves.png`（训练曲线需要 `--results`，本图在 Win 端生成）。

## 8. 下一阶段（Stage 4：数据增强消融）

| 组 | 配置 | 相对 baseline 变化 |
|---|---|---|
| baseline（aug_combo） | Ultralytics 默认：hsv 0.015/0.7/0.4 + translate 0.1 + scale 0.5 + fliplr 0.5 + mosaic 1.0 | 参照 |
| aug_none | 仅 fliplr 0.5 | 去掉 mosaic / HSV / 几何 |
| aug_mosaic | fliplr 0.5 + mosaic 1.0 | 去掉 HSV / 几何 |
| aug_hsv | fliplr 0.5 + hsv 0.015/0.7/0.4 | 去掉 mosaic / 几何 |
| aug_geom | fliplr 0.5 + translate 0.1 + scale 0.5 | 去掉 mosaic / HSV |

其余超参（40 epoch、640、batch 16、seed 0、deterministic、amp、close_mosaic 10）与 `configs/baseline.yaml` 完全一致，均写进 `configs/experiments.yaml`；每组按同一 `predict.py → evaluate.py → plot_results.py` 流程评测，比较整体 mAP 与分组/类别差异。
