# Stage 1 数据集统计报告

由 `datasets/bdd_stats.py` 自动生成。

## train

- 帧数：69863，框数：1286871
- 每图框数：均值 18.4，中位数 17，P90 31，最大 91，无框图 0 帧
- 框面积（px²）：中位数 817，P10 159，P90 13081；小目标 55.2%，中目标 32.2%，大目标 12.7%
- 遮挡比例 47.3%，截断比例 6.9%

| 类别 | 实例数 | 出现帧数 | 遮挡比例 |
|---|---|---|---|
| person | 91349 | 22076 | 58.0% |
| rider | 4517 | 3586 | 89.2% |
| car | 713211 | 69072 | 67.7% |
| truck | 29971 | 18890 | 65.5% |
| bus | 11672 | 8993 | 65.5% |
| train | 136 | 105 | 58.8% |
| bike | 7210 | 4343 | 83.8% |
| motor | 3002 | 2284 | 76.5% |
| traffic light | 186117 | 39237 | 3.2% |
| traffic sign | 239686 | 57154 | 11.3% |

| timeofday | 帧数 |
|---|---|
| daytime | 36728 |
| night | 27971 |
| dawn/dusk | 5027 |
| undefined | 137 |

| weather | 帧数 |
|---|---|
| clear | 37344 |
| overcast | 8770 |
| undefined | 8119 |
| snowy | 5549 |
| rainy | 5070 |
| partly cloudy | 4881 |
| foggy | 130 |

| scene | 帧数 |
|---|---|
| city street | 43516 |
| highway | 17379 |
| residential | 8074 |
| parking lot | 377 |
| undefined | 361 |
| tunnel | 129 |
| gas stations | 27 |

`timeofday | weather` 交叉计数：

| 单元 | 帧数 |
|---|---|
| night|clear | 22884 |
| daytime|clear | 12454 |
| daytime|overcast | 7551 |
| daytime|undefined | 7029 |
| daytime|partly cloudy | 4262 |
| daytime|snowy | 2862 |
| daytime|rainy | 2522 |
| night|snowy | 2249 |
| night|rainy | 2208 |
| dawn/dusk|clear | 2004 |
| dawn/dusk|overcast | 1147 |
| dawn/dusk|partly cloudy | 570 |
| dawn/dusk|undefined | 527 |
| night|undefined | 442 |
| dawn/dusk|snowy | 436 |
| dawn/dusk|rainy | 328 |
| undefined|undefined | 121 |
| night|overcast | 72 |
| night|foggy | 67 |
| night|partly cloudy | 49 |
| daytime|foggy | 48 |
| dawn/dusk|foggy | 15 |
| undefined|rainy | 12 |
| undefined|clear | 2 |
| undefined|snowy | 2 |

## val

- 帧数：10000，框数：185526
- 每图框数：均值 18.6，中位数 17，P90 31，最大 66，无框图 0 帧
- 框面积（px²）：中位数 809，P10 160，P90 12652；小目标 55.4%，中目标 32.2%，大目标 12.5%
- 遮挡比例 47.2%，截断比例 6.8%

| 类别 | 实例数 | 出现帧数 | 遮挡比例 |
|---|---|---|---|
| person | 13262 | 3220 | 58.0% |
| rider | 649 | 515 | 88.3% |
| car | 102506 | 9879 | 67.7% |
| truck | 4245 | 2689 | 65.2% |
| bus | 1597 | 1242 | 66.9% |
| train | 15 | 14 | 86.7% |
| bike | 1007 | 578 | 88.1% |
| motor | 452 | 334 | 74.6% |
| traffic light | 26885 | 5653 | 3.4% |
| traffic sign | 34908 | 8221 | 11.5% |

| timeofday | 帧数 |
|---|---|
| daytime | 5258 |
| night | 3929 |
| dawn/dusk | 778 |
| undefined | 35 |

| weather | 帧数 |
|---|---|
| clear | 5346 |
| overcast | 1239 |
| undefined | 1157 |
| snowy | 769 |
| rainy | 738 |
| partly cloudy | 738 |
| foggy | 13 |

| scene | 帧数 |
|---|---|
| city street | 6112 |
| highway | 2499 |
| residential | 1253 |
| undefined | 53 |
| parking lot | 49 |
| tunnel | 27 |
| gas stations | 7 |

`timeofday | weather` 交叉计数：

| 单元 | 帧数 |
|---|---|
| night|clear | 3274 |
| daytime|clear | 1764 |
| daytime|overcast | 1039 |
| daytime|undefined | 994 |
| daytime|partly cloudy | 638 |
| daytime|snowy | 422 |
| daytime|rainy | 396 |
| dawn/dusk|clear | 307 |
| night|rainy | 286 |
| night|snowy | 273 |
| dawn/dusk|overcast | 182 |
| dawn/dusk|partly cloudy | 95 |
| dawn/dusk|snowy | 74 |
| night|undefined | 66 |
| dawn/dusk|undefined | 64 |
| dawn/dusk|rainy | 55 |
| undefined|undefined | 33 |
| night|overcast | 18 |
| night|foggy | 7 |
| daytime|foggy | 5 |
| night|partly cloudy | 5 |
| dawn/dusk|foggy | 1 |
| undefined|rainy | 1 |
| undefined|clear | 1 |
