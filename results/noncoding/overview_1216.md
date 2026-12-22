# PerturbMAGE 非编码结果 · 1216

| 图 | 评测口径 | 文件 |
|---|---|---|
| 主结果 | 原位点分组划分。同一元件和细胞背景内，各路线使用共同可评位点 | [PNG](main_top1_1216.png) · [PDF](main_top1_1216.pdf) · [TSV](main_top1_1216.tsv) |
| 信号补齐 | H3K27ac 候选，逐划分配对比较同一批位点上的 Before 和 After | [PNG](enhancer_signal_before_after_1216.png) · [PDF](enhancer_signal_before_after_1216.pdf) · [TSV](enhancer_signal_1216.tsv) |
| 展示案例 | 四个事后选取的案例，两列为实测和预测榜单，青绿表示重合 | [PNG](top20_gene_showcase_1216.png) · [PDF](top20_gene_showcase_1216.pdf) · [模型表](top20_case_models_1216.tsv) |

## 主结果

| 元件 | 背景 | 位点数 | Agent | Post | Full | 最近基因 |
|---|---|---:|---:|---:|---:|---:|
| 增强子候选 | K562 | 27 | 14.8% | 37.0% | 33.3% | 33.3% |
| 增强子候选 | WTC11 | 30 | 26.7% | 30.0% | 16.7% | 30.0% |
| 启动子 | K562 | 8 | 62.5% | 0.0% | 50.0% | 62.5% |
| 启动子 | WTC11 | 12 | 41.7% | 8.3% | 41.7% | 41.7% |
| CTCF 候选 | K562 | 16 | 12.5% | 31.3% | 18.8% | 31.3% |
| CTCF 候选 | WTC11 | 24 | 25.0% | 50.0% | 50.0% | 33.3% |

Full 在三个元件中均指 Agent + Post。增强子用原三路线归档分数，按细胞与坐标匹配 H3K27ac 注释筛选。原增强子分支全候选面板还包含其他类别，因此位点数和命中率与之前汇报的全候选面板不同。启动子与 CTCF 候选用各自原划分的区域内评分。横向比较各模型时，以同一组内成绩为准。

## 补齐表观信号

Before 和 After 使用同一种岭回归与训练集基因残差校正。After 复用经过一致性核查的同背景、同坐标表观信号。图展示 H3K27ac 候选子集，原划分 K562 为 36.5% 对 36.5%，WTC11 为 36.1% 对 36.1%。其他五次划分有升有降，逐位点成绩随图附表。

## Top-20 案例

- 增强子用 K562 距离及基因残差校正的变化幅度模型（mag_distance_history）。
- 启动子用 WTC11 距离、表观信号及基因残差校正的变化幅度模型（magnitude）。
- 沉默子用冻结 K562 的 mag_distance_history 做迁移预测。
- CTCF 候选用原划分 Full。

候选总数依次为 27、21、22、23。模型重合数依次为 17、20、19、19，最近基因依次为 16、19、19、17。案例模型按各自归档使用，供展示逐基因结果。榜单重合衡量排序，实验可检测效应另行报告。

绘图入口为 [build_1216.py](build_1216.py)。旧版结果及其他项目限制见 [历史总览](../overview.md) 和 [限制清单](../limitations.md)。

四类案例的命中数同图对照见 [PNG](top20_four_elements_1216.png) 和 [PDF](top20_four_elements_1216.pdf)。

[横向 Top-1 总图](top1_overview_1216.pdf) · [PNG](top1_overview_1216.png) · [数据](top1_overview_1216.tsv)。图中的 Insulator 对应 CTCF 注释候选，Baseline 为最近基因排序。
