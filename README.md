# FinConserve-RL

## Reproducing Tables 3–7

[Code license (MIT)](LICENSE) · [Derived data license (CC BY 4.0)](LICENSE-DATA.txt) · [Sources and construction](DATA.md) · [Croissant metadata](croissant.json) · [Wharton splits](splits/wharton.csv) · [Transfer cohorts](splits/transfer.csv)

We use the Penn Wharton Budget Model's Corporate Effective Tax Rates release 0.1.0. We screen for consolidated, internally consistent four-quarter filings with complete reconciliations, select one filing per company-year, then pair consecutive years. The deterministic company split assigns 19,695 pairs to training, 2,371 to validation and 5,492 to testing. Evaluation also covers the Fin-RATE LT-QA numeric subset and TAT-QA arithmetic questions. [DATA.md](DATA.md) documents the upstream terms, hashed membership keys and construction steps. This repository excludes raw filings, source questions and model weights.

From the extracted repository root, run the following CPU-only commands. They validate the company split and checkpoint ranking, recompute estimates and 95% confidence intervals from the released scores, rebuild the paper tables and check all seven CSV outputs. The workbook and plots are written to `artifacts/replayed/`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/reproduce_tables.py
```

Use the table topic and column names to select the corresponding output across manuscript revisions.

| Analysis | Full-precision results | Selection and interpretation |
| --- | --- | --- |
| Main attribution and model size | [main.csv](results/main.csv) | 16 deterministic or greedy rows. Compare M2 at 3B, 7B and 14B with both zero-shot 32B formats. `rl_step` denotes the validation selection. |
| Ablations and paired comparisons | [paired.csv](results/paired.csv), [step250.csv](results/step250.csv) | Filter `scope=overall` for paired differences. The six fixed-step controls are separate. M1 stopped early and has no full-budget result. |
| Diagnostic slices | [diagnostic_slices.csv](results/diagnostic_slices.csv) | 16 arms × four potentially overlapping conditions. Denominators are provided for each slice. |
| Test-time scaling | [ipac_vs_vote.csv](results/ipac_vs_vote.csv) | Filter by `arm`, `scope` and `method`. Sort `N` numerically from 1 through 32. The first sampled response differs from greedy decoding. |
| Zero-shot transfer | [transfer.csv](results/transfer.csv) | Filter `subset=overall` and leave `subtract` empty for single-model estimates. Use `arithmetic` for TAT-QA and `including_prose` with `all_target_facts` for the primary Fin-RATE result. Strict extraction is separate. |

The [full Wharton file](results/wharton.csv) includes the main estimates, every sampling budget, all slices and the step-250 controls. The bootstrap uses 1,000 draws of whole clusters with seed 42. The cluster is an issuer for Wharton and Fin-RATE and a table for TAT-QA. The [reproduction guide](REPRODUCE.md) covers input checksums, fresh training, frozen validation selection, inference and metadata validation.

## 项目与实验结果

**公司有效税率为什么会在两年间变化？** 给定同一公司连续两年的税率调节表，模型为每一行分配经济类别。Ledger-PoT 将金额计算交给 Python，用原始精度汇总 10 类贡献，检查每行是否恰好出现一次、贡献之和是否与税率变化一致，再找出最主要的两个驱动因素。

[复现指南](REPRODUCE.md) · [完整终测报告](results/FINAL_RESULTS_REPORT.md) · [论文工作簿](results/FinConserve-RL_paper.xlsx) · [离线网页](results/FINCONSERVE_RESULTS.html) · [实验记录](records/README.md)

本仓库收录 2026 年 12 月 1 日至 7 日的云端实验，以及 12 月 16 日从冻结评测日志补算的 Median AE、置信区间和作图数据。网页下载后可在本地打开。论文用数以 [完整精度表](results/wharton.csv) 和 [跨域表](results/transfer.csv) 为准。

## 主要发现

- 在 662 家公司的 5,492 个留出年度对上，双期账本 SFT **B2a** 的 Top-2 EM 点估计最高，为 **78.75%**。A2-7B 为 **78.08%**。二者按 A2 减 B2a 的配对差值为 −0.67 个百分点，95% 区间为 [−1.76, 0.32]，未显示 A2 优于 B2a。
- 与自由文本 RL 基线 B3-7B 相比，A2-7B 的 Top-2 EM 提高 **4.90** 个百分点，配对 95% 区间为 [3.89, 5.97]。守恒违规率从 28.55% 降至 0.04%。该比较同时改变输出形式和奖励设计。
- 7 组 RL 均完成 350 步。M1-7B 另行提前停止，最后一次续训至 172 步，保留 170 步检查点，未纳入等预算比较。详见 [训练终态](records/training.json) 和 [配对结果](results/paired.csv)。

## Wharton 留出集

下表给出确定性基线和贪心解码结果。RL 步数为验证集选出的检查点。Top-2 EM 要求类别、次序和方向全部正确，ACVR 为守恒违规率，MAE 为 10 类贡献绝对误差的均值，单位为百分点。各项指标的 95% 区间、Median AE 与确切命中数见 [主表](results/main.csv)。

| 模型或方法 | RL 步数 | Top-2 EM ↑ % [95% CI] | MAE ↓ | ACVR ↓ % | 证据行 F1 ↑ % |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0a 词典 | — | 45.54 [43.27, 47.96] | 8.32 | 0.00 | 76.18 |
| B0b TF-IDF | — | 74.53 [72.50, 76.64] | 3.15 | 0.00 | 89.59 |
| Base-7B CoT | — | 0.29 [0.09, 0.54] | 16.43 | 95.63 | 53.08 |
| Base-7B Ledger-PoT | — | 37.45 [35.63, 39.45] | 11.31 | 12.78 | 75.34 |
| B1-32B CoT | — | 37.82 [35.93, 39.84] | 8.92 | 66.08 | 52.57 |
| B1-32B Ledger-PoT | — | 48.38 [46.38, 50.53] | 7.29 | 0.36 | 81.36 |
| B2_single 单期 SFT | — | 75.00 [72.81, 77.13] | 2.97 | 0.00 | 89.88 |
| B2a 双期 SFT | — | **78.75 [76.93, 80.60]** | 1.84 | 0.02 | 91.53 |
| B2b 加权双期 SFT | — | 77.26 [75.37, 79.18] | 2.53 | 0.02 | 90.69 |
| B3-7B 自由文本 RL | 280 | 73.18 [71.26, 75.12] | 3.69 | 28.55 | 52.02 |
| A1-7B 去守恒门控 | 280 | 77.79 [75.80, 79.67] | 1.75 | 0.15 | 91.15 |
| A2-7B 去相消加权 | 240 | 78.08 [76.14, 79.99] | 1.79 | 0.04 | 91.19 |
| M2-3B 完整奖励 | 320 | 76.58 [74.66, 78.46] | 2.14 | 0.00 | 90.51 |
| M2-7B 完整奖励 | 180 | 77.68 [75.65, 79.51] | 3.08 | 0.02 | 90.93 |
| M2-14B 完整奖励 | 270 | 77.79 [75.78, 79.71] | 3.03 | 0.02 | 91.24 |
| A2-14B 去相消加权 | 350 | 78.57 [76.60, 80.48] | 1.84 | 0.00 | 91.58 |

A2-7B 的重点报告顺序来自较早的第 250 步观察。各 RL 组在冻结验证集上分别选模。第 250 步对照与最终选模结果使用相同留出集，解读时应考虑此前已观察该集合。

## 测试时扩展与跨域

![五组模型在 N 从 1 到 32 时的 IPAC 与多数投票 Top-2 EM 曲线](results/preview.png)

五组各为每对生成 32 条样本，按相同前缀比较两个聚合方法。N=1 表示第一条随机样本，贪心解码单列。各子图纵轴范围不同，区间为逐点区间。[PDF](results/IPAC_Top2_EM.pdf) · [全量曲线](results/ipac_vs_vote.csv) · [四个诊断切片](results/diagnostic_slices.csv) · [第 250 步](results/step250.csv) · [SFT 汇总](results/SFT_RESULTS.csv)

跨域零样本测试覆盖 TAT-QA 算术子集的 699 题、276 张表，以及 Fin-RATE LT-QA 跨年数字事实子集的 128 题、29 家公司。[跨域分项与配对结果](results/transfer.csv) 分列严格结构解析和含正文解析的结果。这里的 Fin-RATE 指标仅适用于该子集。

## 仅用 CPU 复核论文数字

以下命令在仓库根目录执行，无需原始数据、模型或 GPU。脚本读取已发布的匿名评分，将复算结果写入 `artifacts/replayed/`。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/study.py check
OPENBLAS_NUM_THREADS=1 python scripts/bootstrap.py
python -m scripts.transfer
python scripts/tables.py
python scripts/curve.py
```

## 代码和数据边界

- [src](src) 包含数据构建、提示、账本执行、奖励、SFT 和推理代码。[scripts](scripts) 提供训练入口、选模、评测及 CPU 复算工具。[cloud](cloud) 保留按运行阶段区分的云端脚本。
- [records](records) 提供源码指纹、模型版本、训练曲线、验证集选模记录和任务配置。[results](results) 提供终测汇总、匿名逐对评分与跨域聚类统计。
- 仓库不提供模型权重、适配器、训练检查点、原始数据、逐题生成文本或平台访问配置。匿名评分支持统计复核。从头训练及重新生成预测需要另行取得相应输入，参见 [复现指南](REPRODUCE.md)。
