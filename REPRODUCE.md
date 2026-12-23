# 复现 FinConserve-RL

仓库提供两种复现方式。**核对现有结果**只需要 CPU，数据已随仓库提供。**重新训练和生成预测**需要自备对应输入、共享存储和 H200。原实验的训练中断与恢复记录见 [实验台账](records/README.md)。以下命令从仓库根目录运行。

## 1. 从匿名评分复算

```bash
# 在解压或克隆得到的仓库根目录中执行
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m scripts.split_ids
python scripts/study.py check
OPENBLAS_NUM_THREADS=1 python scripts/bootstrap.py
python -m scripts.transfer
python scripts/tables.py
python scripts/curve.py
```

分区清单与原始条款见 [DATA.md](DATA.md)。根目录的 [croissant.json](croissant.json) 用相对路径描述两个划分文件与三份完整精度结果表。建议在独立环境中运行以下校验，避免影响论文数值复算依赖。

```bash
python3.12 -m venv artifacts/venv-metadata
artifacts/venv-metadata/bin/python -m pip install mlcroissant==1.1.1
artifacts/venv-metadata/bin/mlcroissant validate --jsonld croissant.json
artifacts/venv-metadata/bin/python scripts/croissant_metadata.py
```

最后一条命令逐个检查文件指纹与所有字段，并读取五个记录集。重新生成描述文件时可追加 `--write`。

不要启用 Python 的 `-O`，部分校验使用断言。输出在 `artifacts/replayed/`。用 `sha256sum -c SHA256SUMS` 可以另外核对已发布文件。

| 脚本 | 输入和检查 |
| --- | --- |
| `study.py check` | 核对 39 个源码文件的发布指纹，从 213 个验证候选重新选出 7 组检查点 |
| `bootstrap.py` | 读取 [匿名评分](results/wharton_pair_scores.parquet)，核对 1,710 行结果和 60 行配对比较，共 8,850 个点估计及其 95% 区间 |
| `python -m scripts.transfer` | 读取 [匿名聚类合计](results/transfer_clusters.csv)，复算 177 个跨域点估计及其区间 |
| `tables.py` | 从已发布的完整精度 CSV、评分文件和 [汇总 JSON](results/figure_data.json) 重建五份分表和九个工作表 |
| `curve.py` | 由已发布的曲线表生成 PDF 与 PNG，使用 Matplotlib 的无界面后端 |

### 统计口径

每个 Wharton 年度对先在 10 个因素上计算平均绝对误差。MAE 取各对均值，Median AE 取各对中位数。两者均以百分点计。Top-2 EM、ACVR、Evidence Row F1 在评分文件中为 0 至 1，在论文 CSV 中以百分数表示。格式失败仍进入分母。

匿名评分包含 342 种阶段、模型与解码组合，每种各有 5,492 对，共 1,878,264 条得分。`company_group` 与 `pair_index` 是用于配对和重采样的局部序号。四个布尔字段标记训练词典未见行名、公司自定义标签、高相消及结构变化。这些切片可交叠。

在每个切片内部按公司有放回抽样 1,000 次，种子 42。保留抽中公司的所有年度对及重复次数，计算第 2.5 与 97.5 百分位数。配对比较共用每次抽样，Median AE 差值为两组中位数相减。IPAC 曲线为逐点区间。Fin-RATE 按公司聚类，TAT-QA 按表 UID 聚类。区间反映评测样本的不确定性，未覆盖多次独立训练的方差。

## 2. 新建独立的实验目录

以下为重新训练路径。使用 Linux、Bash、Git、curl、GNU coreutils、patch、Python 3.12 和支持软链接、硬链接、文件锁及原子改名的共享文件系统。所有节点需看到相同绝对路径。可将 `STORE` 指向专用的大容量共享目录，保留 `runs/实验名` 这两级结构。将 HF 缓存也放在共享区，避免复制权重。

```bash
export STORE="$PWD/artifacts"
export RUN="$STORE/runs/replay"
export HF_HOME="$STORE/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
python3.12 scripts/study.py init "$RUN"
python3.12 scripts/task.py "$RUN" list
```

`init` 只接受新目录。在新目录中区分推理和报告版本，验证各自的文件指纹，并应用 [便携补丁](cloud/portable-validation.patch)。补丁使新跑的实验只从原论文相同步数集合选模，且在没有历史 M2-7B 在线诊断缓存时重新评估候选。它不会把原实验选中的步数强制指定为新实验的最佳步数。

`STORE/data` 保存输入，`STORE/outputs` 保存 CPU 基线，`RUN` 保存加工集、日志、检查点和预测。需要保存多套不同输入或基线时，使用不同的 `STORE`。下面的环境均放在本地被 Git 忽略的 `artifacts` 下，可在不同节点分别安装。

## 3. 构建 PWBM 队列和 CPU 基线

原始加工文件的元数据记录了 pandas 2.3.3 与 PyArrow 24.0.0。GPU 运行环境的 PyArrow 为 21.0.0，应分开安装。B0b 使用 scikit-learn 逻辑回归，未找到其独立版本锁。建议保存实际安装版本和底层数值库信息。

```bash
python3.12 -m venv artifacts/venv-data
source artifacts/venv-data/bin/activate
python -m pip install pandas==2.3.3 pyarrow==24.0.0 numpy scikit-learn
python scripts/assets.py "$RUN" wharton
python -m src.baselines_cpu \
  --train-parquet "$RUN/phase1/verl_etr/ledger_pot_train.parquet" \
  --test-parquet "$RUN/phase1/verl_etr/ledger_pot_test.parquet" \
  --out-json "$STORE/outputs/b0_baselines.json" \
  --out-trace-jsonl "$RUN/phase1/b0-replay-a2/predictions.jsonl"
deactivate
```

脚本优先使用 `$STORE/data/pwbm/etr_published.parquet`，缺失时从 [PWBM 发布地址](https://pwbm-website-data.s3.us-east-1.amazonaws.com/etr/production/etr_published.parquet) 下载。原始 SHA-256 见 [cohort.json](records/cohort.json)。发布地址可能更新，哈希不同需自备原版本。脚本还会核对 [8 个加工文件](records/processed.SHA256SUMS)，包括两类提示各自的训练、验证及测试 Parquet。序列化版本不同也会造成字节校验失败。

过滤要求为合并报表、完整四季度、内部一致、关键数值有限、行名和类别齐全。保留含法定税率锚点及至少两条有效明细的申报。同公司同财年取最后一份合格申报，仅连接相隔一年的财年。CIK 去除首尾空格和前导零后，取 MD5 十六进制前 8 位转整数再模 10，0–6 训练、7 验证、8–9 测试。公司之间严格隔离。

| 分区 | 年度对 | 公司数 |
| --- | ---: | ---: |
| 训练 | 19,695 | 2,362 |
| 验证 | 2,371 | 293 |
| 测试 | 5,492 | 662 |
| 合计 | 27,558 | 3,317 |

## 4. GPU 环境、模型和跨域输入

[运行环境快照](records/runtime.lock) 记录云端 GPU Python 包版本，包括 torch 2.8.0、vLLM 0.11.0、transformers 4.57.6 和 verl 0.6.1。需另行提供兼容 CUDA 12.8 的驱动与系统库。快照反映原运行环境，未在全新 GPU 镜像上重新安装验证。

```bash
python3.12 -m venv artifacts/venv-gpu
source artifacts/venv-gpu/bin/activate
python -m pip install -r records/runtime.lock
git clone --depth 1 --branch v0.6.1 https://github.com/verl-project/verl.git "$RUN/preflight/verl-upstream"
test "$(git -C "$RUN/preflight/verl-upstream" rev-parse HEAD)" = "$(cat records/verl.commit)"
python scripts/assets.py "$RUN" models --sizes 3 7 14 32
python scripts/assets.py "$RUN" external --tickers /path/to/company_tickers.json
python -m unittest discover -s tests -v
```

- [模型清单](records/models.json) 固定 Qwen2.5-Instruct 四个尺寸的仓库和 revision。权重缓存在 HF 目录，脚本把解析出的绝对路径写到 `$RUN/preflight`。训练和评测节点均需访问这些文件。
- 将占位路径替换为自行取得的 [SEC 公司映射](https://www.sec.gov/files/company_tickers.json)。原 SHA-256 为 `e7c4b10f0d1e52e297fa568f45895ae795136bc5424d109a7bd2a5ac775dae9b`。若映射更新，脚本仍要求生成的完整 Fin-RATE 题集与原版本逐字节相同，否则停止。原始问答和公司映射没有随仓库发布。
- [TAT-QA](https://github.com/NExTplusplus/TAT-QA/tree/870accc41953dcde885aabeb963d94aabdc0fbc3) 与 [Fin-RATE](https://huggingface.co/datasets/GGLabYale/Fin-RATE/tree/284b1b4f6cd1e58574f1f1d17c29b35c6aa72cce) 固定在对应 revision。Fin-RATE 使用 LT-QA 多年数字事实任务，143 个候选中 15 个不能唯一映射公司，最终 128 题。`src/finrate_tracking.py` 负责终测，`cloud/report/src/finrate_tracking.py` 提供含正文解析。旧入口 `eval_external_finrate.py` 仅保留给历史脚本。
- 上游输入和模型应按各发布方的访问与使用条款取得。只复算现有表格无需下载这些资源。

## 5. 训练

每个实验臂独立运行。以下命令在已分配的训练节点上执行，入口不会自动申请 GPU。单节点必须可见整机 8 张 H200。两节点任务在两台机器同时执行相同命令，配置相同的 `MASTER_ADDR` 和 `ATTEMPT`，并将 `NODE_RANK` 分别设为 0、1。使用隔离的 Ray 作业环境，主节点使用 6379 端口，结束时会执行 `ray stop`。

| 实验臂 | 每组资源 | 训练方式 |
| --- | --- | --- |
| `b2a`、`b2b`、`b2-single` | 1 × 8 H200 | 7B LoRA，2 轮，秩 32，学习率 2e-4 |
| `b3-7b`、`a1-7b`、`a2-7b`、`m2-7b`、`m2-3b` | 1 × 8 H200 | 自由文本结果奖励、去门控、去相消加权、完整奖励 |
| `m2-14b`、`a2-14b` | 2 × 8 H200 | 分别使用完整奖励和去相消加权 |

```bash
# 单节点示例，每个实验臂单独提交
bash scripts/train.sh "$RUN" b2a
bash scripts/train.sh "$RUN" a2-7b

# 两节点示例，在已设置 MASTER_ADDR、NODE_RANK 的两个节点各执行一次
bash scripts/train.sh "$RUN" m2-14b
```

完成上表全部 10 组后才能复现完整终测。原训练的 M1-7B 已停止，相关代码只保留在历史记录中。32B 仅零样本推理。

RL 每步训练批量 128，单提示 16 条 rollout，学习率 1e-6，训练提示和回复上限分别为 1,536 与 1,024。训练共 350 步，使用 `seq-mean-token-sum-norm` 和 `filter_groups`。最终配置中 `max_num_gen_batches=0` 允许为凑齐有效组持续采样，低方差任务可能非常慢。除去门控消融外，合法但不守恒的账本得分为 `min(0.15, 0.05 + 0.10 × row_cov)`，守恒账本得分为 `0.20 + 0.80 × omega × core_reward`。奖励模式以 `FINCONSERVE_REWARD_MODE` 优先。

新入口沿用末阶段配置，每 10 步保存一次。原实验部分阶段以 50、25 或 1 步间隔保存，也经历过抢占和恢复。历史差异见 [启动清单](records/launches.csv)。重试 RL 时保留检查点，使用新的 `ATTEMPT=a2` 等编号以隔离日志。不要将部分训练与完整实验合并。新训练受采样、分布式执行与恢复顺序影响，数值可能变化。选模和第 250 步对照完成前请保留分片和优化器状态。

## 6. 选模、评测和报告

`python scripts/task.py "$RUN" list` 列出所有 34 项任务及各自所需的 H200 数量。每行在单独的工作节点或隔离容器执行一次。原脚本核对 `nvidia-smi` 可见的实际 GPU 数量。以下为每个阶段的单项示例，应对清单中的其余实验臂分别执行对应命令。

```bash
python scripts/task.py "$RUN" list
# 先完成全部 7 个 select 任务
python scripts/task.py "$RUN" select a2-7b
# 七组选模全部完成后执行一次
python scripts/study.py freeze "$RUN"

# 随后可并行执行 14 个 wharton、6 个 step250、7 个 transfer 任务
python scripts/task.py "$RUN" wharton a2-7b
python scripts/task.py "$RUN" step250 a2-7b
python scripts/task.py "$RUN" transfer a2-7b

# 所有评测完成后执行一次
python scripts/study.py report "$RUN"
```

1. 每个候选在完整 2,371 对验证集上贪心生成，最多 2,048 个 token。依次按 Top-2 命中数降序、守恒违规数升序、步数升序选模。在线训练验证有 1 对超出提示上限，未用该 2,370 对的在线得分选模。
2. `freeze` 校验导出模型和候选清单并锁定七组选模指纹。每个终测任务读取锁，失败续接使用 `--attempt a2` 等新编号。
3. Wharton 贪心解码温度为 0。五个扩展组另外以温度 0.7、top-p 0.95、种子 42 生成 32 条样本，共用每个 N 的前缀。所有 Wharton 解码的生成上限统一为 2,048。跨域题集、解码和评分分别见 [TAT-QA](src/eval_external_tatqa.py) 和 [Fin-RATE](src/finrate_tracking.py)。
4. `report` 使用已核对题目指纹的 B2a 结果作为 TAT-QA 队列参照，调用 [原报告程序](cloud/operations/scripts/full350_report.py)。输出在 `$RUN/final-eval-full350-a2/`，包含本地原始案例。请将原始日志、报告和模型保留在实验存储区。

可从新运行提取训练记录与评分，用于独立分析。

```bash
python scripts/training_history.py "$RUN" "$RUN/derived"
python scripts/export_scores.py "$RUN" "$RUN/derived"
python -m scripts.transfer --from-run "$RUN" --output "$RUN/derived/transfer_clusters.csv"
python -m scripts.split_ids --run "$RUN"
```

第 1 节的验证脚本始终以仓库发布的冻结结果为比较基准。新实验的输出与已发布表格分开保存。发布前已对原终测日志执行报告重建，未删节 Markdown 和 JSON 均与原件的 SHA-256 一致。公开文件去掉了案例及内部定位信息，具体差异见 [实验台账](records/README.md)。
