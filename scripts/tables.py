import csv
import json
from pathlib import Path

import pyarrow.parquet as pq
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

final = Path(__file__).resolve().parents[1] / "results"
folder = final.parent / "artifacts/replayed"
folder.mkdir(parents=True, exist_ok=True)
fig = json.loads((final / "figure_data.json").read_bytes())
f = pq.ParquetFile(final / "wharton_pair_scores.parquet")
labels = {
    "B0a_Exact_Lexicon": "B0a Lexicon",
    "B0b_CharWord_TFIDF_Linear": "B0b TF-IDF",
    "base-7b": "Base-7B CoT",
    "base-7b-ledger": "Base-7B Ledger-PoT",
    "b1-32b-cot": "B1-32B CoT",
    "b1-32b-ledger": "B1-32B Ledger-PoT",
    "b2-single": "B2_single",
    "b2a": "B2a",
    "b2b": "B2b",
}


def label(k):
    return labels.get(k, k.upper())


order = [*labels, "b3-7b", "a1-7b", "a2-7b", "m2-3b", "m2-7b", "m2-14b", "a2-14b"]
scopes = {
    "overall": "总体",
    "unseen_lexicon": "未见行名",
    "custom_tag": "自定义标签",
    "high_cancellation": "高相消",
    "structure_shift": "结构变化",
}


def read(name):
    with (final / name).open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def write(name, rows):
    with (folder / name).open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


stats = read("wharton.csv")
paired = read("paired.csv")
count = {}
for i in range(f.num_row_groups):
    a = f.read_row_group(i, columns=["stage", "arm", "method", "mae_pp", "top2_em"])
    if a["stage"][0].as_py() == "main" and a["method"][0].as_py() in ["greedy", "deterministic"]:
        count[a["arm"][0].as_py()] = (
            int(a["top2_em"].to_numpy().sum()),
            int((a["mae_pp"].to_numpy() == 0).sum()),
        )
primary = [r for r in stats if r["stage"] == "main" and r["method"] in ("greedy", "deterministic")]
primary.sort(key=lambda r: (list(scopes).index(r["scope"]), order.index(r["arm"])))
main = [
    dict(r, top2_hits=count[r["arm"]][0], zero_error_pairs=count[r["arm"]][1])
    for r in primary
    if r["scope"] == "overall"
]
sliced = [r for r in primary if r["scope"] != "overall"]
curves = [r for r in stats if r["method"] in ("ipac", "majority")]
curves.sort(key=lambda r: (list(scopes).index(r["scope"]), r["arm"], int(r["N"]), r["method"]))
step = [r for r in stats if r["stage"] == "step250"]
assert (len(main), len(sliced), len(curves), len(step)) == (16, 64, 1600, 30)
write("main.csv", main)
write("diagnostic_slices.csv", sliced)
write("ipac_vs_vote.csv", curves)
write("step250.csv", step)
transfer = []


def add(dataset, protocol, subset, n, cluster, clusters, arm, metric, base, values):
    transfer.append(
        {
            "dataset": dataset,
            "protocol": protocol,
            "subset": subset,
            "questions": n,
            "cluster": cluster,
            "clusters": clusters,
            "arm": arm,
            "metric": metric,
            "subtract": base,
            "unit": "pp" if base else "%",
            "point": values["mean"] * 100,
            "lo95": values["ci95"][0] * 100,
            "hi95": values["ci95"][1] * 100,
        }
    )


for arm, record in fig["tatqa"].items():
    for base, v in [("", record), *record["paired"].items()]:
        add("TAT-QA", "arithmetic", "overall", 699, "table UID", 276, arm, "accuracy", base, v)
fin = fig["finrate"]
prose = fin["including_prose"]
for protocol, subset, source in [
    ("including_prose", "overall", prose),
    ("strict", "overall", fin),
    *(("including_prose", key, value) for key, value in prose["by_wharton_train_cik"].items()),
]:
    for col, base in [("metrics", ""), ("paired_vs_base_7b", "base-7b")]:
        for arm, results in source[col].items():
            for metric, v in results.get("metrics", results).items():
                add(
                    "Fin-RATE",
                    protocol,
                    subset,
                    source.get("questions", 128),
                    "CIK",
                    source.get("companies", 29),
                    arm,
                    metric,
                    base,
                    v,
                )
write("transfer.csv", transfer)

wb = Workbook()
wb.remove(wb.active)
dark = "122C40"
teal = "07685F"
pale = "E7F5F1"
fields = ["top2_em_pct", "mae_pp", "median_ae_pp", "acvr_pct", "evidence_f1_pct"]
titles = ["Top-2 EM ↑ (%)", "MAE ↓ (pp)", "Median AE ↓ (pp)", "ACVR ↓ (%)", "Evidence Row F1 ↑ (%)"]


def metric(r, col):
    digits = 4 if col in ("mae_pp", "median_ae_pp") else 2
    v, l, h = (float(r[col + s]) for s in ("", "_lo95", "_hi95"))
    return f"{v:.{digits}f}  [{l:.{digits}f}, {h:.{digits}f}]"


def sheet(name, title, note, header, widths, rows, freeze="B5", numformat=None):
    ws = wb.create_sheet(name)
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 85
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.print_title_rows = "1:4"
    ws.sheet_properties.tabColor = (
        teal if name in ("主结果", "诊断切片", "IPAC 总体", "跨域终测") else "54839C"
    )
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    for idx, txt, bg, fg, sz in [(1, title, dark, "FFFFFF", 15), (2, note, "E7EFF4", dark, 10)]:
        ws.merge_cells(start_row=idx, end_row=idx, start_column=1, end_column=len(header))
        cell = ws.cell(idx, 1, txt)
        cell.fill = PatternFill("solid", fgColor=bg)
        cell.font = Font(name="Calibri", size=sz, bold=idx == 1, color=fg)
        cell.alignment = Alignment(vertical="center", indent=1, wrap_text=True)
        ws.row_dimensions[idx].height = 33 if idx == 1 else 35
    ws.row_dimensions[3].height = 5
    for i, row in enumerate([header, *rows], 4):
        assert len(row) == len(header)
        highlight = row[0] in ["Base-7B CoT", "Base-7B Ledger-PoT"] and name == "主结果"
        for j, value in enumerate(row, 1):
            cell = ws.cell(i, j, value)
            cell.font = Font(
                name="Calibri",
                size=10 if i == 4 else 11,
                bold=(i == 4 or j == 1 or highlight),
                color="FFFFFF" if i == 4 else (teal if highlight or j == 1 else dark),
            )
            cell.fill = PatternFill(
                "solid",
                fgColor=teal if i == 4 else pale if highlight else "F2F6F9" if i % 2 == 0 else "FFFFFF",
            )
            cell.alignment = Alignment(
                vertical="center",
                horizontal="left" if j == 1 or name == "指标说明" else "center",
                indent=1 if j == 1 else 0,
                wrap_text=name == "指标说明",
            )
            if i > 4 and numformat and j in numformat:
                cell.number_format = numformat[j]
        ws.row_dimensions[i].height = 28 if i == 4 else (40 if name == "指标说明" else 22)
    ws.auto_filter.ref = f"A4:{get_column_letter(len(header))}{len(rows) + 4}"
    ws.freeze_panes = freeze


def formatted(row):
    return [metric(row, c) for c in fields]


def step_no(r):
    return int(r["rl_step"]) if r["rl_step"] else "—"


sheet(
    "主结果",
    "FinConserve-RL   /   Wharton 留出集主结果",
    "5,492 对 · 662 家公司 · 每格为点估计 [95% CI]。B0 为确定性聚合，其余为 Greedy。RL 列为验证集选中的检查点。零误差指 10 个因素的预测均与真值一致。",
    ["模型", "RL 步数", *titles, "Top-2 命中数", "零误差对数"],
    [25, 12, 25, 29, 29, 25, 27, 16, 16],
    [[label(r["arm"]), step_no(r), *formatted(r), r["top2_hits"], r["zero_error_pairs"]] for r in main],
)


def by_slice(r):
    return [label(r["arm"]), scopes[r["scope"]], int(r["pairs"]), int(r["companies"]), *formatted(r)]


for name, text, rows in [
    (
        "诊断切片",
        "四个诊断切片可重叠。每个切片按其实际公司集合独立进行 1,000 次 CIK 聚类重采样。",
        sliced,
    ),
    ("第250步", "固定第 250 步的独立对照。主结果使用验证集选出的检查点。", step),
]:
    sheet(
        name,
        "Wharton   /   " + name,
        text,
        ["模型", "切片", "年度对", "公司数", *titles],
        [25, 18, 11, 11, 25, 29, 29, 25, 27],
        [by_slice(r) for r in rows],
        "C5",
    )
for name, allset in [("IPAC 总体", True), ("IPAC 切片", False)]:
    sheet(
        name,
        "测试时扩展   /   " + name,
        "每个 N 使用同一组 32 条采样轨迹的前 N 条。N=1 表示首条随机采样。Majority 为朴素多数投票。每格为点估计 [95% CI]。",
        ["模型", "切片", "N", "方法", *titles],
        [17, 18, 7, 14, 25, 29, 29, 25, 27],
        [
            [
                label(r["arm"]),
                scopes[r["scope"]],
                int(r["N"]),
                r["method"].upper() if r["method"] == "ipac" else "Majority",
                *formatted(r),
            ]
            for r in curves
            if (r["scope"] == "overall") == allset
        ],
        "E5",
    )
sheet(
    "配对差值",
    "Wharton   /   配对比较",
    "每列均为前项减后项，单位为百分点。Median AE 为两组中位数之差，同一次重采样复用相同的公司及重复次数。",
    ["比较", "切片", *[x.split(" ↑")[0].split(" ↓")[0] for x in titles]],
    [43, 18, 27, 30, 30, 27, 27],
    [[r["comparison"], scopes[r["scope"]], *formatted(r)] for r in paired],
    "C5",
)
sheet(
    "跨域终测",
    "零样本迁移   /   TAT-QA 与 Fin-RATE",
    "TAT-QA 按表 UID 聚类。Fin-RATE 按公司 CIK 聚类，取正文口径 including_prose 的全目标命中。跨域完整分项及配对差值见 transfer.csv。",
    [
        "模型",
        "TAT-QA 准确率 (%)",
        "相对 Base (pp)",
        "相对 B2a (pp)",
        "Fin-RATE 命中 (%)",
        "相对 Base (pp)",
    ],
    [24, 26, 26, 26, 27, 27],
    [
        [
            label(arm),
            *[
                f"{100 * v['mean']:.2f}  [{100 * v['ci95'][0]:.2f}, {100 * v['ci95'][1]:.2f}]"
                if v
                else "基准"
                for v in [
                    record,
                    record["paired"]["base-7b"],
                    record["paired"]["b2a"],
                    prose["metrics"][arm]["all_target_facts"],
                    prose["paired_vs_base_7b"].get(arm, {}).get("all_target_facts"),
                ]
            ],
        ]
        for arm, record in fig["tatqa"].items()
    ],
)
sheet(
    "曲线数值",
    "总体曲线   /   作图数值",
    "百分数按 0 至 100 表示，误差单位为百分点。完整精度和分切片数值见 ipac_vs_vote.csv。",
    ["模型", "N", "方法", *[s for t in titles for s in [t, "95% 下界", "95% 上界"]]],
    [16, 8, 14, *[w for t in titles for w in [26, 15, 15]]],
    [
        [
            label(r["arm"]),
            int(r["N"]),
            r["method"],
            *[float(r[c + s]) for c in fields for s in ("", "_lo95", "_hi95")],
        ]
        for r in curves
        if r["scope"] == "overall"
    ],
    "D5",
    {i: "0.0000" for i in range(4, 19)},
)
notes = [
    (
        "评测来源",
        "2026-12-07 终测 final-eval-full350-a2，Wharton 统一 2,048-token 生成上限。主表覆盖 16 组，另含 6 组第 250 步对照。M1 提前结束，缺少等预算终测。",
    ),
    (
        "Base-7B",
        "CoT 使用自由文本归因，Ledger-PoT 使用结构化账本。两组分别对应 base-7b 和 base-7b-ledger。",
    ),
    ("Top-2 EM", "两个主要驱动的类别、顺序和正负方向都正确算命中。分母包含格式失败样本。"),
    (
        "MAE 与 Median AE",
        "先在每个公司相邻年度对上，求 10 个因素预测值与真值之差的绝对值均值。MAE 取各对均值，Median AE 取各对中位数，单位均为百分点。Median AE 为本次补算。",
    ),
    (
        "ACVR 与证据 F1",
        "ACVR 是守恒约束违规比例。Evidence Row F1 衡量预测证据行与真实证据行的匹配程度。",
    ),
    (
        "Bootstrap",
        "对各切片内的公司 CIK 有放回重采样 1,000 次，保留抽中公司的全部年度对及重复次数。随机种子为 42。按 2.5 与 97.5 百分位数报告 95% 区间。曲线按 N 分别计算点态区间。",
    ),
    ("未见行名", "unseen_lexicon，至少有一个标准化行名未出现在训练词典中。"),
    ("自定义标签", "custom_tag，含至少一行公司自定义扩展标签。"),
    ("高相消", "high_cancellation，相消指数 κ ≥ 3。"),
    ("结构变化", "structure_shift，两年行数相差至少 3 行，或两年行名集合的 Jaccard 相似度低于 0.5。"),
    (
        "IPAC",
        "A2-7B、M2-3B、M2-7B、M2-14B 和 B3-7B 各有 32 条采样。B3 对自由文本向量检查数值守恒，账本模型还检查行覆盖。",
    ),
    (
        "数值精度",
        "主结果的误差展示 4 位小数，百分数展示 2 位。CSV 保留完整数值。逐样本分数文件中的 Top-2、ACVR 与 F1 采用 0 至 1 的原始比例。",
    ),
]
sheet(
    "指标说明",
    "统计口径与数据来源",
    "2026-12-16 根据冻结终测日志导出。wharton_pair_scores.parquet 保存逐样本得分，bootstrap.py 可用这份数据与 figure_data.json 复算。",
    ["项目", "定义"],
    [26, 115],
    notes,
)
path = folder / "FinConserve-RL_paper.xlsx"
wb.save(path)
check = load_workbook(path, read_only=True)
print([(s.title, s.max_row - 4) for s in check])
print("transfer rows", len(transfer))
check.close()
