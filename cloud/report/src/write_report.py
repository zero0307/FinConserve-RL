"""Build final FinConserve tables only after all expected result artifacts exist."""
import argparse
import json
from pathlib import Path

CORE_MODELS = ("b1-32b-cot", "b1-32b-ledger", "b2a", "b2b", "b2-single",
               "b3-7b", "m1-7b", "m2-3b", "m2-7b", "m2-14b", "a1-7b", "a2-7b", "base-7b")
FINRATE = ("base-7b", "b2a", "b3-7b", "m2-3b", "m2-7b", "m2-14b")
EVAL_FILES = ("m2-7b", "m2-3b", "m2-14b", "m1-7b", "a1-7b")


def load(path):
    return json.loads(path.read_bytes())


def triple(metric, percent=False):
    scale = 100 if percent else 1
    low, high = metric["ci95"]
    return f"{scale * metric['mean']:.3f} [{scale * low:.3f}, {scale * high:.3f}]"


def metric_row(model, subset, result):
    metrics = result["metrics"]
    fields = [model, subset, str(result["pairs"]), str(result["companies"])]
    for name in ("top2_em", "mae_pp", "acvr", "evidence_f1"):
        fields.append(triple(metrics[name], percent=name != "mae_pp") if metrics else "—")
    return "| " + " | ".join(fields) + " |"


def fetch_example(path, pair_id=None):
    best = None
    with path.open() as source:
        for line in source:
            if pair_id is not None and f'"pair_id": "{pair_id}"' not in line:
                continue
            item = json.loads(line)
            if pair_id is not None:
                return item
            if best is None or (item["kappa"], item["pair_id"]) > (best["kappa"], best["pair_id"]):
                best = item
    return best


def audited_sections(audit):
    lines = ["", "## 配对对照与消融", "",
             "所有差值均为前者减后者。Top-2 EM、ACVR 和证据 F1 用百分点，MAE 用 pp。", "",
             "| 对比 | 切片 | Top-2 EM | MAE | ACVR | 证据 F1 |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for label, scopes in audit["paired_deltas"].items():
        for scope, result in scopes.items():
            metrics = result["metrics"]
            fields = [triple(metrics[name], percent=name != "mae_pp")
                      for name in ("top2_em", "mae_pp", "acvr", "evidence_f1")]
            lines.append("| " + " | ".join([label, scope, *fields]) + " |")
    cases = audit["qualitative_audit"]
    lines.extend(["", "## 典型案例", "", f"高相消切片有 {cases['high_cancellation_contrast_count']:,} 对"
                  "同时满足两模型命中 Top-2、B3 违规、M2 守恒。"])
    for pair, case in cases["cases"].items():
        lines.extend(["", f"### {pair}", "",
                      f"Wharton 公布的调整项同比变动为 {case['headline_delta_pp']:+.6f} pp，"
                      f"相消指数为 {case['kappa']:.3f}。", ""])
        reference = sorted(case["reference_factors_pp"].items(), key=lambda factor: (-abs(factor[1]), factor[0]))[:2]
        lines.append("- 参考前两项为 " + "、".join(f"{name} {delta:+.6f} pp" for name, delta in reference) + "。")
        for model, prediction in case["predictions"].items():
            scores = prediction["scores"]
            lines.append(f"- {model} 的原精度汇总为 {prediction['factor_sum_pp']:+.6f} pp，"
                         f"绝对守恒差 {prediction['headline_error_pp']:.6f} pp，"
                         f"Top-2 EM {scores['top2_em']:.0%}，ACVR {scores['acvr']:.0%}。")
    lines.extend(["", "逐行账本、参考证据和原始模型输出见 `figure_data.json` 中的 `audit.qualitative_audit`。"])
    return lines


def finrate_company_rows(tracking):
    lines = ["", "按 SEC CIK 是否出现在冻结的 Wharton 训练集分层。下表使用 JSON 与正文重计。", "",
             "| 公司分层 | 模型 | 题数 | 公司 | 全部目标事实命中 (%) | 相对 Base 7B（百分点） |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    strata = tracking["including_prose"]["by_wharton_train_cik"]
    for key, label in (("seen_wharton_train", "Wharton 训练已见"), ("unseen_wharton_train", "Wharton 训练未见")):
        group = strata[key]
        for model, stats in group["metrics"].items():
            delta = group["paired_vs_base_7b"].get(model)
            difference = triple(delta["all_target_facts"], percent=True) if delta else "—"
            lines.append(f"| {label} | {model} | {group['questions']} | {group['companies']} | "
                         f"{triple(stats['all_target_facts'], percent=True)} | {difference} |")
    return lines


def main(run, final, audit_path=None):
    cohort = load(run / "phase1/verl_etr/cohort.json")
    results = {model: load(run / f"eval/{model}.json") for model in CORE_MODELS}
    b0 = load(run / "phase1/b0_cluster_ci.json")
    external = {model: load(run / f"eval/finrate-{model}.json") for model in FINRATE}
    tatqa = {model: load(run / f"eval/tatqa-{model}.json") for model in FINRATE}
    audit = load(audit_path) if audit_path else None
    full_ipac = {}
    if audit is not None:
        if audit["missing_eval_files"]:
            raise ValueError("Cannot publish unverified evaluation coverage")
        expected_methods = {f"{method}_{n}" for method in ("majority", "ipac") for n in range(1, 33)}
        for model in EVAL_FILES:
            full_ipac[model] = load(run / f"eval/ipac-full/{model}.json")
            if set(full_ipac[model]) != expected_methods:
                raise ValueError(f"Incomplete N=1 through 32 curve for {model}")
            if any(full_ipac[model][key] != outcome for key, outcome in results[model].items() if key != "greedy"):
                raise ValueError(f"Replayed curve disagrees with the recorded evaluations for {model}")
    table = "| 模型 | 切片 | 年度对 | 公司 | Top-2 EM (%) | MAE (pp) | ACVR (%) | 证据 F1 (%) |"
    separator = "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines = [
        "# FinConserve-RL 最终结果", "",
        f"使用 Wharton 固定快照，共 {cohort['pairs']:,} 对、{cohort['companies']:,} 家公司。",
        "区间为 1,000 次 CIK 聚类 Bootstrap 的 95% 百分位区间。四类诊断切片可以重叠。", "",
        "## 未见公司与诊断切片", "", table, separator,
    ]
    for model, scores in {**b0, **{m: v["greedy"] for m, v in results.items()}}.items():
        lines.extend(metric_row(model, subset, result) for subset, result in scores.items())
    lines.extend(["", "## IPAC 测试时扩展", "", table, separator])
    for model in EVAL_FILES:
        for count in (1, 2, 4, 8, 16, 32):
            for method in ("majority", "ipac"):
                key = f"{method}_{count}"
                lines.append(metric_row(model, key, results[model][key]["overall"]))
    if full_ipac:
        lines.extend(["", "每个整数 N=1 至 32 的结果、四个诊断切片和区间见 `figure_data.json` 中的 `ipac_full`。"])
    lines += ["", "## Fin-RATE 零样本迁移", "",
              "| 模型 | 样本 | 公司 | 数值准确率 (%) |", "| --- | ---: | ---: | ---: |"]
    for model, value in external.items():
        if value["bootstrap_cluster"] != "SEC CIK":
            raise ValueError("Fin-RATE results are missing CIK clustering")
        lines.append(f"| {model} | {value['scored']} | {value['clusters']} | "
                     f"{triple({'mean': value['accuracy'], 'ci95': value['ci95']}, percent=True)} |")
    if audit and "finrate_tracking" in audit:
        tracking = audit["finrate_tracking"]
        lines += ["", "## Fin-RATE 跨期定量事实", "",
                  f"使用官方 LT-QA 的 {tracking['questions']} 道定量题、{tracking['companies']} 家公司。"
                  "参考为公开要点中的年份、金额或比率、单位与不等号。证据按问题本身检索，"
                  "区间按 SEC CIK 重采样 1,000 次。正文重计把明确标注年份的文字和表格数值纳入。", "",
                  "| 模型 | 提取口径 | 事实召回 (%) | 全部目标事实命中 (%) | 目标事实精度 (%) |",
                  "| --- | --- | ---: | ---: | ---: |"]
        for model, structured in tracking["metrics"].items():
            for label, stats in (("JSON", structured["metrics"]),
                                 ("JSON 与正文", tracking["including_prose"]["metrics"][model])):
                values = [triple(stats[field], percent=True)
                          for field in ("recall", "all_target_facts", "target_precision")]
                lines.append("| " + " | ".join([model, label, *values]) + " |")
        lines.extend(finrate_company_rows(tracking))
    lines += ["", "## TAT-QA 算术子集", "",
              "TAT-QA 测试集无公司 CIK，区间按披露表 UID 聚类。", "",
              "| 模型 | 题数 | 数值与单位准确率 (%) |", "| --- | ---: | ---: |"]
    for model, value in tatqa.items():
        lines.append(f"| {model} | {value['scored']} | "
                     f"{triple({'mean': value['accuracy'], 'ci95': value['ci95']}, percent=True)} |")
    if audit is not None:
        lines.extend(audited_sections(audit))
    else:
        lines += ["", "## 典型案例", ""]
        m2_path = run / "eval/m2-7b.predictions.jsonl"
        b3_path = run / "eval/b3-7b.predictions.jsonl"
        extreme = fetch_example(m2_path)
        apple = fetch_example(m2_path, "320193_2024_2025")
        for item in (apple, extreme):
            if item is None:
                continue
            other = fetch_example(b3_path, item["pair_id"])
            lines.append(f"- {item['pair_id']}，相消指数 {item['kappa']:.3f}，"
                         f"调整项同比总变动 {item['headline_delta_pp']:.4f} pp。")
            for name, fields in (("Wharton 参考", item["gt_factor_deltas"]),
                                 ("M2", item["greedy_factor_deltas"]), ("B3", other["greedy_factor_deltas"])):
                top = sorted(fields.items(), key=lambda entry: (-abs(entry[1]), entry[0]))[:2]
                lines.append(f"  - {name}前两项 " + "、".join(f"{category} {value:+.4f} pp" for category, value in top))
    lines += ["", "尺度数据和各实验臂的预测原件见本批次 `figure_data.json` 和 `eval/`。", ""]
    if final.exists() and not final.is_symlink():
        raise FileExistsError(final)
    figures = {"cohort": cohort, "baselines": b0, "main": results, "finrate": external, "tatqa": tatqa}
    if audit is not None:
        figures.update(ipac_full=full_ipac, audit=audit)
    for name, content in (("figure_data.json", json.dumps(figures, indent=2, allow_nan=False) + "\n"),
                          ("FINAL_RESULTS_REPORT.md", "\n".join(lines))):
        path = run / name
        tmp = path.with_suffix(path.suffix + ".new")
        with tmp.open("x") as stream:
            stream.write(content)
        tmp.replace(path)
    output = run / "FINAL_RESULTS_REPORT.md"
    tmp = final.with_name(final.name + ".new")
    tmp.symlink_to(output)
    tmp.replace(final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    directory = args.run.resolve()
    main(directory, directory.parents[1] / "outputs/FINAL_RESULTS_REPORT.md", args.audit)
