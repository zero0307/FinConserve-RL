"""Audit and publish the complete 350-step study and the frozen 250-step control."""

from collections import Counter
import json
import math
from pathlib import Path
import sys

import cloud_best_validation as validation
from full350_eval_task import ARMS, BASELINES, FINAL, SCALING, TRANSFERS, verified_gate
from study_arms import ORIGINAL


SAMPLES = (1, 2, 4, 8, 16, 32)
METHODS = ("greedy", *(f"{mode}_{n}" for n in range(1, 33) for mode in ("majority", "ipac")))
LABELS = {"B0a_Exact_Lexicon": "B0a 词典", "B0b_CharWord_TFIDF_Linear": "B0b TF-IDF",
          "base-7b": "Base-7B CoT", "base-7b-ledger": "Base-7B Ledger",
          "b1-32b-cot": "B1 32B CoT", "b1-32b-ledger": "B1 32B Ledger",
          "b2-single": "B2 单期", "b2a": "B2a 双期", "b2b": "B2b 加权"}


def label(arm):
    return LABELS.get(arm, arm.upper())


def method_label(method):
    if method == "greedy":
        return "Greedy Pass@1"
    mode, n = method.split("_")
    return f"{'IPAC' if mode == 'ipac' else 'Naive Majority Vote'} N={n}"


def format_stat(metric, scale=100):
    lower, upper = metric["ci95"]
    return f"{metric['mean'] * scale:.2f} [{lower * scale:.2f}, {upper * scale:.2f}]"


def check_generation(item, counts):
    reason = item.get("finish_reason")
    length = item.get("generated_tokens")
    if not isinstance(reason, str) or not reason or type(length) is not int or not 0 <= length <= 2048:
        raise ValueError(f"Missing or invalid terminal generation metadata: {item.keys()}")
    counts[reason] += 1


def read_wharton(path, arm, cohort, scopes, methods, cluster_metrics):
    scores = {}
    counts = Counter()
    model = path / f"{arm}.json"
    declared = validation.read(model)
    if set(declared) != set(methods):
        raise ValueError(f"Wrong inference methods for {arm}")
    with model.with_suffix(".predictions.jsonl").open() as trace:
        for line in trace:
            row = json.loads(line)
            pair = row["pair_id"]
            if pair in scores or (row["cik"], tuple(row["slices"])) != cohort.get(pair):
                raise ValueError(f"Unexpected Wharton test item for {arm}: {pair}")
            pred, gold = row["greedy_factor_deltas"], row["gt_factor_deltas"]
            if pred.keys() != gold.keys() or not gold or not math.isclose(
                sum(abs(pred[k] - v) for k, v in gold.items()) / len(gold), row["scores"]["greedy"][1],
                abs_tol=1e-12, rel_tol=1e-12,
            ):
                raise ValueError(f"Greedy MAE is inconsistent for {arm} {pair}")
            if set(row["scores"]) != set(methods) or any(
                len(values) != 4 or not all(math.isfinite(x) for x in values)
                for values in row["scores"].values()
            ):
                raise ValueError(f"Incomplete metrics for {arm} {pair}")
            greedy, rollouts = row["greedy_generations"], row["rollout_generations"]
            if (not greedy or (arm != "b2-single" and len(greedy) != 1)
                    or len(rollouts) != len(row["rollouts"]) or len(rollouts) != (32 if len(methods) > 1 else 0)):
                raise ValueError(f"Incomplete generation log for {arm} {pair}")
            for entry in (*greedy, *rollouts):
                check_generation(entry, counts)
            scores[pair] = row["scores"]
    if scores.keys() != cohort.keys():
        raise ValueError(f"Wharton cohort mismatch for {arm}")
    results = {}
    for method in methods:
        results[method] = {}
        for scope in scopes:
            metrics = cluster_metrics([{"cik": cik, "scores": scores[pair][method]}
                                       for pair, (cik, tags) in cohort.items()
                                       if scope == "overall" or scope in tags])
            expected = declared[method][scope]
            if any(expected[k] != metrics[k] for k in ("pairs", "companies")) or any(
                not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)
                for key, item in metrics["metrics"].items()
                for a, b in zip((item["mean"], *item["ci95"]),
                                (expected["metrics"][key]["mean"], *expected["metrics"][key]["ci95"]), strict=True)
            ):
                raise ValueError(f"Wharton Bootstrap mismatch for {arm} {method} {scope}")
            results[method][scope] = metrics
    return results, scores, dict(counts)


def paired_wharton(scores, cohort, scopes, cluster_metrics, left, method, right):
    return {scope: cluster_metrics([{"cik": cik, "scores": [a - b for a, b in zip(
        scores[left][pair][method], scores[right][pair]["greedy"], strict=True)]}
        for pair, (cik, tags) in cohort.items() if scope == "overall" or scope in tags])
        for scope in scopes}


def audit_validation(run, read_cohort):
    validation_pairs = set(read_cohort(run, "val"))
    counts = {}
    for arm in ARMS:
        directory = validation.output_dir(run, arm)
        selected = validation.read(directory / "selected.json")
        if selected["validation_pairs"] != 2371:
            raise ValueError(f"Wrong frozen validation size for {arm}")
        tally = Counter()
        for candidate in selected["scoreboard"]:
            records = validation.read(directory / f"step-{candidate['step']}.json")["generations"]
            if len(records) != 2371 or {row["pair_id"] for row in records} != validation_pairs:
                raise ValueError(f"Incomplete validation generation metadata for {arm}")
            for row in records:
                check_generation(row, tally)
        counts[arm] = dict(tally)
    return counts


def read_transfer(run, final, read_finrate_tracking, company_bootstrap):
    directory = final / "eval"
    anchors = validation.read(run / "eval/tatqa-b2a.predictions.json")
    anchor = {row["qid"]: (row["table_id"], row["gold"], row["scale"]) for row in anchors}
    if len(anchors) != len(anchor) or len(anchor) != 699:
        raise ValueError("Missing original TAT-QA comparison cohort")
    tatqa, finish, pair_scores = {}, {}, {}
    for arm in TRANSFERS:
        path = directory / f"tatqa-{arm}.json"
        traces = validation.read(path.with_suffix(".predictions.json"))
        raw = validation.read(path)
        if (len(traces) != 699 or raw["scored"] != 699 or
                {row["qid"]: (row["table_id"], row["gold"], row["scale"]) for row in traces} != anchor):
            raise ValueError(f"TAT-QA inputs changed for {arm}")
        pair_scores[arm] = {row["qid"]: row["hit"] for row in traces}
        counts = Counter()
        for row in traces:
            check_generation(row, counts)
        for row in validation.read(directory / f"finrate-tracking-v1/{arm}.predictions.json"):
            check_generation(row, counts)
        finish[arm] = dict(counts)
        tatqa[arm] = {"mean": raw["accuracy"], "ci95": raw["ci95"], "paired": {}}
    for arm, item in tatqa.items():
        for baseline in ("base-7b", "b2a"):
            mean, lower, upper = company_bootstrap([v[0] for v in anchor.values()],
                [pair_scores[arm][qid] - pair_scores[baseline][qid] for qid in anchor], n_boot=1000)
            item["paired"][baseline] = {"mean": mean, "ci95": [lower, upper]}
    finrate = read_finrate_tracking(final, arms=TRANSFERS, include_prose=True)
    if finrate["questions"] != 128 or finrate["companies"] != 29:
        raise ValueError("Unexpected Fin-RATE cohort")
    return tatqa, finrate, finish


def render(payload, scopes, fields):
    main = payload["wharton"]
    text = ["# FinConserve-RL 七组终测", "",
            "七组 RL 模型完成 350 步训练。M1-7B 提前结束，最后更新至第 172 步，保留至第 170 步检查点。此次终测不含 M1 与 A2 的等预算消融比较。", "",
            "A2-7B 是 7B 主推配置。M2-7B 与其并列报告，用于衡量相消加权的效果。"
            "这一主推顺序基于较早的第 250 步结果。各组 350 步主表的检查点只由冻结验证集决定。", "",
            "Wharton 留出集包含 5,492 对、662 家公司。所有 Wharton 解码使用 2,048 个生成 token。"
            "MAE 按真实向量误差计算。四项指标使用 1,000 次公司 CIK 聚类 Bootstrap。"
            "每格为点估计和 95% CI。MAE 以百分点显示，其余指标以百分数显示。", "",
            "32 条采样轨迹供各 N 的前缀共用。B3 的共识使用自由文本解析出的归因向量和数值守恒，"
            "账本模型的共识同时核验行覆盖和数值守恒。", "",
            "## 锁定的验证检查点", "",
            "| 模型 | 步数 | 候选数 | 验证 Top-2 EM | 验证 ACVR |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for arm, item in payload["selection"].items():
        metrics = item["validation_metrics"]
        text.append(f"| {label(arm)} | {item['step']} | {len(item['scoreboard'])} | "
                    f"{metrics['top2_em'] * 100:.2f}% | {metrics['acvr'] * 100:.2f}% |")
    for scope in scopes:
        text.extend(("", f"## Wharton · {scope}", "",
                     "| 模型 | 解码 | 对数 | 公司数 | Top-2 EM ↑ | MAE ↓ | ACVR ↓ | Evidence Row F1 ↑ |",
                     "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"))
        sources = ((arm, "确定性聚合", rows[scope]) for arm, rows in payload["b0"].items())
        learned = ((arm, method_label(mode), rows[scope]) for arm, modes in main.items() for mode, rows in modes.items())
        for arm, mode, row in (*sources, *learned):
            stats = [format_stat(row["metrics"][k], 1 if k == "mae_pp" else 100) for k in fields]
            text.append("| " + " | ".join((label(arm), mode, str(row["pairs"]), str(row["companies"]), *stats)) + " |")
    text.extend(("", "## Wharton 配对差值", "", "差值为表中前项减后项。同一次重采样在两项中使用相同的公司。",
                 "", "| 比较 | 切片 | Top-2 EM | MAE | ACVR | Evidence Row F1 |",
                 "| --- | --- | ---: | ---: | ---: | ---: |"))
    for name, outcomes in payload["paired"].items():
        for scope, row in outcomes.items():
            stats = [format_stat(row["metrics"][k], 1 if k == "mae_pp" else 100) for k in fields]
            text.append("| " + " | ".join((name, scope, *stats)) + " |")
    text.extend(("", "## 跨域零样本迁移", "",
                 "TAT-QA 使用冻结的 699 道算术题和原量纲匹配规则，按表 UID 重采样。"
                 "Fin-RATE 使用冻结的 128 道扩展定量题，正文口径按公司 CIK 重采样。", "",
                 "| 模型 | TAT-QA 准确率 | TAT-QA 相对 Base | TAT-QA 相对 B2a | Fin-RATE 全目标命中 | Fin-RATE 相对 Base |",
                 "| --- | ---: | ---: | ---: | ---: | ---: |"))
    finrate = payload["finrate"]["including_prose"]
    for arm, item in payload["tatqa"].items():
        numerator = finrate["metrics"][arm]["all_target_facts"]
        relative = finrate["paired_vs_base_7b"].get(arm)
        text.append("| " + " | ".join((label(arm), format_stat(item), format_stat(item["paired"]["base-7b"]),
                    format_stat(item["paired"]["b2a"]), format_stat(numerator),
                    format_stat(relative["all_target_facts"]) if relative else "基准")) + " |")
    text.extend(("", "## 第 250 步对照", "",
                 "各困难切片及置信区间保存在 figure_data.json。下表展示 overall。", "",
                 "| 模型 | Top-2 EM ↑ | MAE ↓ | ACVR ↓ | Evidence Row F1 ↑ |",
                 "| --- | ---: | ---: | ---: | ---: |"))
    for arm, result in payload["step250"].items():
        stats = result["greedy"]["overall"]["metrics"]
        text.append("| " + " | ".join((label(arm), *[format_stat(stats[k], 1 if k == "mae_pp" else 100)
                                                    for k in fields])) + " |")
    cases = payload["qualitative_audit"]
    text.extend(("", "## 典型案例", "",
                 f"高相消测试样本中，有 {cases['high_cancellation_contrast_count']} 对同时满足两模型命中 Top-2、"
                 "B3 违反守恒且 M2 守恒。下表展示 Apple FY2024–FY2025 和上述样本中相消指数最高的一对（若存在）。",
                 "", "| 公司财年对 | 模型 | 披露变化（百分点） | 预测合计（百分点） | 绝对守恒差（百分点） | Top-2 命中 |",
                 "| --- | --- | ---: | ---: | ---: | ---: |"))
    for pair, case in cases["cases"].items():
        for arm, prediction in case["predictions"].items():
            text.append(f"| {pair} | {label(arm)} | {case['headline_delta_pp']:+.4f} | "
                        f"{prediction['factor_sum_pp']:+.4f} | {prediction['headline_error_pp']:.4f} | "
                        f"{prediction['scores']['top2_em']:.0%} |")
    text.append("逐行归类、真值、证据行与两个模型的原始回答见 figure_data.json 的 qualitative_audit。")
    proof = payload["validation_replay"]
    excluded = proof["excluded"][0]
    text.extend(("", "---", "",
                 f"冻结验证集包含 2,371 对。1,024-token 回放复刻在线训练的数据过滤规则，"
                 f"应用原聊天模板后唯一一对 `{excluded['pair_id']}` 的输入为 {excluded['prompt_tokens']:,} tokens，"
                 f"超过当时 {proof['prompt_limit']:,} token 的提示词上限，故在线回放剩 2,370 对。"
                 "1,024 是生成上限，1,536 是输入上限。", ""))
    return "\n".join(text)


def publish_report(run):
    sys.path.insert(0, str(run / "pipeline-source-full-bestval-step250-report"))
    from src.audit_results import audit_cases, read_cohort, read_finrate_tracking
    from src.eval_ipac_bootstrap import company_cluster_bootstrap_ci
    from src.eval_main import METRICS, SLICES, cluster_metrics

    final = run / FINAL
    gate = verified_gate(run)
    scopes = ("overall", *SLICES)
    cohort = read_cohort(run)
    if len(cohort) != 5492 or len({value[0] for value in cohort.values()}) != 662:
        raise ValueError("Unexpected Wharton held-out cohort")
    summaries, scores, metadata = {}, {}, {}
    for arm in (*ARMS, *BASELINES):
        summaries[arm], scores[arm], metadata[arm] = read_wharton(final / "eval", arm, cohort, scopes,
            METHODS if arm in SCALING else ("greedy",), cluster_metrics)
    control = {}
    for arm in ORIGINAL:
        control[arm], _, metadata[f"step250/{arm}"] = read_wharton(final / "step250", arm, cohort, scopes,
                                                                   ("greedy",), cluster_metrics)
    paired = {}
    for mode in ("greedy", *(f"ipac_{n}" for n in SAMPLES)):
        paired[f"A2-7B {method_label(mode)} − B2a Greedy"] = paired_wharton(
            scores, cohort, scopes, cluster_metrics, "a2-7b", mode, "b2a")
    for left, right in (("a2-7b", "m2-7b"), ("a2-7b", "b3-7b"), ("b2b", "b2a"),
                        ("m2-7b", "a1-7b"), ("a2-14b", "m2-14b")):
        paired[f"{label(left)} Greedy − {label(right)} Greedy"] = paired_wharton(
            scores, cohort, scopes, cluster_metrics, left, "greedy", right)
    tatqa, finrate, transfer = read_transfer(run, final, read_finrate_tracking, company_cluster_bootstrap_ci)
    exclusion = run / "control/full350-a2/validation-cohort-exclusion.json"
    if validation.digest(exclusion) != gate["validation_exclusion_sha256"]:
        raise ValueError("Validation cohort footnote changed")
    payload = {
        "selection": {arm: validation.read(validation.output_dir(run, arm) / "selected.json") for arm in ARMS},
        "wharton": summaries, "b0": validation.read(run.parents[1] / "outputs/b0_baselines.json"),
        "paired": paired, "step250": control, "tatqa": tatqa, "finrate": finrate,
        "validation_replay": validation.read(exclusion),
        "qualitative_audit": audit_cases(final, scores, cohort),
        "generation_metadata": {"wharton": metadata, "transfer": transfer,
                                "validation": audit_validation(run, read_cohort)},
    }
    files = {"FINAL_RESULTS_REPORT.md": render(payload, scopes, METRICS),
             "figure_data.json": json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"}
    for name, content in files.items():
        path = final / name
        if path.exists():
            if path.read_text() != content:
                raise ValueError(f"Published report differs: {name}")
            continue
        temporary = path.with_suffix(".partial")
        temporary.write_text(content)
        temporary.replace(path)
    checksum = final / "SHA256SUMS"
    expected = "".join(f"{validation.digest(final / name)}  {name}\n" for name in files)
    if checksum.exists() and checksum.read_text() != expected:
        raise ValueError("Published report checksum differs")
    if not checksum.exists():
        checksum.write_text(expected)


if __name__ == "__main__":
    from full350_eval_task import OPERATIONS, verified_sources
    root = Path(sys.argv[1]).resolve()
    verified_sources(root, (OPERATIONS, "pipeline-source-full-bestval-step250-report"))
    publish_report(root)
