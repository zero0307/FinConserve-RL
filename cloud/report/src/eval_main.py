"""Generate held-out ETR predictions and score paired company-clustered metrics."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from src.eval_ipac_bootstrap import select_ipac_consensus, select_naive_majority_vote
from src.ledger_reward import (
    compute_evidence_f1, evaluate_free_cot_output, execute_ledger_kernel, top2_exact_match_score,
)
from src.prompts import build_single_row_prompt

N_SAMPLES = (1, 2, 4, 8, 16, 32)
SLICES = ("unseen_lexicon", "custom_tag", "high_cancellation", "structure_shift")
METRICS = ("top2_em", "mae_pp", "acvr", "evidence_f1")


def score(parsed, gt):
    pred = parsed["factor_deltas"]
    target = gt["gt_factor_deltas"]
    valid = parsed["valid_format"]
    if "acvr_violated" in parsed:
        acvr = parsed["acvr_violated"]
    else:
        acvr = float(not (parsed["exact_partition"] and parsed.get("headline_err_pp", float("inf")) <= 0.05))
    return [
        top2_exact_match_score(pred, target)[0] if valid else 0.0,
        sum(abs(pred[k] - v) for k, v in target.items()) / len(target),
        acvr,
        compute_evidence_f1(parsed["pred_evidence_rows"], gt["gt_evidence_rows"]) if valid else 0.0,
    ]


def cluster_metrics(records, iterations=1000, seed=42):
    if not records:
        return {"pairs": 0, "companies": 0, "metrics": None}
    ids, indices = np.unique([r["cik"] for r in records], return_inverse=True)
    values = np.asarray([r["scores"] for r in records], dtype=np.float64)
    counts = np.bincount(indices)
    sums = np.zeros((len(ids), len(METRICS)), dtype=np.float64)
    np.add.at(sums, indices, values)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(ids), size=(iterations, len(ids)))
    boot = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)[:, None]
    intervals = np.percentile(boot, [2.5, 97.5], axis=0)
    return {
        "pairs": len(records), "companies": len(ids),
        "metrics": {k: {"mean": float(v), "ci95": [float(intervals[0, i]), float(intervals[1, i])]}
                    for i, (k, v) in enumerate(zip(METRICS, values.mean(axis=0)))},
    }


def ledger_inputs(gt):
    return gt["prev_rows"], gt["curr_rows"], gt["allowed_categories"], gt["headline_delta_pp"]


def evaluate_batch(rows, llm, params, style, ipac, adapter, predictions):
    tokenizer = llm.get_tokenizer()

    def generate(messages, sampling):
        prompts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                   for m in messages]
        return llm.generate(prompts, sampling, lora_request=adapter, use_tqdm=False)

    if style == "single":
        prompts = {}
        for _, gt in rows:
            for row in gt["gt_prev_full"] + gt["gt_curr_full"]:
                key = (gt["cik"], row["filing_id"], int(row["row_id"][1:]))
                if key not in predictions and key not in prompts:
                    prompts[key] = build_single_row_prompt(row, gt["allowed_categories"])
        if prompts:
            results = generate(list(prompts.values()), params["greedy"])
            predictions.update((key, result.outputs[0].text.strip()) for key, result in zip(prompts, results))
        greedy = []
        for _, gt in rows:
            ledger = {}
            for period in ("prev", "curr"):
                ledger[period] = [
                    {"row_id": row["row_id"], "category": predictions[
                        (gt["cik"], row["filing_id"], int(row["row_id"][1:]))
                    ]} for row in gt[f"gt_{period}_full"]
                ]
            greedy.append("<ledger>" + json.dumps(ledger) + "</ledger>")
    else:
        greedy = [x.outputs[0].text for x in generate([r["prompt"] for r, _ in rows], params["greedy"])]
    samples = (generate([r["prompt"] for r, _ in rows], params["samples"]) if ipac else [None] * len(rows))
    for (row, gt), answer, sampled in zip(rows, greedy, samples):
        if style == "free_cot":
            parsed = evaluate_free_cot_output(answer, gt["allowed_categories"], gt["headline_delta_pp"])
        else:
            parsed = execute_ledger_kernel(answer, *ledger_inputs(gt))
        methods = {"greedy": score(parsed, gt)}
        rollouts = []
        if sampled is not None:
            rollouts = [output.text for output in sampled.outputs]
            for count in N_SAMPLES:
                for name, select in (("majority", select_naive_majority_vote), ("ipac", select_ipac_consensus)):
                    chosen = select(rollouts[:count], *ledger_inputs(gt))
                    methods[f"{name}_{count}"] = score(chosen, gt)
        yield {
            "pair_id": gt["pair_id"], "cik": gt["cik"],
            "slices": [name for name in SLICES if row["extra_info"][f"slice_{name}"]],
            "headline_delta_pp": gt["headline_delta_pp"], "kappa": gt["kappa"],
            "gt_factor_deltas": gt["gt_factor_deltas"], "gt_evidence_rows": gt["gt_evidence_rows"],
            "greedy_factor_deltas": parsed["factor_deltas"], "greedy_evidence_rows": parsed["pred_evidence_rows"],
            "greedy_output": answer, "scores": methods, "rollouts": rollouts,
        }


def main():
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--style", choices=["ledger", "free_cot", "single"], default="ledger")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--ipac", action="store_true")
    args = parser.parse_args()
    if args.ipac and args.style != "ledger":
        parser.error("IPAC requires joint ledger generation")

    llm = LLM(model=args.model, tensor_parallel_size=args.tp, dtype="bfloat16",
              max_model_len=8192, enable_lora=bool(args.adapter), max_lora_rank=32)
    adapter = LoRARequest("sft", 1, args.adapter) if args.adapter else None
    params = {
        "greedy": SamplingParams(temperature=0, max_tokens=(24 if args.style == "single" else 1024)),
        "samples": SamplingParams(n=32, temperature=0.7, top_p=0.95, max_tokens=1024, seed=42),
    }
    rows = pq.ParquetFile(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metrics = {}
    predictions = {}
    with args.output.with_suffix(".predictions.jsonl").open("x") as trace:
        for batch in rows.iter_batches(batch_size=16 if args.ipac else 128):
            records = [(row, json.loads(row["reward_model"]["ground_truth"])) for row in batch.to_pylist()]
            for result in evaluate_batch(records, llm, params, args.style, args.ipac, adapter, predictions):
                trace.write(json.dumps(result, ensure_ascii=False) + "\n")
                for method, scores in result["scores"].items():
                    metrics.setdefault(method, []).append(
                        {"cik": result["cik"], "slices": result["slices"], "scores": scores}
                    )
            trace.flush()
    summary = {method: {name: cluster_metrics([r for r in records if name == "overall" or name in r["slices"]])
                        for name in ("overall", *SLICES)} for method, records in metrics.items()}
    args.output.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
