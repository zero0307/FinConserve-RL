"""Evaluate a reproducible scalar subset of the official Fin-RATE LT-QA corpus."""
import argparse
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

from src.eval_ipac_bootstrap import company_cluster_bootstrap_ci

NUMBER = r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?"
CHANGE = re.compile(
    rf"\b(increas\w*|decreas\w*|rose|fell|declin\w*|drop\w*|grew|reduc\w*) by "
    rf"(?:approximately |about |roughly )?({NUMBER})\s*(percentage points?|basis points?|percent\b|%)(?![\w])",
    re.I,
)
QUESTION = re.compile(r"\b(?:chang\w*|increas\w*|decreas\w*|evolv\w*|compar\w*|differ\w*|grow\w*|trends?)\b", re.I)
OUTPUT = re.compile(rf"<answer>\s*({NUMBER})\s*</answer>", re.I)


def load_items(root, max_samples):
    with zipfile.ZipFile(root / "corpus/corpus.zip") as archive, archive.open("corpus.jsonl") as corpus:
        docs = {d["_id"]: d for d in map(json.loads, corpus)}
    qa = json.loads((root / "qa/LT-QA.json").read_bytes())
    items = []
    for row in qa:
        question = row["question"]
        if not QUESTION.search(question):
            continue
        matches = list(CHANGE.finditer(row["answer"]))
        if len(matches) != 1:
            continue
        direction, value, unit = matches[0].groups()
        gold = abs(float(value.replace(",", "")))
        if direction.lower().startswith(("decreas", "fell", "declin", "drop", "reduc")):
            gold *= -1
        if unit.lower().startswith("basis"):
            gold /= 100
        unit = "percent" if unit.lower() in ("percent", "%") else "percentage points"
        evidence = [docs[doc_id] for doc_id in row["doc_ids"]]
        issuers = {doc["title"].split("_", 1)[0] for doc in evidence}
        if len(issuers) != 1:
            continue
        items.append({
            "question_id": row["q_id"], "issuer_ticker": issuers.pop(), "question": question,
            "gold": gold, "unit": unit, "doc_ids": row["doc_ids"], "context": "\n\n".join(d["text"] for d in evidence),
        })
        if len(items) == max_samples:
            break
    return items


def main():
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--sec-tickers", type=Path)
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    items = load_items(args.dataset_dir, args.max_samples)
    if not items:
        raise ValueError("No Fin-RATE LT-QA rows matched the scalar percent-change protocol")
    mapping = {}
    if args.sec_tickers:
        source = json.loads(args.sec_tickers.read_bytes())
        mapping = {r["ticker"].upper(): str(r["cik_str"]) for r in source.values()}
    llm = LLM(model=args.model_path, tensor_parallel_size=args.tp_size, dtype="bfloat16",
              max_model_len=32768, enable_lora=bool(args.adapter), max_lora_rank=32)
    adapter = LoRARequest("baseline", 1, args.adapter) if args.adapter else None
    tokenizer = llm.get_tokenizer()
    prompt_ids = []
    scored = []
    excluded = Counter()
    for item in items:
        ticker = item["issuer_ticker"]
        if mapping and ticker.upper() not in mapping:
            excluded["unmapped_sec_ticker"] += 1
            continue
        prompt = tokenizer.apply_chat_template([
            {"role": "system", "content": f"Use the supplied filings. Return the main signed change in {item['unit']} "
             "as one number in <answer>...</answer>. One percentage point is 100 basis points."},
            {"role": "user", "content": f"Filings:\n{item['context']}\n\nQuestion: {item['question']}"},
        ], tokenize=True, add_generation_prompt=True)
        if len(prompt) + 128 > 32768:
            excluded["over_context"] += 1
            continue
        item["cluster"] = mapping.get(ticker.upper(), ticker)
        scored.append(item)
        prompt_ids.append({"prompt_token_ids": list(prompt)})
    if not scored:
        raise ValueError("No Fin-RATE items eligible for generation")
    outputs = llm.generate(prompt_ids, SamplingParams(temperature=0, max_tokens=128), lora_request=adapter)
    for item, result in zip(scored, outputs):
        answer = result.outputs[0].text
        match = OUTPUT.search(answer)
        pred = float(match.group(1).replace(",", "")) if match else None
        item["output"] = answer
        item["pred"] = pred
        item["hit"] = float(pred is not None and abs(pred - item["gold"]) <= 0.05)
        del item["context"]
    clusters = [item["cluster"] for item in scored]
    estimate, low, high = company_cluster_bootstrap_ci(clusters, [r["hit"] for r in scored], n_boot=1000)
    result = {
        "protocol": "Fin-RATE LT-QA, explicit signed scalar percent-change subset",
        "bootstrap_cluster": "SEC CIK" if mapping else "issuer ticker",
        "eligible": len(items), "scored": len(scored), "clusters": len(set(clusters)), "excluded": dict(excluded),
        "accuracy": estimate, "ci95": [low, high],
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.with_suffix(".predictions.json").write_text(json.dumps(scored, indent=2) + "\n")
    args.out_json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
