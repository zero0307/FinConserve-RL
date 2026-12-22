"""Evaluate the labeled arithmetic split of the official TAT-QA test set."""
import argparse
import json
import math
import re
from pathlib import Path

from src.eval_ipac_bootstrap import company_cluster_bootstrap_ci

ANSWER = re.compile(r"<answer>\s*([-+]?\d+(?:,\d{3})*(?:\.\d+)?)\s*"
                    r"(none|thousand|million|billion|percent|%)?\s*</answer>", re.I)


def load_test(path):
    for entry in json.loads(path.read_bytes()):
        table = entry["table"]
        text = "\n".join(" | ".join(str(c) for c in row) for row in table["table"])
        context = text + "\n\n" + "\n".join(p["text"] for p in entry["paragraphs"])
        for question in entry["questions"]:
            if question["answer_type"] != "arithmetic":
                continue
            gold = float(str(question["answer"]).replace(",", ""))
            if math.isfinite(gold):
                yield {
                    "qid": question["uid"], "table_id": table["uid"], "context": context,
                    "question": question["question"], "gold": gold, "scale": question["scale"] or "none",
                }


def main():
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tp", type=int, default=2)
    args = parser.parse_args()
    llm = LLM(model=args.model, tensor_parallel_size=args.tp, dtype="bfloat16",
              max_model_len=8192, enable_lora=bool(args.adapter), max_lora_rank=32)
    adapter = LoRARequest("sft", 1, args.adapter) if args.adapter else None
    tokenizer = llm.get_tokenizer()
    input_rows = list(load_test(args.input))
    accepted = []
    prompts = []
    for row in input_rows:
        prompt = tokenizer.apply_chat_template([
            {"role": "system", "content": "Use the financial table and paragraphs. Return your numerical answer "
             "with its scale as <answer>value scale</answer>. The scale is one of none, thousand, million, "
             "billion, percent. For 12.3%, write <answer>12.3 percent</answer>."},
            {"role": "user", "content": f"{row['context']}\n\nQuestion: {row['question']}"},
        ], tokenize=True, add_generation_prompt=True)
        if len(prompt) + 512 <= 8192:
            prompts.append({"prompt_token_ids": list(prompt)})
            accepted.append(row)
    if not accepted:
        raise ValueError("No TAT-QA test rows fit the evaluation context")
    answers = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=512), lora_request=adapter)
    for row, answer in zip(accepted, answers):
        completion = answer.outputs[0]
        output = completion.text
        row.update(finish_reason=completion.finish_reason, generated_tokens=len(completion.token_ids))
        match = ANSWER.search(output)
        row["output"] = output
        row["hit"] = 0
        if match:
            value = float(match[1].replace(",", ""))
            scale = (match[2] or "none").lower().replace("%", "percent")
            row["hit"] = int(scale == row["scale"] and round(value, 2) == round(row["gold"], 2))
        del row["context"]
    mean, low, high = company_cluster_bootstrap_ci(
        [r["table_id"] for r in accepted], [r["hit"] for r in accepted], n_boot=1000)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".predictions.json").write_text(json.dumps(accepted, indent=2) + "\n")
    args.output.write_text(json.dumps({
        "protocol": "TAT-QA arithmetic test, exact numeric with scale",
        "n_input": len(input_rows), "scored": len(accepted), "excluded_over_context": len(input_rows) - len(accepted),
        "cluster": "table UID (published test has no CIK)", "accuracy": mean, "ci95": [low, high],
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
