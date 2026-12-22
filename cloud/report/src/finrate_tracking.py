"""Frozen LT-QA numeric transfer evaluation based on published comparative key points."""
import argparse
from collections import Counter
from decimal import Decimal
import json
import math
from pathlib import Path
import re
import zipfile

from src.eval_ipac_bootstrap import company_cluster_bootstrap_ci

YEAR = re.compile(r"\b20\d{2}\b")
COMPARATIVE = re.compile(r"\b(?:chang\w*|increas\w*|decreas\w*|declin\w*|rose|fell|grew|compar\w*|"
                         r"evolv\w*|shift\w*|variation\w*|stable|unchanged|from|between)\b", re.I)
AMOUNT = r"\d+(?:,\d{3})*(?:\.\d+)?"
FINANCIAL = re.compile(
    rf"(?<![\w.])(?:(?:(?P<sign>[-+−])\s*)?(?P<currency>[$€£])\s*(?P<money>[-+−]?{AMOUNT})"
    rf"(?:\s*(?P<scale>thousand|million|billion|trillion|[KMBT])\b)?|"
    rf"(?P<rate>[-+−]?{AMOUNT})\s*(?P<unit>percentage points?\b|basis points?\b|percent\b|%))",
    re.I,
)
SCALES = {"": 0, "thousand": 3, "million": 6, "billion": 9, "trillion": 12,
          "k": 3, "m": 6, "b": 9, "t": 12}
BEFORE = re.compile(r"(?P<year>20\d{2})\s*[:=(,]*\s*(?:(?:was|were|about|approximately)\s+)?$", re.I)
AFTER = re.compile(r"^\s*[),]?\s+(?:in|during|for|as of|at the end of)\s+"
                   r"(?:(?:fiscal(?: year)?|FY)\s*)?(?P<year>20\d{2})\b", re.I)
BOUND = re.compile(r"(?:\b(below|under|less than|above|over|greater than|at least|at most)\s+|([<>]=?|[≤≥])\s*)$", re.I)
RELATIONS = {"below": "<", "under": "<", "less than": "<", "above": ">", "over": ">", "greater than": ">",
             "at least": ">=", "at most": "<="}
YEAR_HEADING = re.compile(r"^\s*(?:[-#]+\s*|\d+[.)]\s*)?(?:(?:in|fiscal(?: year)?|FY)\s+)?(20\d{2})\s*:?\s*$", re.I)
YEAR_LEAD = re.compile(r"^\s*(?:[-#]+\s*)?(?:in|during|for|fiscal(?: year)?|FY)\s+(20\d{2})\b", re.I)
STRUCTURED = re.compile(r"<figures>(.*?)</figures>", re.S)
WORD = re.compile(r"[a-z0-9]+")
STOP = set("a an and are as at based between by did do does for from had has how in into is it of on or that "
           "the their these this to was were what when where which who with would year years fiscal company inc corp".split())
MAX_CONTEXT = 32768
MAX_OUTPUT = 1024


def money_or_rate(match):
    def number(text):
        return Decimal(text.replace(",", "").replace("−", "-"))

    if match["currency"]:
        value = number(match["money"])
        if match["sign"] == "-" or match["sign"] == "−":
            value = -abs(value)
        value = value.scaleb(SCALES[(match["scale"] or "").lower()])
        return match["currency"], value
    unit = match["unit"].lower()
    value = number(match["rate"])
    if unit.startswith("basis"):
        return "pp", value.scaleb(-2)
    return ("pp" if unit.startswith("percentage") else "%"), value


def relation(prefix):
    match = BOUND.search(prefix)
    if match is None:
        return "="
    if match[2]:
        return match[2].replace("≤", "<=").replace("≥", ">=")
    return RELATIONS[match[1].lower()]


def timed_facts(text, allowed_years):
    result = set()
    for match in FINANCIAL.finditer(text):
        prefix = text[max(0, match.start() - 48):match.start()]
        qualifier = relation(prefix)
        unbounded_prefix = BOUND.sub("", prefix) if qualifier != "=" else prefix
        before = BEFORE.search(unbounded_prefix)
        after = AFTER.match(text[match.end():])
        years = {item["year"] for item in (before, after) if item is not None}
        if len(years) == 1 and years <= allowed_years:
            unit, value = money_or_rate(match)
            result.add((int(years.pop()), unit, qualifier, value))
    return result


def reference_facts(row):
    question_years = set(YEAR.findall(row["question"]))
    if len(question_years) < 2 or not COMPARATIVE.search(row["question"]):
        return []
    facts = set()
    points = row["key_points"] if isinstance(row["key_points"], list) else [row["key_points"]]
    for point in points:
        if not COMPARATIVE.search(point):
            continue
        point_facts = timed_facts(point, question_years)
        if len({item[0] for item in point_facts}) >= 2:
            facts.update(point_facts)
    return sorted(facts)


def candidate_rows(root):
    rows = json.loads((root / "qa/LT-QA.json").read_bytes())
    for row in rows:
        facts = reference_facts(row)
        if facts:
            yield row, facts


def prompt_messages(question, excerpts):
    return [
        {"role": "system", "content": "Answer the question using the supplied SEC filing excerpts. "
         "Answer in concise prose and include the requested year-specific figures as JSON inside "
         '<figures>[{"year": 2099, "value": "2.5%"}]</figures>. Include the currency or rate unit and '
         "any inequality for each value. Include each requested year. The example shows the format only."},
        {"role": "user", "content": f"SEC filing excerpts:\n{excerpts}\n\nQuestion: {question}"},
    ]


def select_excerpts(tokenizer, question, documents):
    query = set(WORD.findall(question.lower())) - STOP
    candidates = []
    for index, doc in enumerate(documents):
        tokens = tokenizer.encode(doc["text"], add_special_tokens=False)
        for start in range(0, len(tokens), 640):
            token_slice = tokens[start:start + 768]
            text = tokenizer.decode(token_slice, clean_up_tokenization_spaces=False)
            counts = Counter(WORD.findall(text.lower()))
            candidates.append((index, start, len(token_slice), text, counts))
            if start + 768 >= len(tokens):
                break
    frequencies = {term: sum(term in item[4] for item in candidates) for term in query}

    def rank(item):
        score = sum(math.log1p(item[4][term]) * math.log1p(len(candidates) / (1 + frequency))
                    for term, frequency in sorted(frequencies.items()))
        return (-score, item[0], item[1])

    ranked = sorted(candidates, key=rank)
    # Give every released evidence chunk a slot, then allocate the remaining budget by question relevance.
    best_by_doc = {}
    for item in ranked:
        best_by_doc.setdefault(item[0], item)
    initial = list(best_by_doc.values())
    remaining = [item for item in ranked if item is not best_by_doc[item[0]]]
    selected = initial[:]
    consumed = sum(item[2] + 64 for item in selected)
    for item in remaining:
        consumed += item[2] + 64
        if consumed > 26000:
            break
        selected.append(item)
    passages = "\n\n".join(f"[{documents[index]['title']}]\n{text}"
                            for index, _, _, text, _ in sorted(selected, key=lambda item: item[:2]))
    return passages


def prepare(root, tokenizer_path, output):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    mapping = {item["ticker"].upper(): str(item["cik_str"])
               for item in json.loads((root / "company_tickers.json").read_bytes()).values()}
    candidates = list(candidate_rows(root))
    wanted = {doc_id for row, _ in candidates for doc_id in row["doc_ids"]}
    with zipfile.ZipFile(root / "corpus/corpus.zip") as archive, archive.open("corpus.jsonl") as corpus:
        docs = {row["_id"]: row for row in map(json.loads, corpus) if row["_id"] in wanted}
    eligible = []
    excluded = Counter()
    for row, facts in candidates:
        evidence = [docs[doc_id] for doc_id in row["doc_ids"]]
        if len({item["title"].split("_", 2)[1][:4] for item in evidence}) < 2:
            excluded["evidence_single_year"] += 1
            continue
        issuers = {item["title"].split("_", 1)[0].upper() for item in evidence}
        if len(issuers) != 1 or not issuers <= mapping.keys():
            excluded["no_unique_sec_cik"] += 1
            continue
        excerpts = select_excerpts(tokenizer, row["question"], evidence)
        messages = prompt_messages(row["question"], excerpts)
        if len(tokenizer.apply_chat_template(messages, add_generation_prompt=True)) + MAX_OUTPUT > MAX_CONTEXT:
            excluded["over_context"] += 1
            continue
        eligible.append({"question_id": row["q_id"], "cik": mapping[issuers.pop()], "doc_ids": row["doc_ids"],
                         "messages": messages, "gold": [[year, unit, op, str(value)] for year, unit, op, value in facts]})
    if not eligible:
        raise ValueError("Empty Fin-RATE numeric tracking cohort")
    with output.open("x") as stream:
        json.dump({"candidates": len(candidates), "excluded": dict(excluded), "items": eligible}, stream, ensure_ascii=False)


def predictions(text):
    result = set()
    for block in STRUCTURED.findall(text):
        try:
            rows = json.loads(block)
        except ValueError:
            continue
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("value"), str):
                continue
            year = str(row.get("year"))
            if not YEAR.fullmatch(year):
                continue
            result.update(facts_at_year(row["value"], year))
    return result


def facts_at_year(text, year):
    result = set()
    for match in FINANCIAL.finditer(text):
        unit, value = money_or_rate(match)
        result.add((int(year), unit, relation(text[:match.start()]), value))
    return result


def prose_predictions(text, question):
    """Supplement XML extraction with explicit dates in prose, headings and table columns."""
    years = set(YEAR.findall(question))
    result = predictions(text)
    section_year = None
    table_years = {}
    for line in STRUCTURED.sub("", text).replace("*", "").replace("`", "").splitlines():
        if not line.strip():
            table_years = {}
            continue
        heading = YEAR_HEADING.fullmatch(line)
        if heading:
            section_year = heading[1] if heading[1] in years else None
            table_years = {}
            continue
        result.update(timed_facts(line, years))
        if "|" in line:
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            year_columns = {index: cell for index, cell in enumerate(cells) if cell in years}
            if len(set(year_columns.values())) >= 2:
                table_years = year_columns
            else:
                for index, year in table_years.items():
                    if index < len(cells):
                        result.update(facts_at_year(cells[index], year))
            continue
        table_years = {}
        if line.lstrip().startswith("#") or line.rstrip().endswith(":"):
            section_year = None
        lead = YEAR_LEAD.match(line)
        stated_years = set(YEAR.findall(line))
        if lead and stated_years == {lead[1]} and lead[1] in years:
            result.update(facts_at_year(line, lead[1]))
        elif section_year and not stated_years:
            result.update(facts_at_year(line, section_year))
    return {fact for fact in result if str(fact[0]) in years}


def evaluate(cohort, model, adapter, output):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    data = json.loads(cohort.read_bytes())
    llm = LLM(model=model, tensor_parallel_size=2, dtype="bfloat16", max_model_len=MAX_CONTEXT,
              enable_lora=bool(adapter), max_lora_rank=32)
    lora = LoRARequest("sft", 1, adapter) if adapter else None
    tokenizer = llm.get_tokenizer()
    prompts = [{"prompt_token_ids": tokenizer.apply_chat_template(item["messages"], add_generation_prompt=True)}
               for item in data["items"]]
    if any(len(item["prompt_token_ids"]) + MAX_OUTPUT > MAX_CONTEXT for item in prompts):
        raise ValueError("Model tokenizer exceeds the locked Fin-RATE context limit")
    results = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=MAX_OUTPUT), lora_request=lora)
    traces = []
    for item, answer in zip(data["items"], results, strict=True):
        gold = {(y, u, op, Decimal(v)) for y, u, op, v in item["gold"]}
        text = answer.outputs[0].text
        predicted = predictions(text)
        matched = len(gold & predicted)
        traces.append({k: item[k] for k in ("question_id", "cik", "doc_ids", "gold")} | {
            "output": text, "predicted": [[y, u, op, str(v)] for y, u, op, v in sorted(predicted)],
            "recall": matched / len(gold), "all_target_facts": float(matched == len(gold)),
            "target_precision": matched / len(predicted) if predicted else 0.0,
        })
    ciks = [row["cik"] for row in traces]
    stats = {}
    for field in ("recall", "all_target_facts", "target_precision"):
        mean, low, high = company_cluster_bootstrap_ci(ciks, [row[field] for row in traces], n_boot=1000)
        stats[field] = {"mean": mean, "ci95": [low, high]}
    with output.with_suffix(".predictions.json").open("x") as stream:
        json.dump(traces, stream, ensure_ascii=False, indent=2)
    with output.open("x") as stream:
        json.dump({"protocol": "Fin-RATE LT-QA timed numeric facts from released key points",
                   "bootstrap_cluster": "SEC CIK", "eligible": data["candidates"], "scored": len(traces),
                   "clusters": len(set(ciks)), "excluded": data["excluded"], "metrics": stats}, stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    tasks = parser.add_subparsers(dest="action", required=True)
    prep = tasks.add_parser("prepare")
    prep.add_argument("--dataset", type=Path, required=True)
    prep.add_argument("--tokenizer", required=True)
    inference = tasks.add_parser("evaluate")
    inference.add_argument("--cohort", type=Path, required=True)
    inference.add_argument("--model", required=True)
    inference.add_argument("--adapter")
    for task in (prep, inference):
        task.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.dataset, args.tokenizer, args.output)
    else:
        evaluate(args.cohort, args.model, args.adapter, args.output)
