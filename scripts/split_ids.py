"""Build shareable, deterministic split keys from a local run, or check the release."""

import argparse
import csv
import json
import re
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "splits"
COLUMNS = ("dataset", "split", "item_key", "cluster_key")
EXPECTED = {
    ("wharton", "train"): (19695, 2362),
    ("wharton", "val"): (2371, 293),
    ("wharton", "test"): (5492, 662),
    ("finrate", "test"): (128, 29),
    ("tatqa", "test"): (699, 276),
}


def key(namespace, value):
    return sha256((namespace + "/" + str(value)).encode("utf-8")).hexdigest()


def row(dataset, split, item, group):
    cluster = key("table", group) if dataset == "tatqa" else key("cik", int(group))
    return dataset, split, key(dataset, item), cluster


def build(run):
    import pyarrow.parquet as pq

    from src.inspect_and_build_data import cik_bucket

    pairs = []
    for split in ["train", "val", "test"]:
        source = run / f"phase1/verl_etr/ledger_pot_{split}.parquet"
        for item in pq.read_table(source, columns=["extra_info"])["extra_info"].to_pylist():
            bucket = cik_bucket(item["cik"])
            expected = "train" if bucket < 7 else "val" if bucket == 7 else "test"
            _, year, following = item["pair_id"].split("_")
            if split != expected or split != item["split"] or int(following) != int(year) + 1:
                raise ValueError("Unexpected split or fiscal year interval")
            pairs.append(row("wharton", split, item["pair_id"], item["cik"]))

    finrate = json.loads((run / "external/finrate-tracking-v1/cohort.json").read_bytes())
    tatqa = json.loads((run / "final-eval-full350-a2/eval/tatqa-b2a.predictions.json").read_bytes())
    external = [row("finrate", "test", r["question_id"], r["cik"]) for r in finrate["items"]]
    external.extend(row("tatqa", "test", r["qid"], r["table_id"]) for r in tatqa)
    return {"wharton.csv": sorted(pairs), "transfer.csv": sorted(external)}


def check(files):
    items, clusters = set(), defaultdict(set)
    counts = defaultdict(int)
    for name, rows in files.items():
        for dataset, split, item, group in rows:
            if (name == "wharton.csv") != (dataset == "wharton"):
                raise ValueError("Unexpected dataset in split manifest")
            if not all(re.fullmatch(r"[a-f0-9]{64}", s) for s in (item, group)) or item in items:
                raise ValueError("Malformed or duplicate item key")
            items.add(item)
            clusters[dataset, split].add(group)
            counts[dataset, split] += 1
    sizes = {k: (v, len(clusters[k])) for k, v in counts.items()}
    if sizes != EXPECTED:
        raise ValueError(sizes)
    if len(set.union(*(clusters["wharton", s] for s in ("train", "val", "test")))) != 3317:
        raise ValueError("Company leakage across splits")
    for label, (n, k) in sorted(sizes.items()):
        print(*label, n, "items,", k, "clusters")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, help="Rebuild from local processed files and frozen TAT-QA IDs"
    )
    parser.add_argument("--out", type=Path, help="Write into a new directory instead of comparing")
    args = parser.parse_args()
    if args.out:
        if not args.run:
            parser.error("--out requires --run")
        data = build(args.run)
        check(data)
        args.out.mkdir(parents=True, exist_ok=False)
        for name, rows in data.items():
            with (args.out / name).open("x", newline="", encoding="utf-8") as stream:
                csv.writer(stream, lineterminator="\n").writerows([COLUMNS, *rows])
        return
    data = {}
    for name in ("wharton.csv", "transfer.csv"):
        with (SPLITS / name).open(encoding="utf-8") as stream:
            rows = csv.reader(stream)
            if tuple(next(rows)) != COLUMNS:
                raise ValueError(name)
            data[name] = list(map(tuple, rows))
    check(data)
    if args.run and data != build(args.run):
        raise ValueError("Run membership differs from the release")
    print("Split checks passed.")


if __name__ == "__main__":
    main()
