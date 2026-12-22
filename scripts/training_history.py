"""Extract the allowlisted numeric training history from an existing run."""

import argparse
import csv
import json
import re
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", type=Path)
parser.add_argument("out", type=Path)
args = parser.parse_args()
r = args.run.resolve(strict=True)
dest = args.out
dest.mkdir(parents=True, exist_ok=True)


def csvout(name, columns, rows):
    with (dest / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(name, len(rows))


state = json.loads((Path(__file__).resolve().parents[1] / "records/training.json").read_bytes())
events = []
fields = [
    "actor/pg_loss",
    "actor/grad_norm",
    "actor/lr",
    "actor/entropy",
    "actor/kl_loss",
    "critic/rewards/mean",
    "train/num_gen_batches",
    "timing_s/step",
    "response_length/mean",
    "prompt_length/mean",
]
validation = ["top2_em", "mae_pp", "acvr", "evidence_f1"]
pat = re.compile(r"(?:^|\s)([\w./@-]+):(-?[+\d.eE-]+)(?=\s|$)")
for arm in sorted(state):
    logs = sorted((r / "logs").rglob(arm + "-fit-node0.log"), key=lambda f: f.stat().st_mtime_ns)
    for segment, log in enumerate(logs, 1):
        for line in log.read_text(errors="ignore").splitlines():
            step = re.search(r"\bstep:(\d+) -", line)
            if not step:
                continue
            values = dict(pat.findall(line))
            keep = {k: float(values[k]) for k in fields if k in values}
            for k in validation:
                key = f"val-aux/pwbm_etr_reconciliation/{k}/mean@1"
                if key in values:
                    keep["val/" + k] = float(values[key])
            if keep:
                events.append(dict(arm=arm, log_segment=segment, step=int(step[1]), **keep))
    steps = {e["step"] for e in events if e["arm"] == arm and "actor/pg_loss" in e}
    if steps:
        print(arm, len(steps), (min(steps), max(steps)), "first gaps", sorted(set(range(1, 351)) - steps)[:8])
csvout(
    "rl_training.csv", ["arm", "log_segment", "step"] + fields + ["val/" + k for k in validation], events
)
sft = []
fields = [
    "step",
    "epoch",
    "loss",
    "learning_rate",
    "grad_norm",
    "entropy",
    "mean_token_accuracy",
    "num_tokens",
]
for arm in ["b2a", "b2b", "b2-single"]:
    checkpoints = list((r / "checkpoints" / arm).glob("checkpoint-*"))
    if not checkpoints:
        continue
    checkpoint = max(checkpoints, key=lambda p: int(p.name.split("-")[-1]))
    history = json.loads((checkpoint / "trainer_state.json").read_bytes())["log_history"]
    for item in history:
        sft.append(
            dict(arm=arm, **{k: item[k] for k in fields if isinstance(item.get(k), (int, float))})
        )
csvout("sft_training.csv", ["arm"] + fields, sft)
