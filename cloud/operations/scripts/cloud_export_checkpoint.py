"""Export the pinned verl FSDP checkpoint on an instrument CPU worker."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


EXPORT_RECORD = "finconserve-export.json"
FINAL_STEP = 350


def file_stamps(paths):
    stamps = {}
    for path in paths:
        stat = path.stat()
        if not stat.st_size:
            raise ValueError(f"Empty checkpoint or weight file: {path}")
        stamps[path.name] = [stat.st_size, stat.st_mtime_ns]
    return stamps


def exported_model(output, actor, world_size, *, probe_only=False):
    record = json.loads((output / EXPORT_RECORD).read_bytes())
    if (record["actor"] != str(actor) or record["world_size"] != world_size
            or actor.parent.name != f"global_step_{record['step']}" or record["probe_only"] is not probe_only
            or not record["source_shards_unchanged"] or not record["config_and_tokenizer_reloaded"]):
        raise ValueError(f"Export belongs to a different checkpoint: {output}")
    for name in ("config.json", "tokenizer_config.json"):
        if not (output / name).is_file():
            raise ValueError(f"Missing published model metadata: {name}")
    weights = record["weights"]
    if not weights or set(weights) != {p.name for p in output.glob("*.safetensors")}:
        raise ValueError(f"Unexpected published weight shards: {output}")
    for name, evidence in weights.items():
        if (output / name).stat().st_size != evidence["bytes"]:
            raise ValueError(f"Published weight size changed: {name}")
    return output


def validated_weights(path, expected):
    from safetensors import safe_open

    weights = {}
    tensors = {}
    for shard in sorted(path.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key in tensors:
                    raise ValueError(f"Duplicate model tensor: {key}")
                tensors[key] = (shard.name, handle.get_slice(key).get_shape())
        with shard.open("rb") as stream:
            weights[shard.name] = {"bytes": shard.stat().st_size,
                                   "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
    embedding = tensors.get("model.embed_tokens.weight", (None, None))[1]
    last = f"model.layers.{expected.num_hidden_layers - 1}.input_layernorm.weight"
    if embedding != [expected.vocab_size, expected.hidden_size] or last not in tensors:
        raise ValueError("Checkpoint export is missing expected Qwen decoder tensors")
    index = path / "model.safetensors.index.json"
    if index.is_file():
        if json.loads(index.read_bytes())["weight_map"] != {key: value[0] for key, value in tensors.items()}:
            raise ValueError("Checkpoint export index disagrees with tensor shards")
    elif len(weights) != 1:
        raise ValueError("Checkpoint export with multiple shards requires a weight index")
    return weights, len(tensors)


def merge(actor, source, world_size, target):
    from transformers import AutoConfig, AutoTokenizer

    if json.loads((actor / "fsdp_config.json").read_bytes())["world_size"] != world_size:
        raise ValueError(f"Unexpected FSDP world size: {actor}")
    original_metadata = actor / "huggingface"
    inputs = [actor / f"model_world_size_{world_size}_rank_{rank}.pt" for rank in range(world_size)]
    model_metadata = ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json",
                      "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt", "chat_template.jinja")
    metadata = [original_metadata / name for name in model_metadata if (original_metadata / name).is_file()]
    before = file_stamps([*inputs, *metadata])
    original_config = AutoConfig.from_pretrained(original_metadata, local_files_only=True)
    original_tokenizer = AutoTokenizer.from_pretrained(original_metadata, local_files_only=True)
    command = [sys.executable, "-B", "-m", "verl.model_merger", "merge", "--backend", "fsdp",
               "--local_dir", str(actor), "--target_dir", str(target)]
    subprocess.run(command, cwd=source, check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    config = AutoConfig.from_pretrained(target, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
    fields = ("model_type", "vocab_size", "hidden_size", "num_hidden_layers")
    if any(getattr(config, field) != getattr(original_config, field) for field in fields):
        raise ValueError("Exported configuration disagrees with FSDP checkpoint")
    example = "Income tax reconciliation: 2024–2025 (−8.665 pp)"
    if (not tokenizer(example)["input_ids"] or tokenizer(example) != original_tokenizer(example)
            or tokenizer.chat_template != original_tokenizer.chat_template):
        raise ValueError("Exported tokenizer disagrees with FSDP checkpoint")
    weights, tensor_count = validated_weights(target, original_config)
    if file_stamps([*inputs, *metadata]) != before:
        raise ValueError("FSDP source changed during CPU export")
    return {"at": datetime.now(timezone.utc).isoformat(), "actor": str(actor), "world_size": world_size,
            "source_shards_unchanged": True, "config_and_tokenizer_reloaded": True,
            "model_config": {field: getattr(config, field) for field in fields},
            "weights": weights, "tensor_count": tensor_count, "python": sys.version.split()[0]}


def export(run, arm, world_size, step, probe_report):
    model_root = run / "checkpoints" / arm
    actor = model_root / f"global_step_{step}/actor"
    output = actor / "huggingface-cpu-recovery"
    if probe_report is None:
        marker = int((model_root / "latest_checkpointed_iteration.txt").read_text().strip())
        if step != FINAL_STEP or marker != FINAL_STEP:
            raise ValueError("Evaluation weights require the durable final FSDP checkpoint")
        if output.is_dir():
            exported_model(output, actor, world_size)
            return
    parent = probe_report.parent if probe_report else actor
    with TemporaryDirectory(prefix="cpu-export-", dir=parent) as directory:
        target = Path(directory) / "huggingface"
        record = merge(actor, run / "preflight/verl-upstream", world_size, target)
        record["step"] = step
        record["probe_only"] = probe_report is not None
        record_path = target / EXPORT_RECORD
        with record_path.open("x") as stream:
            json.dump(record, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        exported_model(target, actor, world_size, probe_only=probe_report is not None)
        if probe_report is None:
            target.rename(output)
            directory_fd = os.open(actor, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    if probe_report is not None:
        with probe_report.open("x") as stream:
            json.dump({**record, "scratch_export_retained": False}, stream, indent=2)
            stream.write("\n")
    print(f"Validated {record['tensor_count']} tensors from {world_size} FSDP shards", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("arm", choices=("m2-3b", "m2-7b", "m2-14b", "m1-7b", "a1-7b", "a2-7b", "b3-7b"))
    parser.add_argument("world_size", type=int, choices=(8, 16, 32))
    parser.add_argument("--step", type=int, default=FINAL_STEP)
    parser.add_argument("--probe-report", type=Path)
    args = parser.parse_args()
    export(args.run.resolve(), args.arm, args.world_size, args.step, args.probe_report)


if __name__ == "__main__":
    main()
