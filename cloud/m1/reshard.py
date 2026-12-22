"""Expand the pinned M1 FSDP1 checkpoint from 8 to 32 ranks on an instrument CPU job."""

import copy
import hashlib
import json
import math
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import torch
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._dtensor_spec import DTensorSpec


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def digest(tensor):
    return hashlib.sha256(memoryview(tensor.detach().contiguous().numpy()).cast("B")).hexdigest()


def convert_rank(source, target, rank):
    def original(kind):
        return load(source / f"{kind}_world_size_8_rank_{rank}.pt")

    model = original("model")
    optim = original("optim")
    groups = Counter()
    for name, tensor in model.items():
        layer = re.match(r"model\.layers\.\d+\.", name)
        groups[layer[0] if layer else "root"] += tensor.numel()
        if (not isinstance(tensor, DTensor) or len(tensor.placements) != 1
                or not tensor.placements[0].is_shard(0) or tensor.shape[0] % 32
                or tensor.to_local().shape[0] * 8 != tensor.shape[0]):
            raise ValueError(f"Unsupported checkpoint parameter layout: {name}")

    # This Qwen checkpoint has one unpadded flat parameter per decoder layer and one for the root.
    flat_sizes = Counter(state["exp_avg"].numel() * 8 for state in optim["state"].values())
    if flat_sizes != Counter(groups.values()):
        raise ValueError(f"Optimizer layout disagrees with the model: {flat_sizes} vs {groups}")
    for state in optim["state"].values():
        if (set(state) != {"step", "exp_avg", "exp_avg_sq"} or state["exp_avg"].ndim != 1
                or state["exp_avg"].numel() % 4 or state["exp_avg_sq"].shape != state["exp_avg"].shape):
            raise ValueError("Unsupported Adam state")

    for part in range(4):
        dst_rank = rank * 4 + part
        mesh = copy.copy(next(iter(model.values())).device_mesh)
        if mesh.mesh.tolist() != list(range(8)) or mesh._dim_group_names != ["0"]:
            raise ValueError(f"Unexpected source mesh: {mesh}, {mesh._dim_group_names}")
        mesh.mesh = torch.arange(32, dtype=torch.int32)
        mesh._flatten_mesh_list = tuple(range(32))
        mesh._coordinate_on_dim = [dst_rank]
        mesh._hash = None

        model_part = model.copy()
        for name, tensor in model.items():
            local = tensor.to_local().chunk(4, dim=0)[part].clone()
            spec = DTensorSpec(mesh, tensor.placements, tensor._spec.tensor_meta)
            model_part[name] = DTensor(local, spec, requires_grad=tensor.requires_grad)
        if hasattr(model, "_metadata"):
            model_part._metadata = model._metadata
        path = target / f"model_world_size_32_rank_{dst_rank}.pt"
        torch.save(model_part, path)
        del model_part
        reread = load(path)
        for name, tensor in reread.items():
            expected = model[name].to_local().chunk(4)[part]
            if (tensor.device_mesh.mesh.numel() != 32 or tensor.device_mesh.get_coordinate() != [dst_rank]
                    or tensor.shape != model[name].shape or digest(tensor.to_local()) != digest(expected)):
                raise ValueError(f"Model reload mismatch: {dst_rank}/{name}")
        del reread

        states = {}
        for key, state in optim["state"].items():
            states[key] = {k: v if k == "step" else v.chunk(4)[part].clone() for k, v in state.items()}
        path = target / f"optim_world_size_32_rank_{dst_rank}.pt"
        torch.save({**optim, "state": states}, path)
        del states
        reread = load(path)
        for key, state in reread["state"].items():
            for kind, tensor in state.items():
                old = optim["state"][key][kind]
                expected = old if kind == "step" else old.chunk(4)[part]
                if digest(tensor) != digest(expected):
                    raise ValueError(f"Adam reload mismatch: {dst_rank}/{key}/{kind}")
        del reread

        # Preserve original RNG streams for ranks 0..7. Additional ranks use their
        # own trainer-initialized RNG; scheduler state is restored on every rank.
        extra = load(source / f"extra_state_world_size_8_rank_{dst_rank % 8}.pt")
        if dst_rank >= 8:
            del extra["rng"]
        torch.save(extra, target / f"extra_state_world_size_32_rank_{dst_rank}.pt")
        print(f"Verified expanded rank {dst_rank}", flush=True)
    return len(model), len(optim["state"])


def main(checkpoint, destination):
    source = checkpoint / "actor"
    config = json.loads((source / "fsdp_config.json").read_text())
    if config != {"FSDP_version": 1, "world_size": 8} or destination.exists():
        raise ValueError("Expected the original FSDP1 checkpoint and an unused destination")
    scratch = destination.with_suffix(".partial")
    scratch.mkdir()
    target = scratch / "actor"
    target.mkdir()
    for rank in range(8):
        num_model, num_optim = convert_rank(source, target, rank)
    shutil.copytree(source / "huggingface", target / "huggingface")
    shutil.copy2(checkpoint / "data.pt", scratch / "data.pt")
    (target / "fsdp_config.json").write_text(json.dumps({**config, "world_size": 32}))
    (scratch / "reshard-evidence.json").write_text(json.dumps({
        "source": str(checkpoint), "target_world": 32, "source_world": 8,
        "parameters_per_rank": num_model, "flat_adam_states_per_rank": num_optim,
        "all_target_model_and_adam_shards_reloaded_and_compared": True,
        "additional_rank_rng": "native trainer initialization", "gpu_restore_tested": False,
    }, indent=2))
    scratch.rename(destination)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
