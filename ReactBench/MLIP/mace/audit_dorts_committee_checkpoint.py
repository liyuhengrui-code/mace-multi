#!/usr/bin/env python3
"""Audit a trained DORTS committee checkpoint before pool inference."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence

import torch

from mace.mace_module import PotentialModule


E0_KEY = "potential.atomic_energies_fn.atomic_energies"


def tensor_group(key: str) -> str:
    lowered = key.lower()
    if "committee_readouts" in lowered:
        return "committee"
    if "readout" in lowered:
        return "original_readout"
    if key == E0_KEY:
        return "e0"
    return "backbone"


def compare_group(
    current: dict[str, torch.Tensor],
    source: dict[str, torch.Tensor],
    group: str,
) -> dict:
    keys = [key for key in current if tensor_group(key) == group and key in source]
    missing_from_source = [
        key for key in current if tensor_group(key) == group and key not in source
    ]
    changed = []
    maximum_delta = 0.0
    for key in keys:
        if current[key].shape != source[key].shape:
            changed.append(key)
            maximum_delta = math.inf
            continue
        if not torch.equal(current[key], source[key]):
            changed.append(key)
            if current[key].is_floating_point():
                maximum_delta = max(
                    maximum_delta,
                    float((current[key] - source[key]).abs().max()),
                )
            else:
                maximum_delta = math.inf
    return {
        "tensor_count": len(keys),
        "changed_tensor_count": len(changed),
        "max_abs_delta": maximum_delta,
        "missing_from_source": missing_from_source,
        "changed_tensor_examples": changed[:10],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--fixed-source-checkpoint", type=Path, required=True)
    parser.add_argument("--expected-step", type=int, required=True)
    parser.add_argument("--expected-committee-size", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    module = PotentialModule.load_from_checkpoint(
        str(args.checkpoint), map_location="cpu"
    )
    committee = getattr(module.potential, "committee_readouts", None)
    committee_size = len(committee) if isinstance(committee, torch.nn.ModuleList) else 0
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    source_checkpoint = torch.load(args.fixed_source_checkpoint, map_location="cpu")
    current = checkpoint["state_dict"]
    source = source_checkpoint["state_dict"]
    global_step = int(checkpoint.get("global_step", -1))

    groups = {
        name: compare_group(current, source, name)
        for name in ("e0", "original_readout", "committee", "backbone")
    }
    nonfinite = []
    for key, value in current.items():
        if value.is_floating_point() and not torch.isfinite(value).all():
            nonfinite.append(key)

    reasons = []
    if global_step != args.expected_step:
        reasons.append("global_step mismatch")
    if committee_size != args.expected_committee_size:
        reasons.append("committee head count mismatch")
    if groups["e0"]["tensor_count"] != 1 or groups["e0"]["changed_tensor_count"]:
        reasons.append("fixed E0 changed")
    if (
        not groups["original_readout"]["tensor_count"]
        or groups["original_readout"]["changed_tensor_count"]
    ):
        reasons.append("original readout was not frozen")
    if (
        not groups["committee"]["tensor_count"]
        or not groups["committee"]["changed_tensor_count"]
    ):
        reasons.append("committee readouts did not update")
    if (
        not groups["backbone"]["tensor_count"]
        or not groups["backbone"]["changed_tensor_count"]
    ):
        reasons.append("backbone did not update")
    if nonfinite:
        reasons.append("checkpoint contains non-finite tensors")

    result = {
        "status": "failed" if reasons else "passed",
        "reasons": reasons,
        "checkpoint": str(args.checkpoint.resolve()),
        "fixed_source_checkpoint": str(args.fixed_source_checkpoint.resolve()),
        "load_device": "cpu",
        "full_module_load": True,
        "global_step": global_step,
        "expected_step": args.expected_step,
        "committee_head_count": committee_size,
        "expected_committee_size": args.expected_committee_size,
        "groups": groups,
        "nonfinite_tensor_count": len(nonfinite),
        "nonfinite_tensor_examples": nonfinite[:10],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(result, indent=2))
    return 2 if reasons else 0


if __name__ == "__main__":
    raise SystemExit(main())
