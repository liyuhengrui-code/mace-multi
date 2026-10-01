"""Provenance-locked MACE/GET representation cache pipeline."""

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
from e3nn import o3

from .get_encoder import GETConfigurationEncoder
from .irrep_whitening import ElementIrrepWhitener
from .lacl_alignment import audit_geometry_pairs
from .mace_irreps import LayerFeatures, layer_irreps


SCHEMA = "mace-equivariant-representation-v1"


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _torch_save(path: Path, payload) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _as_numpy(value, dtype=None) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    result = np.asarray(value, dtype=dtype)
    return result


def _validate_bridge(numbers, positions, ptr, uids, layers) -> None:
    atom_count = len(numbers)
    if numbers.ndim != 1 or numbers.dtype.kind not in "iu":
        raise ValueError("Atomic numbers must be a one-dimensional integer array")
    if positions.shape != (atom_count, 3) or not np.isfinite(positions).all():
        raise ValueError("Positions do not match the atomic ordering")
    if (
        ptr.ndim != 1
        or ptr.dtype.kind not in "iu"
        or len(ptr) < 2
        or ptr[0] != 0
        or ptr[-1] != atom_count
        or np.any(np.diff(ptr) <= 0)
    ):
        raise ValueError("Invalid structure ptr bridge")
    if len(uids) != len(ptr) - 1 or len(set(uids)) != len(uids):
        raise ValueError("UID ordering does not match the ptr bridge")
    for index, item in enumerate(layers):
        if item.scalars.shape[0] != atom_count or item.vectors.shape != (
            atom_count,
            item.vectors.shape[1],
            3,
        ):
            raise ValueError(f"Layer {index} does not match the atomic ordering")
        scalar_finite = (
            bool(torch.isfinite(item.scalars).all())
            if isinstance(item.scalars, torch.Tensor)
            else bool(np.isfinite(item.scalars).all())
        )
        vector_finite = (
            bool(torch.isfinite(item.vectors).all())
            if isinstance(item.vectors, torch.Tensor)
            else bool(np.isfinite(item.vectors).all())
        )
        if not scalar_finite or not vector_finite:
            raise ValueError(f"Layer {index} contains non-finite values")


@dataclass(frozen=True)
class CachedLayer:
    irreps: str
    scalars: np.ndarray
    vectors: np.ndarray


@dataclass(frozen=True)
class AtomicCache:
    path: Path
    receipt: dict
    numbers: np.ndarray
    positions: np.ndarray
    ptr: np.ndarray
    uids: Tuple[str, ...]
    layers: Tuple[CachedLayer, ...]

    def torch_numbers(self, start: Optional[int] = None, stop: Optional[int] = None):
        selection = slice(start, stop)
        return torch.as_tensor(np.array(self.numbers[selection], copy=True), dtype=torch.long)

    def torch_layers(
        self, start: Optional[int] = None, stop: Optional[int] = None
    ) -> Tuple[LayerFeatures, ...]:
        selection = slice(start, stop)
        return tuple(
            LayerFeatures(
                torch.as_tensor(np.array(item.scalars[selection], copy=True)),
                torch.as_tensor(np.array(item.vectors[selection], copy=True)),
                o3.Irreps(item.irreps),
            )
            for item in self.layers
        )


def write_atomic_cache(
    output,
    layers: Sequence[LayerFeatures],
    numbers,
    positions,
    ptr,
    uids,
    *,
    pool_digest: str,
    checkpoint_digest: str,
    source_split: str = "train",
    labels_read: bool = False,
    validation_or_test_used: bool = False,
) -> Path:
    if source_split != "train":
        raise ValueError("MACE representation statistics require the training split")
    if labels_read:
        raise ValueError("MACE acquisition representation must not read labels")
    if validation_or_test_used:
        raise ValueError("MACE acquisition representation must not use validation/test data")
    if not pool_digest or not checkpoint_digest:
        raise ValueError("Pool and checkpoint digests are required")
    output = Path(output)
    if (output / "RECEIPT.json").exists():
        raise ValueError("Atomic cache is immutable once RECEIPT.json exists")
    numbers_array = _as_numpy(numbers)
    positions_array = _as_numpy(positions)
    ptr_array = _as_numpy(ptr, np.int64)
    uid_tuple = tuple(map(str, uids))
    _validate_bridge(numbers_array, positions_array, ptr_array, uid_tuple, layers)
    output.mkdir(parents=True, exist_ok=True)
    files = {}

    def save(name, array):
        path = output / name
        np.save(path, array, allow_pickle=False)
        files[name] = sha256_file(path)

    save("numbers.npy", numbers_array.astype(np.int64, copy=False))
    save("positions.npy", positions_array)
    save("ptr.npy", ptr_array)
    save("uids.npy", np.asarray(uid_tuple, dtype=np.str_))
    layout = []
    for index, item in enumerate(layers):
        scalar_file = f"layer_{index}_scalars.npy"
        vector_file = f"layer_{index}_vectors.npy"
        save(scalar_file, _as_numpy(item.scalars))
        save(vector_file, _as_numpy(item.vectors))
        layout.append(
            {
                "layer": index,
                "irreps": str(item.irreps),
                "scalar_file": scalar_file,
                "vector_file": vector_file,
            }
        )
    receipt = {
        "schema": SCHEMA,
        "kind": "raw_mace_atomic_cache",
        "source_split": source_split,
        "labels_read": False,
        "validation_or_test_used": False,
        "pool_digest": pool_digest,
        "checkpoint_digest": checkpoint_digest,
        "structure_count": len(uid_tuple),
        "atom_count": len(numbers_array),
        "layer_layout": layout,
        "files": files,
    }
    _write_json(output / "RECEIPT.json", receipt)
    return output


def load_atomic_cache(
    path,
    *,
    expected_pool_digest: Optional[str] = None,
    expected_checkpoint_digest: Optional[str] = None,
) -> AtomicCache:
    path = Path(path)
    receipt_path = path / "RECEIPT.json"
    if not receipt_path.exists():
        raise ValueError("Atomic cache has no completed receipt")
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("schema") != SCHEMA or receipt.get("kind") != "raw_mace_atomic_cache":
        raise ValueError("Unknown atomic cache schema")
    if (
        receipt.get("source_split") != "train"
        or receipt.get("labels_read") is not False
        or receipt.get("validation_or_test_used") is not False
    ):
        raise ValueError("Atomic cache is not training-geometry-only and label-free")
    if expected_pool_digest is not None and receipt["pool_digest"] != expected_pool_digest:
        raise ValueError("Atomic cache pool digest changed")
    if (
        expected_checkpoint_digest is not None
        and receipt["checkpoint_digest"] != expected_checkpoint_digest
    ):
        raise ValueError("Atomic cache checkpoint digest changed")
    for name, expected in receipt["files"].items():
        if not (path / name).exists() or sha256_file(path / name) != expected:
            raise ValueError(f"Atomic cache artifact changed: {name}")
    numbers = np.load(path / "numbers.npy", mmap_mode="r", allow_pickle=False)
    positions = np.load(path / "positions.npy", mmap_mode="r", allow_pickle=False)
    ptr = np.load(path / "ptr.npy", mmap_mode="r", allow_pickle=False)
    uids_array = np.load(path / "uids.npy", allow_pickle=False)
    layers = tuple(
        CachedLayer(
            item["irreps"],
            np.load(path / item["scalar_file"], mmap_mode="r", allow_pickle=False),
            np.load(path / item["vector_file"], mmap_mode="r", allow_pickle=False),
        )
        for item in receipt["layer_layout"]
    )
    uids = tuple(map(str, uids_array.tolist()))
    _validate_bridge(numbers, positions, ptr, uids, layers)
    if receipt["structure_count"] != len(uids) or receipt["atom_count"] != len(numbers):
        raise ValueError("Atomic cache counts changed")
    return AtomicCache(path, receipt, numbers, positions, ptr, uids, layers)


def fit_whitener(cache_path, output, *, chunk_atoms: int = 65536) -> Path:
    if chunk_atoms <= 0:
        raise ValueError("chunk_atoms must be positive")
    cache = load_atomic_cache(cache_path)

    def batches():
        for start in range(0, len(cache.numbers), chunk_atoms):
            stop = min(start + chunk_atoms, len(cache.numbers))
            yield cache.torch_layers(start, stop), cache.torch_numbers(start, stop)

    whitener = ElementIrrepWhitener.fit_batches(
        batches(),
        pool_digest=cache.receipt["pool_digest"],
        checkpoint_digest=cache.receipt["checkpoint_digest"],
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "whitener.pt"
    _torch_save(state_path, whitener.state_dict())
    receipt = {
        "schema": SCHEMA,
        "kind": "element_irrep_whitener",
        "labels_read": False,
        "validation_or_test_used": False,
        "input_cache_receipt_sha256": sha256_file(cache.path / "RECEIPT.json"),
        "pool_digest": cache.receipt["pool_digest"],
        "checkpoint_digest": cache.receipt["checkpoint_digest"],
        "chunk_atoms": chunk_atoms,
        "files": {"whitener.pt": sha256_file(state_path)},
    }
    _write_json(output / "RECEIPT.json", receipt)
    return output


def load_whitener(path, cache: AtomicCache) -> ElementIrrepWhitener:
    path = Path(path)
    receipt_path = path / "RECEIPT.json"
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("kind") != "element_irrep_whitener":
        raise ValueError("Unknown whitener receipt")
    actual_cache_receipt = sha256_file(cache.path / "RECEIPT.json")
    if receipt.get("input_cache_receipt_sha256") != actual_cache_receipt:
        raise ValueError("Whitener input cache receipt changed")
    for name, expected in receipt["files"].items():
        if sha256_file(path / name) != expected:
            raise ValueError(f"Whitener artifact changed: {name}")
    state = torch.load(path / "whitener.pt", map_location="cpu")
    return ElementIrrepWhitener.from_state_dict(
        state,
        expected_pool_digest=cache.receipt["pool_digest"],
        expected_checkpoint_digest=cache.receipt["checkpoint_digest"],
    )


def save_get_checkpoint(path, model: GETConfigurationEncoder, config: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _torch_save(
        path,
        {
            "schema": SCHEMA,
            "kind": "trained_get_encoder",
            "encoder_class": type(model).__name__,
            "config": dict(config),
            "state_dict": model.state_dict(),
            "trained_provenance": model.trained_provenance,
        },
    )
    return path


def _load_get_checkpoint(path, device="cpu") -> Tuple[GETConfigurationEncoder, dict]:
    payload = torch.load(path, map_location="cpu")
    if payload.get("schema") != SCHEMA or payload.get("kind") != "trained_get_encoder":
        raise ValueError("Unknown GET checkpoint schema")
    encoder_class = payload.get("encoder_class", "GETConfigurationEncoder")
    if encoder_class == "GETConfigurationEncoder":
        constructor = GETConfigurationEncoder
    elif encoder_class == "MACEVectorGET":
        from .vector_get import MACEVectorGET
        constructor = MACEVectorGET
    else:
        raise ValueError(f"Unknown GET encoder class: {encoder_class}")
    dtype = next(value.dtype for value in payload["state_dict"].values() if value.is_floating_point())
    model = constructor(**payload["config"]).to(device=device, dtype=dtype)
    model.load_state_dict(payload["state_dict"])
    if payload.get("trained_provenance") is not None:
        model.mark_trained(payload["trained_provenance"])
    return model.eval(), payload


def encode_get(
    cache_path,
    whitener_path,
    get_checkpoint,
    output,
    *,
    chunk_structures: int = 256,
    device: str = "cpu",
) -> Path:
    if chunk_structures <= 0:
        raise ValueError("chunk_structures must be positive")
    cache = load_atomic_cache(cache_path)
    whitener = load_whitener(whitener_path, cache)
    model, payload = _load_get_checkpoint(get_checkpoint, device=device)
    if model.trained_provenance is None:
        raise RuntimeError("Refusing encoding with an untrained GET checkpoint")
    expected_inputs = {
        "input_cache_receipt_sha256": sha256_file(cache.path / "RECEIPT.json"),
        "whitener_receipt_sha256": sha256_file(Path(whitener_path) / "RECEIPT.json"),
    }
    for name, expected in expected_inputs.items():
        if model.trained_provenance.get(name) != expected:
            raise ValueError(f"GET training input provenance changed or missing: {name}")
    scalar_dim = sum(layer.scalars.shape[1] for layer in cache.layers)
    if int(payload["config"]["scalar_dim"]) != scalar_dim:
        raise ValueError("GET scalar input dimension disagrees with MACE cache")
    dtype = next(model.parameters()).dtype
    features = []
    for structure_start in range(0, len(cache.uids), chunk_structures):
        structure_stop = min(structure_start + chunk_structures, len(cache.uids))
        atom_start = int(cache.ptr[structure_start])
        atom_stop = int(cache.ptr[structure_stop])
        layers = cache.torch_layers(atom_start, atom_stop)
        numbers = cache.torch_numbers(atom_start, atom_stop)
        transformed = whitener.transform(layers, numbers)
        scalar = torch.cat([item.scalars for item in transformed], dim=1).to(device=device, dtype=dtype)
        positions = torch.as_tensor(
            np.array(cache.positions[atom_start:atom_stop], copy=True), dtype=dtype, device=device
        )
        counts = torch.as_tensor(
            np.diff(np.asarray(cache.ptr[structure_start : structure_stop + 1])),
            dtype=torch.long,
        )
        batch = torch.repeat_interleave(torch.arange(len(counts)), counts).to(device)
        numbers = numbers.to(device)
        vectors = None
        if payload.get("encoder_class") == "MACEVectorGET":
            vectors = torch.cat([item.vectors for item in transformed], dim=1).to(device=device, dtype=dtype)
        features.append(
            model.acquisition_features(scalar, numbers, positions, batch, vectors).cpu().numpy()
        )
    configuration_features = np.concatenate(features).astype(np.float32, copy=False)
    if len(configuration_features) != len(cache.uids) or not np.isfinite(
        configuration_features
    ).all():
        raise ValueError("GET configuration feature bridge is incomplete")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "configuration_features.npy", configuration_features, allow_pickle=False)
    np.save(output / "uids.npy", np.asarray(cache.uids, dtype=np.str_), allow_pickle=False)
    receipt = {
        "schema": SCHEMA,
        "kind": "get_configuration_features",
        "labels_read": False,
        "validation_or_test_used": False,
        "input_cache_receipt_sha256": sha256_file(cache.path / "RECEIPT.json"),
        "whitener_receipt_sha256": sha256_file(Path(whitener_path) / "RECEIPT.json"),
        "get_checkpoint_sha256": sha256_file(get_checkpoint),
        "trained_get_provenance": model.trained_provenance,
        "shape": list(configuration_features.shape),
        "encoder_class": type(model).__name__,
        "mace_vector_channels_used": int(getattr(model, "vector_dim", 0)),
        "files": {
            "configuration_features.npy": sha256_file(output / "configuration_features.npy"),
            "uids.npy": sha256_file(output / "uids.npy"),
        },
    }
    _write_json(output / "RECEIPT.json", receipt)
    return output


def inspect_model(checkpoint, output) -> dict:
    checkpoint = Path(checkpoint)
    model = torch.load(checkpoint, map_location="cpu")
    irreps = layer_irreps(model)
    persistent_degrees = sorted({ir.l for value in irreps for _, ir in value})
    receipt = {
        "schema": SCHEMA,
        "kind": "mace_model_irrep_audit",
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint),
        "model_class": f"{model.__class__.__module__}.{model.__class__.__name__}",
        "num_interactions": int(model.num_interactions),
        "layer_irreps": [str(value) for value in irreps],
        "persistent_degrees": persistent_degrees,
        "has_persistent_l2": 2 in persistent_degrees,
        "spherical_harmonics_irreps": str(model.spherical_harmonics.irreps_out),
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(output, receipt)
    return receipt


def _read_jsonl(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect-model")
    inspect.add_argument("--checkpoint", required=True)
    inspect.add_argument("--output", required=True)
    fit = commands.add_parser("fit-whitener")
    fit.add_argument("--cache", required=True)
    fit.add_argument("--output", required=True)
    fit.add_argument("--chunk-atoms", type=int, default=65536)
    encode = commands.add_parser("encode-get")
    encode.add_argument("--cache", required=True)
    encode.add_argument("--whitener", required=True)
    encode.add_argument("--get-checkpoint", required=True)
    encode.add_argument("--output", required=True)
    encode.add_argument("--chunk-structures", type=int, default=256)
    encode.add_argument("--device", default="cpu")
    audit = commands.add_parser("audit-lacl-pairs")
    audit.add_argument("--source-jsonl", required=True)
    audit.add_argument("--target-jsonl", required=True)
    audit.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "inspect-model":
        inspect_model(args.checkpoint, args.output)
    elif args.command == "fit-whitener":
        fit_whitener(args.cache, args.output, chunk_atoms=args.chunk_atoms)
    elif args.command == "encode-get":
        encode_get(
            args.cache,
            args.whitener,
            args.get_checkpoint,
            args.output,
            chunk_structures=args.chunk_structures,
            device=args.device,
        )
    elif args.command == "audit-lacl-pairs":
        receipt = audit_geometry_pairs(
            _read_jsonl(args.source_jsonl), _read_jsonl(args.target_jsonl)
        ).receipt()
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        _write_json(output, receipt)


if __name__ == "__main__":
    main()
