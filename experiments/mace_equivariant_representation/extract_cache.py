"""Extract the complete, digest-pinned training-geometry MACE atom cache.

This stage never opens the oracle. Run it in screen; a completed receipt is
written only after every structure and every atomic irrep has been stored.
"""
import argparse
import fcntl
import inspect
import json
import os
from pathlib import Path
import time

import h5py
import numpy as np
import torch
from e3nn import o3

from .mace_irreps import LayerFeatures, layer_irreps, split_node_irreps
from .pipeline import (SCHEMA, _write_json, fit_whitener, load_atomic_cache,
                       load_whitener, sha256_file, write_atomic_cache)


def read_training_geometry(path, expected_digest, source_split):
    if source_split != "train":
        raise ValueError("Only the train split may be cached")
    if sha256_file(path) != expected_digest:
        raise ValueError("Training geometry digest mismatch")
    keys = ("numbers", "positions", "ptr", "uids", "frame_ids", "master_indices")
    with h5py.File(path, "r") as handle:
        if set(handle).difference(keys):
            raise ValueError("Geometry contains label or unsupported fields")
        arrays = {key: handle[key][:] for key in keys}
    for key in ("uids", "frame_ids"):
        arrays[key] = np.asarray([value.decode() if isinstance(value, bytes) else str(value)
                                  for value in arrays[key]], dtype=np.str_)
    ptr = arrays["ptr"]
    if (ptr.ndim != 1 or len(ptr) < 2 or ptr[0] != 0
            or ptr[-1] != len(arrays["numbers"]) or np.any(np.diff(ptr) <= 0)):
        raise ValueError("Invalid training atom pointer bridge")
    count = len(ptr) - 1
    if (len(arrays["uids"]) != count or len(set(arrays["uids"])) != count
            or len(arrays["frame_ids"]) != count or len(arrays["master_indices"]) != count):
        raise ValueError("Invalid training identity bridge")
    if arrays["positions"].shape != (len(arrays["numbers"]), 3):
        raise ValueError("Invalid training coordinates")
    if not np.isfinite(arrays["positions"]).all():
        raise ValueError("Nonfinite training coordinates")
    return arrays


class GeometryGraphs(torch.utils.data.Dataset):
    def __init__(self, arrays, model):
        from mace.tools.utils import AtomicNumberTable
        self.arrays = arrays
        self.table = AtomicNumberTable([int(z) for z in model.atomic_numbers])
        self.cutoff = float(model.r_max)
        self.heads = list(model.heads)

    def __len__(self):
        return len(self.arrays["ptr"]) - 1

    def __getitem__(self, index):
        from mace import data
        lo, hi = self.arrays["ptr"][index:index + 2]
        config = data.Configuration(atomic_numbers=self.arrays["numbers"][lo:hi],
                                    positions=self.arrays["positions"][lo:hi],
                                    cell=np.zeros((3, 3)), pbc=(False, False, False),
                                    head=self.heads[0])
        return data.AtomicData.from_config(config, self.table, self.cutoff, heads=self.heads)


def raw_equivariance_audit(model, arrays, device):
    """Recompute three real training geometries after independent rigid motions."""
    from mace.tools.torch_geometric.batch import Batch
    generator = torch.Generator().manual_seed(20260920)
    errors = []
    for index in sorted(set((0, (len(arrays["ptr"]) - 2) // 2, len(arrays["ptr"]) - 2))):
        lo, hi = arrays["ptr"][index:index + 2]
        number = arrays["numbers"][lo:hi]
        position = arrays["positions"][lo:hi]
        rotation, _ = torch.linalg.qr(torch.randn(3, 3, generator=generator))
        if torch.det(rotation) < 0:
            rotation[:, 0] *= -1
        permutation = torch.randperm(len(number), generator=generator).numpy()
        def compute(n, x):
            mini = {"numbers": n, "positions": x, "ptr": np.array([0, len(n)])}
            graph = Batch.from_data_list([GeometryGraphs(mini, model)[0]]).to(device)
            with torch.no_grad():
                return split_node_irreps(model, model(graph.to_dict(), compute_force=False)["node_feats"])
        original = compute(number, position)
        changed = compute(number[permutation], (position @ rotation.numpy().T + [2., -1., .5])[permutation])
        inverse = np.argsort(permutation)
        vector_rotation = o3.Irrep("1o").D_from_matrix(rotation).to(device)
        maxima = []
        for left, right in zip(original, changed):
            torch.testing.assert_close(left.scalars, right.scalars[inverse], rtol=1e-6, atol=1e-7)
            expected_vectors = left.vectors @ vector_rotation.T
            torch.testing.assert_close(expected_vectors, right.vectors[inverse], rtol=1e-6, atol=1e-7)
            maxima.append({"scalar_max_abs": float((left.scalars - right.scalars[inverse]).abs().max()),
                           "vector_max_abs": float((expected_vectors - right.vectors[inverse]).abs().max())
                           if left.vectors.numel() else 0.})
        errors.append({"pool_index": int(index), "layers": maxima})
    return {"passed": True, "source_split": "train", "independent_rotation_translation_permutation": errors}


def run(args):
    from mace.tools.torch_geometric.dataloader import DataLoader
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    arrays = read_training_geometry(args.geometry, args.expected_pool_sha256, "train")
    if len(arrays["ptr"]) - 1 != args.expected_count:
        raise ValueError("Training structure count differs from frozen protocol")
    checkpoint_digest = sha256_file(args.checkpoint)
    if checkpoint_digest != args.expected_checkpoint_sha256:
        raise ValueError("MACE checkpoint digest mismatch")
    raw_path = output / "raw_cache"
    if not (raw_path / "RECEIPT.json").exists():
        model = torch.load(args.checkpoint, map_location="cpu").double().eval().to(args.device)
        audit = raw_equivariance_audit(model, arrays, args.device)
        _write_json(output / "real_equivariance_audit.json", audit)
        layout = layer_irreps(model)
        atom_count = len(arrays["numbers"])
        layers = tuple(LayerFeatures(np.empty((atom_count, sum(m for m, ir in value if ir.l == 0))),
                                     np.empty((atom_count, sum(m for m, ir in value if ir.l == 1), 3)), value)
                       for value in layout)
        loader = DataLoader(GeometryGraphs(arrays, model), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers)
        cursor = 0
        structure_cursor = 0
        start = time.monotonic()
        for batch_index, graph in enumerate(loader):
            graph = graph.to(args.device)
            with torch.no_grad():
                result = split_node_irreps(model, model(graph.to_dict(), compute_force=False)["node_feats"])
            size = len(result[0].scalars)
            for target, source in zip(layers, result):
                target.scalars[cursor:cursor + size] = source.scalars.cpu().numpy()
                target.vectors[cursor:cursor + size] = source.vectors.cpu().numpy()
            cursor += size
            structure_cursor += graph.num_graphs
            if cursor != arrays["ptr"][structure_cursor]:
                raise ValueError("Extraction lost the structure-to-atom ordering")
            if batch_index % 10 == 0 or structure_cursor == args.expected_count:
                progress = {"phase": "raw_mace_extraction", "structures": structure_cursor,
                            "total": args.expected_count, "atoms": cursor,
                            "elapsed_seconds": time.monotonic() - start, "pid": os.getpid()}
                print(json.dumps(progress), flush=True)
                _write_json(output / "STATUS.json", progress)
        if cursor != atom_count or structure_cursor != args.expected_count:
            raise ValueError("Incomplete MACE extraction")
        write_atomic_cache(raw_path, layers, arrays["numbers"], arrays["positions"], arrays["ptr"],
                           arrays["uids"], pool_digest=args.expected_pool_sha256,
                           checkpoint_digest=checkpoint_digest)
        _write_json(output / "EXTRACTION.json", {
            "schema": SCHEMA, "structure_count": structure_cursor, "atom_count": cursor,
            "geometry": str(Path(args.geometry).resolve()), "checkpoint": str(Path(args.checkpoint).resolve()),
            "source_sha256": sha256_file(__file__), "mace_model_source_sha256": sha256_file(inspect.getfile(type(model))),
            "frame_ids_sha256": __import__("hashlib").sha256("\n".join(arrays["frame_ids"]).encode()).hexdigest(),
            "labels_read": False, "cache_dtype": "float64", "layer_irreps": [str(v) for v in layout]})
        del model, layers, result, graph
        if str(args.device).startswith("cuda"):
            torch.cuda.empty_cache()
    cache = load_atomic_cache(raw_path, expected_pool_digest=args.expected_pool_sha256,
                              expected_checkpoint_digest=checkpoint_digest)
    if not (output / "whitener/RECEIPT.json").exists():
        _write_json(output / "STATUS.json", {"phase": "fitting_whitener", "pid": os.getpid()})
        fit_whitener(raw_path, output / "whitener", chunk_atoms=65536)
    whitener = load_whitener(output / "whitener", cache)
    transformed = whitener.transform(cache.torch_layers(0, 256), cache.torch_numbers(0, 256))
    if not all(torch.isfinite(x.scalars).all() and torch.isfinite(x.vectors).all() for x in transformed):
        raise ValueError("Nonfinite whitened features")
    _write_json(output / "CACHE_AND_WHITENER_COMPLETED.json", {
        "passed": True, "structures": args.expected_count, "atoms": len(cache.numbers),
        "raw_receipt_sha256": sha256_file(raw_path / "RECEIPT.json"),
        "whitener_receipt_sha256": sha256_file(output / "whitener/RECEIPT.json"),
        "labels_read": False, "new_label_jobs": 0, "get_training_started": False,
        "selection_started": False, "mace_training_started": False})
    _write_json(output / "STATUS.json", {"phase": "cache_and_whitener_complete", "pid": os.getpid()})
    print("Cache and whitener complete; GET training and acquisition have NOT started.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--expected-pool-sha256", required=True)
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument("--expected-count", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Invalid loader settings")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "cache_controller.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
