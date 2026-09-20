"""Durable vector-GET -> unchanged ActiveFT -> matched MACE 131/262 workflow."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd

from .pipeline import _write_json, sha256_file, load_atomic_cache, load_whitener


LEGACY = Path("/mnt/public/lyh/home/workspace/rlyh/model_ini_dorts/experiments/swap_threelevel_maxherding_20260918")
MODULE = "experiments.mace_equivariant_representation"


def nested_indices(pool_keys, increment_keys, prefix, total):
    keys = list(map(str, pool_keys))
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate candidate identities")
    mapping = {value: i for i, value in enumerate(keys)}
    increment_keys = list(map(str, increment_keys))
    if any(key not in mapping for key in increment_keys):
        raise ValueError("Selection contains an unknown candidate")
    result = np.r_[np.asarray(prefix, dtype=np.int64), [mapping[key] for key in increment_keys]].astype(np.int64)
    if len(result) != total or len(np.unique(result)) != total or (result < 0).any() or (result >= len(keys)).any():
        raise ValueError("Wrong nested budget or duplicate/prefix reselection")
    return result


def require_encoder_ready(directory, *, expected_protocol=None):
    directory = Path(directory)
    receipt = json.loads((directory / "COMPLETED.json").read_text())
    quality = json.loads((directory / "QUALITY.json").read_text())
    if not receipt.get("passed") or not quality.get("passed") or quality.get("smoke"):
        raise ValueError("Representation quality gate did not pass")
    if receipt.get("mace_vector_channels_used", 0) <= 0:
        raise ValueError("Representation did not use MACE vector channels")
    for key, file in (("checkpoint_sha256", "trained_get.pt"), ("quality_sha256", "QUALITY.json"),
                       ("protocol_sha256", "PROTOCOL.json")):
        if sha256_file(directory / file) != receipt[key]:
            raise ValueError(f"Trained representation artifact changed: {file}")
    if expected_protocol is not None and json.loads((directory / "PROTOCOL.json").read_text()) != expected_protocol:
        raise ValueError("Completed GET upstream inputs or training protocol changed")
    return directory / "trained_get.pt"


def assert_matched_config(config, baseline):
    ignored = {"method", "run_name", "train_npz", "train_npz_sha256"}
    changed = [key for key in baseline if key not in ignored and config.get(key) != baseline[key]]
    if changed:
        raise ValueError(f"Training is not matched to baseline: {changed}")


def legacy_runtime():
    if str(LEGACY) not in sys.path:
        sys.path.insert(0, str(LEGACY))
    import reactive_pes_atomic_experiment as legacy
    legacy.verify_code()
    return legacy


def command(module, **kwargs):
    result = [sys.executable, "-u", "-m", MODULE + "." + module]
    for key, value in kwargs.items():
        result.extend(["--" + key.replace("_", "-"), str(value)])
    return result


def run_stage(root, legacy, gpu, name, argv):
    logfile = root / "logs" / f"{name}.log"
    logfile.parent.mkdir(parents=True, exist_ok=True)
    _write_json(root / "STATUS.json", {"phase": "waiting_for_gpu", "stage": name, "gpu": gpu})
    with legacy.gpu_lock(gpu) as lock, logfile.open("a", buffering=1) as log:
        if (root / "STOP").exists():
            raise RuntimeError("Workflow STOP present")
        child = subprocess.Popen(list(map(str, argv)), env=legacy.environment(gpu),
                                  cwd=Path(__file__).resolve().parents[2], stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1,
                                  pass_fds=(lock.fileno(),))
        status = {"phase": name, "gpu": gpu, "pid": child.pid, "command": list(map(str, argv)),
                  "logfile": str(logfile), "started_unix": time.time()}
        _write_json(root / "STATUS.json", status)
        print(json.dumps(status), flush=True)
        for line in child.stdout:
            log.write(line)
            print(line, end="", flush=True)
        code = child.wait()
        if code:
            raise RuntimeError(f"Stage {name} exited {code}; see {logfile}")


def verify_feature_receipt(directory, checkpoint, *, expected_inputs):
    receipt = json.loads((directory / "RECEIPT.json").read_text())
    if receipt.get("get_checkpoint_sha256") != sha256_file(checkpoint) or receipt.get("mace_vector_channels_used", 0) <= 0:
        raise ValueError("Feature encoder or vector usage changed")
    if any(receipt.get(key) != value for key, value in expected_inputs.items()):
        raise ValueError("Feature upstream inputs changed")
    for name, expected in receipt["files"].items():
        if sha256_file(directory / name) != expected:
            raise ValueError(f"Feature artifact changed: {name}")
    return receipt


def verify_selection_dependencies(receipt, features, source_checkpoint):
    expected = {"feature_receipt_sha256": sha256_file(features / "RECEIPT.json"),
                "acquisition_checkpoint_sha256": sha256_file(source_checkpoint)}
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError("Selection upstream inputs changed")


def require_pes_ready(directory, expected_inputs):
    directory = Path(directory)
    receipt = json.loads((directory / "COMPLETED.json").read_text())
    inputs = json.loads((directory / "INPUTS.json").read_text())
    if inputs != expected_inputs or receipt.get("inputs") != expected_inputs:
        raise ValueError("Completed PES upstream training inputs changed")
    checkpoint = directory / "best_ema.model"
    if not receipt.get("convergence_gate_passed") or receipt.get("model_sha256") != sha256_file(checkpoint):
        raise ValueError("PES training did not pass the matched completion gate")
    return checkpoint


def pes_input_pins(directory, cfg, legacy):
    return dict(config_sha256=sha256_file(directory / "config.json"), train_sha256=sha256_file(cfg["train_npz"]),
                source_sha256=sha256_file(cfg["source"]), code_sha256=sha256_file(legacy.ATOMIC_SOURCE / "train_atomic_af.py"),
                code_manifest_sha256=sha256_file(legacy.ROOT / "CODE.json"),
                validation_geometry_sha256=sha256_file(legacy.DATASET / "val/geometry.h5"),
                validation_oracle_sha256=sha256_file(legacy.DATASET / "val/oracle.h5"))


def selector_attempt(directory):
    """Preserve partial publications, then retry from a clean selector directory."""
    attempt = Path(directory) / "selector"
    expected = [attempt / ("manifest" + suffix) for suffix in
                (".csv", ".centroids.pt", ".optimization.csv", ".summary.json")]
    if attempt.exists() and any(attempt.iterdir()):
        complete = all(path.is_file() and path.stat().st_size > 0 for path in expected)
        if complete:
            try:
                complete = isinstance(json.loads(expected[-1].read_text()), dict)
            except (ValueError, UnicodeError):
                complete = False
        if not complete:
            backup = attempt.with_name(f"selector.interrupted.{time.time_ns()}")
            attempt.rename(backup)
            print(f"Preserved incomplete selector attempt at {backup}", flush=True)
    attempt.mkdir(parents=True, exist_ok=True)
    return attempt


def select(root, legacy, gpu, count, prefix, features, source_checkpoint):
    directory = root / f"activeft_{count}"
    rows = legacy.manifest()
    uids = np.load(features / "uids.npy", allow_pickle=False)
    if not np.array_equal(uids, rows.uid.astype(str).to_numpy()):
        raise ValueError("Encoded feature identities differ from training manifest")
    if (directory / "selection/COMPLETED.json").exists():
        selected = legacy.read_selection(directory)
        verify_selection_dependencies(json.loads((directory / "selection/COMPLETED.json").read_text()),
                                      features, source_checkpoint)
        if len(selected) != count or not np.array_equal(selected[:len(prefix)], prefix):
            raise ValueError("Resumed nested selection changed")
        return directory, selected
    attempt = selector_attempt(directory)
    pool = rows[["frame_id", "parent_id", "master_index", "uid"]].rename(columns={"frame_id": "key"})
    pool.to_csv(attempt / "pool.csv", index=False)
    (attempt / "keys.txt").write_text("\n".join(pool.key.astype(str)) + "\n")
    outfile = attempt / "manifest.csv"
    argv = [sys.executable, "-u", legacy.SELECTORS / "run_activeft_selection.py",
            "--features", features / "configuration_features.npy", "--ordered-keys", attempt / "keys.txt",
            "--pool-manifest", attempt / "pool.csv", "--output-manifest", outfile,
            "--budget", count - len(prefix), "--seed", 42, "--device", "cuda",
            "--steps", 100, "--temperature", .07, "--learning-rate", .001,
            "--balance", 1, "--candidate-batch", 100000]
    if len(prefix):
        pool.iloc[prefix].to_csv(attempt / "history.csv", index=False)
        argv += ["--exclude-manifest", attempt / "history.csv"]
    if not outfile.exists():
        run_stage(root, legacy, gpu, f"activeft_selection_{count}", argv)
    summary = json.loads(outfile.with_suffix(".summary.json").read_text())
    expected = dict(features_sha256=sha256_file(features / "configuration_features.npy"),
                    ordered_keys_sha256=sha256_file(attempt / "keys.txt"),
                    exclude_manifest_sha256=sha256_file(attempt / "history.csv") if len(prefix) else None,
                    selector_sha256=sha256_file(legacy.SELECTORS / "run_activeft_selection.py"),
                    seed=42, steps=100, temperature=.07, learning_rate=.001, balance=1.,
                    candidate_batch=100000, repulsion_mode="all_centres", nearest_topk=128,
                    new_selected_count=count - len(prefix), excluded_count=len(prefix))
    if any(summary.get(key) != value for key, value in expected.items()):
        raise ValueError("ActiveFT upstream inputs or selection protocol changed")
    selected = nested_indices(pool.key, pd.read_csv(outfile).key, prefix, count)
    legacy.save_selection(directory, rows, selected, {
        "method": "global_mace_vector_get_activeft", "role_tier_stratified": False,
        "prefix_count": len(prefix), "mace_vector_channels_used": 128,
        "feature_receipt_sha256": sha256_file(features / "RECEIPT.json"),
        "acquisition_checkpoint_sha256": sha256_file(source_checkpoint), "new_label_jobs": 0,
        "selector_summary_sha256": sha256_file(outfile.with_suffix(".summary.json"))})
    return directory, selected


def run(args):
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    legacy = legacy_runtime()
    legacy.verify_dataset()
    if sha256_file(legacy.PRIOR) != legacy.PRIOR_SHA:
        raise ValueError("Fixed acquisition/training prior changed")
    parent_cache = Path(args.initial_cache_root).resolve()
    geometry = legacy.DATASET / "train/geometry.h5"
    manifest = legacy.DATASET / "train/manifest.csv"
    protocol = {"method": "mace_vector_get_adaptation_global_activeft", "budgets": [131, 262],
                "dataset_artifacts_sha256": legacy.DATASET_SHA, "geometry_sha256": sha256_file(geometry),
                "initial_model_sha256": legacy.PRIOR_SHA, "new_label_jobs": 0,
                "representation_target_labels_used": False, "gpu": args.gpu,
                "code": {file.name: sha256_file(file) for file in sorted(Path(__file__).parent.glob("*.py"))
                         if not file.name.startswith("test_")},
                "selection": {"seed": 42, "steps": 100, "temperature": .07, "lr": .001,
                              "balance": 1., "candidate_batch": 100000},
                "training_settings": {str(n): legacy.budget_settings(n) for n in (131, 262)},
                "round2_acquisition": "own_131_best_EMA_reextract_refit_retrain_GET",
                "PES_training_initialization": "same_fixed_prior_every_budget"}
    legacy.frozen_json(root / "PROTOCOL.json", protocol)
    prefix = np.empty(0, dtype=np.int64)
    source_checkpoint = legacy.PRIOR
    for count in (131, 262):
        if (root / "STOP").exists():
            raise RuntimeError("Workflow STOP present")
        cache = parent_cache if count == 131 else root / "cache_262"
        if not (cache / "CACHE_AND_WHITENER_COMPLETED.json").exists():
            run_stage(root, legacy, args.gpu, f"mace_cache_whiten_{count}", command(
                "extract_cache", geometry=geometry, checkpoint=source_checkpoint,
                expected_pool_sha256=protocol["geometry_sha256"],
                expected_checkpoint_sha256=sha256_file(source_checkpoint), expected_count=legacy.POOL_COUNT,
                output=cache, device="cuda:0", batch_size=128, workers=4))
        raw = load_atomic_cache(cache / "raw_cache", expected_pool_digest=protocol["geometry_sha256"],
                                expected_checkpoint_digest=sha256_file(source_checkpoint))
        whitener = load_whitener(cache / "whitener", raw)
        from .train_vector_get import training_split, training_protocol
        _, held_ids = training_split(raw, manifest)
        expected_get = training_protocol(raw, whitener, cache_path=cache / "raw_cache", whitener_path=cache / "whitener",
                                        mace_checkpoint=source_checkpoint, manifest=manifest, heldout_count=len(held_ids))
        del raw, whitener
        get_dir = root / f"get_{count}"
        if not (get_dir / "COMPLETED.json").exists():
            run_stage(root, legacy, args.gpu, f"get_denoising_{count}", command(
                "train_vector_get", cache=cache / "raw_cache", whitener=cache / "whitener",
                mace_checkpoint=source_checkpoint, manifest=manifest, output=get_dir, device="cuda:0"))
        get_checkpoint = require_encoder_ready(get_dir, expected_protocol=expected_get)
        features = root / f"features_{count}"
        if not (features / "RECEIPT.json").exists():
            run_stage(root, legacy, args.gpu, f"encode_vector_get_{count}",
                      [sys.executable, "-u", "-m", MODULE + ".pipeline", "encode-get",
                       "--cache", cache / "raw_cache", "--whitener", cache / "whitener",
                       "--get-checkpoint", get_checkpoint, "--output", features,
                       "--chunk-structures", 64, "--device", "cuda:0"])
        verify_feature_receipt(features, get_checkpoint, expected_inputs={key: expected_get[key] for key in
                               ("input_cache_receipt_sha256", "whitener_receipt_sha256")})
        directory, prefix = select(root, legacy, args.gpu, count, prefix, features, source_checkpoint)
        method = f"mace_vector_get_activeft_{count}"
        legacy.prepare_training(directory, method, count)
        cfg = json.loads((directory / "config.json").read_text())
        assert_matched_config(cfg, legacy.training_config(method, count, directory))
        worker = [sys.executable, "-u", legacy.__file__, "worker", "train", "--round-dir", directory]
        if not (directory / "smoke/SMOKE.json").exists():
            run_stage(root, legacy, args.gpu, f"mace_smoke_{count}", [*worker, "--smoke"])
        if not (directory / "training/COMPLETED.json").exists():
            run_stage(root, legacy, args.gpu, f"mace_training_{count}", worker)
        source_checkpoint = require_pes_ready(directory / "training", pes_input_pins(directory, cfg, legacy))
    legacy.frozen_json(root / "COMPLETED.json", {"passed": True, "budgets": [131, 262], "new_label_jobs": 0})
    _write_json(root / "STATUS.json", {"phase": "complete", "budgets": [131, 262]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--initial-cache-root", required=True)
    parser.add_argument("--gpu", type=int, default=7)
    args = parser.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "controller.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args)
        except Exception as error:
            _write_json(root / "STATUS.json", {"phase": "failed", "error": str(error), "pid": os.getpid()})
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
