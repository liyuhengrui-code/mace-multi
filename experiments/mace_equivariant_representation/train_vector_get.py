"""Train the vector GET adaptation on noisy training geometry, never DFT labels."""
import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

from .denoising import GeometryScoreModel, group_split, noise_loss, quality_gate
from .extract_cache import GeometryGraphs
from .get_encoder import _scatter_sum, state_dict_sha256
from .pipeline import (_torch_save, _write_json, load_atomic_cache, load_whitener,
                       save_get_checkpoint, sha256_file)
from .vector_get import MACEVectorGET


def load_training_state(path, expected_pins):
    state = torch.load(path, map_location="cpu")
    if state["pins"] != expected_pins:
        raise ValueError("GET training inputs or configuration changed on resume")
    return state


def training_split(cache, manifest, eval_count=512):
    rows = pd.read_csv(manifest, usecols=["uid", "leakage_group", "parent_aliases", "split"], keep_default_na=False)
    if tuple(rows.uid) != cache.uids or not rows.split.eq("train").all():
        raise ValueError("Denoising manifest is not the ordered training pool")
    training_ids, held_ids = group_split(rows.leakage_group.to_numpy(), seed=42)
    train_parents = {v for row in rows.iloc[training_ids].parent_aliases for v in row.split("|")}
    held_parents = {v for row in rows.iloc[held_ids].parent_aliases for v in row.split("|")}
    if train_parents & held_parents:
        raise ValueError("Denoising parent groups overlap")
    return training_ids, np.random.default_rng(43).permutation(held_ids)[:eval_count]


def training_protocol(cache, whitener, *, cache_path, whitener_path, mace_checkpoint,
                      manifest, heldout_count, steps=4000, batch_size=32, eval_every=250, smoke=False):
    """One source of truth for training AND completed-checkpoint reuse gates."""
    config = dict(scalar_dim=sum(x.scalars.shape[1] for x in cache.layers),
                  vector_dim=sum(x.vectors.shape[1] for x in cache.layers),
                  atomic_numbers=whitener.elements, hidden_dim=128, radial_dim=64,
                  num_rbf=32, num_heads=4, num_layers=3, cutoff=7., sparse_k=3, dropout=.1,
                  vector_scale=1.)
    settings = dict(steps=steps, batch_size=batch_size, eval_count=heldout_count,
                    eval_every=eval_every, learning_rate=1e-4, minimum_lr=1e-6,
                    seed=42, sigma_min=.01, sigma_max=1., sigma_levels=50, smoke=smoke)
    pins = {"input_cache_receipt_sha256": sha256_file(Path(cache_path) / "RECEIPT.json"),
            "whitener_receipt_sha256": sha256_file(Path(whitener_path) / "RECEIPT.json"),
            "mace_checkpoint_sha256": sha256_file(mace_checkpoint),
            "manifest_sha256": sha256_file(manifest), "config": config, "settings": settings,
            "code": {name: sha256_file(Path(__file__).with_name(name)) for name in
                     ("train_vector_get.py", "denoising.py", "vector_get.py", "get_encoder.py",
                      "mace_irreps.py", "irrep_whitening.py", "pipeline.py")}}
    return json.loads(json.dumps(pins))


def make_batch(cache, indices, mace, generator, device, *, sigma_min=.01, sigma_max=1.):
    from mace.tools.torch_geometric.batch import Batch
    counts = np.array([int(cache.ptr[i + 1] - cache.ptr[i]) for i in indices])
    positions = np.concatenate([cache.positions[cache.ptr[i]:cache.ptr[i + 1]] for i in indices])
    numbers = np.concatenate([cache.numbers[cache.ptr[i]:cache.ptr[i + 1]] for i in indices])
    levels = torch.randint(50, (len(indices),), generator=generator)
    sigmas = torch.logspace(math.log10(sigma_min), math.log10(sigma_max), 50)[levels]
    noise = torch.randn((len(numbers), 3), generator=generator, dtype=torch.float64)
    noisy = positions + (noise * torch.repeat_interleave(sigmas, torch.from_numpy(counts))[:, None]).numpy()
    arrays = {"numbers": numbers, "positions": noisy, "ptr": np.r_[0, counts.cumsum()]}
    dataset = GeometryGraphs(arrays, mace)
    graph = Batch.from_data_list([dataset[i] for i in range(len(indices))]).to(device)
    return graph, torch.as_tensor(numbers, device=device, dtype=torch.long), noise.to(device)


def evaluate(model, cache, indices, device, batch_size):
    model.eval()
    rng = torch.Generator().manual_seed(2026092042)
    total = zero = 0.
    for start in range(0, len(indices), batch_size):
        ids = indices[start:start + batch_size]
        graph, numbers, noise = make_batch(cache, ids, model.mace, rng, device)
        with torch.enable_grad():
            energy, _ = model(graph, numbers)
            value, _ = noise_loss(energy, graph.positions, noise, graph.batch, training=False)
        total += float(value.detach()) * len(ids)
        zero += float(.5 * noise.square().sum())
    return total / len(indices), zero / len(indices)


def encoder_audit(encoder, cache, whitener, indices, device):
    from .mace_irreps import LayerFeatures
    ids = indices[:8]
    atom_indices = np.concatenate([np.arange(cache.ptr[i], cache.ptr[i + 1]) for i in ids])
    counts = np.array([cache.ptr[i + 1] - cache.ptr[i] for i in ids])
    numbers = torch.tensor(np.asarray(cache.numbers[atom_indices]), dtype=torch.long)
    layers = tuple(LayerFeatures(torch.tensor(np.asarray(x.scalars[atom_indices])),
                                 torch.tensor(np.asarray(x.vectors[atom_indices])),
                                 __import__("e3nn").o3.Irreps(x.irreps)) for x in cache.layers)
    transformed = whitener.transform(layers, numbers)
    scalar = torch.cat([x.scalars for x in transformed], 1).to(device)
    vectors = torch.cat([x.vectors for x in transformed], 1).to(device)
    numbers = numbers.to(device)
    positions = torch.tensor(np.asarray(cache.positions[atom_indices]), device=device)
    batch = torch.repeat_interleave(torch.arange(len(ids)), torch.from_numpy(counts)).to(device)
    encoder.eval()
    vectors.requires_grad_(True)
    reference = encoder(scalar, numbers, positions, batch, vectors).configuration_embedding
    gradient = torch.autograd.grad(reference[:, 0].sum(), vectors)[0]
    with torch.no_grad():
        zero = encoder(scalar, numbers, positions, batch, torch.zeros_like(vectors)).configuration_embedding
        q, _ = torch.linalg.qr(torch.randn(3, 3, generator=torch.Generator().manual_seed(29)))
        q = q.to(device)
        permutation = torch.arange(len(numbers) - 1, -1, -1, device=device)
        moved = encoder(scalar[permutation], numbers[permutation],
                         (positions @ q.T + 2)[permutation], batch[permutation],
                         (vectors @ q.T)[permutation]).configuration_embedding
    return dict(vector_ablation=float((reference - zero).abs().max()),
                invariance_error=float((reference - moved).abs().max()),
                feature_std=float(reference.std(0, unbiased=False).square().mean().sqrt()),
                min_channel_gradient=float(gradient.abs().sum((0, 2)).min()),
                vector_channels=encoder.vector_dim)


def train(args):
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    cache = load_atomic_cache(args.cache)
    whitener = load_whitener(args.whitener, cache)
    if sha256_file(args.mace_checkpoint) != cache.receipt["checkpoint_digest"]:
        raise ValueError("GET backbone differs from cache backbone")
    training_ids, held_ids = training_split(cache, args.manifest, args.eval_count)
    pins = training_protocol(cache, whitener, cache_path=args.cache, whitener_path=args.whitener,
                             mace_checkpoint=args.mace_checkpoint, manifest=args.manifest,
                             heldout_count=len(held_ids), steps=args.steps, batch_size=args.batch_size,
                             eval_every=args.eval_every, smoke=args.smoke)
    config = pins["config"]
    protocol = output / "PROTOCOL.json"
    if protocol.exists() and json.loads(protocol.read_text()) != pins:
        raise ValueError("Registered GET protocol changed")
    _write_json(protocol, pins)
    np.savez(output / "geometry_split.npz", training_indices=training_ids, heldout_indices=held_ids)
    encoder = MACEVectorGET(**config).double().to(args.device)
    initial_hash = state_dict_sha256(encoder)
    mace = torch.load(args.mace_checkpoint, map_location="cpu").double().to(args.device)
    model = GeometryScoreModel(mace, whitener, encoder).double().to(args.device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=1e-6)
    sampling = np.random.default_rng(42)
    noise_rng = torch.Generator().manual_seed(4201)
    step = best_step = 0
    tracker = None
    start = time.monotonic()
    if (output / "last.pt").exists():
        saved = load_training_state(output / "last.pt", pins)
        encoder.load_state_dict(saved["encoder"])
        model.energy_head.load_state_dict(saved["head"])
        optimizer.load_state_dict(saved["optimizer"])
        sampling.bit_generator.state = saved["sampling"]
        noise_rng.set_state(saved["noise_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if str(args.device).startswith("cuda"):
            torch.cuda.set_rng_state(saved["cuda_rng"], device=args.device)
        step, best_step = saved["step"], saved["best_step"]
        best, initial, zero = saved["best"], saved["initial"], saved["zero"]
        best_state = saved["best_state"]
    else:
        _write_json(output / "STATUS.json", {"phase": "initial_denoising_validation", "step": 0})
        initial, zero = evaluate(model, cache, held_ids, args.device, args.batch_size)
        if not math.isfinite(initial):
            raise ValueError("Nonfinite initial denoising objective")
        best = initial
        best_state = {"encoder": copy.deepcopy(encoder.state_dict()), "head": copy.deepcopy(model.energy_head.state_dict())}
    if not args.smoke:
        legacy = Path("/mnt/public/lyh/home/workspace/rlyh/model_ini_dorts/experiments/swap_threelevel_maxherding_20260918")
        sys.path.append(str(legacy))
        from model_runtime import init_wandb
        tracker = init_wandb(output, f"swap_mace_vector_get_{output.name}_geomonly_seed42", pins)
    def save():
        payload = dict(pins=pins, step=step, best_step=best_step, best=best, initial=initial, zero=zero,
                       encoder=encoder.state_dict(), head=model.energy_head.state_dict(),
                       optimizer=optimizer.state_dict(), best_state=best_state,
                       sampling=sampling.bit_generator.state, noise_rng=noise_rng.get_state(),
                       torch_rng=torch.get_rng_state(),
                       cuda_rng=torch.cuda.get_rng_state(args.device) if str(args.device).startswith("cuda") else None)
        _torch_save(output / "last.pt", payload)
    save()
    print(json.dumps({"initial_loss": initial, "zero_score_loss": zero, "step": step,
                      "vector_channels": encoder.vector_dim, "noisy_features_recomputed": True}), flush=True)
    for step in range(step + 1, args.steps + 1):
        if (output / "STOP").exists():
            raise RuntimeError("User STOP present; last validation checkpoint retained")
        ids = sampling.choice(training_ids, args.batch_size, replace=False)
        graph, numbers, noise = make_batch(cache, ids, mace, noise_rng, args.device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        lr = 1e-6 + .5 * (1e-4 - 1e-6) * (1 + math.cos(math.pi * step / args.steps))
        for group in optimizer.param_groups:
            group["lr"] = lr
        energy, _ = model(graph, numbers)
        value, _ = noise_loss(energy, graph.positions, noise, graph.batch, training=True)
        if not torch.isfinite(value):
            raise ValueError(f"Nonfinite denoising loss at step {step}")
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, 10.)
        if not torch.isfinite(norm):
            raise ValueError(f"Nonfinite denoising gradient at step {step}")
        optimizer.step()
        row = {"step": step, "loss": float(value.detach()), "gradient_norm": float(norm), "lr": lr,
               "elapsed_seconds": time.monotonic() - start}
        if step % 10 == 0 or step == 1:
            print(json.dumps(row), flush=True)
            _write_json(output / "STATUS.json", {"phase": "denoising_training", **row})
            if tracker:
                tracker.log({"update": step, **row})
        del graph, energy, value
        if step % args.eval_every == 0 or step == args.steps:
            current, zero = evaluate(model, cache, held_ids, args.device, args.batch_size)
            if math.isfinite(current) and current < best:
                best, best_step = current, step
                best_state = {"encoder": copy.deepcopy(encoder.state_dict()), "head": copy.deepcopy(model.energy_head.state_dict())}
            row.update(heldout_loss=current, best_loss=best, best_step=best_step, zero_score_loss=zero)
            with (output / "history.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            save()
            if tracker:
                tracker.log({"update": step, "denoising/heldout": current,
                             "denoising/zero_score": zero, "denoising/best": best})
    if tracker:
        tracker.finish()
    encoder.load_state_dict(best_state["encoder"])
    audit = encoder_audit(encoder, cache, whitener, held_ids, args.device)
    gate = quality_gate(step=best_step, best_loss=best, initial_loss=initial, zero_loss=zero,
                        changed_weights=state_dict_sha256(encoder) != initial_hash,
                        **{k: v for k, v in audit.items() if k != "vector_channels"})
    _write_json(output / "QUALITY.json", {**gate, **audit, "smoke": args.smoke})
    if args.smoke:
        _write_json(output / "SMOKE.json", {"passed": True, "optimizer_steps": step,
                    "all_gradients_finite": True, "acquisition_authorized": False, **audit})
        return
    if not gate["passed"]:
        _write_json(output / "STATUS.json", {"phase": "quality_gate_failed", **gate})
        raise RuntimeError("Trained GET failed quality gate; selection and PES training remain stopped")
    encoder.mark_trained({"status": "complete", "objective": "physical_coordinate_energy_gradient_denoising_mace_vector_get",
                         "training_digest": sha256_file(protocol), "checkpoint_digest": sha256_file(args.mace_checkpoint),
                         "step": best_step, "state_dict_sha256": state_dict_sha256(encoder),
                         **{k: pins[k] for k in ("input_cache_receipt_sha256", "whitener_receipt_sha256")}})
    save_get_checkpoint(output / "trained_get.pt", encoder, config)
    _write_json(output / "COMPLETED.json", {"passed": True, "step": step, "best_step": best_step,
                "checkpoint_sha256": sha256_file(output / "trained_get.pt"),
                "quality_sha256": sha256_file(output / "QUALITY.json"), "protocol_sha256": sha256_file(protocol),
                "labels_read": False, "noisy_features_recomputed": True, "mace_vector_channels_used": encoder.vector_dim})
    _write_json(output / "STATUS.json", {"phase": "complete", "step": step, "best_step": best_step})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "whitener", "mace-checkpoint", "manifest", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-count", type=int, default=512)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.steps, args.batch_size, args.eval_count, args.eval_every = 3, 2, 8, 3
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "training.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)


if __name__ == "__main__":
    main()
