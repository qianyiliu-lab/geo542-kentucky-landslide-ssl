"""Submission figure for spatial-v2 SSL task construction and model outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.kentucky_spatial_v2_cache import SpatialV2MemmapPatchDataset
from src.kentucky_spatial_v2_data import MODEL_FACTORS, SpatialV2Config
from src.kentucky_spatial_v2_ssl import create_ssl_model, load_normalization
from src.ssl_contrastive import DualViewContrastiveAugmentation
from src.ssl_masked_recon import apply_dual_view_factor_mask


TASKS = ("masked_reconstruction", "contrastive_learning", "vicreg", "simsiam")


def _checkpoint(config: SpatialV2Config, task: str, seed: int = 42) -> Path:
    path = (
        config.paths.checkpoints
        / "stage2_ssl_pretraining"
        / task
        / f"seed_{seed}"
        / "full_model_best.pt"
    )
    if not path.exists():
        raise RuntimeError(f"Figure 7 blocked by missing canonical checkpoint: {path}")
    return path


def _load_model(config: SpatialV2Config, task: str, seed: int = 42) -> torch.nn.Module:
    model = create_ssl_model(task)
    payload = torch.load(_checkpoint(config, task, seed), map_location="cpu", weights_only=False)
    metadata = payload.get("config", {})
    if (
        metadata.get("protocol") not in {"spatial-v2.0", "spatial-v2.1"}
        or int(metadata.get("in_channels", -1)) != 15
        or int(metadata.get("mask_channel_index", -1)) != 14
        or not bool(metadata.get("aspect_cyclic", False))
    ):
        raise RuntimeError(f"Figure 7 checkpoint metadata mismatch for {task}.")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return model


def _next_fully_valid_index(
    dataset: SpatialV2MemmapPatchDataset,
    start: int,
    *,
    excluded: set[int],
) -> int:
    for offset in range(len(dataset)):
        index = (start + offset) % len(dataset)
        if index in excluded:
            continue
        local = np.asarray(dataset.local[index])
        global_x = np.asarray(dataset.global_x[index])
        if local[14].mean() >= 0.999 and global_x[14].mean() >= 0.999:
            return int(index)
    raise RuntimeError("No additional fully valid monitor patch is available for Figure 7.")


def _representative_indices(dataset: SpatialV2MemmapPatchDataset) -> tuple[int, int, int]:
    elevation_index = MODEL_FACTORS.index("elevation")
    best_index = None
    best_score = -np.inf
    candidates: list[tuple[float, float, int]] = []
    limit = min(len(dataset), 12_000)
    for index in range(limit):
        local = np.asarray(dataset.local[index])
        global_x = np.asarray(dataset.global_x[index])
        if local[14].mean() < 0.999 or global_x[14].mean() < 0.999:
            continue
        score = float(np.std(global_x[elevation_index]))
        mean_elevation = float(np.mean(global_x[elevation_index]))
        candidates.append((score, mean_elevation, index))
        if score > best_score:
            best_score = score
            best_index = index
    if best_index is None:
        raise RuntimeError("No fully valid monitor patch is available for Figure 7.")
    anchor_mean = next(mean for _, mean, index in candidates if index == best_index)
    comparable = sorted(
        (
            item
            for item in candidates
            if item[2] != best_index and abs(item[1] - anchor_mean) <= 75.0
        ),
        reverse=True,
    )
    if len(comparable) >= 2:
        negative_index_1, negative_index_2 = comparable[0][2], comparable[1][2]
    else:
        negative_index_1 = _next_fully_valid_index(
            dataset,
            best_index + 7_919,
            excluded={int(best_index)},
        )
        negative_index_2 = _next_fully_valid_index(
            dataset,
            best_index + 15_401,
            excluded={int(best_index), negative_index_1},
        )
    return int(best_index), negative_index_1, negative_index_2


def _unnormalize(array: torch.Tensor, mean: float, std: float) -> np.ndarray:
    return (array.detach().cpu().float().numpy() * float(std) + float(mean)).astype("float32")


def _cosine(first: torch.Tensor, second: torch.Tensor) -> float:
    return float(F.cosine_similarity(first, second, dim=1).mean().detach().cpu())


def _best_validation_row(
    config: SpatialV2Config,
    task: str,
    seed: int,
) -> pd.Series:
    output_dir = (
        config.paths.outputs
        / "stage2_ssl_pretraining"
        / task
        / f"seed_{seed}"
    )
    summary_path = output_dir / "job_summary.json"
    log_path = output_dir / "training_log.csv"
    if not summary_path.exists() or not log_path.exists():
        raise RuntimeError(f"Missing canonical SSL log metadata for {task}, seed {seed}.")
    import json

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    log = pd.read_csv(log_path)
    selected = log.loc[log["epoch"].astype(int).eq(int(summary["best_epoch"]))]
    if len(selected) != 1:
        raise RuntimeError(f"Best epoch is not unique for {task}, seed {seed}.")
    return selected.iloc[0]


def prepare_pretext_example_data(
    config: SpatialV2Config,
    *,
    seed: int = 42,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Run deterministic inference for one high-relief monitor patch."""

    cache_root = config.paths.outputs / "shared_patch_cache" / "monitor_50000"
    dataset = SpatialV2MemmapPatchDataset(cache_root)
    sample_index, negative_index_1, negative_index_2 = _representative_indices(dataset)
    sample = dataset[sample_index]
    negative_1 = dataset[negative_index_1]
    negative_2 = dataset[negative_index_2]
    local = sample["local"].unsqueeze(0)
    global_x = sample["global"].unsqueeze(0)
    negative_local_1_raw = negative_1["local"].unsqueeze(0)
    negative_global_1_raw = negative_1["global"].unsqueeze(0)
    negative_local_2_raw = negative_2["local"].unsqueeze(0)
    negative_global_2_raw = negative_2["global"].unsqueeze(0)
    means, stds, _ = load_normalization(config)
    channel = MODEL_FACTORS.index("elevation")
    mean, std = means[channel], stds[channel]
    arrays: dict[str, Any] = {
        "sample_id": sample["unlabeled_id"],
        "sample_index": sample_index,
        "factor": "Elevation",
        "unit": "m",
        "original_local": _unnormalize(local[0, channel], mean, std),
        "original_global": _unnormalize(global_x[0, channel], mean, std),
        "negative_original_local_1": _unnormalize(
            negative_local_1_raw[0, channel], mean, std
        ),
        "negative_original_global_1": _unnormalize(
            negative_global_1_raw[0, channel], mean, std
        ),
        "negative_original_local_2": _unnormalize(
            negative_local_2_raw[0, channel], mean, std
        ),
        "negative_original_global_2": _unnormalize(
            negative_global_2_raw[0, channel], mean, std
        ),
    }
    metric_rows: list[dict[str, Any]] = []

    torch.manual_seed(seed + 10_000)
    masked_payload = apply_dual_view_factor_mask(
        local,
        global_x,
        local_mask_ratio=0.5,
        global_mask_ratio=0.5,
        local_block_size=3,
        global_block_size=4,
        factor_channels=14,
    )
    masked_model = _load_model(config, "masked_reconstruction", seed)
    with torch.no_grad():
        reconstructed = masked_model(
            masked_payload["local_masked"],
            masked_payload["global_masked"],
        )
    for view in ("local", "global"):
        original = local if view == "local" else global_x
        masked = masked_payload[f"{view}_masked"]
        mask = masked_payload[f"{view}_recon_loss_mask"]
        reconstruction = reconstructed[f"{view}_recon"][0, channel]
        original_raw = _unnormalize(original[0, channel], mean, std)
        arrays[f"masked_{view}"] = _unnormalize(masked[0, channel], mean, std)
        arrays[f"mask_{view}"] = mask[0, 0].detach().cpu().numpy().astype("float32")
        arrays[f"reconstruction_{view}"] = _unnormalize(reconstruction, mean, std)
        arrays[f"error_{view}"] = np.abs(arrays[f"reconstruction_{view}"] - original_raw)
        selected = arrays[f"mask_{view}"] > 0.5
        rmse = float(np.sqrt(np.mean((arrays[f"reconstruction_{view}"][selected] - original_raw[selected]) ** 2)))
        metric_rows.append({"task": "masked_reconstruction", "metric": f"{view}_masked_RMSE", "value": rmse})

    augmentation = DualViewContrastiveAugmentation(
        {"factor_channels": 14, "mask_channel": 14}
    )
    torch.manual_seed(seed + 20_001)
    local_1, global_1 = augmentation(local[0], global_x[0])
    torch.manual_seed(seed + 20_002)
    local_2, global_2 = augmentation(local[0], global_x[0])
    torch.manual_seed(seed + 20_003)
    negative_local_1, negative_global_1 = augmentation(
        negative_local_1_raw[0], negative_global_1_raw[0]
    )
    torch.manual_seed(seed + 20_004)
    negative_local_2, negative_global_2 = augmentation(
        negative_local_2_raw[0], negative_global_2_raw[0]
    )
    for view, first, second in (
        ("local", local_1, local_2),
        ("global", global_1, global_2),
    ):
        arrays[f"augmented_{view}_1"] = _unnormalize(first[channel], mean, std)
        arrays[f"augmented_{view}_2"] = _unnormalize(second[channel], mean, std)
        arrays[f"augmentation_mask_{view}_1"] = (
            first[channel].detach().cpu().numpy() == 0
        ).astype("float32")
        arrays[f"augmentation_mask_{view}_2"] = (
            second[channel].detach().cpu().numpy() == 0
        ).astype("float32")
    for negative_number, negative_local, negative_global in (
        (1, negative_local_1, negative_global_1),
        (2, negative_local_2, negative_global_2),
    ):
        arrays[f"negative_local_{negative_number}"] = _unnormalize(
            negative_local[channel], mean, std
        )
        arrays[f"negative_global_{negative_number}"] = _unnormalize(
            negative_global[channel], mean, std
        )

        for view, tensor in (("local", negative_local), ("global", negative_global)):
            arrays[f"negative_mask_{view}_{negative_number}"] = (
                tensor[channel].detach().cpu().numpy() == 0
            ).astype("float32")

    pair_inputs = {
        "first": (local_1.unsqueeze(0), global_1.unsqueeze(0)),
        "second": (local_2.unsqueeze(0), global_2.unsqueeze(0)),
        "negative_1": (negative_local_1.unsqueeze(0), negative_global_1.unsqueeze(0)),
        "negative_2": (negative_local_2.unsqueeze(0), negative_global_2.unsqueeze(0)),
    }
    for task in ("contrastive_learning", "vicreg", "simsiam"):
        model = _load_model(config, task, seed)
        with torch.no_grad():
            first = model(*pair_inputs["first"])
            second = model(*pair_inputs["second"])
            negative_output_1 = model(*pair_inputs["negative_1"])
            negative_output_2 = model(*pair_inputs["negative_2"])
        if task == "contrastive_learning":
            positive_similarity = _cosine(first["z"], second["z"])
            negative_similarity_1 = _cosine(first["z"], negative_output_1["z"])
            negative_similarity_2 = _cosine(first["z"], negative_output_2["z"])
            metric_rows.extend(
                [
                    {"task": task, "metric": "positive_cosine_similarity", "value": positive_similarity},
                    {"task": task, "metric": "negative_cosine_similarity", "value": negative_similarity_1},
                    {"task": task, "metric": "negative_1_cosine_similarity", "value": negative_similarity_1},
                    {"task": task, "metric": "negative_2_cosine_similarity", "value": negative_similarity_2},
                    {"task": task, "metric": "mean_negative_cosine_similarity", "value": 0.5 * (negative_similarity_1 + negative_similarity_2)},
                ]
            )
        elif task == "vicreg":
            positive_similarity = _cosine(first["z"], second["z"])
            negative_similarity = _cosine(first["z"], negative_output_1["z"])
            alignment = float(F.mse_loss(first["z"], second["z"]).detach().cpu())
            best = _best_validation_row(config, task, seed)
            metric_rows.extend(
                [
                    {"task": task, "metric": "positive_cosine_similarity", "value": positive_similarity},
                    {"task": task, "metric": "negative_cosine_similarity", "value": negative_similarity},
                    {"task": task, "metric": "pair_invariance_MSE", "value": alignment},
                    {"task": task, "metric": "best_val_weighted_invariance", "value": 25.0 * float(best["val_invariance_loss"])},
                    {"task": task, "metric": "best_val_weighted_variance", "value": 25.0 * float(best["val_variance_loss"])},
                    {"task": task, "metric": "best_val_weighted_covariance", "value": float(best["val_covariance_loss"])},
                    {"task": task, "metric": "best_val_embedding_std", "value": float(best["val_embedding_std"])},
                ]
            )
        else:
            forward_similarity = _cosine(first["p"], second["z"])
            reverse_similarity = _cosine(second["p"], first["z"])
            negative_similarity = _cosine(first["p"], negative_output_1["z"])
            best = _best_validation_row(config, task, seed)
            metric_rows.extend(
                [
                    {"task": task, "metric": "forward_predictor_target_similarity", "value": forward_similarity},
                    {"task": task, "metric": "reverse_predictor_target_similarity", "value": reverse_similarity},
                    {"task": task, "metric": "negative_pair_similarity", "value": negative_similarity},
                    {"task": task, "metric": "best_val_predictor_target_similarity", "value": float(best["val_predictor_target_similarity"])},
                    {"task": task, "metric": "best_val_embedding_spread", "value": float(best["val_embedding_spread"])},
                ]
            )

    array_rows = []
    for name, array in arrays.items():
        if not isinstance(array, np.ndarray):
            continue
        for row, col in np.ndindex(array.shape):
            array_rows.append(
                {
                    "sample_id": arrays["sample_id"],
                    "panel": name,
                    "row": row,
                    "col": col,
                    "value": float(array[row, col]),
                }
            )
    metadata = pd.DataFrame(
        [
            {
                "sample_id": arrays["sample_id"],
                "sample_index": sample_index,
                "negative_sample_id": negative_1["unlabeled_id"],
                "negative_sample_id_1": negative_1["unlabeled_id"],
                "negative_sample_id_2": negative_2["unlabeled_id"],
                "factor": arrays["factor"],
                "unit": arrays["unit"],
                "seed": seed,
                "selection_rule": "highest global elevation SD among first 12000 fully valid monitor patches",
            }
        ]
    )
    return arrays, pd.DataFrame(metric_rows), pd.DataFrame(array_rows).merge(metadata, on="sample_id", how="left")


__all__ = ["prepare_pretext_example_data"]
