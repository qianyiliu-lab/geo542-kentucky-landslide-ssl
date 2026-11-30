"""Kentucky spatial-v2 dual-view self-supervised pretraining.

The runner is isolated from the legacy 14-channel pipeline.  Every task uses
the same 15-channel input contract, 50,000 transductive training centers, and
50,000 disjoint monitor centers.  Monitor centers are used for early stopping
and diagnostics but never for gradient updates.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import json
from pathlib import Path
import random
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.kentucky_spatial_v2_data import (
    MODEL_FACTORS,
    PHYSICAL_FACTORS,
    SpatialV2Config,
    dataframe_hash,
)
from src.kentucky_spatial_v2_cache import SpatialV2MemmapPatchDataset
from src.patch_dataset import DualViewPaddedUnlabeledRasterPatchDataset
from src.ssl_contrastive import (
    DualViewContrastiveDataset,
    create_dual_view_contrastive_model,
)
from src.ssl_masked_recon import create_dual_view_masked_reconstruction_model
from src.ssl_spatial_v2 import (
    DualViewSimSiamModel,
    DualViewVICRegModel,
    SSLPairBatch,
    extract_ssl_encoder_state,
    simsiam_loss,
    vicreg_loss,
)
from src.train_ssl import (
    evaluate_dual_view_contrastive,
    evaluate_dual_view_masked_reconstruction,
    train_dual_view_contrastive_one_epoch,
    train_dual_view_masked_reconstruction_one_epoch,
)


SSL_TASKS = (
    "masked_reconstruction",
    "contrastive_learning",
    "vicreg",
    "simsiam",
)


@dataclass(frozen=True)
class SSLJob:
    task: str
    seed: int
    learning_rate: float
    job_id: str


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_normalization(config: SpatialV2Config) -> tuple[list[float], list[float], dict[str, Any]]:
    path = (
        config.paths.outputs
        / "stage0_protocol"
        / "normalization_stats_10m_14numerical_aspect_cyclic.json"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["model_factor_names"] != MODEL_FACTORS:
        raise RuntimeError("Spatial-v2 SSL normalization factor order is invalid.")
    means = [float(value) for value in payload["means"]]
    stds = [float(value) for value in payload["stds"]]
    if len(means) != 14 or len(stds) != 14:
        raise RuntimeError("Spatial-v2 SSL requires 14 numerical normalization values.")
    return means, stds, payload


def build_ssl_manifest(config: SpatialV2Config) -> pd.DataFrame:
    rows = []
    for task in config.raw["ssl"]["tasks"]:
        if task not in SSL_TASKS:
            raise ValueError(f"Unsupported spatial-v2 SSL task: {task}")
        for seed in config.raw["ssl"]["seeds"]:
            rows.append(
                {
                    "job_id": f"{task}_seed_{int(seed)}",
                    "ssl_task": task,
                    "seed": int(seed),
                    "learning_rate": float(config.raw["ssl"]["learning_rates"][task]),
                    "max_epochs": int(config.raw["ssl"]["max_epochs"]),
                    "patience": int(config.raw["ssl"]["patience"]),
                    "batch_size": int(config.raw["ssl"]["batch_size"]),
                    "in_channels": 15,
                    "factor_channels": 14,
                    "mask_channel_index": 14,
                    "aspect_cyclic": True,
                    "protocol": config.raw["protocol_version"],
                }
            )
    manifest = pd.DataFrame(rows)
    if len(manifest) != 12 or manifest["job_id"].duplicated().any():
        raise RuntimeError("Spatial-v2 SSL manifest must contain 12 unique jobs.")
    return manifest


def _base_dataset(
    config: SpatialV2Config,
    index_path: Path,
    means: list[float],
    stds: list[float],
) -> DualViewPaddedUnlabeledRasterPatchDataset:
    return DualViewPaddedUnlabeledRasterPatchDataset(
        patch_index_csv=index_path,
        raster_dir=config.paths.raster_dir,
        local_size=15,
        global_size=31,
        factor_names=PHYSICAL_FACTORS,
        nodata_value=float(config.raw["nodata"]),
        normalize=True,
        channel_means=means,
        channel_stds=stds,
        return_metadata=False,
        selected_only=False,
        aspect_cyclic=True,
    )


def build_ssl_loaders(
    config: SpatialV2Config,
    task: str,
    seed: int,
) -> tuple[DataLoader, DataLoader, dict[str, Any]]:
    means, stds, normalization = load_normalization(config)
    frozen_index_dir = (
        config.paths.outputs / "stage0_protocol" / "frozen_transductive_indices"
    )
    train_index = frozen_index_dir / "ssl_transductive_unlabeled_index_50000.csv"
    monitor_index = frozen_index_dir / "fixed_spatial_monitor_index_50000.csv"
    train_frame = pd.read_csv(train_index)
    monitor_frame = pd.read_csv(monitor_index)
    if len(train_frame) != 50_000 or len(monitor_frame) != 50_000:
        raise RuntimeError("SSL train and monitor indexes must each contain 50,000 centers.")
    overlap = pd.merge(
        train_frame[["row", "col"]], monitor_frame[["row", "col"]], on=["row", "col"]
    )
    if not overlap.empty:
        raise RuntimeError("SSL train and monitor centers overlap.")

    cache_root = config.paths.outputs / "shared_patch_cache"
    train_cache = cache_root / "ssl_train_50000" / "cache_manifest.json"
    monitor_cache = cache_root / "monitor_50000" / "cache_manifest.json"
    if train_cache.exists() and monitor_cache.exists():
        train_base = SpatialV2MemmapPatchDataset(train_cache.parent)
        monitor_base = SpatialV2MemmapPatchDataset(monitor_cache.parent)
    else:
        train_base = _base_dataset(config, train_index, means, stds)
        monitor_base = _base_dataset(config, monitor_index, means, stds)
    if task == "masked_reconstruction":
        train_dataset = train_base
        monitor_dataset = monitor_base
    else:
        augmentation = {
            "factor_channels": 14,
            "mask_channel": 14,
        }
        train_dataset = DualViewContrastiveDataset(
            train_base, augmentation_config=augmentation, augment=True, return_metadata=False
        )
        monitor_dataset = DualViewContrastiveDataset(
            monitor_base, augmentation_config=augmentation, augment=True, return_metadata=False
        )

    batch_size = int(config.raw["ssl"]["batch_size"])
    generator = torch.Generator().manual_seed(int(seed))
    common = {
        "batch_size": batch_size,
        "num_workers": 0,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": False,
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        drop_last=True,
        generator=generator,
        **common,
    )
    monitor_loader = DataLoader(
        monitor_dataset,
        shuffle=False,
        drop_last=False,
        **common,
    )
    provenance = {
        "train_index": str(train_index.resolve()),
        "monitor_index": str(monitor_index.resolve()),
        "train_index_hash": dataframe_hash(train_frame, ["unlabeled_id", "row", "col"]),
        "monitor_index_hash": dataframe_hash(monitor_frame, ["unlabeled_id", "row", "col"]),
        "normalization": normalization,
        "means": means,
        "stds": stds,
    }
    return train_loader, monitor_loader, provenance


def create_ssl_model(task: str) -> torch.nn.Module:
    if task == "masked_reconstruction":
        return create_dual_view_masked_reconstruction_model(
            in_channels=15,
            factor_channels=14,
            local_size=15,
            global_size=31,
        )
    if task == "contrastive_learning":
        return create_dual_view_contrastive_model(in_channels=15)
    if task == "vicreg":
        return DualViewVICRegModel(in_channels=15)
    if task == "simsiam":
        return DualViewSimSiamModel(in_channels=15)
    raise ValueError(f"Unsupported SSL task: {task}")


def _amp_helpers(device: torch.device, enabled: bool):
    active = bool(enabled and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=active) if active else None

    def context():
        return torch.amp.autocast("cuda", enabled=True) if active else nullcontext()

    return active, scaler, context


def _pair_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    task: str,
    *,
    optimizer: torch.optim.Optimizer | None,
    scaler,
    autocast_context: Callable[[], Any],
    grad_clip_norm: float,
    vicreg_weights: dict[str, float],
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals: dict[str, float] = {}
    total_n = 0
    context = nullcontext() if training else torch.no_grad()
    with context:
        for raw_batch in loader:
            batch = SSLPairBatch.from_mapping(raw_batch, device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with autocast_context():
                first = model(batch.local_view1, batch.global_view1)
                second = model(batch.local_view2, batch.global_view2)
                if task == "vicreg":
                    payload = vicreg_loss(
                        first["z"],
                        second["z"],
                        invariance_weight=float(vicreg_weights["invariance"]),
                        variance_weight=float(vicreg_weights["variance"]),
                        covariance_weight=float(vicreg_weights["covariance"]),
                    )
                elif task == "simsiam":
                    payload = simsiam_loss(
                        first["p"], first["z"], second["p"], second["z"]
                    )
                else:
                    raise ValueError(task)
            loss = payload["loss"]
            if training:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    optimizer.step()
            batch_n = int(batch.local_view1.shape[0])
            for key, value in payload.items():
                scalar = float(value.detach().float().item())
                totals[key] = totals.get(key, 0.0) + scalar * batch_n
            total_n += batch_n
    if total_n == 0:
        raise RuntimeError("SSL pair loader produced no samples.")
    result = {key: value / total_n for key, value in totals.items()}
    if not all(np.isfinite(value) for value in result.values()):
        raise FloatingPointError(f"Nonfinite {task} SSL metrics: {result}")
    return result


def _state_payload(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler,
    *,
    epoch: int,
    best_epoch: int,
    best_val_loss: float,
    job: SSLJob,
    config: SpatialV2Config,
    provenance: dict[str, Any],
    train_metrics: dict[str, float],
    val_metrics: dict[str, float],
    execution_max_epochs: int,
) -> dict[str, Any]:
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": int(epoch),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "ssl_task": job.task,
        "seed": int(job.seed),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "config": {
            "protocol": config.raw["protocol_version"],
            "in_channels": 15,
            "factor_channels": 14,
            "mask_channel_index": 14,
            "physical_factors": PHYSICAL_FACTORS,
            "model_factor_names": MODEL_FACTORS,
            "aspect_cyclic": True,
            "local_patch_size": 15,
            "global_patch_size": 31,
            "learning_rate": float(job.learning_rate),
            "weight_decay": float(config.raw["ssl"]["weight_decay"]),
            "batch_size": int(config.raw["ssl"]["batch_size"]),
            "execution_max_epochs": int(execution_max_epochs),
            "amp": bool(config.raw["ssl"]["amp"]),
            "transductive_target_region_pretraining": True,
            "monitor_used_for_gradient_updates": False,
            "vicreg_weights": config.raw["ssl"]["vicreg_weights"],
            "simsiam_stop_gradient": job.task == "simsiam",
        },
        "channel_means": provenance["means"],
        "channel_stds": provenance["stds"],
        "train_index_hash": provenance["train_index_hash"],
        "monitor_index_hash": provenance["monitor_index_hash"],
    }
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()
    return payload


def _resume_is_valid(path: Path, job: SSLJob, *, expected_max_epochs: int = 50) -> bool:
    if not path.exists():
        return False
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cfg = payload["config"]
        return bool(
            payload["ssl_task"] == job.task
            and int(payload["seed"]) == job.seed
            and int(cfg["in_channels"]) == 15
            and int(cfg["mask_channel_index"]) == 14
            and bool(cfg["aspect_cyclic"])
            and cfg["protocol"] in {"spatial-v2.0", "spatial-v2.1"}
            and int(cfg.get("execution_max_epochs", -1)) == int(expected_max_epochs)
        )
    except Exception:
        return False


def run_ssl_job(
    config: SpatialV2Config,
    job: SSLJob,
    *,
    device: torch.device,
    resume: bool = True,
    max_epochs_override: int | None = None,
) -> dict[str, Any]:
    output_dir = config.paths.outputs / "stage2_ssl_pretraining" / job.task / f"seed_{job.seed}"
    checkpoint_dir = config.paths.checkpoints / "stage2_ssl_pretraining" / job.task / f"seed_{job.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    encoder_path = checkpoint_dir / "encoder_best.pt"
    full_best_path = checkpoint_dir / "full_model_best.pt"
    last_path = checkpoint_dir / "last.pt"
    metrics_path = output_dir / "training_log.csv"
    summary_path = output_dir / "job_summary.json"
    canonical_max_epochs = int(config.raw["ssl"]["max_epochs"])
    if (
        resume
        and _resume_is_valid(
            encoder_path, job, expected_max_epochs=canonical_max_epochs
        )
        and metrics_path.exists()
        and summary_path.exists()
    ):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["status"] = "skipped_valid"
        return summary

    seed_everything(job.seed)
    train_loader, val_loader, provenance = build_ssl_loaders(config, job.task, job.seed)
    model = create_ssl_model(job.task).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(job.learning_rate),
        weight_decay=float(config.raw["ssl"]["weight_decay"]),
    )
    amp_enabled, scaler, autocast_context = _amp_helpers(
        device, bool(config.raw["ssl"]["amp"])
    )
    max_epochs = int(max_epochs_override or config.raw["ssl"]["max_epochs"])
    patience = int(config.raw["ssl"]["patience"])
    rows: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_epoch = -1
    patience_count = 0
    start = time.time()

    for epoch in range(1, max_epochs + 1):
        seed_everything(job.seed + epoch)
        epoch_start = time.time()
        if job.task == "masked_reconstruction":
            train_metrics = train_dual_view_masked_reconstruction_one_epoch(
                model,
                train_loader,
                optimizer,
                device,
                local_mask_ratio=0.5,
                global_mask_ratio=0.5,
                local_block_size=3,
                global_block_size=4,
                grad_clip_norm=5.0,
                scaler=scaler,
                autocast_context=autocast_context,
            )
            seed_everything(job.seed + 10_000)
            val_metrics = evaluate_dual_view_masked_reconstruction(
                model,
                val_loader,
                device,
                local_mask_ratio=0.5,
                global_mask_ratio=0.5,
                local_block_size=3,
                global_block_size=4,
                autocast_context=autocast_context,
            )
        elif job.task == "contrastive_learning":
            train_metrics = train_dual_view_contrastive_one_epoch(
                model,
                train_loader,
                optimizer,
                device,
                temperature=0.2,
                grad_clip_norm=5.0,
                scaler=scaler,
                autocast_context=autocast_context,
            )
            seed_everything(job.seed + 10_000)
            val_metrics = evaluate_dual_view_contrastive(
                model,
                val_loader,
                device,
                temperature=0.2,
                autocast_context=autocast_context,
            )
        else:
            train_metrics = _pair_epoch(
                model,
                train_loader,
                device,
                job.task,
                optimizer=optimizer,
                scaler=scaler,
                autocast_context=autocast_context,
                grad_clip_norm=5.0,
                vicreg_weights=config.raw["ssl"]["vicreg_weights"],
            )
            seed_everything(job.seed + 10_000)
            val_metrics = _pair_epoch(
                model,
                val_loader,
                device,
                job.task,
                optimizer=None,
                scaler=None,
                autocast_context=autocast_context,
                grad_clip_norm=5.0,
                vicreg_weights=config.raw["ssl"]["vicreg_weights"],
            )

        val_loss = float(val_metrics["loss"])
        if not np.isfinite(val_loss) or not np.isfinite(float(train_metrics["loss"])):
            raise FloatingPointError(f"Nonfinite SSL loss in {job.job_id}, epoch {epoch}.")
        row = {
            "job_id": job.job_id,
            "ssl_task": job.task,
            "seed": job.seed,
            "epoch": epoch,
            "train_loss": float(train_metrics["loss"]),
            "val_loss": val_loss,
            "learning_rate": float(job.learning_rate),
            "epoch_time_sec": time.time() - epoch_start,
            "amp_enabled": amp_enabled,
        }
        row.update({f"train_{key}": float(value) for key, value in train_metrics.items() if key != "loss"})
        row.update({f"val_{key}": float(value) for key, value in val_metrics.items() if key != "loss"})
        rows.append(row)
        pd.DataFrame(rows).to_csv(metrics_path, index=False)

        improved = val_loss < best_val_loss - 1e-8
        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_count = 0
            best_payload = _state_payload(
                model,
                optimizer,
                scaler,
                epoch=epoch,
                best_epoch=best_epoch,
                best_val_loss=best_val_loss,
                job=job,
                config=config,
                provenance=provenance,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                execution_max_epochs=max_epochs,
            )
            torch.save(best_payload, full_best_path)
            encoder_payload = {
                key: value for key, value in best_payload.items() if key != "model_state_dict"
            }
            encoder_payload["encoder_state_dict"] = extract_ssl_encoder_state(model)
            torch.save(encoder_payload, encoder_path)
        else:
            patience_count += 1
        last_payload = _state_payload(
            model,
            optimizer,
            scaler,
            epoch=epoch,
            best_epoch=best_epoch,
            best_val_loss=best_val_loss,
            job=job,
            config=config,
            provenance=provenance,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            execution_max_epochs=max_epochs,
        )
        torch.save(last_payload, last_path)
        print(
            f"[{job.job_id}] epoch {epoch:02d}/{max_epochs} "
            f"train={train_metrics['loss']:.5f} val={val_loss:.5f} "
            f"best={best_val_loss:.5f}@{best_epoch}",
            flush=True,
        )
        if patience_count >= patience:
            break

    if best_epoch < 1 or not _resume_is_valid(
        encoder_path, job, expected_max_epochs=max_epochs
    ):
        raise RuntimeError(f"SSL checkpoint QA failed for {job.job_id}.")
    summary = {
        "job_id": job.job_id,
        "ssl_task": job.task,
        "seed": job.seed,
        "status": "completed",
        "n_epochs": len(rows),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "encoder_checkpoint": str(encoder_path.resolve()),
        "full_model_checkpoint": str(full_best_path.resolve()),
        "training_log": str(metrics_path.resolve()),
        "elapsed_sec": time.time() - start,
        "qa_passed": True,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def ssl_preflight(config: SpatialV2Config) -> pd.DataFrame:
    manifest = build_ssl_manifest(config)
    means, stds, _ = load_normalization(config)
    frozen_index_dir = (
        config.paths.outputs / "stage0_protocol" / "frozen_transductive_indices"
    )
    train_index = pd.read_csv(
        frozen_index_dir / "ssl_transductive_unlabeled_index_50000.csv"
    )
    monitor_index = pd.read_csv(
        frozen_index_dir / "fixed_spatial_monitor_index_50000.csv"
    )
    qa = pd.DataFrame(
        [
            {"check": "manifest_rows", "value": len(manifest), "expected": 12, "qa_passed": len(manifest) == 12},
            {"check": "train_centers", "value": len(train_index), "expected": 50000, "qa_passed": len(train_index) == 50000},
            {"check": "monitor_centers", "value": len(monitor_index), "expected": 50000, "qa_passed": len(monitor_index) == 50000},
            {"check": "numerical_normalization_channels", "value": len(means), "expected": 14, "qa_passed": len(means) == len(stds) == 14},
            {"check": "input_channels", "value": 15, "expected": 15, "qa_passed": True},
            {"check": "deprecated_pretexts_present", "value": int(manifest["ssl_task"].isin(["jigsaw", "rotation_prediction"]).sum()), "expected": 0, "qa_passed": not manifest["ssl_task"].isin(["jigsaw", "rotation_prediction"]).any()},
        ]
    )
    return qa


def aggregate_ssl_pretraining(config: SpatialV2Config) -> dict[str, Path]:
    """Audit all canonical SSL jobs and write the Stage 2 checkpoint manifest."""

    root = config.paths.outputs / "stage2_ssl_pretraining"
    manifest = build_ssl_manifest(config)
    rows: list[dict[str, Any]] = []
    for item in manifest.itertuples(index=False):
        output_dir = root / item.ssl_task / f"seed_{item.seed}"
        checkpoint_dir = (
            config.paths.checkpoints
            / "stage2_ssl_pretraining"
            / item.ssl_task
            / f"seed_{item.seed}"
        )
        summary_path = output_dir / "job_summary.json"
        log_path = output_dir / "training_log.csv"
        encoder_path = checkpoint_dir / "encoder_best.pt"
        full_path = checkpoint_dir / "full_model_best.pt"
        failure_reason = ""
        collapse_diagnostic = float("nan")
        qa_passed = True
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            log = pd.read_csv(log_path)
            encoder = torch.load(encoder_path, map_location="cpu", weights_only=False)
            full = torch.load(full_path, map_location="cpu", weights_only=False)
            numeric = log.select_dtypes(include=[np.number])
            if log.empty or not np.isfinite(numeric.to_numpy(dtype="float64")).all():
                raise RuntimeError("nonfinite_or_empty_training_log")
            cfg = encoder["config"]
            if not (
                cfg.get("protocol") in {"spatial-v2.0", "spatial-v2.1"}
                and int(cfg.get("in_channels", -1)) == 15
                and int(cfg.get("mask_channel_index", -1)) == 14
                and bool(cfg.get("aspect_cyclic"))
                and encoder.get("ssl_task") == item.ssl_task
                and int(encoder.get("seed", -1)) == int(item.seed)
                and "encoder_state_dict" in encoder
                and "model_state_dict" in full
            ):
                raise RuntimeError("checkpoint_protocol_mismatch")
            best_epoch = int(summary["best_epoch"])
            best_row = log.loc[log["epoch"].astype(int).eq(best_epoch)]
            if len(best_row) != 1:
                raise RuntimeError("best_epoch_not_unique_in_log")
            best_row = best_row.iloc[0]
            if item.ssl_task == "contrastive_learning":
                collapse_diagnostic = float(best_row["val_pos_sim"] - best_row["val_neg_sim"])
                qa_passed &= collapse_diagnostic > 0.0
            elif item.ssl_task == "vicreg":
                collapse_diagnostic = float(best_row["val_embedding_std"])
                qa_passed &= collapse_diagnostic > 1e-4
            elif item.ssl_task == "simsiam":
                collapse_diagnostic = float(best_row["val_embedding_spread"])
                qa_passed &= collapse_diagnostic > 1e-4
            if not qa_passed:
                failure_reason = "task_specific_collapse_diagnostic_failed"
        except Exception as error:
            summary = {}
            best_epoch = -1
            qa_passed = False
            failure_reason = str(error)
        rows.append(
            {
                "job_id": item.job_id,
                "ssl_task": item.ssl_task,
                "seed": int(item.seed),
                "learning_rate": float(item.learning_rate),
                "n_epochs": int(summary.get("n_epochs", 0)),
                "best_epoch": int(summary.get("best_epoch", best_epoch)),
                "best_val_loss": float(summary.get("best_val_loss", np.nan)),
                "collapse_diagnostic": collapse_diagnostic,
                "encoder_checkpoint": str(encoder_path.resolve()),
                "full_model_checkpoint": str(full_path.resolve()),
                "training_log": str(log_path.resolve()),
                "qa_passed": bool(qa_passed),
                "failure_reason": failure_reason,
            }
        )
    inventory = pd.DataFrame(rows)
    inventory_path = root / "ssl_pretraining_checkpoint_manifest.csv"
    inventory.to_csv(inventory_path, index=False)
    qa = pd.DataFrame(
        [
            {"check": "completed_jobs", "value": int(inventory["qa_passed"].sum()), "expected": 12, "qa_passed": bool(inventory["qa_passed"].all() and len(inventory) == 12)},
            {"check": "task_count", "value": inventory["ssl_task"].nunique(), "expected": 4, "qa_passed": inventory["ssl_task"].nunique() == 4},
            {"check": "seeds_per_task", "value": int(inventory.groupby("ssl_task")["seed"].nunique().min()), "expected": 3, "qa_passed": bool((inventory.groupby("ssl_task")["seed"].nunique() == 3).all())},
            {"check": "deprecated_tasks", "value": int(inventory["ssl_task"].isin(["jigsaw", "rotation_prediction"]).sum()), "expected": 0, "qa_passed": not inventory["ssl_task"].isin(["jigsaw", "rotation_prediction"]).any()},
        ]
    )
    qa_path = root / "ssl_pretraining_completion_QA.csv"
    qa.to_csv(qa_path, index=False)
    if not qa["qa_passed"].all():
        failures = inventory.loc[~inventory["qa_passed"], ["job_id", "failure_reason"]]
        raise RuntimeError(f"Spatial-v2 SSL completion QA failed: {failures.to_dict('records')}")
    return {"checkpoint_manifest": inventory_path, "completion_qa": qa_path}
