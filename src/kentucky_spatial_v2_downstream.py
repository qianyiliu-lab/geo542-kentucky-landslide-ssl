"""Spatial inner-CV model development and locked-test evaluation for Kentucky.

The module intentionally separates model development from final evaluation.
``run_downstream_job`` can only read the outer-training cache and inner-fold
roles.  The locked outer test is accessible only through
``evaluate_locked_outer_test`` after all setting-level selection is complete.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
import time
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    log_loss,
    roc_auc_score,
)
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from src.kentucky_spatial_v2_cache import SpatialV2MemmapPatchDataset
from src.kentucky_spatial_v2_data import (
    MODEL_FACTORS,
    PHYSICAL_FACTORS,
    SpatialV2Config,
    dataframe_hash,
)
from src.models_resnet18 import create_dual_view_resnet18_classifier
from src.kentucky_spatial_v2_epoch_selection import (
    EARLY_STOPPING_RULE, EPOCH_SELECTION_RULE, EpochStateFrontier,
    epoch_selection_verified, select_epoch,
)


MODEL_FAMILIES = (
    "scratch",
    "masked_reconstruction",
    "contrastive_learning",
    "vicreg",
    "simsiam",
)

PROTOCOL_VERSION = "spatial-v2.1"
SSL_COMPATIBLE_PROTOCOLS = {"spatial-v2.0", "spatial-v2.1"}
STABILITY_MONITOR_SCOPE = "outer_train_center_partition_no_exclusion"


@dataclass(frozen=True)
class DownstreamJob:
    job_id: str
    model_family: str
    encoder_lr: float
    head_lr: float
    seed: int
    inner_fold_id: int
    ssl_encoder_checkpoint: str | None


def _format_lr(value: float) -> str:
    if value == 0:
        return "0"
    return f"{value:.0e}".replace("e-0", "e-").replace("e+0", "e+")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def stage3_root(config: SpatialV2Config) -> Path:
    return config.paths.outputs / "stage3_spatial_model_development"


def build_stage3_manifest(config: SpatialV2Config) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    checkpoint_root = config.paths.checkpoints / "stage2_ssl_pretraining"
    for family in config.raw["downstream"]["model_families"]:
        if family not in MODEL_FAMILIES:
            raise ValueError(f"Unknown downstream family: {family}")
        for encoder_lr in config.raw["downstream"]["encoder_lrs"]:
            for head_lr in config.raw["downstream"]["head_lrs"]:
                for seed in config.raw["downstream"]["seeds"]:
                    ssl_checkpoint = None
                    if family != "scratch":
                        ssl_checkpoint = str(
                            (
                                checkpoint_root
                                / family
                                / f"seed_{int(seed)}"
                                / "encoder_best.pt"
                            ).resolve()
                        )
                    for fold in range(int(config.raw["downstream"]["n_inner_folds"])):
                        job_id = (
                            f"{family}__enc_{_format_lr(float(encoder_lr))}"
                            f"__head_{_format_lr(float(head_lr))}"
                            f"__seed_{int(seed)}__fold_{fold}"
                        )
                        rows.append(
                            {
                                "job_id": job_id,
                                "model_family": family,
                                "encoder_lr": float(encoder_lr),
                                "head_lr": float(head_lr),
                                "seed": int(seed),
                                "inner_fold_id": int(fold),
                                "ssl_encoder_checkpoint": ssl_checkpoint,
                                "strict_frozen_encoder": float(encoder_lr) == 0.0,
                                "scratch_random_frozen_diagnostic": bool(
                                    family == "scratch" and float(encoder_lr) == 0.0
                                ),
                                "in_channels": 15,
                                "mask_channel_index": 14,
                                "protocol": config.raw["protocol_version"],
                            }
                        )
    manifest = pd.DataFrame(rows)
    expected = 5 * 9 * 3 * 3 * 5
    if len(manifest) != expected or manifest["job_id"].duplicated().any():
        raise RuntimeError(f"Stage 3 manifest must contain {expected} unique jobs.")
    return manifest


def manifest_row_to_job(row: pd.Series | Any) -> DownstreamJob:
    getter = row.get if isinstance(row, pd.Series) else lambda key, default=None: getattr(row, key, default)
    checkpoint = getter("ssl_encoder_checkpoint")
    if checkpoint is not None and (pd.isna(checkpoint) or str(checkpoint).strip() == ""):
        checkpoint = None
    return DownstreamJob(
        job_id=str(getter("job_id")),
        model_family=str(getter("model_family")),
        encoder_lr=float(getter("encoder_lr")),
        head_lr=float(getter("head_lr")),
        seed=int(getter("seed")),
        inner_fold_id=int(getter("inner_fold_id")),
        ssl_encoder_checkpoint=None if checkpoint is None else str(checkpoint),
    )


def _state_hash(state: dict[str, torch.Tensor]) -> str:
    digest = sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _batch_norm_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    for module_name, module in model.encoder.named_modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            state[f"{module_name}.running_mean"] = module.running_mean.detach().clone()
            state[f"{module_name}.running_var"] = module.running_var.detach().clone()
            state[f"{module_name}.num_batches_tracked"] = module.num_batches_tracked.detach().clone()
    return state


def create_downstream_model(job: DownstreamJob, device: torch.device) -> torch.nn.Module:
    seed_everything(job.seed * 10_000 + job.inner_fold_id)
    model = create_dual_view_resnet18_classifier(
        in_channels=15,
        shared_encoder=True,
        fusion_mode="fixed_alpha",
        alpha=0.2,
        dropout=0.3,
    )
    if job.model_family != "scratch":
        if job.ssl_encoder_checkpoint is None:
            raise RuntimeError(f"SSL checkpoint is missing from job {job.job_id}.")
        path = Path(job.ssl_encoder_checkpoint)
        if not path.exists():
            raise FileNotFoundError(path)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cfg = payload.get("config", {})
        if (
            int(cfg.get("in_channels", -1)) != 15
            or int(cfg.get("mask_channel_index", -1)) != 14
            or not bool(cfg.get("aspect_cyclic"))
            or cfg.get("protocol") not in SSL_COMPATIBLE_PROTOCOLS
        ):
            raise RuntimeError(f"SSL checkpoint protocol mismatch: {path}")
        missing, unexpected = model.encoder.load_state_dict(
            payload["encoder_state_dict"], strict=True
        )
        if missing or unexpected:
            raise RuntimeError(f"Encoder load mismatch: missing={missing}, unexpected={unexpected}")
    strict_frozen = job.encoder_lr == 0.0
    if strict_frozen:
        for parameter in model.encoder.parameters():
            parameter.requires_grad = False
    return model.to(device)


def build_optimizer(model: torch.nn.Module, job: DownstreamJob, weight_decay: float):
    expected_head_names = {
        "local_head.0.weight",
        "local_head.0.bias",
        "global_correction_head.0.weight",
        "global_correction_head.0.bias",
    }
    named_head_parameters = {
        name: parameter
        for name, parameter in model.named_parameters()
        if name.startswith("local_head.") or name.startswith("global_correction_head.")
    }
    if set(named_head_parameters) != expected_head_names:
        raise RuntimeError(
            "Downstream head-parameter contract failed: "
            f"observed={sorted(named_head_parameters)}"
        )
    head_parameters = list(named_head_parameters.values())
    encoder_parameters = list(model.encoder.parameters())
    if job.encoder_lr == 0.0:
        groups = [{"params": head_parameters, "lr": job.head_lr, "name": "heads"}]
    else:
        groups = [
            {"params": encoder_parameters, "lr": job.encoder_lr, "name": "encoder"},
            {"params": head_parameters, "lr": job.head_lr, "name": "heads"},
        ]
    optimizer = torch.optim.AdamW(groups, weight_decay=float(weight_decay))
    if len(optimizer.param_groups) != (1 if job.encoder_lr == 0.0 else 2):
        raise RuntimeError("Optimizer parameter-group contract failed.")
    optimizer_parameter_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    head_parameter_ids = {id(parameter) for parameter in head_parameters}
    encoder_parameter_ids = {id(parameter) for parameter in encoder_parameters}
    if job.encoder_lr == 0.0:
        trainable_names = {
            name for name, parameter in model.named_parameters() if parameter.requires_grad
        }
        if (
            trainable_names != expected_head_names
            or optimizer_parameter_ids != head_parameter_ids
            or optimizer_parameter_ids & encoder_parameter_ids
        ):
            raise RuntimeError(
                "Strict frozen optimizer must contain exactly the four head tensors."
            )
    elif optimizer_parameter_ids != head_parameter_ids | encoder_parameter_ids:
        raise RuntimeError("Fine-tuning optimizer does not cover encoder and heads exactly.")
    return optimizer


def _amp_helpers(device: torch.device, enabled: bool):
    active = bool(enabled and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=active) if active else None

    def context():
        return torch.amp.autocast("cuda", enabled=True) if active else nullcontext()

    return active, scaler, context


def _move_batch(batch: dict[str, Any], device: torch.device):
    return (
        batch["local"].to(device, non_blocking=True),
        batch["global"].to(device, non_blocking=True),
        batch["label"].to(device, non_blocking=True).float(),
    )


def train_epoch(
    model,
    loader,
    optimizer,
    device,
    *,
    scaler,
    autocast_context,
    grad_clip_norm: float,
    strict_frozen: bool,
) -> dict[str, float]:
    model.train()
    if strict_frozen:
        model.encoder.eval()
    criterion = torch.nn.BCEWithLogitsLoss(reduction="sum")
    total_loss = 0.0
    labels: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    for batch in loader:
        local, global_x, target = _move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context():
            logits = model(local, global_x)["logit"]
            loss_sum = criterion(logits, target)
            loss = loss_sum / target.numel()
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
        total_loss += float(loss_sum.detach().float())
        labels.append(target.detach().cpu().numpy())
        probabilities.append(torch.sigmoid(logits.detach()).float().cpu().numpy())
    y = np.concatenate(labels)
    p = np.concatenate(probabilities)
    return {
        "loss": total_loss / len(y),
        "auc": float(roc_auc_score(y, p)),
        "n": int(len(y)),
    }


@torch.no_grad()
def evaluate_model(model, loader, device, *, autocast_context) -> dict[str, Any]:
    model.eval()
    criterion = torch.nn.BCEWithLogitsLoss(reduction="sum")
    total_loss = 0.0
    labels: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    sample_ids: list[str] = []
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    for batch in loader:
        local, global_x, target = _move_batch(batch, device)
        with autocast_context():
            logits = model(local, global_x)["logit"]
        total_loss += float(criterion(logits, target).detach().float())
        labels.append(target.cpu().numpy())
        probabilities.append(torch.sigmoid(logits).float().cpu().numpy())
        if "sample_id" in batch:
            sample_ids.extend([str(value) for value in batch["sample_id"]])
        rows.append(np.asarray(batch["row"], dtype="int64"))
        cols.append(np.asarray(batch["col"], dtype="int64"))
    y = np.concatenate(labels)
    p = np.concatenate(probabilities)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise FloatingPointError("Invalid downstream probabilities.")
    result = {
        "loss": total_loss / len(y),
        "auc": float(roc_auc_score(y, p)),
        "n": int(len(y)),
        "labels": y,
        "probabilities": p,
        "sample_ids": sample_ids,
        "rows": np.concatenate(rows),
        "cols": np.concatenate(cols),
    }
    return result


@torch.no_grad()
def predict_unlabeled(model, loader, device, *, autocast_context) -> np.ndarray:
    model.eval()
    probabilities: list[np.ndarray] = []
    for batch in loader:
        local = batch["local"].to(device, non_blocking=True)
        global_x = batch["global"].to(device, non_blocking=True)
        with autocast_context():
            logits = model(local, global_x)["logit"]
        probabilities.append(torch.sigmoid(logits).float().cpu().numpy())
    result = np.concatenate(probabilities)
    if not np.isfinite(result).all() or ((result < 0) | (result > 1)).any():
        raise FloatingPointError("Invalid monitor probabilities.")
    return result


def _load_job_datasets(
    config: SpatialV2Config,
    job: DownstreamJob,
    *,
    training_sample_ids: set[str] | None = None,
):
    cache_root = config.paths.outputs / "shared_patch_cache"
    train_dataset = SpatialV2MemmapPatchDataset(cache_root / "outer_train_balanced")
    monitor_dataset = SpatialV2MemmapPatchDataset(
        cache_root / "stage3_stability_monitor_outer_train"
    )
    roles = pd.read_csv(
        stage3_root(config) / "preflight" / "inner_spatial_fold_roles.csv"
    )
    role = roles.loc[roles["inner_fold_id"] == job.inner_fold_id].set_index("sample_id")["role"]
    metadata = train_dataset.metadata
    mapped = metadata["sample_id"].astype(str).map(role)
    if mapped.isna().any():
        raise RuntimeError("Inner-fold role manifest does not cover the outer-train cache.")
    train_indices = np.flatnonzero(mapped.to_numpy() == "train").tolist()
    validation_indices = np.flatnonzero(mapped.to_numpy() == "validation").tolist()
    if training_sample_ids is not None:
        identifiers = metadata["sample_id"].astype(str).to_numpy()
        train_indices = [
            index for index in train_indices if identifiers[index] in training_sample_ids
        ]
        validation_indices = [
            index for index in validation_indices if identifiers[index] in training_sample_ids
        ]
        if not train_indices or not validation_indices:
            raise RuntimeError(
                "Budget-specific spatial-v2 train or validation subset is empty."
            )
    return train_dataset, monitor_dataset, train_indices, validation_indices


def _job_paths(
    config: SpatialV2Config,
    job: DownstreamJob,
    *,
    output_root: Path | None = None,
    checkpoint_root: Path | None = None,
) -> dict[str, Path]:
    output = (output_root or (stage3_root(config) / "jobs")) / job.job_id
    checkpoint = (
        checkpoint_root
        or (config.paths.checkpoints / "stage3_spatial_model_development")
    ) / job.job_id
    output.mkdir(parents=True, exist_ok=True)
    checkpoint.mkdir(parents=True, exist_ok=True)
    return {
        "output": output,
        "checkpoint": checkpoint / "best.pt",
        "log": output / "training_log.csv",
        "metrics": output / "fold_metrics.json",
        "validation_predictions": output / "validation_predictions.csv",
        "monitor_predictions": output / "monitor_predictions.npz",
    }


def _valid_completed_job(
    paths: dict[str, Path],
    job: DownstreamJob,
    *,
    required_metadata: dict[str, Any] | None = None,
) -> bool:
    required = [
        paths["checkpoint"], paths["log"], paths["metrics"],
        paths["validation_predictions"], paths["monitor_predictions"],
    ]
    if not all(path.exists() for path in required):
        return False
    try:
        metadata = json.loads(paths["metrics"].read_text(encoding="utf-8"))
        checkpoint = torch.load(paths["checkpoint"], map_location="cpu", weights_only=False)
        with np.load(paths["monitor_predictions"]) as monitor_payload:
            monitor_hash = str(np.asarray(monitor_payload["monitor_index_hash"]).item())
            monitor_scope = str(
                np.asarray(monitor_payload["stability_monitor_scope"]).item()
            )
        metadata_matches = all(
            metadata.get(key) == value
            and checkpoint["config"].get(key) == value
            for key, value in (required_metadata or {}).items()
        )
        return bool(
            metadata.get("qa_passed")
            and metadata.get("job_id") == job.job_id
            and checkpoint["config"]["protocol"] == PROTOCOL_VERSION
            and checkpoint["config"]["in_channels"] == 15
            and checkpoint["config"]["encoder_lr"] == job.encoder_lr
            and checkpoint["config"]["head_lr"] == job.head_lr
            and metadata.get("stability_monitor_scope")
            == STABILITY_MONITOR_SCOPE
            and checkpoint["config"].get("stability_monitor_scope")
            == STABILITY_MONITOR_SCOPE
            and monitor_scope == STABILITY_MONITOR_SCOPE
            and monitor_hash == metadata.get("stability_monitor_index_hash")
            and monitor_hash == checkpoint["config"].get("stability_monitor_index_hash")
            and metadata_matches
            and int(checkpoint["best_epoch"]) == int(metadata["best_epoch"])
            and epoch_selection_verified(metadata, paths["log"], float(metadata.get("auc_tolerance", 1e-3)))
        )
    except Exception:
        return False


def run_downstream_job(
    config: SpatialV2Config,
    job: DownstreamJob,
    *,
    device: torch.device,
    resume: bool = True,
    max_epochs_override: int | None = None,
    training_sample_ids: set[str] | None = None,
    output_root: Path | None = None,
    checkpoint_root: Path | None = None,
    analysis_metadata: dict[str, Any] | None = None,
    replay_reference_log: Path | None = None,
) -> dict[str, Any]:
    analysis_metadata = dict(analysis_metadata or {})
    paths = _job_paths(
        config,
        job,
        output_root=output_root,
        checkpoint_root=checkpoint_root,
    )
    if resume and _valid_completed_job(
        paths, job, required_metadata=analysis_metadata
    ):
        result = json.loads(paths["metrics"].read_text(encoding="utf-8"))
        result["status"] = "skipped_valid"
        return result

    train_dataset, monitor_dataset, train_indices, validation_indices = _load_job_datasets(
        config, job, training_sample_ids=training_sample_ids
    )
    batch_size = int(config.raw["downstream"]["batch_size"])
    common = {
        "batch_size": batch_size,
        "num_workers": 0,
        "pin_memory": device.type == "cuda",
        "persistent_workers": False,
    }
    generator = torch.Generator().manual_seed(job.seed * 10_000 + job.inner_fold_id)
    train_loader = DataLoader(
        Subset(train_dataset, train_indices),
        shuffle=True,
        generator=generator,
        drop_last=False,
        **common,
    )
    validation_loader = DataLoader(
        Subset(train_dataset, validation_indices), shuffle=False, drop_last=False, **common
    )
    monitor_loader = DataLoader(
        monitor_dataset, shuffle=False, drop_last=False, **common
    )
    model = create_downstream_model(job, device)
    optimizer = build_optimizer(model, job, config.raw["downstream"]["weight_decay"])
    amp_enabled, scaler, autocast_context = _amp_helpers(
        device, bool(config.raw["downstream"]["amp"])
    )
    strict_frozen = job.encoder_lr == 0.0
    initial_encoder_hash = _state_hash(model.encoder.state_dict())
    initial_bn_hash = _state_hash(_batch_norm_state(model))
    initial_encoder_parameters = {
        name: parameter.detach().cpu().float().clone()
        for name, parameter in model.encoder.named_parameters()
    }
    max_epochs = int(max_epochs_override or config.raw["downstream"]["max_epochs"])
    patience = int(config.raw["downstream"]["patience"])
    tolerance = float(config.raw["downstream"]["auc_tolerance"])
    rows: list[dict[str, Any]] = []
    best_auc_seen = -np.inf
    max_validation_auc_observed = -np.inf
    best_epoch = -1
    best_val_loss = np.inf
    best_state = None
    patience_count = 0
    start = time.time()
    reference = pd.read_csv(replay_reference_log) if replay_reference_log else None
    with EpochStateFrontier(paths["checkpoint"].parent.parent, tolerance) as epoch_states:
        for epoch in range(1, max_epochs + 1):
            seed_everything(job.seed * 100_000 + job.inner_fold_id * 1_000 + epoch)
            epoch_start = time.time()
            train_metrics = train_epoch(
                model, train_loader, optimizer, device, scaler=scaler,
                autocast_context=autocast_context,
                grad_clip_norm=float(config.raw["downstream"]["grad_clip_norm"]),
                strict_frozen=strict_frozen,
            )
            validation_metrics = evaluate_model(
                model, validation_loader, device, autocast_context=autocast_context
            )
            val_auc = float(validation_metrics["auc"])
            val_loss = float(validation_metrics["loss"])
            max_validation_auc_observed = max(max_validation_auc_observed, val_auc)
            row = {
                "epoch": epoch,
                "train_auc": float(train_metrics["auc"]),
                "validation_auc": val_auc,
                "train_bce": float(train_metrics["loss"]),
                "validation_bce": val_loss,
                "train_minus_validation_auc_gap": float(train_metrics["auc"] - val_auc),
                "validation_minus_train_bce_gap": float(val_loss - train_metrics["loss"]),
                "epoch_time_sec": time.time() - epoch_start,
                "encoder_lr": job.encoder_lr,
                "head_lr": job.head_lr,
            }
            if reference is not None:
                columns = ["train_auc", "validation_auc", "train_bce", "validation_bce"]
                if epoch > len(reference) or not np.allclose(
                    [row[name] for name in columns], reference.iloc[epoch - 1][columns].to_numpy(dtype=float),
                    rtol=0, atol=1e-6,
                ):
                    raise RuntimeError(f"Deterministic epoch replay mismatch: {job.job_id}, epoch {epoch}.")
            rows.append(row)
            pd.DataFrame(rows).to_csv(paths["log"], index=False)
            epoch_states.observe(epoch, val_auc, val_loss, model)

            # Preserve the original stopping trajectory, independently of final selection.
            strict_improvement = val_auc > best_auc_seen + tolerance
            within_best_tolerance = val_auc >= best_auc_seen - tolerance
            bce_tie_improvement = within_best_tolerance and val_loss < best_val_loss - 1e-12
            if strict_improvement or bce_tie_improvement:
                if strict_improvement:
                    best_auc_seen = val_auc
                best_val_loss = val_loss
                patience_count = 0
            else:
                patience_count += 1
            print(
                f"[{job.job_id}] epoch={epoch} train_auc={train_metrics['auc']:.4f} "
                f"val_auc={val_auc:.4f} val_bce={val_loss:.4f} max_auc={max_validation_auc_observed:.4f}",
                flush=True,
            )
            if patience_count >= patience:
                break
        best_epoch, best_state = epoch_states.selected()
    if best_epoch != select_epoch(pd.DataFrame(rows), tolerance):
        raise RuntimeError("Saved epoch frontier disagrees with full-history selection.")
    if reference is not None and len(rows) != len(reference):
        raise RuntimeError("Checkpoint recovery changed the early-stopping trajectory.")

    if best_state is None or best_epoch < 1:
        raise RuntimeError(f"No valid checkpoint selected for {job.job_id}.")
    final_train_evaluation = evaluate_model(
        model, train_loader, device, autocast_context=autocast_context
    )
    final_validation_evaluation = evaluate_model(
        model, validation_loader, device, autocast_context=autocast_context
    )
    model.load_state_dict(best_state, strict=True)
    selected_validation = evaluate_model(
        model, validation_loader, device, autocast_context=autocast_context
    )
    selected_train = evaluate_model(
        model, train_loader, device, autocast_context=autocast_context
    )
    monitor_probability = predict_unlabeled(
        model, monitor_loader, device, autocast_context=autocast_context
    )
    final_encoder_hash = _state_hash(model.encoder.state_dict())
    final_bn_hash = _state_hash(_batch_norm_state(model))
    encoder_displacement = 0.0
    if not strict_frozen:
        squared = 0.0
        for name, parameter in model.encoder.named_parameters():
            reference = initial_encoder_parameters[name]
            squared += float(
                torch.square(parameter.detach().cpu().float() - reference).sum()
            )
        encoder_displacement = float(np.sqrt(squared))
    freeze_qa = bool(
        not strict_frozen
        or (
            initial_encoder_hash == final_encoder_hash
            and initial_bn_hash == final_bn_hash
            and all(parameter.grad is None for parameter in model.encoder.parameters())
            and len(optimizer.param_groups) == 1
        )
    )
    expected_head_names = {
        "local_head.0.weight",
        "local_head.0.bias",
        "global_correction_head.0.weight",
        "global_correction_head.0.bias",
    }
    trainable_parameter_names = sorted(
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    )
    optimizer_parameter_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    encoder_parameter_ids = {id(parameter) for parameter in model.encoder.parameters()}
    strict_trainable_parameter_qa = bool(
        not strict_frozen
        or (
            set(trainable_parameter_names) == expected_head_names
            and not (optimizer_parameter_ids & encoder_parameter_ids)
            and len(optimizer_parameter_ids) == 4
        )
    )
    freeze_qa = bool(freeze_qa and strict_trainable_parameter_qa)
    config_payload = {
        "protocol": config.raw["protocol_version"],
        "model_family": job.model_family,
        "encoder_lr": job.encoder_lr,
        "head_lr": job.head_lr,
        "seed": job.seed,
        "inner_fold_id": job.inner_fold_id,
        "in_channels": 15,
        "mask_channel_index": 14,
        "physical_factors": PHYSICAL_FACTORS,
        "model_factor_names": MODEL_FACTORS,
        "aspect_cyclic": True,
        "dropout": float(config.raw["downstream"]["dropout"]),
        "weight_decay": float(config.raw["downstream"]["weight_decay"]),
        "strict_frozen_encoder": strict_frozen,
        "strict_trainable_parameter_qa_passed": strict_trainable_parameter_qa,
        "trainable_parameter_names": trainable_parameter_names,
        "optimizer_group_names": [group.get("name", "unnamed") for group in optimizer.param_groups],
        "outer_test_accessed": False,
        "epoch_selection_rule": EPOCH_SELECTION_RULE,
        "early_stopping_rule": EARLY_STOPPING_RULE,
        "auc_tolerance": tolerance,
        "stability_monitor_scope": STABILITY_MONITOR_SCOPE,
        "stability_monitor_index_hash": monitor_dataset.manifest["index_hash"],
        "stability_monitor_rows": len(monitor_dataset),
        **analysis_metadata,
    }
    torch.save(
        {
            "model_state_dict": best_state,
            "config": config_payload,
            "best_epoch": best_epoch,
            "selected_validation_auc": float(selected_validation["auc"]),
            "selected_validation_bce": float(selected_validation["loss"]),
        },
        paths["checkpoint"],
    )
    validation_frame = pd.DataFrame(
        {
            "sample_id": selected_validation["sample_ids"],
            "row": selected_validation["rows"],
            "col": selected_validation["cols"],
            "label": selected_validation["labels"].astype(int),
            "probability": selected_validation["probabilities"],
            "inner_fold_id": job.inner_fold_id,
            "seed": job.seed,
            "model_family": job.model_family,
            "encoder_lr": job.encoder_lr,
            "head_lr": job.head_lr,
        }
    )
    validation_frame.to_csv(paths["validation_predictions"], index=False)
    np.savez_compressed(
        paths["monitor_predictions"],
        probability=monitor_probability.astype("float32"),
        monitor_index_hash=monitor_dataset.manifest["index_hash"],
        stability_monitor_scope=STABILITY_MONITOR_SCOPE,
    )
    metrics = {
        "job_id": job.job_id,
        "model_family": job.model_family,
        "encoder_lr": job.encoder_lr,
        "head_lr": job.head_lr,
        "seed": job.seed,
        "inner_fold_id": job.inner_fold_id,
        "n_train": len(train_indices),
        "n_validation": len(validation_indices),
        "best_epoch": best_epoch,
        "selected_train_auc": float(selected_train["auc"]),
        "selected_validation_auc": float(selected_validation["auc"]),
        "selected_train_bce": float(selected_train["loss"]),
        "selected_validation_bce": float(selected_validation["loss"]),
        "selected_train_minus_validation_auc_gap": float(selected_train["auc"] - selected_validation["auc"]),
        "selected_validation_minus_train_bce_gap": float(selected_validation["loss"] - selected_train["loss"]),
        "final_train_minus_validation_auc_gap": float(
            final_train_evaluation["auc"] - final_validation_evaluation["auc"]
        ),
        "final_validation_minus_train_bce_gap": float(
            final_validation_evaluation["loss"] - final_train_evaluation["loss"]
        ),
        "post_best_validation_auc_decline": float(
            max(0.0, max_validation_auc_observed - final_validation_evaluation["auc"])
        ),
        "maximum_validation_auc_observed": float(max_validation_auc_observed),
        "checkpoint_auc_tolerance_anchor": float(max_validation_auc_observed),
        "early_stopping_auc_anchor": float(best_auc_seen),
        "epoch_selection_rule": EPOCH_SELECTION_RULE,
        "early_stopping_rule": EARLY_STOPPING_RULE,
        "auc_tolerance": tolerance,
        "encoder_parameter_displacement_l2": encoder_displacement,
        "auc_gap_trigger": bool(
            final_train_evaluation["auc"] - final_validation_evaluation["auc"] > 0.05
        ),
        "bce_gap_trigger": bool(
            final_validation_evaluation["loss"] - final_train_evaluation["loss"] > 0.10
        ),
        "post_best_decline_trigger": bool(
            max(0.0, max_validation_auc_observed - final_validation_evaluation["auc"])
            > 0.02
        ),
        "strict_freeze_qa_passed": freeze_qa,
        "strict_trainable_parameter_qa_passed": strict_trainable_parameter_qa,
        "trainable_parameter_names": trainable_parameter_names,
        "optimizer_group_names": [group.get("name", "unnamed") for group in optimizer.param_groups],
        "checkpoint_path": str(paths["checkpoint"].resolve()),
        "validation_prediction_path": str(paths["validation_predictions"].resolve()),
        "monitor_prediction_path": str(paths["monitor_predictions"].resolve()),
        "training_log_path": str(paths["log"].resolve()),
        "amp_enabled": amp_enabled,
        "elapsed_sec": time.time() - start,
        "outer_test_accessed": False,
        "stability_monitor_scope": STABILITY_MONITOR_SCOPE,
        "stability_monitor_index_hash": monitor_dataset.manifest["index_hash"],
        "stability_monitor_rows": len(monitor_dataset),
        "qa_passed": bool(freeze_qa),
        "status": "completed",
        **analysis_metadata,
    }
    paths["metrics"].write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if not _valid_completed_job(
        paths, job, required_metadata=analysis_metadata
    ):
        raise RuntimeError(f"Completed job failed resume QA: {job.job_id}")
    return metrics


def pareto_mask(values: np.ndarray) -> np.ndarray:
    """Return nondominated rows for maximization objectives."""

    values = np.asarray(values, dtype="float64")
    result = np.ones(len(values), dtype=bool)
    for index, value in enumerate(values):
        dominates = np.all(values >= value, axis=1) & np.any(values > value, axis=1)
        dominates[index] = False
        if dominates.any():
            result[index] = False
    return result


def aggregate_stage3(config: SpatialV2Config) -> dict[str, Path]:
    root = stage3_root(config)
    manifest = pd.read_csv(root / "stage3_manifest.csv")
    expected_oof_n = len(
        pd.read_csv(root / "preflight" / "inner_spatial_fold_assignment.csv")
    )
    metric_rows = []
    for row in manifest.itertuples(index=False):
        path = root / "jobs" / row.job_id / "fold_metrics.json"
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not epoch_selection_verified(payload, path.with_name("training_log.csv"),
                                            float(config.raw["downstream"]["auc_tolerance"])):
                raise RuntimeError(f"Stage 3 epoch selection has not passed revised QA: {row.job_id}")
            metric_rows.append(payload)
    fold_metrics = pd.DataFrame(metric_rows)
    if len(fold_metrics) != len(manifest) or not fold_metrics["qa_passed"].all():
        raise RuntimeError(
            f"Stage 3 aggregation requires {len(manifest)} QA-passing jobs; found {len(fold_metrics)}."
        )
    comparison = root / "comparison"
    comparison.mkdir(parents=True, exist_ok=True)
    fold_metrics.to_csv(comparison / "stage3_spatial_v2_fold_metrics.csv", index=False)

    stability_cache_manifest = json.loads(
        (
            config.paths.outputs
            / "shared_patch_cache"
            / "stage3_stability_monitor_outer_train"
            / "cache_manifest.json"
        ).read_text(encoding="utf-8")
    )
    expected_monitor_n = int(stability_cache_manifest["n_samples"])
    expected_monitor_hash = str(stability_cache_manifest["index_hash"])
    setting_columns = ["model_family", "encoder_lr", "head_lr"]
    setting_rows: list[dict[str, Any]] = []
    for keys, group in fold_metrics.groupby(setting_columns, sort=False):
        monitor_arrays = []
        monitor_hashes: set[str] = set()
        oof_frames = []
        for job_id in group["job_id"]:
            job_dir = root / "jobs" / job_id
            with np.load(job_dir / "monitor_predictions.npz") as payload:
                monitor_arrays.append(np.asarray(payload["probability"]))
                monitor_hashes.add(str(np.asarray(payload["monitor_index_hash"]).item()))
            oof_frames.append(pd.read_csv(job_dir / "validation_predictions.csv"))
        if monitor_hashes != {expected_monitor_hash}:
            raise RuntimeError(
                f"Monitor sample-order hash mismatch for setting {keys}: {sorted(monitor_hashes)}"
            )
        monitor = np.stack(monitor_arrays, axis=0)
        if monitor.shape != (15, expected_monitor_n):
            raise RuntimeError(
                f"Expected 15 x {expected_monitor_n:,} outer-train monitor predictions "
                f"for setting {keys}; found {monitor.shape}."
            )
        stability = float(1.0 - monitor.std(axis=0, ddof=0).mean())
        oof = pd.concat(oof_frames, ignore_index=True)
        per_seed_auc = []
        for seed, seed_frame in oof.groupby("seed"):
            if len(seed_frame) != expected_oof_n or seed_frame["sample_id"].duplicated().any():
                raise RuntimeError(f"Incomplete spatial OOF coverage for setting {keys}, seed {seed}.")
            per_seed_auc.append(float(roc_auc_score(seed_frame["label"], seed_frame["probability"])))
        setting_rows.append(
            {
                "model_family": keys[0],
                "encoder_lr": keys[1],
                "head_lr": keys[2],
                "mean_spatial_oof_auc": float(np.mean(per_seed_auc)),
                "sd_seed_spatial_oof_auc": float(np.std(per_seed_auc, ddof=1)),
                "prediction_stability": stability,
                "prediction_stability_support": STABILITY_MONITOR_SCOPE,
                "prediction_stability_support_rows": expected_monitor_n,
                "prediction_stability_support_hash": expected_monitor_hash,
                "n_training_realizations": 15,
                "mean_selected_auc_gap": float(group["selected_train_minus_validation_auc_gap"].mean()),
                "mean_selected_bce_gap": float(group["selected_validation_minus_train_bce_gap"].mean()),
                "mean_post_best_auc_decline": float(group["post_best_validation_auc_decline"].mean()),
                "mean_best_epoch": float(group["best_epoch"].mean()),
                "mean_encoder_displacement": float(group["encoder_parameter_displacement_l2"].mean()),
                "auc_gap_trigger_rate": float(group["auc_gap_trigger"].mean()),
                "bce_gap_trigger_rate": float(group["bce_gap_trigger"].mean()),
                "post_best_decline_trigger_rate": float(group["post_best_decline_trigger"].mean()),
                "hard_failure": False,
                "qa_passed": True,
            }
        )
    settings = pd.DataFrame(setting_rows)
    if len(settings) != 135:
        raise RuntimeError(f"Expected 135 setting summaries; found {len(settings)}.")
    settings["single_model_hv"] = (
        (settings["mean_spatial_oof_auc"] - 0.5).clip(lower=0)
        * (settings["prediction_stability"] - 0.5).clip(lower=0)
    )
    settings["scratch_random_frozen_diagnostic"] = (
        (settings["model_family"] == "scratch") & (settings["encoder_lr"] == 0)
    )
    settings["formal_selection_eligible"] = ~settings[
        "scratch_random_frozen_diagnostic"
    ]
    settings["pareto_global"] = False
    eligible_global = settings.loc[settings["formal_selection_eligible"]]
    settings.loc[eligible_global.index, "pareto_global"] = pareto_mask(
        eligible_global[["mean_spatial_oof_auc", "prediction_stability"]].to_numpy()
    )
    family_winners = []
    for family, group in settings.groupby("model_family", sort=False):
        eligible = group.loc[~group["scratch_random_frozen_diagnostic"]].copy()
        eligible["pareto_within_family"] = pareto_mask(
            eligible[["mean_spatial_oof_auc", "prediction_stability"]].to_numpy()
        )
        candidate = eligible.loc[eligible["pareto_within_family"]].sort_values(
            ["single_model_hv", "mean_spatial_oof_auc", "prediction_stability", "encoder_lr", "head_lr"],
            ascending=[False, False, False, True, True],
            kind="stable",
        ).iloc[0]
        family_winners.append(candidate.to_dict())
    winners = pd.DataFrame(family_winners)
    ssl_winner = winners.loc[winners["model_family"] != "scratch"].sort_values(
        ["single_model_hv", "mean_spatial_oof_auc", "prediction_stability"],
        ascending=False,
        kind="stable",
    ).iloc[0]
    winners["selected_overall_ssl"] = winners.apply(
        lambda row: bool(
            row["model_family"] == ssl_winner["model_family"]
            and row["encoder_lr"] == ssl_winner["encoder_lr"]
            and row["head_lr"] == ssl_winner["head_lr"]
        ),
        axis=1,
    )
    settings.to_csv(comparison / "stage3_spatial_v2_setting_summary.csv", index=False)
    settings.loc[settings["pareto_global"]].to_csv(
        comparison / "stage3_spatial_v2_global_pareto_candidates.csv", index=False
    )
    winners.to_csv(comparison / "stage3_spatial_v2_family_winners.csv", index=False)
    return {
        "fold_metrics": comparison / "stage3_spatial_v2_fold_metrics.csv",
        "settings": comparison / "stage3_spatial_v2_setting_summary.csv",
        "pareto": comparison / "stage3_spatial_v2_global_pareto_candidates.csv",
        "winners": comparison / "stage3_spatial_v2_family_winners.csv",
    }


def _inverse_block_weights(metadata: pd.DataFrame, block_m: float = 2000.0) -> np.ndarray:
    bx = np.floor(metadata["x"].to_numpy(dtype="float64") / block_m).astype("int64")
    by = np.floor(metadata["y"].to_numpy(dtype="float64") / block_m).astype("int64")
    blocks = pd.Series([f"{x}_{y}" for x, y in zip(bx, by)])
    counts = blocks.map(blocks.value_counts()).to_numpy(dtype="float64")
    weights = 1.0 / counts
    labels = metadata["label"].to_numpy(dtype=int)
    for label in np.unique(labels):
        member = labels == label
        weights[member] *= member.sum() / weights[member].sum()
    return weights


def evaluate_locked_outer_test(config: SpatialV2Config, device: torch.device, *, families_to_evaluate=None) -> Path:
    """Evaluate only the preselected family winners on the locked outer test."""

    root = stage3_root(config)
    comparison = root / "comparison"
    winners = pd.read_csv(comparison / "stage3_spatial_v2_family_winners.csv")
    if len(winners) != 5:
        raise RuntimeError("Locked-test evaluation requires five family winners.")
    output_path = comparison / "stage3_spatial_v2_locked_outer_test_family_evaluation.csv"
    previous = pd.read_csv(output_path) if output_path.exists() else pd.DataFrame()
    test_dataset = SpatialV2MemmapPatchDataset(
        config.paths.outputs / "shared_patch_cache" / "locked_outer_test_balanced"
    )
    loader = DataLoader(
        test_dataset,
        batch_size=int(config.raw["downstream"]["batch_size"]),
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    _, _, autocast_context = _amp_helpers(device, bool(config.raw["downstream"]["amp"]))
    result_rows = []
    prediction_root = root / "locked_outer_test_predictions"
    prediction_root.mkdir(parents=True, exist_ok=True)
    labels = test_dataset.metadata["label"].to_numpy(dtype=int)
    inverse_weights = _inverse_block_weights(test_dataset.metadata)
    for winner in winners.itertuples(index=False):
        cached = previous.loc[previous.model_family.eq(winner.model_family)] if not previous.empty else previous
        if families_to_evaluate is not None and winner.model_family not in families_to_evaluate:
            if len(cached) != 1 or not np.isclose(cached.iloc[0].encoder_lr, winner.encoder_lr, rtol=1e-9, atol=0) or not np.isclose(cached.iloc[0].head_lr, winner.head_lr, rtol=1e-9, atol=0):
                raise RuntimeError("Cannot reuse an unmatched Stage 3 ensemble evaluation.")
            result_rows.append(cached.iloc[0].to_dict())
            continue
        probabilities = []
        individual_auc = []
        matching = build_stage3_manifest(config)
        matching = matching.loc[
            (matching["model_family"] == winner.model_family)
            & np.isclose(matching["encoder_lr"], winner.encoder_lr, rtol=1e-9, atol=0)
            & np.isclose(matching["head_lr"], winner.head_lr, rtol=1e-9, atol=0)
        ]
        if len(matching) != 15:
            raise RuntimeError(f"Winner {winner.model_family} does not map to 15 jobs.")
        for manifest_row in matching.itertuples(index=False):
            job = manifest_row_to_job(manifest_row)
            model = create_downstream_model(job, device)
            checkpoint_path = _job_paths(config, job)["checkpoint"]
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            result = evaluate_model(model, loader, device, autocast_context=autocast_context)
            probabilities.append(result["probabilities"])
            individual_auc.append(float(result["auc"]))
        matrix = np.stack(probabilities, axis=0)
        mean_probability = matrix.mean(axis=0)
        sd_probability = matrix.std(axis=0, ddof=0)
        ensemble_auc = float(roc_auc_score(labels, mean_probability))
        inverse_auc = float(
            roc_auc_score(labels, mean_probability, sample_weight=inverse_weights)
        )
        output = pd.DataFrame(
            {
                "sample_id": test_dataset.metadata["sample_id"].astype(str),
                "row": test_dataset.metadata["row"],
                "col": test_dataset.metadata["col"],
                "x": test_dataset.metadata["x"],
                "y": test_dataset.metadata["y"],
                "label": labels,
                "ensemble_mean_probability": mean_probability,
                "population_prediction_sd": sd_probability,
            }
        )
        prediction_path = prediction_root / f"{winner.model_family}_locked_outer_test.csv"
        output.to_csv(prediction_path, index=False)
        result_rows.append(
            {
                "model_family": winner.model_family,
                "encoder_lr": winner.encoder_lr,
                "head_lr": winner.head_lr,
                "ensemble_record_weighted_auc": ensemble_auc,
                "ensemble_inverse_spatial_block_weighted_auc": inverse_auc,
                "mean_individual_model_auc": float(np.mean(individual_auc)),
                "sd_individual_model_auc": float(np.std(individual_auc, ddof=1)),
                "prediction_stability": float(1.0 - sd_probability.mean()),
                "n_training_realizations": 15,
                "n_locked_test_samples": len(labels),
                "outer_test_access_count": int(cached.iloc[0].get("outer_test_access_count", 0)) + 1 if len(cached) else 1,
                "epoch_selection_rule": EPOCH_SELECTION_RULE,
                "prediction_path": str(prediction_path.resolve()),
                "qa_passed": True,
            }
        )
    output_path = comparison / "stage3_spatial_v2_locked_outer_test_family_evaluation.csv"
    pd.DataFrame(result_rows).to_csv(output_path, index=False)
    return output_path


def stage3_preflight(config: SpatialV2Config) -> pd.DataFrame:
    manifest = build_stage3_manifest(config)
    root = stage3_root(config)
    assignment = pd.read_csv(root / "preflight" / "inner_spatial_fold_assignment.csv")
    roles = pd.read_csv(root / "preflight" / "inner_spatial_fold_roles.csv")
    inner_qa = pd.read_csv(root / "preflight" / "inner_spatial_fold_QA.csv")
    outer_train_samples = len(assignment)
    expected_role_rows = outer_train_samples * int(config.raw["downstream"]["n_inner_folds"])
    realization_counts = manifest.groupby(
        ["model_family", "encoder_lr", "head_lr"]
    ).size()
    realization_range = (
        f"{int(realization_counts.min())}-{int(realization_counts.max())}"
    )
    monitor_qa_path = root / "preflight" / "stage3_stability_monitor_QA.csv"
    monitor_manifest_path = (
        config.paths.outputs
        / "shared_patch_cache"
        / "stage3_stability_monitor_outer_train"
        / "cache_manifest.json"
    )
    monitor_qa_passed = False
    monitor_rows = 0
    if monitor_qa_path.exists() and monitor_manifest_path.exists():
        monitor_qa = pd.read_csv(monitor_qa_path)
        monitor_manifest = json.loads(monitor_manifest_path.read_text(encoding="utf-8"))
        monitor_qa_passed = bool(monitor_qa["qa_passed"].all())
        monitor_rows = int(monitor_manifest.get("n_samples", 0))
    qa = pd.DataFrame(
        [
            {"check": "manifest_rows", "value": len(manifest), "expected": 2025, "qa_passed": len(manifest) == 2025},
            {"check": "setting_count", "value": len(manifest[["model_family", "encoder_lr", "head_lr"]].drop_duplicates()), "expected": 135, "qa_passed": len(manifest[["model_family", "encoder_lr", "head_lr"]].drop_duplicates()) == 135},
            {"check": "realizations_per_setting", "value": realization_range, "expected": "15-15", "qa_passed": (realization_counts == 15).all()},
            {"check": "outer_train_samples", "value": outer_train_samples, "expected": "dynamic_from_split_first_pu", "qa_passed": outer_train_samples > 0},
            {"check": "role_rows", "value": len(roles), "expected": expected_role_rows, "qa_passed": len(roles) == expected_role_rows},
            {"check": "inner_spatial_fold_QA", "value": bool(inner_qa["qa_passed"].astype(bool).all()), "expected": True, "qa_passed": bool(len(inner_qa) == int(config.raw["downstream"]["n_inner_folds"]) and inner_qa["qa_passed"].astype(bool).all())},
            {"check": "outer_test_columns_in_job_manifest", "value": int(any("test" in column.lower() for column in manifest.columns)), "expected": 0, "qa_passed": not any("test" in column.lower() for column in manifest.columns)},
            {"check": "stage3_stability_monitor_rows", "value": monitor_rows, "expected": ">0_outer_train_only", "qa_passed": monitor_rows > 0},
            {"check": "stage3_stability_monitor_QA", "value": monitor_qa_passed, "expected": True, "qa_passed": monitor_qa_passed},
        ]
    )
    return qa
