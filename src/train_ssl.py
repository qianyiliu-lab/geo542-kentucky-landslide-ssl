"""Training loops for self-supervised raster patch pretraining."""

from __future__ import annotations

from pathlib import Path
import time

import pandas as pd
import torch

from src.ssl_contrastive import nt_xent_loss
from src.ssl_contrastive import dual_view_nt_xent_loss
from src.ssl_jigsaw import topk_accuracy
from src.ssl_masked_recon import (
    apply_dual_view_factor_mask,
    dual_view_masked_reconstruction_loss,
    generate_block_mask,
    masked_reconstruction_loss,
)
from src.ssl_rotation import rotation_accuracy


def _batch_to_tensor(batch):
    return batch[0] if isinstance(batch, (list, tuple)) else batch


def _batch_to_views(batch):
    if not isinstance(batch, (list, tuple)) or len(batch) < 2:
        raise ValueError("Contrastive dataloader batches must contain view1 and view2.")
    return batch[0], batch[1]


def _batch_to_jigsaw(batch):
    if not isinstance(batch, (list, tuple)) or len(batch) < 2:
        raise ValueError("Jigsaw dataloader batches must contain X_jigsaw and y_perm.")
    return batch[0], batch[1]


def _batch_to_rotation(batch):
    if not isinstance(batch, (list, tuple)) or len(batch) < 2:
        raise ValueError("Rotation dataloader batches must contain X_rot and y_rot.")
    return batch[0], batch[1]


def _get_amp_helpers(device, use_amp: bool = True):
    enabled = bool(use_amp and getattr(device, "type", str(device)) == "cuda")
    if not enabled:
        return False, None, None
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=True)

        def autocast_context():
            return torch.amp.autocast("cuda", enabled=True)

        return True, scaler, autocast_context
    except Exception:
        try:
            scaler = torch.cuda.amp.GradScaler(enabled=True)

            def autocast_context():
                return torch.cuda.amp.autocast(enabled=True)

            return True, scaler, autocast_context
        except Exception as exc:
            print(f"WARNING: AMP requested but unavailable; falling back to FP32. {exc}")
            return False, None, None


def _batch_to_dual_view(batch):
    if not isinstance(batch, dict):
        raise ValueError("Dual-view dataloader batches must be dictionaries.")
    return batch["local"], batch["global"]


def train_masked_reconstruction_one_epoch(
    model,
    dataloader,
    optimizer,
    device,
    mask_ratio: float = 0.5,
    block_size: int = 4,
    grad_clip_norm: float | None = 5.0,
) -> float:
    """Train masked reconstruction for one epoch."""

    model.train()
    total_loss = 0.0
    total_samples = 0
    for batch in dataloader:
        X = _batch_to_tensor(batch).to(device, non_blocking=True)
        mask = generate_block_mask(
            batch_size=X.shape[0],
            height=X.shape[2],
            width=X.shape[3],
            mask_ratio=mask_ratio,
            block_size=block_size,
            device=X.device,
        )
        X_masked = X * (1.0 - mask)
        optimizer.zero_grad(set_to_none=True)
        X_recon = model(X_masked)
        loss = masked_reconstruction_loss(X_recon, X, mask)
        loss.backward()
        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()
        total_loss += float(loss.item()) * X.shape[0]
        total_samples += X.shape[0]
    return total_loss / total_samples


@torch.no_grad()
def evaluate_masked_reconstruction(
    model,
    dataloader,
    device,
    mask_ratio: float = 0.5,
    block_size: int = 4,
) -> float:
    """Evaluate masked reconstruction loss."""

    model.eval()
    total_loss = 0.0
    total_samples = 0
    for batch in dataloader:
        X = _batch_to_tensor(batch).to(device, non_blocking=True)
        mask = generate_block_mask(
            batch_size=X.shape[0],
            height=X.shape[2],
            width=X.shape[3],
            mask_ratio=mask_ratio,
            block_size=block_size,
            device=X.device,
        )
        X_recon = model(X * (1.0 - mask))
        loss = masked_reconstruction_loss(X_recon, X, mask)
        total_loss += float(loss.item()) * X.shape[0]
        total_samples += X.shape[0]
    return total_loss / total_samples


def _save_ssl_checkpoints(
    model,
    optimizer,
    epoch: int,
    train_loss: float,
    val_loss: float,
    config: dict,
    channel_means,
    channel_stds,
    full_model_path: Path,
    encoder_path: Path,
) -> None:
    full_model_path.parent.mkdir(parents=True, exist_ok=True)
    encoder_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "val_loss": val_loss,
        "train_loss": train_loss,
        "config": config,
        "channel_means": channel_means,
        "channel_stds": channel_stds,
    }
    torch.save(payload, full_model_path)
    torch.save(
        {
            "encoder_state_dict": model.encoder.state_dict(),
            "epoch": epoch,
            "val_loss": val_loss,
            "config": config,
            "channel_means": channel_means,
            "channel_stds": channel_stds,
        },
        encoder_path,
    )


def train_masked_reconstruction_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    full_model_best_path: str | Path,
    encoder_best_path: str | Path,
    last_checkpoint_path: str | Path,
    config: dict,
    channel_means,
    channel_stds,
    max_epochs: int = 50,
    early_stopping_patience: int = 10,
    mask_ratio: float = 0.5,
    block_size: int = 4,
    grad_clip_norm: float | None = 5.0,
) -> tuple[pd.DataFrame, dict]:
    """Train masked reconstruction model with early stopping by val loss."""

    full_model_best_path = Path(full_model_best_path).resolve()
    encoder_best_path = Path(encoder_best_path).resolve()
    last_checkpoint_path = Path(last_checkpoint_path).resolve()
    rows = []
    best_val_loss = float("inf")
    best_epoch = -1
    best_train_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, max_epochs + 1):
        train_loss = train_masked_reconstruction_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            mask_ratio=mask_ratio,
            block_size=block_size,
            grad_clip_norm=grad_clip_norm,
        )
        val_loss = evaluate_masked_reconstruction(
            model,
            val_loader,
            device,
            mask_ratio=mask_ratio,
            block_size=block_size,
        )
        learning_rate = float(optimizer.param_groups[0]["lr"])
        rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "learning_rate": learning_rate,
            }
        )
        print(
            f"epoch {epoch:03d}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}",
            flush=True,
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_train_loss = train_loss
            best_epoch = epoch
            _save_ssl_checkpoints(
                model,
                optimizer,
                epoch,
                train_loss,
                val_loss,
                config,
                channel_means,
                channel_stds,
                full_model_best_path,
                encoder_best_path,
            )
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                break

    last_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": rows[-1]["epoch"],
            "val_loss": rows[-1]["val_loss"],
            "train_loss": rows[-1]["train_loss"],
            "config": config,
            "channel_means": channel_means,
            "channel_stds": channel_stds,
        },
        last_checkpoint_path,
    )
    return pd.DataFrame(rows), {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_train_loss": best_train_loss,
    }


def _dual_view_masked_recon_step(
    model,
    local_x,
    global_x,
    local_mask_ratio: float,
    global_mask_ratio: float,
    local_block_size: int,
    global_block_size: int,
    lambda_global: float,
    autocast_context=None,
):
    factor_channels = int(getattr(model, "factor_channels", local_x.shape[1] - 1))
    mask_payload = apply_dual_view_factor_mask(
        local_x,
        global_x,
        local_mask_ratio=local_mask_ratio,
        global_mask_ratio=global_mask_ratio,
        local_block_size=local_block_size,
        global_block_size=global_block_size,
        factor_channels=factor_channels,
    )
    context = autocast_context() if autocast_context is not None else torch.autocast(device_type="cpu", enabled=False)
    with context:
        output = model(
            mask_payload["local_masked"],
            mask_payload["global_masked"],
            local_input_mask=mask_payload["local_input_mask"],
            global_input_mask=mask_payload["global_input_mask"],
            local_recon_loss_mask=mask_payload["local_recon_loss_mask"],
            global_recon_loss_mask=mask_payload["global_recon_loss_mask"],
            local_masked_ratio=mask_payload["local_masked_ratio"],
            global_masked_ratio=mask_payload["global_masked_ratio"],
        )
        loss_payload = dual_view_masked_reconstruction_loss(
            local_recon=output["local_recon"],
            global_recon=output["global_recon"],
            local_target=local_x[:, :factor_channels],
            global_target=global_x[:, :factor_channels],
            local_loss_mask=mask_payload["local_recon_loss_mask"],
            global_loss_mask=mask_payload["global_recon_loss_mask"],
            lambda_global=lambda_global,
        )
    output.update(mask_payload)
    output.update(loss_payload)
    return output


def train_dual_view_masked_reconstruction_one_epoch(
    model,
    dataloader,
    optimizer,
    device,
    local_mask_ratio: float = 0.5,
    global_mask_ratio: float = 0.5,
    local_block_size: int = 3,
    global_block_size: int = 4,
    lambda_global: float = 1.0,
    grad_clip_norm: float | None = 5.0,
    scaler=None,
    autocast_context=None,
) -> dict[str, float]:
    """Train dual-view masked reconstruction for one epoch."""

    model.train()
    totals = {
        "loss": 0.0,
        "local_loss": 0.0,
        "global_loss": 0.0,
        "local_effective_masked_pixels": 0.0,
        "global_effective_masked_pixels": 0.0,
        "local_loss_denominator": 0.0,
        "global_loss_denominator": 0.0,
        "local_masked_ratio": 0.0,
        "global_masked_ratio": 0.0,
    }
    total_samples = 0
    amp_enabled = scaler is not None
    for batch in dataloader:
        local_x, global_x = _batch_to_dual_view(batch)
        local_x = local_x.to(device, non_blocking=True)
        global_x = global_x.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        output = _dual_view_masked_recon_step(
            model,
            local_x,
            global_x,
            local_mask_ratio,
            global_mask_ratio,
            local_block_size,
            global_block_size,
            lambda_global,
            autocast_context=autocast_context,
        )
        loss = output["loss"]
        if amp_enabled:
            scaler.scale(loss).backward()
            if grad_clip_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
        batch_size = int(local_x.shape[0])
        totals["loss"] += float(output["loss"].detach().item()) * batch_size
        totals["local_loss"] += float(output["local_loss"].detach().item()) * batch_size
        totals["global_loss"] += float(output["global_loss"].detach().item()) * batch_size
        totals["local_effective_masked_pixels"] += float(output["local_effective_masked_pixels"].detach().item())
        totals["global_effective_masked_pixels"] += float(output["global_effective_masked_pixels"].detach().item())
        totals["local_loss_denominator"] += float(output["local_denominator"].detach().item())
        totals["global_loss_denominator"] += float(output["global_denominator"].detach().item())
        totals["local_masked_ratio"] += float(output["local_masked_ratio"].detach().item()) * batch_size
        totals["global_masked_ratio"] += float(output["global_masked_ratio"].detach().item()) * batch_size
        total_samples += batch_size
    return {
        "loss": totals["loss"] / total_samples,
        "local_loss": totals["local_loss"] / total_samples,
        "global_loss": totals["global_loss"] / total_samples,
        "local_effective_masked_pixels": totals["local_effective_masked_pixels"],
        "global_effective_masked_pixels": totals["global_effective_masked_pixels"],
        "local_loss_denominator": totals["local_loss_denominator"],
        "global_loss_denominator": totals["global_loss_denominator"],
        "local_masked_ratio": totals["local_masked_ratio"] / total_samples,
        "global_masked_ratio": totals["global_masked_ratio"] / total_samples,
    }


@torch.no_grad()
def evaluate_dual_view_masked_reconstruction(
    model,
    dataloader,
    device,
    local_mask_ratio: float = 0.5,
    global_mask_ratio: float = 0.5,
    local_block_size: int = 3,
    global_block_size: int = 4,
    lambda_global: float = 1.0,
    autocast_context=None,
) -> dict[str, float]:
    """Evaluate dual-view masked reconstruction."""

    model.eval()
    totals = {
        "loss": 0.0,
        "local_loss": 0.0,
        "global_loss": 0.0,
        "local_effective_masked_pixels": 0.0,
        "global_effective_masked_pixels": 0.0,
        "local_loss_denominator": 0.0,
        "global_loss_denominator": 0.0,
        "local_masked_ratio": 0.0,
        "global_masked_ratio": 0.0,
    }
    total_samples = 0
    for batch in dataloader:
        local_x, global_x = _batch_to_dual_view(batch)
        local_x = local_x.to(device, non_blocking=True)
        global_x = global_x.to(device, non_blocking=True)
        output = _dual_view_masked_recon_step(
            model,
            local_x,
            global_x,
            local_mask_ratio,
            global_mask_ratio,
            local_block_size,
            global_block_size,
            lambda_global,
            autocast_context=autocast_context,
        )
        batch_size = int(local_x.shape[0])
        totals["loss"] += float(output["loss"].detach().item()) * batch_size
        totals["local_loss"] += float(output["local_loss"].detach().item()) * batch_size
        totals["global_loss"] += float(output["global_loss"].detach().item()) * batch_size
        totals["local_effective_masked_pixels"] += float(output["local_effective_masked_pixels"].detach().item())
        totals["global_effective_masked_pixels"] += float(output["global_effective_masked_pixels"].detach().item())
        totals["local_loss_denominator"] += float(output["local_denominator"].detach().item())
        totals["global_loss_denominator"] += float(output["global_denominator"].detach().item())
        totals["local_masked_ratio"] += float(output["local_masked_ratio"].detach().item()) * batch_size
        totals["global_masked_ratio"] += float(output["global_masked_ratio"].detach().item()) * batch_size
        total_samples += batch_size
    return {
        "loss": totals["loss"] / total_samples,
        "local_loss": totals["local_loss"] / total_samples,
        "global_loss": totals["global_loss"] / total_samples,
        "local_effective_masked_pixels": totals["local_effective_masked_pixels"],
        "global_effective_masked_pixels": totals["global_effective_masked_pixels"],
        "local_loss_denominator": totals["local_loss_denominator"],
        "global_loss_denominator": totals["global_loss_denominator"],
        "local_masked_ratio": totals["local_masked_ratio"] / total_samples,
        "global_masked_ratio": totals["global_masked_ratio"] / total_samples,
    }


def _save_dual_view_masked_recon_checkpoints(
    model,
    optimizer,
    scaler,
    epoch: int,
    train_result: dict[str, float],
    val_result: dict[str, float],
    config: dict,
    channel_means,
    channel_stds,
    full_model_path: Path,
    encoder_path: Path,
) -> None:
    full_model_path.parent.mkdir(parents=True, exist_ok=True)
    encoder_path.parent.mkdir(parents=True, exist_ok=True)
    factor_channels = int(config.get("factor_channels", len(channel_means)))
    input_channels = int(config.get("input_channels", factor_channels + 1))
    ssl_task_name = str(config.get("ssl_task", "dual_view_masked_reconstruction"))
    full_payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "val_loss": val_result["loss"],
        "val_local_loss": val_result["local_loss"],
        "val_global_loss": val_result["global_loss"],
        "train_loss": train_result["loss"],
        "config": config,
        "channel_means": channel_means,
        "channel_stds": channel_stds,
        "factor_channel_means": channel_means,
        "factor_channel_stds": channel_stds,
        "mask_channel_handling": "not_normalized",
        "input_channels": input_channels,
        "factor_channels": factor_channels,
        "local_patch_size": int(config.get("local_patch_size", 15)),
        "global_patch_size": int(config.get("global_patch_size", 31)),
        "ssl_task": ssl_task_name,
    }
    if scaler is not None:
        full_payload["scaler_state_dict"] = scaler.state_dict()
    torch.save(full_payload, full_model_path)
    torch.save(
        {
            "encoder_state_dict": model.encoder.state_dict(),
            "epoch": epoch,
            "val_loss": val_result["loss"],
            "config": config,
            "channel_means": channel_means,
            "channel_stds": channel_stds,
            "factor_channel_means": channel_means,
            "factor_channel_stds": channel_stds,
            "mask_channel_handling": "not_normalized",
            "input_channels": input_channels,
            "factor_channels": factor_channels,
            "local_patch_size": int(config.get("local_patch_size", 15)),
            "global_patch_size": int(config.get("global_patch_size", 31)),
            "ssl_task": ssl_task_name,
        },
        encoder_path,
    )


def _save_dual_view_masked_recon_last_checkpoint(
    model,
    optimizer,
    scaler,
    epoch: int,
    train_loss: float,
    val_loss: float,
    val_local_loss: float,
    val_global_loss: float,
    config: dict,
    channel_means,
    channel_stds,
    last_checkpoint_path: Path,
) -> None:
    last_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    factor_channels = int(config.get("factor_channels", len(channel_means)))
    input_channels = int(config.get("input_channels", factor_channels + 1))
    last_payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "val_loss": val_loss,
        "val_local_loss": val_local_loss,
        "val_global_loss": val_global_loss,
        "train_loss": train_loss,
        "config": config,
        "channel_means": channel_means,
        "channel_stds": channel_stds,
        "factor_channel_means": channel_means,
        "factor_channel_stds": channel_stds,
        "mask_channel_handling": "not_normalized",
        "input_channels": input_channels,
        "factor_channels": factor_channels,
        "local_patch_size": int(config.get("local_patch_size", 15)),
        "global_patch_size": int(config.get("global_patch_size", 31)),
        "ssl_task": str(config.get("ssl_task", "dual_view_masked_reconstruction")),
    }
    if scaler is not None:
        last_payload["scaler_state_dict"] = scaler.state_dict()
    torch.save(last_payload, last_checkpoint_path)


def _dual_view_result_is_finite(*results: dict[str, float]) -> bool:
    keys = ["loss", "local_loss", "global_loss"]
    for result in results:
        for key in keys:
            value = torch.as_tensor(float(result[key]))
            if not torch.isfinite(value).item():
                return False
    return True


def train_dual_view_masked_reconstruction_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    full_model_best_path: str | Path,
    encoder_best_path: str | Path,
    last_checkpoint_path: str | Path,
    config: dict,
    channel_means,
    channel_stds,
    max_epochs: int = 50,
    early_stopping_patience: int = 10,
    local_mask_ratio: float = 0.5,
    global_mask_ratio: float = 0.5,
    local_block_size: int = 3,
    global_block_size: int = 4,
    lambda_global: float = 1.0,
    grad_clip_norm: float | None = 5.0,
    use_amp: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Train dual-view masked reconstruction with early stopping by val loss."""

    full_model_best_path = Path(full_model_best_path).resolve()
    encoder_best_path = Path(encoder_best_path).resolve()
    last_checkpoint_path = Path(last_checkpoint_path).resolve()
    amp_enabled, scaler, autocast_context = _get_amp_helpers(device, use_amp=use_amp)
    rows = []
    best_val_loss = float("inf")
    best_epoch = -1
    best_result = {}
    patience_counter = 0

    for epoch in range(1, max_epochs + 1):
        train_seed = int(config.get("random_seed", 42)) + epoch
        torch.manual_seed(train_seed)
        if getattr(device, "type", str(device)) == "cuda":
            torch.cuda.manual_seed_all(train_seed)
        start_time = time.time()
        train_result = train_dual_view_masked_reconstruction_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            local_mask_ratio=local_mask_ratio,
            global_mask_ratio=global_mask_ratio,
            local_block_size=local_block_size,
            global_block_size=global_block_size,
            lambda_global=lambda_global,
            grad_clip_norm=grad_clip_norm,
            scaler=scaler,
            autocast_context=autocast_context,
        )
        validation_seed = int(config.get("validation_random_seed", int(config.get("random_seed", 42)) + 10_000))
        torch.manual_seed(validation_seed)
        if getattr(device, "type", str(device)) == "cuda":
            torch.cuda.manual_seed_all(validation_seed)
        val_result = evaluate_dual_view_masked_reconstruction(
            model,
            val_loader,
            device,
            local_mask_ratio=local_mask_ratio,
            global_mask_ratio=global_mask_ratio,
            local_block_size=local_block_size,
            global_block_size=global_block_size,
            lambda_global=lambda_global,
            autocast_context=autocast_context,
        )
        if not _dual_view_result_is_finite(train_result, val_result):
            print(
                "WARNING: non-finite dual-view masked reconstruction loss "
                f"detected at epoch {epoch}. Stopping and preserving the last "
                "finite checkpoint/log row.",
                flush=True,
            )
            break
        epoch_time = time.time() - start_time
        learning_rate = float(optimizer.param_groups[0]["lr"])
        rows.append(
            {
                "epoch": epoch,
                "train_loss": train_result["loss"],
                "train_local_loss": train_result["local_loss"],
                "train_global_loss": train_result["global_loss"],
                "val_loss": val_result["loss"],
                "val_local_loss": val_result["local_loss"],
                "val_global_loss": val_result["global_loss"],
                "lr": learning_rate,
                "epoch_time_sec": epoch_time,
                "local_effective_masked_pixels_train": train_result["local_effective_masked_pixels"],
                "global_effective_masked_pixels_train": train_result["global_effective_masked_pixels"],
                "local_effective_masked_pixels_val": val_result["local_effective_masked_pixels"],
                "global_effective_masked_pixels_val": val_result["global_effective_masked_pixels"],
                "local_loss_denominator_train": train_result["local_loss_denominator"],
                "global_loss_denominator_train": train_result["global_loss_denominator"],
                "local_loss_denominator_val": val_result["local_loss_denominator"],
                "global_loss_denominator_val": val_result["global_loss_denominator"],
                "train_masked_ratio_local": train_result["local_masked_ratio"],
                "train_masked_ratio_global": train_result["global_masked_ratio"],
                "val_masked_ratio_local": val_result["local_masked_ratio"],
                "val_masked_ratio_global": val_result["global_masked_ratio"],
                "amp_enabled": bool(amp_enabled),
            }
        )
        print(
            "epoch "
            f"{epoch:03d}: train_loss={train_result['loss']:.6f}, "
            f"val_loss={val_result['loss']:.6f}, "
            f"val_local={val_result['local_loss']:.6f}, "
            f"val_global={val_result['global_loss']:.6f}",
            flush=True,
        )
        if val_result["loss"] < best_val_loss:
            best_val_loss = val_result["loss"]
            best_epoch = epoch
            best_result = {
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "best_train_loss": train_result["loss"],
                "best_val_local_loss": val_result["local_loss"],
                "best_val_global_loss": val_result["global_loss"],
            }
            _save_dual_view_masked_recon_checkpoints(
                model,
                optimizer,
                scaler,
                epoch,
                train_result,
                val_result,
                config,
                channel_means,
                channel_stds,
                full_model_best_path,
                encoder_best_path,
            )
            patience_counter = 0
        else:
            patience_counter += 1
        _save_dual_view_masked_recon_last_checkpoint(
            model,
            optimizer,
            scaler,
            rows[-1]["epoch"],
            rows[-1]["train_loss"],
            rows[-1]["val_loss"],
            rows[-1]["val_local_loss"],
            rows[-1]["val_global_loss"],
            config,
            channel_means,
            channel_stds,
            last_checkpoint_path,
        )
        if patience_counter >= early_stopping_patience:
            break
    if not rows:
        raise RuntimeError("Dual-view masked reconstruction stopped before any finite epoch completed.")
    if not best_result:
        best_result = {
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "best_train_loss": float("nan"),
            "best_val_local_loss": float("nan"),
            "best_val_global_loss": float("nan"),
        }
    best_result["amp_enabled"] = bool(amp_enabled)
    return pd.DataFrame(rows), best_result


def train_contrastive_one_epoch(
    model,
    dataloader,
    optimizer,
    device,
    temperature: float = 0.2,
    grad_clip_norm: float | None = 5.0,
) -> float:
    """Train contrastive SSL for one epoch."""

    model.train()
    total_loss = 0.0
    total_samples = 0
    for batch in dataloader:
        view1, view2 = _batch_to_views(batch)
        view1 = view1.to(device, non_blocking=True)
        view2 = view2.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        _, z1 = model(view1)
        _, z2 = model(view2)
        loss = nt_xent_loss(z1, z2, temperature=temperature)
        loss.backward()
        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()
        total_loss += float(loss.item()) * view1.shape[0]
        total_samples += view1.shape[0]
    return total_loss / total_samples


@torch.no_grad()
def evaluate_contrastive(
    model,
    dataloader,
    device,
    temperature: float = 0.2,
) -> float:
    """Evaluate contrastive NT-Xent loss."""

    model.eval()
    total_loss = 0.0
    total_samples = 0
    for batch in dataloader:
        view1, view2 = _batch_to_views(batch)
        view1 = view1.to(device, non_blocking=True)
        view2 = view2.to(device, non_blocking=True)
        _, z1 = model(view1)
        _, z2 = model(view2)
        loss = nt_xent_loss(z1, z2, temperature=temperature)
        total_loss += float(loss.item()) * view1.shape[0]
        total_samples += view1.shape[0]
    return total_loss / total_samples


def train_contrastive_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    full_model_best_path: str | Path,
    encoder_best_path: str | Path,
    last_checkpoint_path: str | Path,
    config: dict,
    channel_means,
    channel_stds,
    max_epochs: int = 50,
    early_stopping_patience: int = 10,
    temperature: float = 0.2,
    batch_size: int = 128,
    grad_clip_norm: float | None = 5.0,
) -> tuple[pd.DataFrame, dict]:
    """Train contrastive model with early stopping by validation NT-Xent loss."""

    full_model_best_path = Path(full_model_best_path).resolve()
    encoder_best_path = Path(encoder_best_path).resolve()
    last_checkpoint_path = Path(last_checkpoint_path).resolve()
    rows = []
    best_val_loss = float("inf")
    best_epoch = -1
    best_train_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, max_epochs + 1):
        train_loss = train_contrastive_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            temperature=temperature,
            grad_clip_norm=grad_clip_norm,
        )
        val_loss = evaluate_contrastive(
            model,
            val_loader,
            device,
            temperature=temperature,
        )
        learning_rate = float(optimizer.param_groups[0]["lr"])
        rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "learning_rate": learning_rate,
                "temperature": float(temperature),
                "batch_size": int(batch_size),
            }
        )
        print(
            f"epoch {epoch:03d}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}",
            flush=True,
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_train_loss = train_loss
            best_epoch = epoch
            _save_ssl_checkpoints(
                model,
                optimizer,
                epoch,
                train_loss,
                val_loss,
                config,
                channel_means,
                channel_stds,
                full_model_best_path,
                encoder_best_path,
            )
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                break

    last_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": rows[-1]["epoch"],
            "val_loss": rows[-1]["val_loss"],
            "train_loss": rows[-1]["train_loss"],
            "config": config,
            "channel_means": channel_means,
            "channel_stds": channel_stds,
        },
        last_checkpoint_path,
    )
    return pd.DataFrame(rows), {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_train_loss": best_train_loss,
    }


def _batch_to_dual_view_contrastive(batch):
    if not isinstance(batch, dict):
        raise ValueError("Dual-view contrastive batches must be dictionaries.")
    return (
        batch["local_view1"],
        batch["global_view1"],
        batch["local_view2"],
        batch["global_view2"],
    )


def train_dual_view_contrastive_one_epoch(
    model,
    dataloader,
    optimizer,
    device,
    temperature: float = 0.2,
    grad_clip_norm: float | None = 5.0,
    scaler=None,
    autocast_context=None,
) -> dict[str, float]:
    """Train dual-view contrastive SSL for one epoch."""

    model.train()
    totals = {"loss": 0.0, "pos_sim": 0.0, "neg_sim": 0.0, "embedding_norm": 0.0}
    total_samples = 0
    amp_enabled = scaler is not None
    for batch in dataloader:
        local_v1, global_v1, local_v2, global_v2 = _batch_to_dual_view_contrastive(batch)
        local_v1 = local_v1.to(device, non_blocking=True)
        global_v1 = global_v1.to(device, non_blocking=True)
        local_v2 = local_v2.to(device, non_blocking=True)
        global_v2 = global_v2.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        context = autocast_context() if autocast_context is not None else torch.autocast(device_type="cpu", enabled=False)
        with context:
            out1 = model(local_v1, global_v1)
            out2 = model(local_v2, global_v2)
            loss_payload = dual_view_nt_xent_loss(out1["z"], out2["z"], temperature=temperature)
            loss = loss_payload["loss"]
        if amp_enabled:
            scaler.scale(loss).backward()
            if grad_clip_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
        batch_size = int(local_v1.shape[0])
        totals["loss"] += float(loss_payload["loss"].detach().item()) * batch_size
        totals["pos_sim"] += float(loss_payload["positive_similarity_mean"].detach().item()) * batch_size
        totals["neg_sim"] += float(loss_payload["negative_similarity_mean"].detach().item()) * batch_size
        totals["embedding_norm"] += float(loss_payload["embedding_norm_mean"].detach().item()) * batch_size
        total_samples += batch_size
    return {
        "loss": totals["loss"] / total_samples,
        "pos_sim": totals["pos_sim"] / total_samples,
        "neg_sim": totals["neg_sim"] / total_samples,
        "embedding_norm": totals["embedding_norm"] / total_samples,
    }


@torch.no_grad()
def evaluate_dual_view_contrastive(
    model,
    dataloader,
    device,
    temperature: float = 0.2,
    autocast_context=None,
) -> dict[str, float]:
    """Evaluate dual-view contrastive SSL."""

    model.eval()
    totals = {"loss": 0.0, "pos_sim": 0.0, "neg_sim": 0.0, "embedding_norm": 0.0}
    total_samples = 0
    for batch in dataloader:
        local_v1, global_v1, local_v2, global_v2 = _batch_to_dual_view_contrastive(batch)
        local_v1 = local_v1.to(device, non_blocking=True)
        global_v1 = global_v1.to(device, non_blocking=True)
        local_v2 = local_v2.to(device, non_blocking=True)
        global_v2 = global_v2.to(device, non_blocking=True)
        context = autocast_context() if autocast_context is not None else torch.autocast(device_type="cpu", enabled=False)
        with context:
            out1 = model(local_v1, global_v1)
            out2 = model(local_v2, global_v2)
            loss_payload = dual_view_nt_xent_loss(out1["z"], out2["z"], temperature=temperature)
        batch_size = int(local_v1.shape[0])
        totals["loss"] += float(loss_payload["loss"].detach().item()) * batch_size
        totals["pos_sim"] += float(loss_payload["positive_similarity_mean"].detach().item()) * batch_size
        totals["neg_sim"] += float(loss_payload["negative_similarity_mean"].detach().item()) * batch_size
        totals["embedding_norm"] += float(loss_payload["embedding_norm_mean"].detach().item()) * batch_size
        total_samples += batch_size
    return {
        "loss": totals["loss"] / total_samples,
        "pos_sim": totals["pos_sim"] / total_samples,
        "neg_sim": totals["neg_sim"] / total_samples,
        "embedding_norm": totals["embedding_norm"] / total_samples,
    }


def _dual_view_contrastive_result_is_finite(*results: dict[str, float]) -> bool:
    for result in results:
        for key in ["loss", "pos_sim", "neg_sim", "embedding_norm"]:
            if not torch.isfinite(torch.as_tensor(float(result[key]))).item():
                return False
    return True


def _save_dual_view_contrastive_checkpoint_pair(
    model,
    optimizer,
    scaler,
    epoch: int,
    train_result: dict[str, float],
    val_result: dict[str, float],
    config: dict,
    channel_means,
    channel_stds,
    full_model_path: Path,
    encoder_path: Path,
) -> None:
    full_model_path.parent.mkdir(parents=True, exist_ok=True)
    encoder_path.parent.mkdir(parents=True, exist_ok=True)
    ssl_task_name = str(config.get("ssl_task", "dual_view_contrastive"))
    factor_channels = int(config.get("factor_channels", len(channel_means)))
    input_channels = int(config.get("input_channels", factor_channels + 1))
    full_payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "val_loss": val_result["loss"],
        "train_loss": train_result["loss"],
        "config": config,
        "channel_means": channel_means,
        "channel_stds": channel_stds,
        "factor_channel_means": channel_means,
        "factor_channel_stds": channel_stds,
        "mask_channel_handling": "not_normalized",
        "input_channels": input_channels,
        "factor_channels": factor_channels,
        "local_patch_size": int(config.get("local_patch_size", 15)),
        "global_patch_size": int(config.get("global_patch_size", 31)),
        "ssl_task": ssl_task_name,
    }
    if scaler is not None:
        full_payload["scaler_state_dict"] = scaler.state_dict()
    torch.save(full_payload, full_model_path)
    torch.save(
        {
            "encoder_state_dict": model.encoder.state_dict(),
            "epoch": epoch,
            "val_loss": val_result["loss"],
            "config": config,
            "channel_means": channel_means,
            "channel_stds": channel_stds,
            "factor_channel_means": channel_means,
            "factor_channel_stds": channel_stds,
            "mask_channel_handling": "not_normalized",
            "input_channels": input_channels,
            "factor_channels": factor_channels,
            "local_patch_size": int(config.get("local_patch_size", 15)),
            "global_patch_size": int(config.get("global_patch_size", 31)),
            "projection_dim": int(config.get("projection_dim", 128)),
            "temperature": float(config.get("temperature", 0.2)),
            "ssl_task": ssl_task_name,
        },
        encoder_path,
    )


def _save_dual_view_contrastive_last_checkpoint(
    model,
    optimizer,
    scaler,
    epoch: int,
    train_result: dict[str, float],
    val_result: dict[str, float],
    config: dict,
    channel_means,
    channel_stds,
    last_checkpoint_path: Path,
) -> None:
    last_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    ssl_task_name = str(config.get("ssl_task", "dual_view_contrastive"))
    factor_channels = int(config.get("factor_channels", len(channel_means)))
    input_channels = int(config.get("input_channels", factor_channels + 1))
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "val_loss": val_result["loss"],
        "train_loss": train_result["loss"],
        "config": config,
        "channel_means": channel_means,
        "channel_stds": channel_stds,
        "factor_channel_means": channel_means,
        "factor_channel_stds": channel_stds,
        "mask_channel_handling": "not_normalized",
        "input_channels": input_channels,
        "factor_channels": factor_channels,
        "local_patch_size": int(config.get("local_patch_size", 15)),
        "global_patch_size": int(config.get("global_patch_size", 31)),
        "ssl_task": ssl_task_name,
    }
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()
    torch.save(payload, last_checkpoint_path)


def train_dual_view_contrastive_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    full_model_best_path: str | Path,
    encoder_best_path: str | Path,
    last_checkpoint_path: str | Path,
    config: dict,
    channel_means,
    channel_stds,
    max_epochs: int = 50,
    early_stopping_patience: int = 10,
    temperature: float = 0.2,
    batch_size: int = 64,
    projection_dim: int = 128,
    grad_clip_norm: float | None = 5.0,
    use_amp: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Train dual-view contrastive SSL with early stopping by validation loss."""

    full_model_best_path = Path(full_model_best_path).resolve()
    encoder_best_path = Path(encoder_best_path).resolve()
    last_checkpoint_path = Path(last_checkpoint_path).resolve()
    amp_enabled, scaler, autocast_context = _get_amp_helpers(device, use_amp=use_amp)
    rows = []
    best_val_loss = float("inf")
    best_epoch = -1
    best_result = {}
    patience_counter = 0

    for epoch in range(1, max_epochs + 1):
        torch.manual_seed(int(config.get("random_seed", 42)) + epoch)
        if getattr(device, "type", str(device)) == "cuda":
            torch.cuda.manual_seed_all(int(config.get("random_seed", 42)) + epoch)
        start_time = time.time()
        train_result = train_dual_view_contrastive_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            temperature=temperature,
            grad_clip_norm=grad_clip_norm,
            scaler=scaler,
            autocast_context=autocast_context,
        )
        validation_seed = int(config.get("validation_random_seed", int(config.get("random_seed", 42)) + 10_000))
        torch.manual_seed(validation_seed)
        if getattr(device, "type", str(device)) == "cuda":
            torch.cuda.manual_seed_all(validation_seed)
        val_result = evaluate_dual_view_contrastive(
            model,
            val_loader,
            device,
            temperature=temperature,
            autocast_context=autocast_context,
        )
        if not _dual_view_contrastive_result_is_finite(train_result, val_result):
            print(
                f"WARNING: non-finite dual-view contrastive loss at epoch {epoch}; "
                "stopping and preserving the last finite checkpoint/log row.",
                flush=True,
            )
            break
        epoch_time = time.time() - start_time
        lr = float(optimizer.param_groups[0]["lr"])
        rows.append(
            {
                "epoch": epoch,
                "train_loss": train_result["loss"],
                "val_loss": val_result["loss"],
                "train_pos_sim": train_result["pos_sim"],
                "train_neg_sim": train_result["neg_sim"],
                "val_pos_sim": val_result["pos_sim"],
                "val_neg_sim": val_result["neg_sim"],
                "train_embedding_norm": train_result["embedding_norm"],
                "val_embedding_norm": val_result["embedding_norm"],
                "lr": lr,
                "epoch_time_sec": epoch_time,
                "temperature": float(temperature),
                "batch_size": int(batch_size),
                "projection_dim": int(projection_dim),
                "train_aug_noise_std": float(config.get("noise_std", 0.03)),
                "train_channel_drop_prob": float(config.get("per_channel_drop_prob", 0.10)),
                "train_block_mask_ratio": float(config.get("block_mask_ratio", 0.15)),
                "val_aug_noise_std": float(config.get("noise_std", 0.03)),
                "val_channel_drop_prob": float(config.get("per_channel_drop_prob", 0.10)),
                "val_block_mask_ratio": float(config.get("block_mask_ratio", 0.15)),
                "amp_enabled": bool(amp_enabled),
            }
        )
        print(
            "epoch "
            f"{epoch:03d}: train_loss={train_result['loss']:.6f}, "
            f"val_loss={val_result['loss']:.6f}, "
            f"val_pos={val_result['pos_sim']:.4f}, "
            f"val_neg={val_result['neg_sim']:.4f}",
            flush=True,
        )
        if val_result["loss"] < best_val_loss:
            best_val_loss = val_result["loss"]
            best_epoch = epoch
            best_result = {
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "best_train_loss": train_result["loss"],
                "best_val_pos_sim": val_result["pos_sim"],
                "best_val_neg_sim": val_result["neg_sim"],
            }
            _save_dual_view_contrastive_checkpoint_pair(
                model,
                optimizer,
                scaler,
                epoch,
                train_result,
                val_result,
                config,
                channel_means,
                channel_stds,
                full_model_best_path,
                encoder_best_path,
            )
            patience_counter = 0
        else:
            patience_counter += 1
        _save_dual_view_contrastive_last_checkpoint(
            model,
            optimizer,
            scaler,
            epoch,
            train_result,
            val_result,
            config,
            channel_means,
            channel_stds,
            last_checkpoint_path,
        )
        if patience_counter >= early_stopping_patience:
            break
    if not rows:
        raise RuntimeError("Dual-view contrastive training stopped before any finite epoch completed.")
    if not best_result:
        best_result = {
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "best_train_loss": float("nan"),
            "best_val_pos_sim": float("nan"),
            "best_val_neg_sim": float("nan"),
        }
    best_result["amp_enabled"] = bool(amp_enabled)
    return pd.DataFrame(rows), best_result


def train_jigsaw_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device,
    grad_clip_norm: float | None = 5.0,
) -> dict[str, float]:
    """Train Jigsaw SSL for one epoch."""

    model.train()
    total_loss = 0.0
    total_top1 = 0.0
    total_top5 = 0.0
    total_samples = 0
    for batch in dataloader:
        X_jigsaw, y_perm = _batch_to_jigsaw(batch)
        X_jigsaw = X_jigsaw.to(device, non_blocking=True)
        y_perm = y_perm.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(X_jigsaw)
        loss = criterion(logits, y_perm)
        loss.backward()
        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()
        batch_size = X_jigsaw.shape[0]
        acc = topk_accuracy(logits.detach(), y_perm.detach(), topk=(1, 5))
        total_loss += float(loss.item()) * batch_size
        total_top1 += acc[1] * batch_size
        total_top5 += acc[5] * batch_size
        total_samples += batch_size
    return {
        "loss": total_loss / total_samples,
        "acc_top1": total_top1 / total_samples,
        "acc_top5": total_top5 / total_samples,
    }


@torch.no_grad()
def evaluate_jigsaw(
    model,
    dataloader,
    criterion,
    device,
    return_predictions: bool = False,
) -> dict[str, object]:
    """Evaluate Jigsaw SSL loss and top-k accuracy."""

    model.eval()
    total_loss = 0.0
    total_top1 = 0.0
    total_top5 = 0.0
    total_samples = 0
    y_true_parts = []
    y_pred_parts = []
    for batch in dataloader:
        X_jigsaw, y_perm = _batch_to_jigsaw(batch)
        X_jigsaw = X_jigsaw.to(device, non_blocking=True)
        y_perm = y_perm.to(device, non_blocking=True)
        logits = model(X_jigsaw)
        loss = criterion(logits, y_perm)
        batch_size = X_jigsaw.shape[0]
        acc = topk_accuracy(logits, y_perm, topk=(1, 5))
        total_loss += float(loss.item()) * batch_size
        total_top1 += acc[1] * batch_size
        total_top5 += acc[5] * batch_size
        total_samples += batch_size
        if return_predictions:
            y_true_parts.append(y_perm.detach().cpu())
            y_pred_parts.append(torch.argmax(logits.detach().cpu(), dim=1))

    result = {
        "loss": total_loss / total_samples,
        "acc_top1": total_top1 / total_samples,
        "acc_top5": total_top5 / total_samples,
    }
    if return_predictions:
        result["y_true"] = torch.cat(y_true_parts).numpy()
        result["y_pred"] = torch.cat(y_pred_parts).numpy()
    return result


def _save_jigsaw_checkpoints(
    model,
    optimizer,
    epoch: int,
    train_result: dict[str, float],
    val_result: dict[str, float],
    config: dict,
    channel_means,
    channel_stds,
    permutation_bank_path: str | Path,
    full_model_path: Path,
    encoder_path: Path,
) -> None:
    full_model_path.parent.mkdir(parents=True, exist_ok=True)
    encoder_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "val_loss": val_result["loss"],
        "train_loss": train_result["loss"],
        "val_acc_top1": val_result["acc_top1"],
        "val_acc_top5": val_result["acc_top5"],
        "config": config,
        "channel_means": channel_means,
        "channel_stds": channel_stds,
        "permutation_bank_path": str(permutation_bank_path),
    }
    torch.save(payload, full_model_path)
    torch.save(
        {
            "encoder_state_dict": model.encoder.state_dict(),
            "epoch": epoch,
            "val_loss": val_result["loss"],
            "val_acc_top1": val_result["acc_top1"],
            "val_acc_top5": val_result["acc_top5"],
            "config": config,
            "channel_means": channel_means,
            "channel_stds": channel_stds,
            "permutation_bank_path": str(permutation_bank_path),
        },
        encoder_path,
    )


def train_jigsaw_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    device,
    full_model_best_path: str | Path,
    encoder_best_path: str | Path,
    last_checkpoint_path: str | Path,
    config: dict,
    channel_means,
    channel_stds,
    permutation_bank_path: str | Path,
    max_epochs: int = 50,
    early_stopping_patience: int = 10,
    batch_size: int = 128,
    n_permutation_classes: int = 100,
    grad_clip_norm: float | None = 5.0,
) -> tuple[pd.DataFrame, dict]:
    """Train Jigsaw SSL model with early stopping by validation loss."""

    full_model_best_path = Path(full_model_best_path).resolve()
    encoder_best_path = Path(encoder_best_path).resolve()
    last_checkpoint_path = Path(last_checkpoint_path).resolve()
    rows = []
    best_val_loss = float("inf")
    best_epoch = -1
    best_train_loss = float("inf")
    best_val_acc_top1 = 0.0
    best_val_acc_top5 = 0.0
    patience_counter = 0

    for epoch in range(1, max_epochs + 1):
        train_result = train_jigsaw_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            grad_clip_norm=grad_clip_norm,
        )
        val_result = evaluate_jigsaw(model, val_loader, criterion, device)
        learning_rate = float(optimizer.param_groups[0]["lr"])
        rows.append(
            {
                "epoch": epoch,
                "train_loss": train_result["loss"],
                "val_loss": val_result["loss"],
                "train_acc_top1": train_result["acc_top1"],
                "val_acc_top1": val_result["acc_top1"],
                "train_acc_top5": train_result["acc_top5"],
                "val_acc_top5": val_result["acc_top5"],
                "learning_rate": learning_rate,
                "batch_size": int(batch_size),
                "n_permutation_classes": int(n_permutation_classes),
            }
        )
        print(
            "epoch "
            f"{epoch:03d}: train_loss={train_result['loss']:.6f}, "
            f"val_loss={val_result['loss']:.6f}, "
            f"val_top1={val_result['acc_top1']:.4f}, "
            f"val_top5={val_result['acc_top5']:.4f}",
            flush=True,
        )
        if val_result["loss"] < best_val_loss:
            best_val_loss = val_result["loss"]
            best_train_loss = train_result["loss"]
            best_val_acc_top1 = val_result["acc_top1"]
            best_val_acc_top5 = val_result["acc_top5"]
            best_epoch = epoch
            _save_jigsaw_checkpoints(
                model,
                optimizer,
                epoch,
                train_result,
                val_result,
                config,
                channel_means,
                channel_stds,
                permutation_bank_path,
                full_model_best_path,
                encoder_best_path,
            )
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                break

    last_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": rows[-1]["epoch"],
            "val_loss": rows[-1]["val_loss"],
            "train_loss": rows[-1]["train_loss"],
            "val_acc_top1": rows[-1]["val_acc_top1"],
            "val_acc_top5": rows[-1]["val_acc_top5"],
            "config": config,
            "channel_means": channel_means,
            "channel_stds": channel_stds,
            "permutation_bank_path": str(permutation_bank_path),
        },
        last_checkpoint_path,
    )
    return pd.DataFrame(rows), {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_train_loss": best_train_loss,
        "best_val_acc_top1": best_val_acc_top1,
        "best_val_acc_top5": best_val_acc_top5,
    }


def train_rotation_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device,
    grad_clip_norm: float | None = 5.0,
) -> dict[str, float]:
    """Train rotation prediction SSL for one epoch."""

    model.train()
    total_loss = 0.0
    total_acc = 0.0
    total_samples = 0
    for batch in dataloader:
        X_rot, y_rot = _batch_to_rotation(batch)
        X_rot = X_rot.to(device, non_blocking=True)
        y_rot = y_rot.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(X_rot)
        loss = criterion(logits, y_rot)
        loss.backward()
        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()
        batch_size = X_rot.shape[0]
        total_loss += float(loss.item()) * batch_size
        total_acc += rotation_accuracy(logits.detach(), y_rot.detach()) * batch_size
        total_samples += batch_size
    return {"loss": total_loss / total_samples, "acc_top1": total_acc / total_samples}


@torch.no_grad()
def evaluate_rotation(
    model,
    dataloader,
    criterion,
    device,
    return_predictions: bool = False,
) -> dict[str, object]:
    """Evaluate rotation prediction SSL loss and accuracy."""

    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    total_samples = 0
    y_true_parts = []
    y_pred_parts = []
    for batch in dataloader:
        X_rot, y_rot = _batch_to_rotation(batch)
        X_rot = X_rot.to(device, non_blocking=True)
        y_rot = y_rot.to(device, non_blocking=True)
        logits = model(X_rot)
        loss = criterion(logits, y_rot)
        batch_size = X_rot.shape[0]
        total_loss += float(loss.item()) * batch_size
        total_acc += rotation_accuracy(logits, y_rot) * batch_size
        total_samples += batch_size
        if return_predictions:
            y_true_parts.append(y_rot.detach().cpu())
            y_pred_parts.append(torch.argmax(logits.detach().cpu(), dim=1))
    result = {"loss": total_loss / total_samples, "acc_top1": total_acc / total_samples}
    if return_predictions:
        result["y_true"] = torch.cat(y_true_parts).numpy()
        result["y_pred"] = torch.cat(y_pred_parts).numpy()
    return result


def _save_rotation_checkpoints(
    model,
    optimizer,
    epoch: int,
    train_result: dict[str, float],
    val_result: dict[str, float],
    config: dict,
    channel_means,
    channel_stds,
    full_model_path: Path,
    encoder_path: Path,
) -> None:
    full_model_path.parent.mkdir(parents=True, exist_ok=True)
    encoder_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "val_loss": val_result["loss"],
        "train_loss": train_result["loss"],
        "val_acc_top1": val_result["acc_top1"],
        "config": config,
        "channel_means": channel_means,
        "channel_stds": channel_stds,
    }
    torch.save(payload, full_model_path)
    torch.save(
        {
            "encoder_state_dict": model.encoder.state_dict(),
            "epoch": epoch,
            "val_loss": val_result["loss"],
            "val_acc_top1": val_result["acc_top1"],
            "config": config,
            "channel_means": channel_means,
            "channel_stds": channel_stds,
        },
        encoder_path,
    )


def train_rotation_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    device,
    full_model_best_path: str | Path,
    encoder_best_path: str | Path,
    last_checkpoint_path: str | Path,
    config: dict,
    channel_means,
    channel_stds,
    max_epochs: int = 50,
    early_stopping_patience: int = 10,
    batch_size: int = 128,
    n_rotation_classes: int = 4,
    grad_clip_norm: float | None = 5.0,
) -> tuple[pd.DataFrame, dict]:
    """Train rotation prediction SSL model with early stopping by val loss."""

    full_model_best_path = Path(full_model_best_path).resolve()
    encoder_best_path = Path(encoder_best_path).resolve()
    last_checkpoint_path = Path(last_checkpoint_path).resolve()
    rows = []
    best_val_loss = float("inf")
    best_epoch = -1
    best_train_loss = float("inf")
    best_val_acc_top1 = 0.0
    patience_counter = 0

    for epoch in range(1, max_epochs + 1):
        train_result = train_rotation_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            grad_clip_norm=grad_clip_norm,
        )
        val_result = evaluate_rotation(model, val_loader, criterion, device)
        learning_rate = float(optimizer.param_groups[0]["lr"])
        rows.append(
            {
                "epoch": epoch,
                "train_loss": train_result["loss"],
                "val_loss": val_result["loss"],
                "train_acc_top1": train_result["acc_top1"],
                "val_acc_top1": val_result["acc_top1"],
                "learning_rate": learning_rate,
                "batch_size": int(batch_size),
                "n_rotation_classes": int(n_rotation_classes),
            }
        )
        print(
            "epoch "
            f"{epoch:03d}: train_loss={train_result['loss']:.6f}, "
            f"val_loss={val_result['loss']:.6f}, "
            f"val_top1={val_result['acc_top1']:.4f}",
            flush=True,
        )
        if val_result["loss"] < best_val_loss:
            best_val_loss = val_result["loss"]
            best_train_loss = train_result["loss"]
            best_val_acc_top1 = val_result["acc_top1"]
            best_epoch = epoch
            _save_rotation_checkpoints(
                model,
                optimizer,
                epoch,
                train_result,
                val_result,
                config,
                channel_means,
                channel_stds,
                full_model_best_path,
                encoder_best_path,
            )
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                break

    last_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": rows[-1]["epoch"],
            "val_loss": rows[-1]["val_loss"],
            "train_loss": rows[-1]["train_loss"],
            "val_acc_top1": rows[-1]["val_acc_top1"],
            "config": config,
            "channel_means": channel_means,
            "channel_stds": channel_stds,
        },
        last_checkpoint_path,
    )
    return pd.DataFrame(rows), {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_train_loss": best_train_loss,
        "best_val_acc_top1": best_val_acc_top1,
    }
