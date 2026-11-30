"""Isolated GEO 542 single-view experiment; existing data and encoders are read-only."""
from __future__ import annotations

from contextlib import nullcontext
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from src.models_resnet18 import ResNet18Encoder
from src.kentucky_spatial_v2_downstream import seed_everything, pareto_mask, _state_hash
from src.kentucky_spatial_v2_epoch_selection import (
    EARLY_STOPPING_RULE, EPOCH_SELECTION_RULE, EpochStateFrontier, select_epoch,
)

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT / "configs/geo542_single_view_random_20261025.json"


def digest(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def load_config(path=DEFAULT_CONFIG):
    cfg = read_json(path)
    cfg["config_path"] = str(Path(path).resolve())
    cfg["config_sha256"] = digest(path)
    # Portable copy: resolve storage roots against the repository, not the shell cwd.
    for key in ("source_outputs", "source_encoders", "output_root"):
        cfg[key] = str((PROJECT / cfg[key]).resolve())
    return cfg


def output(cfg):
    root = Path(cfg["output_root"]).resolve()
    # Never write into a source namespace, even when passed a modified config.
    for source in (Path(cfg["source_outputs"]).resolve(), Path(cfg["source_encoders"]).resolve()):
        if root == source or root in source.parents or source in root.parents:
            raise ValueError("Experiment output overlaps read-only inputs.")
    return root


class LocalPatchDataset(Dataset):
    """Open only the local cache, never the 31 x 31 global file."""
    def __init__(self, path):
        self.root = Path(path)
        self.manifest = read_json(self.root / "cache_manifest.json")
        shape = tuple(self.manifest["local_shape"])
        if not self.manifest["qa_passed"] or shape[1:] != (15, 15, 15):
            raise ValueError("Single-view cache must have shape N x 15 x 15 x 15.")
        self.local = np.memmap(self.root / "local_normalized.dat", mode="r", dtype="float32", shape=shape)
        self.metadata = pd.read_csv(self.root / "metadata.csv", low_memory=False)
        if len(self.metadata) != shape[0]:
            raise ValueError("Cache metadata length mismatch.")
        self.labels = self.metadata.label.to_numpy(np.float32) if "label" in self.metadata else None

    def __len__(self):
        return len(self.local)

    def __getitem__(self, i):
        return torch.from_numpy(np.array(self.local[i], copy=True)), (
            self.labels[i] if self.labels is not None else np.float32(-1)
        )


@lru_cache(maxsize=6)
def dataset(source, name):
    return LocalPatchDataset(Path(source) / "shared_patch_cache" / name)


def fold_indices(metadata, roles, fold):
    selected = roles.loc[roles.inner_fold_id == fold].set_index("sample_id").role
    if selected.index.duplicated().any():
        raise ValueError("Duplicate fold roles.")
    mapped = metadata.sample_id.map(selected)
    if mapped.isna().any() or not mapped.isin(["train", "validation"]).all():
        raise ValueError("Missing or unexpected inner-fold roles.")
    return np.flatnonzero(mapped == "train"), np.flatnonzero(mapped == "validation")


def roles_for(cfg):
    return pd.read_csv(output(cfg) / "inputs/inner_spatial_fold_roles.csv")


class SingleViewResNet18(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.encoder = ResNet18Encoder(in_channels=15, small_patch_stem=True)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(512, 1)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        return self.head(self.dropout(self.pool(self.encoder(x)).flatten(1))).squeeze(1)


def model_for(cfg, job, device):
    seed_everything(int(job["seed"]) * 10000 + int(job["inner_fold_id"]))
    model = SingleViewResNet18(cfg["dropout"])
    if job["model_family"] != "scratch":
        payload = torch.load(job["ssl_encoder_checkpoint"], map_location="cpu", weights_only=False)
        meta = payload["config"]
        if meta["in_channels"] != 15 or meta["mask_channel_index"] != 14 or not meta["aspect_cyclic"]:
            raise ValueError("Encoder input contract mismatch.")
        model.encoder.load_state_dict(payload["encoder_state_dict"], strict=True)
    if float(job["encoder_lr"]) == 0:
        model.encoder.requires_grad_(False)
    return model.to(device)


def optimizer_for(cfg, job, model):
    groups = [{"params": list(model.head.parameters()), "lr": float(job["head_lr"]), "name": "head"}]
    if float(job["encoder_lr"]) > 0:
        groups.insert(0, {"params": list(model.encoder.parameters()), "lr": float(job["encoder_lr"]), "name": "encoder"})
    return torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])


def build_manifest(cfg):
    rows = []
    # Interleave families so early progress is not all frozen Scratch.
    for enc in cfg["encoder_lrs"]:
        for head in cfg["head_lrs"]:
            for seed in cfg["seeds"]:
                for fold in cfg["folds"]:
                    for family in cfg["families"]:
                        rows.append(dict(
                            job_id=f"{family}__enc_{enc:g}__head_{head:g}__seed_{seed}__fold_{fold}",
                            model_family=family, encoder_lr=enc, head_lr=head, seed=seed, inner_fold_id=fold,
                            ssl_encoder_checkpoint="" if family == "scratch" else str(
                                Path(cfg["source_encoders"]) / family / f"seed_{seed}" / "encoder_best.pt"),
                        ))
    frame = pd.DataFrame(rows)
    if len(frame) != 2025 or frame.job_id.duplicated().any():
        raise ValueError("Expected 2025 unique CNN jobs.")
    return frame


def prepare(cfg):
    root = output(cfg)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "experiment_config.json").exists():
        if read_json(root / "experiment_config.json") != cfg:
            raise RuntimeError("Existing experiment config differs; use a new output directory.")
    write_json(root / "experiment_config.json", cfg)
    source = Path(cfg["source_outputs"])
    inputs = root / "inputs"
    inputs.mkdir(exist_ok=True)
    sources = [
        source / "stage3_spatial_model_development/preflight/inner_spatial_fold_roles.csv",
        source / "stage3_spatial_model_development/preflight/inner_spatial_fold_assignment.csv",
        source / "stage3_spatial_model_development/preflight/stage3_stability_monitor_outer_train_index.csv",
        source / "stage1_spatial_partition/selected_outer_partition.json",
        source / "stage0_protocol/normalization_stats_10m_14numerical_aspect_cyclic.json",
    ]
    for p in sources:
        if (inputs / p.name).exists() and digest(inputs / p.name) != digest(p):
            raise RuntimeError(f"Frozen input changed: {p}")
        shutil.copy2(p, inputs / p.name)
    build_manifest(cfg).to_csv(root / "cnn_manifest.csv", index=False)
    (root / "README.md").write_text(
        "# GEO 542 single-view experiment\n\n"
        "Independent 15 x 15 single-view ResNet-18 downstream experiment.\n"
        "Five CNN initializations; 135 settings x 15 seed-fold realizations = 2025 jobs.\n"
        "Center-pixel L2 logistic regression uses 14 numerical features and five spatial folds.\n"
        "Random background negatives are reused, not independently verified absences.\n"
        "Existing transductive shared encoders are reused; SSL is not retrained.\n"
        "The fixed outer holdout has been used in other experiments; it is not new external validation.\n"
        "No outer-test probabilities or scores are read during this experiment's model selection.\n"
        "CNN selection: mean seed-wise spatial OOF AUC and 15-model monitor stability, Pareto/HV.\n"
        "Logistic selection: spatial OOF AUC, ties favor smaller C. Scaling is fit inside each training fold.\n"
        "Logistic fold stability uses five models, not artificial duplicate seeds.\n"
        "Checkpoints, logs, predictions, selections and final evaluation stay in this folder.\n"
        "Smoke runs are separate and never count toward production results.\n",
        encoding="utf-8",
    )
    code_sources = [Path(__file__), PROJECT / "scripts/run_geo542_single_view.py", Path(cfg["config_path"]),
                    PROJECT / "src/models_resnet18.py", PROJECT / "src/kentucky_spatial_v2_epoch_selection.py",
                    PROJECT / "src/kentucky_spatial_v2_downstream.py"]
    for p in code_sources:
        destination = root / "code_snapshot" / p.name
        destination.parent.mkdir(exist_ok=True)
        if destination.exists() and digest(destination) != digest(p) and list((root / "cnn/jobs").glob("*/metrics.json")):
            raise RuntimeError("Executable source changed after production results were written.")
        shutil.copy2(p, destination)
    return root


def preflight(cfg):
    root = prepare(cfg)
    dev = dataset(cfg["source_outputs"], "outer_train_balanced")
    monitor = dataset(cfg["source_outputs"], "stage3_stability_monitor_outer_train")
    # Test metadata is used only for split QA; test raster values/predictions remain unopened.
    test_root = Path(cfg["source_outputs"]) / "shared_patch_cache/locked_outer_test_balanced"
    test_meta = pd.read_csv(test_root / "metadata.csv")
    partition = read_json(root / "inputs/selected_outer_partition.json")
    assert partition["tile_size_m"] == 2500 and partition["rotation_deg"] == 0
    assert partition["boundary_exclusion_m"] == 0
    normalization_hash = digest(root / "inputs/normalization_stats_10m_14numerical_aspect_cyclic.json")
    assert dev.manifest["normalization_sha256"] == monitor.manifest["normalization_sha256"] == normalization_hash
    test_manifest = read_json(test_root / "cache_manifest.json")
    assert test_manifest["normalization_sha256"] == normalization_hash
    assert test_manifest["local_shape"] == [5554, 15, 15, 15]
    # Historical directory names include 'pu'; verify the actual random-sample metadata.
    source = Path(cfg["source_outputs"])
    for name, metadata in (("outer_train_balanced_dataset.csv", dev.metadata),
                           ("locked_outer_test_balanced_dataset.csv", test_meta)):
        reference = pd.read_csv(source / "stage1_split_first_pu" / name)
        keys = ["sample_id", "row", "col", "label"]
        pd.testing.assert_frame_equal(reference[keys].reset_index(drop=True), metadata[keys].reset_index(drop=True),
                                      check_dtype=False)
        assert reference.loc[reference.label == 0, "sample_id"].astype(str).str.contains("RANDOM", case=False).all()
    assert len(dev) == 12928 and len(test_meta) == 5554
    assert dev.metadata.label.value_counts().to_dict() == {0: 6464, 1: 6464}
    assert test_meta.label.value_counts().to_dict() == {0: 2777, 1: 2777}
    assert not set(dev.metadata.sample_id) & set(test_meta.sample_id)
    dev_cells = set(zip(dev.metadata.row, dev.metadata.col))
    test_cells = set(zip(test_meta.row, test_meta.col))
    monitor_cells = set(zip(monitor.metadata.row, monitor.metadata.col))
    assert not dev_cells & test_cells
    assert not monitor_cells & (dev_cells | test_cells)
    roles = roles_for(cfg)
    coverage = np.zeros(len(dev), dtype=int)
    fold_qa = []
    for fold in cfg["folds"]:
        train, val = fold_indices(dev.metadata, roles, fold)
        assert not set(train) & set(val)
        coverage[val] += 1
        assert len(np.unique(dev.labels[train])) == len(np.unique(dev.labels[val])) == 2
        fold_qa.append(dict(fold=fold, train_n=len(train), validation_n=len(val)))
    assert (coverage == 1).all()
    file_records = []
    for ds in (dev, monitor):
        for start in range(0, len(ds), 2048):
            block = ds.local[start:start + 2048]
            assert np.isfinite(block).all()
            assert np.isin(block[:, 14], [0, 1]).all()
            assert (block[:, 14, 7, 7] == 1).all()
        for name in ("cache_manifest.json", "metadata.csv", "local_normalized.dat"):
            p = ds.root / name
            file_records.append(dict(path=str(p.resolve()), bytes=p.stat().st_size, sha256=digest(p)))
    for family in cfg["families"]:
        if family == "scratch":
            continue
        for seed in cfg["seeds"]:
            p = Path(cfg["source_encoders"]) / family / f"seed_{seed}/encoder_best.pt"
            payload = torch.load(p, map_location="cpu", weights_only=False)
            model_for(cfg, dict(model_family=family, seed=seed, inner_fold_id=0,
                                encoder_lr=0, ssl_encoder_checkpoint=str(p)), torch.device("cpu"))
            assert payload["encoder_state_dict"]["conv1.weight"].shape == (64, 15, 3, 3)
            file_records.append(dict(path=str(p), bytes=p.stat().st_size, sha256=digest(p)))
    for p in (root / "inputs").iterdir():
        file_records.append(dict(path=str(p), bytes=p.stat().st_size, sha256=digest(p)))
    for name in ("metadata.csv", "cache_manifest.json"):
        p = test_root / name
        file_records.append(dict(path=str(p.resolve()), bytes=p.stat().st_size, sha256=digest(p)))
    record = pd.DataFrame(file_records)
    manifest_path = root / "source_input_manifest.csv"
    if manifest_path.exists() and list((root / "cnn/jobs").glob("*/metrics.json")):
        old = pd.read_csv(manifest_path).set_index("path").sha256.to_dict()
        new = record.set_index("path").sha256.to_dict()
        if old != new:
            raise RuntimeError("A frozen dependency changed after production started.")
    record.to_csv(manifest_path, index=False)
    report = dict(qa_passed=True, experiment_id=cfg["experiment_id"], config_sha256=cfg["config_sha256"] ,
                  n_development=len(dev), n_test=len(test_meta), n_monitor=len(monitor), folds=fold_qa,
                  cnn_jobs=2025, cnn_settings=135, input_shape=[15, 15, 15],
                  global_cache_accessed=False, test_features_or_scores_accessed=False,
                  test_metadata_inspected_for_split_qa=True, source_encoders=12,
                  free_gib=shutil.disk_usage(root).free / 2**30)
    if report["free_gib"] < 130:
        raise RuntimeError("Less than 130 GiB free for new checkpoints and epoch candidates.")
    write_json(root / "preflight_QA.json", report)
    return report


def loader(ds, indices, cfg, shuffle=False, seed=42):
    return DataLoader(Subset(ds, list(indices)), batch_size=cfg["batch_size"], shuffle=shuffle,
                      num_workers=0, pin_memory=torch.cuda.is_available(),
                      generator=torch.Generator().manual_seed(seed))


def autocast(device, enabled):
    return torch.autocast("cuda", dtype=torch.float16) if enabled and device.type == "cuda" else nullcontext()


@torch.no_grad()
def predict(model, data, cfg, device):
    model.eval()
    parts = []
    for x, _ in data:
        with autocast(device, cfg["amp"]):
            p = model(x.to(device, non_blocking=True)).sigmoid()
        parts.append(p.float().cpu().numpy())
    probabilities = np.concatenate(parts)
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise FloatingPointError("Invalid predictions.")
    return probabilities


def scores(y, p):
    predicted = p >= 0.5
    return dict(roc_auc=float(roc_auc_score(y, p)), bce=float(log_loss(y, np.clip(p.astype(float), 1e-7, 1-1e-7))),
                balanced_accuracy=float(balanced_accuracy_score(y, predicted)), f1=float(f1_score(y, predicted)),
                landslide_recall=float(predicted[y == 1].mean()), specificity=float((~predicted[y == 0]).mean()))


def job_valid(cfg, job, root=None, deep=False):
    directory = (root or output(cfg)) / "cnn/jobs" / job["job_id"]
    try:
        metric = read_json(directory / "metrics.json")
        if not (metric["qa_passed"] and metric["config_sha256"] == cfg["config_sha256"]
                and metric["job_id"] == job["job_id"] and not metric["outer_test_accessed"]
                and not metric["smoke_test"] and metric["architecture"] == "single_view_resnet18_15"):
            return False
        if any(metric[key] != job[key] for key in ("model_family", "encoder_lr", "head_lr", "seed", "inner_fold_id")):
            return False
        for name in ("best.pt", "validation_predictions.csv", "monitor_predictions.npz", "training_log.csv"):
            if not (directory / name).is_file():
                return False
        if select_epoch(pd.read_csv(directory / "training_log.csv"), cfg["auc_tolerance"]) != metric["best_epoch"]:
            return False
        if deep:
            checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=False)
            assert checkpoint["config_sha256"] == cfg["config_sha256"]
            assert checkpoint["architecture"] == "single_view_resnet18_15"
            assert not any("global" in k for k in checkpoint["model_state_dict"])
            assert checkpoint["best_epoch"] == metric["best_epoch"]
        return True
    except (OSError, ValueError, KeyError, AssertionError):
        return False


def run_job(cfg, job, device, smoke=False):
    root = output(cfg) / "smoke" if smoke else output(cfg)
    if not smoke and job_valid(cfg, job):
        return read_json(root / "cnn/jobs" / job["job_id"] / "metrics.json")
    if shutil.disk_usage(root).free / 2**30 < cfg["minimum_free_gib"]:
        raise RuntimeError("Free disk space below configured reserve.")
    directory = root / "cnn/jobs" / job["job_id"]
    directory.mkdir(parents=True, exist_ok=True)
    start = time.time()
    dev = dataset(cfg["source_outputs"], "outer_train_balanced")
    monitor = dataset(cfg["source_outputs"], "stage3_stability_monitor_outer_train")
    train, val = fold_indices(dev.metadata, roles_for(cfg), int(job["inner_fold_id"]))
    mon = np.arange(len(monitor))
    if smoke:
        train, val, mon = train[:256], val[:256], mon[:256]
        # Metadata are positive-first, so a diagnostic subset must include both classes.
        train_full, val_full = fold_indices(dev.metadata, roles_for(cfg), int(job["inner_fold_id"]))
        train = np.concatenate([train_full[dev.labels[train_full] == c][:128] for c in (0, 1)])
        val = np.concatenate([val_full[dev.labels[val_full] == c][:128] for c in (0, 1)])
    train_loader = loader(dev, train, cfg, True, int(job["seed"]) * 10000 + int(job["inner_fold_id"]))
    train_eval = loader(dev, train, cfg)
    val_loader = loader(dev, val, cfg)
    mon_loader = loader(monitor, mon, cfg)
    model = model_for(cfg, job, device)
    optimizer = optimizer_for(cfg, job, model)
    frozen = float(job["encoder_lr"]) == 0
    initial_hash = _state_hash(model.encoder.state_dict())
    initial_parameters = {k: v.detach().cpu().clone() for k, v in model.encoder.named_parameters()}
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"] and device.type == "cuda")
    criterion = nn.BCEWithLogitsLoss()
    history = []
    anchor, best_bce, patience_count = -np.inf, np.inf, 0
    with EpochStateFrontier(directory, cfg["auc_tolerance"]) as frontier:
        for epoch in range(1, (2 if smoke else cfg["max_epochs"]) + 1):
            epoch_start = time.time()
            seed_everything(int(job["seed"]) * 100000 + int(job["inner_fold_id"]) * 1000 + epoch)
            model.train()
            if frozen:
                model.encoder.eval()
            online_p, online_y, loss_total = [], [], 0.0
            for x, y in train_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with autocast(device, cfg["amp"]):
                    logits = model(x)
                    loss = criterion(logits, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss.")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip_norm"])
                scaler.step(optimizer)
                scaler.update()
                loss_total += float(loss.detach()) * len(y)
                online_p.append(logits.detach().sigmoid().float().cpu().numpy())
                online_y.append(y.cpu().numpy())
            val_p = predict(model, val_loader, cfg, device)
            val_metrics = scores(dev.labels[val], val_p)
            auc, bce = val_metrics["roc_auc"], val_metrics["bce"]
            history.append(dict(epoch=epoch, validation_auc=auc, validation_bce=bce,
                                train_auc=float(roc_auc_score(np.concatenate(online_y), np.concatenate(online_p))),
                                train_bce=loss_total / len(train), epoch_seconds=time.time()-epoch_start))
            pd.DataFrame(history).to_csv(directory / "training_log.csv", index=False)
            frontier.observe(epoch, auc, bce, model)
            improved = auc > anchor + cfg["auc_tolerance"]
            tie = auc >= anchor - cfg["auc_tolerance"] and bce < best_bce - 1e-12
            if improved or tie:
                if improved:
                    anchor = auc
                best_bce, patience_count = bce, 0
            else:
                patience_count += 1
            print(f"[{job['job_id']}] epoch={epoch} val_auc={auc:.5f} val_bce={bce:.5f}", flush=True)
            if patience_count >= cfg["patience"]:
                break
        best_epoch, best_state = frontier.selected()
    assert best_epoch == select_epoch(pd.DataFrame(history), cfg["auc_tolerance"])
    final_train = scores(dev.labels[train], predict(model, train_eval, cfg, device))
    final_val = scores(dev.labels[val], predict(model, val_loader, cfg, device))
    model.load_state_dict(best_state, strict=True)
    val_p = predict(model, val_loader, cfg, device)
    train_p = predict(model, train_eval, cfg, device)
    mon_p = predict(model, mon_loader, cfg, device)
    selected_train, selected_val = scores(dev.labels[train], train_p), scores(dev.labels[val], val_p)
    assert abs(selected_val["roc_auc"] - history[best_epoch-1]["validation_auc"]) < 1e-7
    frozen_ok = not frozen or (
        _state_hash(model.encoder.state_dict()) == initial_hash
        and {k for k, v in model.named_parameters() if v.requires_grad} == {"head.weight", "head.bias"}
        and all(p.grad is None for p in model.encoder.parameters()) and len(optimizer.param_groups) == 1
    )
    if not frozen_ok:
        raise RuntimeError("Frozen encoder parameters or BatchNorm statistics changed.")
    displacement = float(np.sqrt(sum(float(((p.detach().cpu()-initial_parameters[k])**2).sum())
                                    for k, p in model.encoder.named_parameters())))
    meta = dict(architecture="single_view_resnet18_15", protocol=cfg["protocol"],
                config_sha256=cfg["config_sha256"], outer_test_accessed=False, smoke_test=smoke,
                input_shape=[15, 15, 15], global_branch=False, **job)
    torch.save(dict(model_state_dict=best_state, best_epoch=best_epoch, **meta), directory / "best.pt")
    prediction_frame = dev.metadata.iloc[val].copy()
    prediction_frame["probability"] = val_p
    prediction_frame["seed"] = int(job["seed"])
    prediction_frame["inner_fold_id"] = int(job["inner_fold_id"])
    prediction_frame.to_csv(directory / "validation_predictions.csv", index=False)
    np.savez_compressed(directory / "monitor_predictions.npz", probability=mon_p,
                        monitor_index_hash=monitor.manifest["index_hash"])
    metric = dict(**meta, qa_passed=True, best_epoch=best_epoch, epochs=len(history),
                  n_train=len(train), n_validation=len(val), monitor_n=len(mon),
                  selected_train=selected_train, selected_validation=selected_val,
                  final_train=final_train, final_validation=final_val,
                  selected_auc_gap=selected_train["roc_auc"]-selected_val["roc_auc"],
                  selected_bce_gap=selected_val["bce"]-selected_train["bce"],
                  post_best_auc_decline=max(0., max(h["validation_auc"] for h in history)-final_val["roc_auc"]),
                  encoder_displacement_l2=displacement, strict_freeze_qa_passed=frozen_ok,
                  epoch_selection_rule=EPOCH_SELECTION_RULE, early_stopping_rule=EARLY_STOPPING_RULE,
                  elapsed_sec=time.time()-start)
    write_json(directory / "metrics.json", metric)
    if not smoke and not job_valid(cfg, job, deep=True):
        raise RuntimeError("Completed job failed QA.")
    del model, optimizer, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metric


def logistic_pipeline(cfg, C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=float(C), penalty="l2", solver="lbfgs",
                         max_iter=cfg["logistic_max_iter"], tol=1e-7))


def run_logistic(cfg):
    root = output(cfg) / "logistic"
    root.mkdir(exist_ok=True)
    if (root / "selection.json").exists():
        existing = read_json(root / "selection.json")
        if existing["config_sha256"] != cfg["config_sha256"]:
            raise RuntimeError("Logistic config mismatch.")
        if all((root / f"fold_{f}.joblib").exists() for f in cfg["folds"]):
            return existing
    dev = dataset(cfg["source_outputs"], "outer_train_balanced")
    X = np.asarray(dev.local[:, :14, 7, 7], dtype=np.float64)
    y = dev.labels.astype(int)
    roles = roles_for(cfg)
    rows = []
    for C in cfg["logistic_C_grid"]:
        oof = np.full(len(dev), np.nan)
        for fold in cfg["folds"]:
            train, val = fold_indices(dev.metadata, roles, fold)
            model = logistic_pipeline(cfg, C)
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model.fit(X[train], y[train])
            oof[val] = model.predict_proba(X[val])[:, 1]
        rows.append(dict(C=C, inner_spatial_oof_auc=float(roc_auc_score(y, oof))))
    grid = pd.DataFrame(rows)
    grid.to_csv(root / "regularization_search.csv", index=False)
    C = float(grid.sort_values(["inner_spatial_oof_auc", "C"], ascending=[False, True]).iloc[0].C)
    oof = np.full(len(dev), np.nan)
    for fold in cfg["folds"]:
        train, val = fold_indices(dev.metadata, roles, fold)
        model = logistic_pipeline(cfg, C)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(X[train], y[train])
        assert np.allclose(model[0].mean_, X[train].mean(axis=0))
        oof[val] = model.predict_proba(X[val])[:, 1]
        joblib.dump(model, root / f"fold_{fold}.joblib")
    frame = dev.metadata.copy()
    frame["probability"] = oof
    frame.to_csv(root / "spatial_oof_predictions.csv", index=False)
    selection = dict(C=C, inner_spatial_oof_auc=float(roc_auc_score(y, oof)),
                     n_models=5, features=dev.manifest["model_factor_names"],
                     training_fold_only_scaling=True, outer_test_accessed=False,
                     config_sha256=cfg["config_sha256"], qa_passed=True)
    write_json(root / "selection.json", selection)
    return selection


def choose_winners(settings):
    settings = settings.copy()
    settings["single_model_hv"] = ((settings.mean_spatial_oof_auc-.5).clip(lower=0)
                                   * (settings.prediction_stability-.5).clip(lower=0))
    settings["selection_eligible"] = ~((settings.model_family == "scratch") & (settings.encoder_lr == 0))
    settings["pareto_within_family"] = False
    winners = []
    for family, rows in settings.loc[settings.selection_eligible].groupby("model_family"):
        indices = rows.index[pareto_mask(rows[["mean_spatial_oof_auc", "prediction_stability"]].to_numpy())]
        settings.loc[indices, "pareto_within_family"] = True
        winners.append(settings.loc[indices].sort_values(
            ["single_model_hv", "mean_spatial_oof_auc", "prediction_stability", "encoder_lr", "head_lr"],
            ascending=[False, False, False, True, True]).iloc[0].to_dict())
    return settings, pd.DataFrame(winners)


def aggregate(cfg):
    root = output(cfg)
    manifest = build_manifest(cfg)
    monitor = dataset(cfg["source_outputs"], "stage3_stability_monitor_outer_train")
    dev = dataset(cfg["source_outputs"], "outer_train_balanced")
    all_metrics, settings = [], []
    for keys, group in manifest.groupby(["model_family", "encoder_lr", "head_lr"], sort=False):
        predictions, oof, identities = [], [], set()
        for job in group.to_dict("records"):
            if not job_valid(cfg, job, deep=True):
                raise RuntimeError(f"Missing or invalid job: {job['job_id']}")
            directory = root / "cnn/jobs" / job["job_id"]
            all_metrics.append(read_json(directory / "metrics.json"))
            with np.load(directory / "monitor_predictions.npz") as payload:
                assert str(payload["monitor_index_hash"].item()) == monitor.manifest["index_hash"]
                predictions.append(payload["probability"])
            oof.append(pd.read_csv(directory / "validation_predictions.csv"))
            identities.add((job["seed"], job["inner_fold_id"]))
        matrix = np.stack(predictions)
        assert matrix.shape == (15, len(monitor)) and len(identities) == 15
        assert np.isfinite(matrix).all()
        frame = pd.concat(oof, ignore_index=True)
        aucs = []
        for seed, part in frame.groupby("seed"):
            assert len(part) == len(dev) and not part.sample_id.duplicated().any()
            assert set(part.sample_id) == set(dev.metadata.sample_id)
            aucs.append(roc_auc_score(part.label, part.probability))
        assert len(aucs) == 3
        settings.append(dict(model_family=keys[0], encoder_lr=keys[1], head_lr=keys[2],
                             mean_spatial_oof_auc=float(np.mean(aucs)), seed_oof_auc_sd=float(np.std(aucs, ddof=1)),
                             prediction_stability=float(1-matrix.std(axis=0, ddof=0).mean()),
                             n_realizations=15, monitor_n=len(monitor)))
    settings, winners = choose_winners(pd.DataFrame(settings))
    assert len(settings) == 135 and len(winners) == 5
    destination = root / "selection"
    destination.mkdir(exist_ok=True)
    pd.json_normalize(all_metrics).to_csv(destination / "fold_metrics.csv", index=False)
    settings.to_csv(destination / "cnn_settings.csv", index=False)
    winners.to_csv(destination / "cnn_family_winners.csv", index=False)
    logistic = read_json(root / "logistic/selection.json")
    assert logistic["qa_passed"] and not logistic["outer_test_accessed"]
    write_json(destination / "selection_lock.json", dict(
        config_sha256=cfg["config_sha256"], winners_sha256=digest(destination / "cnn_family_winners.csv"),
        logistic_selection_sha256=digest(root / "logistic/selection.json"),
        outer_test_accessed=False, cnn_jobs=2025, qa_passed=True))
    return winners.to_dict("records")


def assert_selection_lock(cfg):
    root = output(cfg)
    lock = read_json(root / "selection/selection_lock.json")
    if not (lock["qa_passed"] and lock["config_sha256"] == cfg["config_sha256"]
            and not lock["outer_test_accessed"] and lock["cnn_jobs"] == 2025
            and lock["winners_sha256"] == digest(root / "selection/cnn_family_winners.csv")
            and lock["logistic_selection_sha256"] == digest(root / "logistic/selection.json")):
        raise RuntimeError("Selection lock is invalid; outer-test inference is forbidden.")
    return lock


def bootstrap_intervals(cfg, metadata, predictions):
    y = metadata.label.to_numpy(int)
    xy = np.floor(metadata[["x", "y"]].to_numpy() / cfg["bootstrap_block_m"]).astype(int)
    _, blocks = np.unique(xy, axis=0, return_inverse=True)
    groups = [np.flatnonzero(blocks == i) for i in np.unique(blocks)]
    rng = np.random.default_rng(20261025)
    samples = {name: [] for name in predictions}
    for _ in range(cfg["bootstrap_replicates"]):
        indices = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if len(np.unique(y[indices])) < 2:
            continue
        for name, matrix in predictions.items():
            metrics = scores(y[indices], matrix[:, indices].mean(axis=0))
            metrics["prediction_stability"] = float(1-matrix[:, indices].std(axis=0).mean())
            samples[name].append(metrics)
    rows = []
    for name, sample in samples.items():
        for metric in sample[0]:
            values = np.array([s[metric] for s in sample])
            lo, hi = np.quantile(values, [.025, .975])
            rows.append(dict(model=name, metric=metric, lower95=lo, upper95=hi, contrast="absolute"))
            if name not in ("scratch", "logistic_regression"):
                delta = values-np.array([s[metric] for s in samples["scratch"]])
                lo, hi = np.quantile(delta, [.025, .975])
                rows.append(dict(model=name, metric=metric, lower95=lo, upper95=hi, contrast="minus_scratch"))
    return pd.DataFrame(rows)


def final_evaluate(cfg, device):
    root = output(cfg)
    lock = assert_selection_lock(cfg)
    destination = root / "final_evaluation"
    destination.mkdir(exist_ok=True)
    if (destination / "completion.json").exists():
        previous = read_json(destination / "completion.json")
        if previous["selection_lock"] == lock and previous["qa_passed"]:
            return previous
        raise RuntimeError("Existing final evaluation has a different selection lock.")
    test = dataset(cfg["source_outputs"], "locked_outer_test_balanced")
    data = loader(test, np.arange(len(test)), cfg)
    winners = pd.read_csv(root / "selection/cnn_family_winners.csv")
    manifest = build_manifest(cfg)
    predictions, summaries, individual = {}, [], []
    for winner in winners.to_dict("records"):
        chosen = manifest.loc[(manifest.model_family == winner["model_family"])
                              & np.isclose(manifest.encoder_lr, winner["encoder_lr"], rtol=1e-10, atol=0)
                              & np.isclose(manifest.head_lr, winner["head_lr"], rtol=1e-10, atol=0)]
        assert len(chosen) == 15
        parts = []
        for job in chosen.to_dict("records"):
            path = root / "cnn/jobs" / job["job_id"] / "best.pt"
            payload = torch.load(path, map_location="cpu", weights_only=False)
            model = SingleViewResNet18(cfg["dropout"]).to(device)
            model.load_state_dict(payload["model_state_dict"], strict=True)
            p = predict(model, data, cfg, device)
            parts.append(p)
            individual.append(dict(model_family=job["model_family"], job_id=job["job_id"], **scores(test.labels, p)))
            del model
        predictions[winner["model_family"]] = np.stack(parts)
    X = np.asarray(test.local[:, :14, 7, 7], dtype=np.float64)
    predictions["logistic_regression"] = np.stack([
        joblib.load(root / f"logistic/fold_{fold}.joblib").predict_proba(X)[:, 1] for fold in cfg["folds"]])
    frame = test.metadata.copy()
    for name, matrix in predictions.items():
        assert np.isfinite(matrix).all() and ((matrix >= 0) & (matrix <= 1)).all()
        mean, sd = matrix.mean(axis=0), matrix.std(axis=0, ddof=0)
        frame[f"{name}_mean"] = mean
        frame[f"{name}_sd"] = sd
        summaries.append(dict(model_family=name, n_models=len(matrix), **scores(test.labels, mean),
                              prediction_stability=float(1-sd.mean()),
                              stability_basis="five_folds_only" if name == "logistic_regression" else "15_seed_fold_models"))
    frame.to_csv(destination / "test_predictions.csv", index=False)
    np.savez_compressed(destination / "individual_test_probabilities.npz", **predictions)
    pd.DataFrame(summaries).to_csv(destination / "model_performance.csv", index=False)
    pd.DataFrame(individual).to_csv(destination / "individual_cnn_performance.csv", index=False)
    bootstrap_intervals(cfg, test.metadata, predictions).to_csv(destination / "spatial_block_bootstrap_95ci.csv", index=False)
    completion = dict(qa_passed=True, selection_lock=lock, test_n=len(test), outer_test_accessed=True,
                      model_families=6, cnn_models=75, logistic_models=5,
                      test_scope=cfg["test_scope"], completed=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_json(destination / "completion.json", completion)
    return completion
