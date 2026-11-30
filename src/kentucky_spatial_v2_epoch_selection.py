"""Global-AUC-window checkpoint selection, separate from early stopping."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch


EPOCH_SELECTION_RULE = "global_max_auc_window_min_bce_v1"
EARLY_STOPPING_RULE = "legacy_auc_patience_anchor_bce_reset_v1"


def select_epoch(history: pd.DataFrame, tolerance: float = 1e-3) -> int:
    """Lowest BCE within tolerance of the true maximum AUC; earliest exact tie."""
    columns = ["epoch", "validation_auc", "validation_bce"]
    if history.empty or not np.isfinite(history[columns].to_numpy(dtype=float)).all():
        raise ValueError("Epoch selection requires finite validation history.")
    if tolerance < 0 or not np.isfinite(tolerance):
        raise ValueError("AUC tolerance must be finite and nonnegative.")
    eligible = history.loc[
        history.validation_auc >= history.validation_auc.max() - tolerance - 1e-12
    ]
    return int(eligible.sort_values(["validation_bce", "epoch"]).iloc[0].epoch)


def epoch_selection_verified(metric: dict, log_path: Path, tolerance: float) -> bool:
    """Allow an old binary only after an explicit unchanged-epoch audit."""
    try:
        if int(metric["best_epoch"]) != select_epoch(pd.read_csv(log_path), tolerance):
            return False
        if metric.get("epoch_selection_rule") == EPOCH_SELECTION_RULE:
            return True
        proof = json.loads(log_path.with_name("epoch_selection_reuse_QA.json").read_text())
        return bool(
            proof["epoch_selection_rule"] == EPOCH_SELECTION_RULE
            and proof["job_id"] == metric["job_id"]
            and proof["accepted_epoch"] == int(metric["best_epoch"])
            and proof["history_sha256"] == sha256(log_path.read_bytes()).hexdigest()
            and proof["qa_passed"]
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


class EpochStateFrontier:
    """Keep only nondominated, still-eligible states on temporary disk."""

    def __init__(self, parent: Path, tolerance: float):
        self.directory = TemporaryDirectory(prefix="epoch-window-", dir=str(parent))
        self.root = Path(self.directory.name).resolve()
        if self.root.parent != parent.resolve():
            raise RuntimeError("Temporary checkpoint path escaped its parent.")
        self.tolerance = tolerance
        self.maximum_auc = -np.inf
        self.frontier = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.directory.cleanup()

    def observe(self, epoch: int, auc: float, bce: float, model) -> None:
        if not np.isfinite([auc, bce]).all():
            raise RuntimeError("Nonfinite validation metric during epoch selection.")
        self.maximum_auc = max(self.maximum_auc, auc)
        retained = []
        for old in self.frontier:
            outside = old["auc"] < self.maximum_auc - self.tolerance - 1e-12
            dominated = auc >= old["auc"] and bce < old["bce"]
            if outside or dominated:
                old["path"].unlink()
            else:
                retained.append(old)
        self.frontier = retained
        if auc < self.maximum_auc - self.tolerance - 1e-12:
            return
        if any(old["auc"] >= auc and old["bce"] <= bce for old in retained):
            return
        path = self.root / f"epoch_{epoch}.pt"
        state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        torch.save(state, path)
        self.frontier.append(dict(epoch=epoch, auc=auc, bce=bce, path=path))

    def selected(self):
        if not self.frontier:
            raise RuntimeError("No finite epoch state is eligible.")
        best = min(self.frontier, key=lambda row: (row["bce"], row["epoch"]))
        return best["epoch"], torch.load(best["path"], map_location="cpu", weights_only=False)
