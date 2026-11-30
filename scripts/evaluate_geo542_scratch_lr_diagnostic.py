"""Post-hoc test diagnostics across validation-selected Scratch learning rates."""
from __future__ import annotations

import json
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.geo542_single_view import (
    SingleViewResNet18, assert_selection_lock, choose_winners, dataset, digest, DEFAULT_CONFIG,
    job_valid, load_config, loader, output, predict, read_json, scores, write_json,
)


def select_heads(settings):
    rows = []
    for lr, group in settings.loc[settings.model_family.eq("scratch")].groupby("encoder_lr"):
        if lr == 0:
            # Frozen random features are a reference, never a formal winner.
            selected = group.sort_values(
                ["single_model_hv", "mean_spatial_oof_auc", "prediction_stability", "head_lr"],
                ascending=[False, False, False, True],
            ).iloc[0].to_dict()
        else:
            _, winner = choose_winners(group)
            selected = winner.iloc[0].to_dict()
        selected["random_frozen_diagnostic"] = lr == 0
        rows.append(selected)
    return pd.DataFrame(rows).sort_values("encoder_lr").reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    started = time.time()
    torch.set_num_threads(4)
    cfg = load_config(args.config)
    root = output(cfg)
    assert_selection_lock(cfg)
    assert read_json(root / "final_evaluation/completion.json")["qa_passed"]
    destination = root / "analysis_scratch_lr_test_20261026"
    destination.mkdir(exist_ok=True)
    sources = [root / p for p in (
        "experiment_config.json", "cnn_manifest.csv", "selection/cnn_settings.csv",
        "selection/cnn_family_winners.csv", "selection/selection_lock.json",
        "selection/fold_metrics.csv", "final_evaluation/model_performance.csv",
        "final_evaluation/test_predictions.csv", "final_evaluation/individual_test_probabilities.npz",
    )]
    before = {str(p): digest(p) for p in sources}
    settings = pd.read_csv(root / "selection/cnn_settings.csv")
    selected = select_heads(settings)
    assert len(selected) == 9 and selected.encoder_lr.tolist() == cfg["encoder_lrs"]
    assert selected.loc[selected.encoder_lr.gt(0), "head_lr"].eq(1e-4).all()
    manifest = pd.read_csv(root / "cnn_manifest.csv").fillna("")
    fold_metrics = pd.read_csv(root / "selection/fold_metrics.csv")
    chosen_frames = []
    for row in selected.itertuples():
        jobs = manifest.loc[manifest.model_family.eq("scratch") & manifest.encoder_lr.eq(row.encoder_lr)
                            & manifest.head_lr.eq(row.head_lr)].sort_values(["seed", "inner_fold_id"])
        assert list(zip(jobs.seed, jobs.inner_fold_id)) == [(s, f) for s in cfg["seeds"] for f in cfg["folds"]]
        chosen_frames.append(jobs)
    chosen = pd.concat(chosen_frames, ignore_index=True)
    assert len(chosen) == 135 and chosen.job_id.is_unique
    # Freeze all diagnostic choices using development metrics before reading test predictions.
    contract = dict(config_sha256=cfg["config_sha256"], source_hashes=before,
                    purpose="user_requested_posthoc_test_learning_rate_diagnostic_not_model_selection",
                    selection="original_inner_Pareto_HV_rule_within_each_encoder_LR",
                    selected_jobs=chosen.job_id.tolist(), new_training=False,
                    original_winners_unchanged=True)
    contract_path = destination / "diagnostic_contract.json"
    if contract_path.exists():
        assert read_json(contract_path) == contract
    else:
        write_json(contract_path, contract)
    selected.to_csv(destination / "validation_selected_heads.csv", index=False)
    test = dataset(cfg["source_outputs"], "locked_outer_test_balanced")
    original = pd.read_csv(root / "final_evaluation/test_predictions.csv")
    assert test.metadata.sample_id.tolist() == original.sample_id.tolist()
    y = test.labels.astype(int)
    assert len(y) == 5554 and np.bincount(y).tolist() == [2777, 2777]
    assert np.array_equal(y, original.label)
    device = torch.device("cuda")
    assert torch.cuda.is_available()
    data = loader(test, np.arange(len(test)), cfg)
    prediction_dir = destination / "predictions"
    prediction_dir.mkdir(exist_ok=True)
    probability_rows, summaries, individuals, provenance = [], [], [], []
    all_matrices = {}
    for setting, jobs in zip(selected.to_dict("records"), chosen_frames):
        lr, head = setting["encoder_lr"], setting["head_lr"]
        key = f"encoder_{lr:g}"
        parts = []
        for job in jobs.to_dict("records"):
            assert job_valid(cfg, job), job["job_id"]
            checkpoint = root / "cnn/jobs" / job["job_id"] / "best.pt"
            checkpoint_hash = digest(checkpoint)
            cached = prediction_dir / (job["job_id"] + ".npz")
            if cached.exists():
                with np.load(cached, allow_pickle=False) as record:
                    assert str(record["checkpoint_sha256"].item()) == checkpoint_hash
                    assert np.array_equal(record["sample_id"], test.metadata.sample_id.to_numpy(str))
                    p = record["probability"]
            else:
                payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
                assert payload["config_sha256"] == cfg["config_sha256"]
                assert payload["job_id"] == job["job_id"] and not payload["outer_test_accessed"]
                metric = fold_metrics.loc[fold_metrics.job_id.eq(job["job_id"])].iloc[0]
                assert payload["best_epoch"] == metric.best_epoch
                model = SingleViewResNet18(cfg["dropout"]).to(device)
                model.load_state_dict(payload["model_state_dict"], strict=True)
                p = predict(model, data, cfg, device)
                del model, payload
                np.savez_compressed(cached, probability=p,
                                    sample_id=test.metadata.sample_id.to_numpy(str),
                                    checkpoint_sha256=checkpoint_hash)
            assert p.shape == (5554,) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
            parts.append(p)
            individuals.append(dict(**job, **scores(y, p)))
            provenance.append(dict(job_id=job["job_id"], checkpoint=str(checkpoint),
                                   sha256=checkpoint_hash))
        matrix = np.stack(parts)
        all_matrices[key] = matrix
        mean, sd = matrix.mean(axis=0), matrix.std(axis=0, ddof=0)
        folds = fold_metrics.loc[fold_metrics.job_id.isin(jobs.job_id)]
        pred = mean >= .5
        summary = dict(encoder_lr=lr, head_lr=head, n_models=15,
                       random_frozen_diagnostic=bool(lr == 0),
                       inner_oof_auc=setting["mean_spatial_oof_auc"],
                       development_monitor_stability=setting["prediction_stability"],
                       **scores(y, mean), prediction_stability=float(1-sd.mean()),
                       individual_test_auc_mean=float(np.mean([roc_auc_score(y, p) for p in matrix])),
                       individual_test_auc_sd=float(np.std([roc_auc_score(y, p) for p in matrix], ddof=1)),
                       mean_best_epoch=float(folds.best_epoch.mean()),
                       mean_selected_auc_gap=float(folds.selected_auc_gap.mean()),
                       mean_post_best_auc_decline=float(folds.post_best_auc_decline.mean()),
                       TP=int((pred & (y == 1)).sum()), FN=int((~pred & (y == 1)).sum()),
                       TN=int((~pred & (y == 0)).sum()), FP=int((pred & (y == 0)).sum()))
        summaries.append(summary)
        probability_rows.append(pd.DataFrame(dict(sample_id=test.metadata.sample_id, label=y,
                                                  encoder_lr=lr, head_lr=head,
                                                  mean_probability=mean, prediction_sd=sd)))
        print(json.dumps({"completed_lrs": len(summaries), "total_lrs": 9,
                          "encoder_lr": lr, "test_auc": summary["roc_auc"],
                          "test_stability": summary["prediction_stability"],
                          "elapsed_seconds": round(time.time()-started, 1)}), flush=True)
    with np.load(root / "final_evaluation/individual_test_probabilities.npz") as old:
        reproduction_error = float(np.max(np.abs(all_matrices["encoder_3e-05"]-old["scratch"])))
    assert reproduction_error <= 1e-6, reproduction_error
    performance = pd.DataFrame(summaries)
    old_performance = pd.read_csv(root / "final_evaluation/model_performance.csv").set_index("model_family")
    for metric in ("roc_auc", "prediction_stability", "bce", "landslide_recall", "specificity"):
        assert abs(performance.iloc[-1][metric]-old_performance.loc["scratch", metric]) < 1e-6
    # Paired spatial resampling quantifies differences between already fixed predictions.
    xy = np.floor(test.metadata[["x", "y"]].to_numpy()/cfg["bootstrap_block_m"]).astype(int)
    _, block_id = np.unique(xy, axis=0, return_inverse=True)
    groups = [np.flatnonzero(block_id == k) for k in np.unique(block_id)]
    rng = np.random.default_rng(20261025)
    keys = list(all_matrices)
    means = np.stack([all_matrices[k].mean(axis=0) for k in keys])
    deviations = np.stack([all_matrices[k].std(axis=0, ddof=0) for k in keys])
    samples = []
    for _ in range(cfg["bootstrap_replicates"]):
        ix = np.concatenate([groups[k] for k in rng.integers(len(groups), size=len(groups))])
        if len(np.unique(y[ix])) < 2:
            continue
        samples.append([[roc_auc_score(y[ix], p[ix]), float(1-s[ix].mean())]
                        for p, s in zip(means, deviations)])
    boot = np.asarray(samples)
    intervals = []
    for i, lr in enumerate(selected.encoder_lr):
        for m, metric in enumerate(("roc_auc", "prediction_stability")):
            lo, hi = np.quantile(boot[:, i, m], [.025, .975])
            intervals.append(dict(encoder_lr=lr, metric=metric, contrast="absolute",
                                  reference_encoder_lr=None, lower95=lo, upper95=hi))
            performance.loc[i, metric+"_lower95"] = lo
            performance.loc[i, metric+"_upper95"] = hi
            for j in (range(1, i) if i > 1 else []):
                lo, hi = np.quantile(boot[:, i, m]-boot[:, j, m], [.025, .975])
                intervals.append(dict(encoder_lr=lr, metric=metric, contrast="minus_lower_nonzero_lr",
                                      reference_encoder_lr=float(selected.iloc[j].encoder_lr),
                                      lower95=lo, upper95=hi))
    performance.to_csv(destination / "scratch_lr_test_performance.csv", index=False)
    pd.DataFrame(individuals).to_csv(destination / "individual_test_performance.csv", index=False)
    pd.concat(probability_rows, ignore_index=True).to_csv(destination / "test_predictions.csv", index=False)
    pd.DataFrame(intervals).to_csv(destination / "paired_spatial_block_intervals.csv", index=False)
    pd.DataFrame(provenance).to_csv(destination / "checkpoint_manifest.csv", index=False)
    assert before == {str(p): digest(p) for p in sources}
    assert_selection_lock(cfg)
    write_json(destination / "analysis_QA.json", dict(
        qa_passed=True, protocol=cfg["protocol"], config_sha256=cfg["config_sha256"],
        test_n=5554, positive_n=2777, negative_n=2777, n_encoder_lrs=9, n_checkpoints=135,
        n_models_per_lr=15, nonzero_lr_head_fixed=1e-4, selection_based_on_development_only=True,
        outer_test_accessed=True, purpose=contract["purpose"], original_sources_unchanged=True,
        new_training=False, previous_winner_prediction_max_error=reproduction_error,
        spatial_block_m=cfg["bootstrap_block_m"], spatial_blocks=len(groups), bootstrap_draws=len(boot),
        intervals="pointwise_paired_spatial_bootstrap_conditional_on_fixed_models_no_multiplicity_adjustment",
        source_hashes=before, script_sha256=digest(__file__), elapsed_seconds=time.time()-started))
    print(performance.to_string(index=False), flush=True)
    print(f"SAVED: {destination}", flush=True)


if __name__ == "__main__":
    main()
