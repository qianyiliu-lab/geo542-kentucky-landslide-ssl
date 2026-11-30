"""Read-only post-analysis of completed GEO 542 outputs; never trains or selects anew."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.geo542_single_view import load_config, output, scores, assert_selection_lock, DEFAULT_CONFIG


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg = load_config(args.config)
    root = output(cfg)
    destination = args.output or root / "analysis_20261026"
    destination = destination.resolve()
    if destination.parent != root or not destination.name.startswith("analysis_"):
        raise ValueError("Post-analysis must remain in a separate analysis subdirectory.")
    assert_selection_lock(cfg)
    completed = json.loads((root / "final_evaluation/completion.json").read_text())
    assert completed["qa_passed"]
    metrics = pd.read_csv(root / "final_evaluation/model_performance.csv").set_index("model_family")
    individual = pd.read_csv(root / "final_evaluation/individual_cnn_performance.csv")
    test = pd.read_csv(root / "final_evaluation/test_predictions.csv")
    settings = pd.read_csv(root / "selection/cnn_settings.csv")
    winners = pd.read_csv(root / "selection/cnn_family_winners.csv")
    folds = pd.read_csv(root / "selection/fold_metrics.csv")
    manifest = pd.read_csv(root / "cnn_manifest.csv")
    ci = pd.read_csv(root / "final_evaluation/spatial_block_bootstrap_95ci.csv")
    assert len(folds) == 2025 and folds.qa_passed.all() and not folds.outer_test_accessed.any()
    assert len(settings) == 135 and len(winners) == 5
    assert len(test) == 5554 and not test.sample_id.duplicated().any()
    y = test.label.to_numpy(int)
    assert np.bincount(y).tolist() == [2777, 2777]
    with np.load(root / "final_evaluation/individual_test_probabilities.npz") as payload:
        matrices = {name: payload[name] for name in payload.files}
    scratch_sd = 1-metrics.loc["scratch", "prediction_stability"]
    performance, variance, seed_rows, fold_rows, diagnostics, grid_rows = [], [], [], [], [], []
    for name, matrix in matrices.items():
        expected_n = 5 if name == "logistic_regression" else 15
        assert matrix.shape == (expected_n, len(test))
        assert np.isfinite(matrix).all() and ((matrix >= 0) & (matrix <= 1)).all()
        mean, sd = matrix.mean(axis=0), matrix.std(axis=0, ddof=0)
        assert np.allclose(mean, test[f"{name}_mean"], atol=1e-7, rtol=0)
        assert np.allclose(sd, test[f"{name}_sd"], atol=1e-7, rtol=0)
        actual = scores(y, mean)
        for metric, value in actual.items():
            assert abs(value-metrics.loc[name, metric]) < 1e-7
        assert abs(float(1-sd.mean())-metrics.loc[name, "prediction_stability"]) < 1e-7
        pred = mean >= .5
        record = dict(model_family=name, **actual, prediction_stability=float(1-sd.mean()),
                      mean_prediction_sd=float(sd.mean()), n_models=expected_n,
                      TP=int((pred & (y == 1)).sum()), FN=int((~pred & (y == 1)).sum()),
                      TN=int((~pred & (y == 0)).sum()), FP=int((pred & (y == 0)).sum()),
                      auc_difference_vs_scratch=actual["roc_auc"]-metrics.loc["scratch", "roc_auc"],
                      stability_difference_vs_scratch=float(1-sd.mean())-metrics.loc["scratch", "prediction_stability"],
                      mean_sd_reduction_vs_scratch_pct=(float(100*(1-sd.mean()/scratch_sd)) if expected_n == 15 else None),
                      stability_basis="five_fold_models" if expected_n == 5 else "15_seed_fold_models")
        for metric in ("roc_auc", "prediction_stability", "landslide_recall", "specificity"):
            rows = ci.loc[ci.model.eq(name) & ci.metric.eq(metric) & ci.contrast.eq("minus_scratch")]
            if len(rows):
                record[f"{metric}_difference_lower95"] = float(rows.iloc[0].lower95)
                record[f"{metric}_difference_upper95"] = float(rows.iloc[0].upper95)
        performance.append(record)
        if name == "logistic_regression":
            variance.append(dict(model_family=name, overall_mean_sd=float(sd.mean()),
                                 mean_within_seed_fold_sd=float(sd.mean()), mean_within_fold_seed_sd=0.,
                                 mean_total_variance=float(matrix.var(axis=0).mean()),
                                 seed_within_fold_variance_share_pct=0., fold_mean_variance_share_pct=100.))
            for f, p in enumerate(matrix):
                fold_rows.append(dict(model_family=name, fold=f, n_seed_members=1, **scores(y, p)))
            continue
        winner = winners.loc[winners.model_family.eq(name)].iloc[0]
        chosen = manifest.loc[manifest.model_family.eq(name) & manifest.encoder_lr.eq(winner.encoder_lr)
                              & manifest.head_lr.eq(winner.head_lr)]
        expected_order = [(s, f) for s in cfg["seeds"] for f in cfg["folds"]]
        assert list(zip(chosen.seed, chosen.inner_fold_id)) == expected_order
        saved = individual.loc[individual.model_family.eq(name)]
        assert saved.job_id.tolist() == chosen.job_id.tolist()
        for row, stored_auc in zip(matrix, saved.roc_auc):
            assert abs(roc_auc_score(y, row)-stored_auc) < 1e-10
        cube = matrix.astype(np.float64).reshape(3, 5, len(test))
        within_seed_var = cube.var(axis=0).mean(axis=0)
        between_fold_mean_var = cube.mean(axis=0).var(axis=0)
        total_var = cube.reshape(15, -1).var(axis=0)
        assert np.allclose(total_var, within_seed_var+between_fold_mean_var, atol=1e-14, rtol=0)
        variance.append(dict(model_family=name, overall_mean_sd=float(sd.mean()),
                             mean_within_seed_fold_sd=float(cube.std(axis=1).mean()),
                             mean_within_fold_seed_sd=float(cube.std(axis=0).mean()),
                             mean_total_variance=float(total_var.mean()),
                             seed_within_fold_variance_share_pct=float(100*within_seed_var.mean()/total_var.mean()),
                             fold_mean_variance_share_pct=float(100*between_fold_mean_var.mean()/total_var.mean())))
        for s, seed in enumerate(cfg["seeds"]):
            seed_rows.append(dict(model_family=name, seed=seed, **scores(y, cube[s].mean(axis=0)),
                                  five_fold_prediction_stability=float(1-cube[s].std(axis=0).mean())))
        for f in cfg["folds"]:
            fold_rows.append(dict(model_family=name, fold=f, n_seed_members=3, **scores(y, cube[:, f].mean(axis=0)),
                                  three_seed_prediction_stability=float(1-cube[:, f].std(axis=0).mean())))
        selected_folds = folds.loc[folds.job_id.isin(chosen.job_id)]
        assert len(selected_folds) == 15
        diagnostic = dict(model_family=name, encoder_lr=float(winner.encoder_lr), head_lr=float(winner.head_lr),
                          encoder_lr_at_upper_boundary=bool(winner.encoder_lr == max(cfg["encoder_lrs"])),
                          head_lr_at_lower_boundary=bool(winner.head_lr == min(cfg["head_lrs"])),
                          head_lr_at_upper_boundary=bool(winner.head_lr == max(cfg["head_lrs"])),
                          stopped_at_max_epochs=int(selected_folds.epochs.eq(cfg["max_epochs"]).sum()))
        for metric in ("selected_train.roc_auc", "selected_validation.roc_auc", "selected_auc_gap", "selected_bce_gap",
                       "post_best_auc_decline", "best_epoch", "epochs", "encoder_displacement_l2"):
            diagnostic[f"mean_{metric}"] = float(selected_folds[metric].mean())
            diagnostic[f"median_{metric}"] = float(selected_folds[metric].median())
        diagnostic["selected_epoch_distribution"] = json.dumps(selected_folds.best_epoch.value_counts().sort_index().to_dict())
        diagnostics.append(diagnostic)
        family = settings.loc[settings.model_family.eq(name) & settings.selection_eligible]
        best_auc = family.sort_values(["mean_spatial_oof_auc", "prediction_stability"], ascending=False).iloc[0]
        frozen = settings.loc[settings.model_family.eq(name) & settings.encoder_lr.eq(0)].sort_values(
            "single_model_hv", ascending=False).iloc[0]
        grid_rows.append(dict(model_family=name, selected_encoder_lr=float(winner.encoder_lr),
                              selected_head_lr=float(winner.head_lr), selected_oof_auc=float(winner.mean_spatial_oof_auc),
                              selected_monitor_stability=float(winner.prediction_stability),
                              auc_only_encoder_lr=float(best_auc.encoder_lr), auc_only_head_lr=float(best_auc.head_lr),
                              auc_only_oof_auc=float(best_auc.mean_spatial_oof_auc),
                              auc_only_monitor_stability=float(best_auc.prediction_stability),
                              auc_tradeoff=float(winner.mean_spatial_oof_auc-best_auc.mean_spatial_oof_auc),
                              stability_tradeoff=float(winner.prediction_stability-best_auc.prediction_stability),
                              frozen_hv_selected_head_lr=float(frozen.head_lr),
                              frozen_oof_auc=float(frozen.mean_spatial_oof_auc),
                              frozen_monitor_stability=float(frozen.prediction_stability)))
    seed_frame, fold_frame = pd.DataFrame(seed_rows), pd.DataFrame(fold_rows)
    for frame, key in ((seed_frame, "seed"), (fold_frame, "fold")):
        reference = frame.loc[frame.model_family.eq("scratch")].set_index(key)
        for metric in ("roc_auc", "landslide_recall", "specificity"):
            frame[f"{metric}_minus_scratch"] = frame[metric]-frame[key].map(reference[metric])
    # All pairwise comparisons use identical spatial-block resamples; no reselection.
    block_xy = np.floor(test[["x", "y"]].to_numpy()/2000).astype(np.int64)
    _, block_id = np.unique(block_xy, axis=0, return_inverse=True)
    block_groups = [np.flatnonzero(block_id == k) for k in np.unique(block_id)]
    rng = np.random.default_rng(20261025)
    point_mean = {k: m.mean(axis=0) for k, m in matrices.items()}
    point_sd = {k: m.std(axis=0) for k, m in matrices.items()}
    contrasts = [(n, "scratch") for n in cfg["families"] if n != "scratch"]
    contrasts += [("scratch", "logistic_regression"), ("vicreg", "masked_reconstruction"),
                  ("vicreg", "simsiam"), ("vicreg", "contrastive_learning")]
    draws = {pair: [] for pair in contrasts}
    for _ in range(1000):
        idx = np.concatenate([block_groups[k] for k in rng.integers(len(block_groups), size=len(block_groups))])
        if len(np.unique(y[idx])) != 2:
            continue
        auc = {k: roc_auc_score(y[idx], p[idx]) for k, p in point_mean.items()}
        for pair in contrasts:
            a, b = pair
            draws[pair].append((auc[a]-auc[b], point_sd[b][idx].mean()-point_sd[a][idx].mean()))
    pair_rows = []
    for pair, values in draws.items():
        a, b = pair
        bounds = np.quantile(np.asarray(values), [.025, .975], axis=0)
        comparable_stability = a != "logistic_regression" and b != "logistic_regression"
        pair_rows.append(dict(model_a=a, model_b=b,
                             auc_difference=float(metrics.loc[a,"roc_auc"]-metrics.loc[b,"roc_auc"]),
                             auc_lower95=bounds[0,0], auc_upper95=bounds[1,0],
                             stability_difference=(float(metrics.loc[a,"prediction_stability"]-metrics.loc[b,"prediction_stability"])
                                                   if comparable_stability else None),
                             stability_lower95=bounds[0,1] if comparable_stability else None,
                             stability_upper95=bounds[1,1] if comparable_stability else None,
                             n_blocks=len(block_groups), repetitions=len(values),
                             same_stability_basis=comparable_stability))
    pair_table = pd.DataFrame(pair_rows)
    for metric, prefix in (("roc_auc", "auc"), ("prediction_stability", "stability")):
        for name in cfg["families"]:
            if name == "scratch":
                continue
            reference = ci.loc[ci.model.eq(name) & ci.metric.eq(metric) & ci.contrast.eq("minus_scratch")].iloc[0]
            checked = pair_table.loc[pair_table.model_a.eq(name) & pair_table.model_b.eq("scratch")].iloc[0]
            assert np.allclose([reference.lower95, reference.upper95],
                               [checked[f"{prefix}_lower95"], checked[f"{prefix}_upper95"]], atol=2e-7, rtol=0)
    destination.mkdir(parents=True, exist_ok=True)
    products = {
        "performance_and_class_counts.csv": pd.DataFrame(performance),
        "stability_variance_components.csv": pd.DataFrame(variance),
        "seed_ensemble_performance.csv": seed_frame,
        "fold_ensemble_performance.csv": fold_frame,
        "selected_training_diagnostics.csv": pd.DataFrame(diagnostics),
        "selection_tradeoffs.csv": pd.DataFrame(grid_rows),
        "paired_spatial_block_intervals.csv": pair_table,
    }
    for name, frame in products.items():
        frame.to_csv(destination / name, index=False)
    report = dict(
        qa_passed=True, analysis_scope="posthoc_fixed_selected_models_no_training_no_reselection",
        n_jobs=2025, n_settings=135, n_test=5554, n_spatial_bootstrap_blocks=len(block_groups),
        variance_decomposition="Var over seed and fold = mean_fold Var_seed + Var_fold mean_seed; seed-fold interaction is included in the first term, not pure seed causality",
        paired_ci_scope="1000 paired 2-km block bootstrap draws conditional on fitted models, test cohort and fixed negative draw; exploratory pairwise intervals, no multiplicity correction",
        logistic_stability_note="Five deterministic fold models, not 15 random-seed realizations",
        model_comparison_note="CNN vs logistic changes both nonlinear model class and spatial context; not an isolated context ablation",
        grid_boundary_note="Scratch selected encoder LR is the grid maximum; current evidence is conditional on the searched grid and training schedule",
        source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        source_files_sha256={str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest() for p in [
            root / "final_evaluation/model_performance.csv", root / "final_evaluation/test_predictions.csv",
            root / "final_evaluation/individual_test_probabilities.npz", root / "selection/cnn_settings.csv",
            root / "selection/cnn_family_winners.csv", root / "selection/fold_metrics.csv",
            root / "final_evaluation/spatial_block_bootstrap_95ci.csv",
        ]},
        files=list(products),
    )
    (destination / "analysis_QA.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    for name in ("performance_and_class_counts.csv", "stability_variance_components.csv",
                 "paired_spatial_block_intervals.csv", "selected_training_diagnostics.csv"):
        print("\n"+name+"\n"+products[name].to_string(index=False))


if __name__ == "__main__":
    main()
