"""Run or audit the 12 Kentucky spatial-v2 SSL pretraining jobs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.kentucky_spatial_v2_data import load_spatial_v2_config  # noqa: E402
from src.kentucky_spatial_v2_cache import build_ssl_patch_caches  # noqa: E402
from src.kentucky_spatial_v2_ssl import (  # noqa: E402
    SSLJob,
    aggregate_ssl_pretraining,
    build_ssl_manifest,
    run_ssl_job,
    ssl_preflight,
)


DEFAULT_CONFIG = (
    PROJECT_ROOT
    / "Conditioning factor preparation"
    / "config"
    / "geo542_spatial_v2.yaml"
)


def _write_job_progress(output_dir: Path, summary: dict) -> None:
    """Persist one concurrency-safe progress record and rebuild the overview."""

    progress_dir = output_dir / "progress_jobs"
    progress_dir.mkdir(parents=True, exist_ok=True)
    destination = progress_dir / f"{summary['job_id']}.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(temporary, destination)
    rows = []
    for path in sorted(progress_dir.glob("*.json")):
        try:
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            continue
    overview = pd.DataFrame(rows)
    overview_path = output_dir / "ssl_pretraining_progress.csv"
    temporary_csv = overview_path.with_name(
        f"{overview_path.stem}.{os.getpid()}.tmp"
    )
    overview.to_csv(temporary_csv, index=False)
    os.replace(temporary_csv, overview_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--mode", choices=["preflight", "build-cache", "execute", "aggregate"], default="preflight")
    parser.add_argument("--task", choices=["all", "masked_reconstruction", "contrastive_learning", "vicreg", "simsiam"], default="all")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--max-epochs-override", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_spatial_v2_config(args.config)
    output_dir = config.paths.outputs / "stage2_ssl_pretraining"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_ssl_manifest(config)
    manifest.to_csv(output_dir / "ssl_pretraining_manifest.csv", index=False)
    qa = ssl_preflight(config)
    qa.to_csv(output_dir / "ssl_pretraining_preflight_QA.csv", index=False)
    if not qa["qa_passed"].all():
        raise RuntimeError("Spatial-v2 SSL preflight failed.")
    if args.mode == "preflight":
        print(qa.to_string(index=False))
        print(f"Manifest rows: {len(manifest)}")
        return
    if args.mode == "build-cache":
        for path in build_ssl_patch_caches(config, overwrite=args.no_resume):
            print(path)
        return
    if args.mode == "aggregate":
        print(json.dumps({key: str(value) for key, value in aggregate_ssl_pretraining(config).items()}, indent=2))
        return

    selected = manifest.copy()
    if args.task != "all":
        selected = selected.loc[selected["ssl_task"] == args.task]
    if args.seed is not None:
        selected = selected.loc[selected["seed"] == args.seed]
    if selected.empty:
        raise RuntimeError("No SSL jobs match the requested filters.")
    device = torch.device(args.device)
    summaries = []
    for row in selected.itertuples(index=False):
        job = SSLJob(
            task=str(row.ssl_task),
            seed=int(row.seed),
            learning_rate=float(row.learning_rate),
            job_id=str(row.job_id),
        )
        summary = run_ssl_job(
                config,
                job,
                device=device,
                resume=not args.no_resume,
                max_epochs_override=args.max_epochs_override,
            )
        summaries.append(summary)
        _write_job_progress(output_dir, summary)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
