"""Run the isolated GEO 542 experiment with resumable workers and final evaluation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import pandas as pd
import psutil
import torch
from src.geo542_single_view import (
    DEFAULT_CONFIG, aggregate, build_manifest, digest, final_evaluate, job_valid,
    load_config, output, preflight, read_json, run_job, run_logistic, write_json,
)


def status(cfg):
    root = output(cfg)
    completed, invalid = 0, []
    families = {family: 0 for family in cfg["families"]}
    total_seconds = 0.
    for path in (root / "cnn/jobs").glob("*/metrics.json"):
        try:
            value = read_json(path)
            if not (value["qa_passed"] and not value["smoke_test"] and not value["outer_test_accessed"]
                    and value["config_sha256"] == cfg["config_sha256"]):
                invalid.append(str(path))
                continue
            completed += 1
            families[value["model_family"]] += 1
            total_seconds += value["elapsed_sec"]
        except (OSError, ValueError, KeyError):
            invalid.append(str(path))
    workers = []
    for path in (root / "logs").glob("worker_*_status.json"):
        item = read_json(path)
        item["alive"] = process_matches(item)
        workers.append(item)
    return dict(completed=completed, total=2025, remaining=2025-completed, by_family=families,
                invalid=invalid, summed_job_seconds=total_seconds, workers=workers,
                updated=time.strftime("%Y-%m-%d %H:%M:%S"))


def process_matches(payload):
    try:
        return abs(psutil.Process(payload["pid"]).create_time()-payload["create_time"]) < 0.1
    except (psutil.Error, KeyError):
        return False


def worker(cfg, index, count, device):
    root = output(cfg)
    meta = dict(pid=os.getpid(), create_time=psutil.Process().create_time(), worker=index)
    jobs = build_manifest(cfg).to_dict("records")[index::count]
    for job in jobs:
        if job_valid(cfg, job):
            continue
        write_json(root / f"logs/worker_{index}_status.json", dict(**meta, status="running", job_id=job["job_id"]))
        try:
            run_job(cfg, job, device)
        except Exception:
            write_json(root / f"logs/worker_{index}_status.json",
                       dict(**meta, status="failed", job_id=job["job_id"], error=traceback.format_exc()))
            raise
    write_json(root / f"logs/worker_{index}_status.json", dict(**meta, status="complete"))


def smoke(cfg, device):
    root = output(cfg)
    (root / "smoke").mkdir(exist_ok=True)
    results = []
    for family in cfg["families"]:
        for enc in (0, 3e-6):
            rows = build_manifest(cfg)
            job = rows.loc[(rows.model_family == family) & (rows.encoder_lr == enc)].iloc[0].to_dict()
            result = run_job(cfg, job, device, smoke=True)
            results.append(dict(family=family, frozen=enc == 0, qa_passed=result["qa_passed"],
                                elapsed_sec=result["elapsed_sec"], encoder_displacement_l2=result["encoder_displacement_l2"]))
            if enc != 0 and result["encoder_displacement_l2"] <= 0:
                raise RuntimeError("Unfrozen smoke encoder did not update.")
    report = dict(config_sha256=cfg["config_sha256"], source_sha256=digest(PROJECT / "src/geo542_single_view.py"),
                  qa_passed=True, cases=results, outer_test_accessed=False)
    write_json(root / "smoke_QA.json", report)
    return report


def execute(cfg, device):
    root = output(cfg)
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    lockpath = root / "run_lock.json"
    if lockpath.exists():
        if process_matches(read_json(lockpath)):
            raise RuntimeError("An experiment supervisor is already alive.")
        lockpath.rename(root / f"stale_run_lock_{time.time_ns()}.json")
    with lockpath.open("x", encoding="utf-8") as stream:
        json.dump(dict(pid=os.getpid(), create_time=psutil.Process().create_time()), stream)
    children, streams = [], []
    try:
        preflight(cfg)
        proof = read_json(root / "smoke_QA.json")
        assert proof["qa_passed"] and proof["config_sha256"] == cfg["config_sha256"]
        assert proof["source_sha256"] == digest(PROJECT / "src/geo542_single_view.py")
        run_logistic(cfg)
        started, before = time.time(), status(cfg)["completed"]
        for index in range(cfg["workers"]):
            stamp = time.strftime("%Y%m%d_%H%M%S")
            stdout = (logs / f"worker_{index}_{stamp}.out.log").open("w", encoding="utf-8")
            stderr = (logs / f"worker_{index}_{stamp}.err.log").open("w", encoding="utf-8")
            streams.extend([stdout, stderr])
            args = [sys.executable, "-u", str(Path(__file__).resolve()), "--mode", "worker",
                    "--config", cfg["config_path"], "--worker-index", str(index), "--device", str(device)]
            children.append(subprocess.Popen(args, cwd=PROJECT, stdout=stdout, stderr=stderr,
                                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)))
        while any(p.poll() is None for p in children):
            failed = [p for p in children if p.poll() not in (None, 0)]
            if failed:
                raise RuntimeError(f"Worker failure, supervisor paused: {[p.pid for p in failed]}")
            snapshot = status(cfg)
            elapsed = time.time()-started
            added = snapshot["completed"]-before
            rate = added / (elapsed/3600) if elapsed > 0 else 0
            snapshot.update(jobs_per_hour=rate,
                            eta_hours=snapshot["remaining"]/rate if added >= 15 else None,
                            status="training", supervisor_pid=os.getpid())
            write_json(root / "progress.json", snapshot)
            time.sleep(20)
        if any(p.returncode != 0 for p in children):
            raise RuntimeError("A worker exited unsuccessfully.")
        write_json(root / "progress.json", dict(**status(cfg), status="aggregation"))
        aggregate(cfg)
        write_json(root / "progress.json", dict(**status(cfg), status="final_evaluation"))
        final_evaluate(cfg, device)
        write_json(root / "progress.json", dict(**status(cfg), status="complete"))
    except Exception:
        write_json(root / "failure.json", dict(error=traceback.format_exc(), time=time.strftime("%Y-%m-%d %H:%M:%S")))
        # Only terminate direct children of this supervisor, never unrelated jobs.
        for p in children:
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=60)
        raise
    finally:
        for stream in streams:
            stream.close()
        if lockpath.exists() and read_json(lockpath).get("pid") == os.getpid():
            lockpath.unlink()


def launch(cfg, device):
    root = output(cfg)
    if (root / "run_lock.json").exists() and process_matches(read_json(root / "run_lock.json")):
        raise RuntimeError("Supervisor already active.")
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path, err_path = logs / f"supervisor_{stamp}.out.log", logs / f"supervisor_{stamp}.err.log"
    with out_path.open("w", encoding="utf-8") as stdout, err_path.open("w", encoding="utf-8") as stderr:
        child = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "--mode", "execute",
                                  "--config", cfg["config_path"], "--device", str(device)],
                                 cwd=PROJECT, stdout=stdout, stderr=stderr,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    result = dict(pid=child.pid, create_time=psutil.Process(child.pid).create_time(),
                  stdout=str(out_path), stderr=str(err_path), output_root=str(root))
    write_json(root / "launch.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--mode", required=True, choices=["preflight", "smoke", "baseline", "launch", "execute", "worker", "status", "aggregate", "final-evaluate"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--worker-index", type=int, default=0)
    args = parser.parse_args()
    cfg = load_config(args.config)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    device = torch.device(args.device)
    if args.mode in ("smoke", "execute", "worker", "final-evaluate") and device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing silent CPU fallback.")
    actions = {
        "preflight": lambda: preflight(cfg), "smoke": lambda: smoke(cfg, device),
        "baseline": lambda: run_logistic(cfg), "launch": lambda: launch(cfg, device),
        "execute": lambda: execute(cfg, device),
        "worker": lambda: worker(cfg, args.worker_index, cfg["workers"], device),
        "status": lambda: status(cfg), "aggregate": lambda: aggregate(cfg),
        "final-evaluate": lambda: final_evaluate(cfg, device),
    }
    result = actions[args.mode]()
    if result is not None:
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
