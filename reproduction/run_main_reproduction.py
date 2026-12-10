#!/usr/bin/env python3
"""Run the resource-limited inductive EvA/PRBCD benchmark matrix."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reproduction"
WORKSPACE = OUT / "expanded_workspace"
DATA = OUT / "expanded_data"
LOGS = OUT / "expanded_logs"
STATUS = OUT / "expanded_status.jsonl"

DEFAULT_DATASETS = ["cora_ml", "citeseer", "pubmed"]
DEFAULT_MODELS = ["GCN", "GAT", "APPNP", "GPRGNN"]
DEFAULT_BUDGETS = ["0.01", "0.02", "0.05", "0.10", "0.15", "0.20"]
METHOD_CONFIGS = {
    "EvA": (
        "EvAttackAccelerated",
        [
            "attack_configs.n_steps=50",
            "attack_configs.num_population=32",
            "attack_configs.capacity=8",
        ],
    ),
    "PRBCD": (
        "PRBCD",
        ["attack_configs.epochs=50", "attack_configs.fine_tune_epochs=10"],
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--budgets", nargs="+", default=DEFAULT_BUDGETS)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-jobs", type=int, help="Stop after this many incomplete jobs.")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def initialize_workspace() -> None:
    conf_dir = WORKSPACE / "conf"
    conf_dir.mkdir(parents=True, exist_ok=True)
    for config_name in ("data-configs.yaml", "model-configs.yaml", "attack-configs.yaml"):
        link = conf_dir / config_name
        source = ROOT / "conf" / config_name
        if link.is_symlink() and link.resolve() == source:
            continue
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(source)

    roots = {
        "dataset_root": DATA / "dataset",
        "splits_root": DATA / "splits",
        "models_root": DATA / "models",
        "results_root": DATA / "logs",
        "reports_root": DATA / "logs",
    }
    config = "".join(f"{key}: {value}\n" for key, value in roots.items())
    general_config = conf_dir / "general-config.yaml"
    if not general_config.exists() or general_config.read_text() != config:
        general_config.write_text(config)
    for directory in roots.values():
        directory.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)


def completed_jobs() -> set[tuple[str, str]]:
    completed: set[tuple[str, str]] = set()
    if not STATUS.exists():
        return completed
    with STATUS.open() as stream:
        for line in stream:
            record = json.loads(line)
            if record.get("event") == "completed":
                completed.add((record["job_key"], record["signature"]))
            elif record.get("event") == "started":
                completed.discard((record["job_key"], record["signature"]))
    return completed


def record_status(event: str, key: str, signature: str, command: list[str], log_file: Path) -> None:
    record = {
        "event": event,
        "job_key": key,
        "signature": signature,
        "command": command,
        "log": str(log_file.relative_to(ROOT)),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    with STATUS.open("a") as stream:
        stream.write(json.dumps(record) + "\n")


def command_signature(command: list[str]) -> str:
    payload = json.dumps(command, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def run_job(key: str, command: list[str], args: argparse.Namespace) -> bool:
    signature = command_signature(command)
    if (key, signature) in completed_jobs():
        print(f"Skipping completed job: {key}")
        return False
    if args.dry_run:
        print(f"[dry-run] {key}: {' '.join(command)}")
        return True

    log_file = LOGS / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', key)}.log"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "GNNSetup"), str(ROOT / "Eva"), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    record_status("started", key, signature, command, log_file)
    print(f"\n==> {key}", flush=True)
    with log_file.open("w") as stream:
        result = subprocess.run(
            command,
            cwd=WORKSPACE,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if result.returncode:
        record_status("failed", key, signature, command, log_file)
        tail = log_file.read_text(errors="replace").splitlines()[-40:]
        print("\n".join(tail), file=sys.stderr)
        raise subprocess.CalledProcessError(result.returncode, command)
    record_status("completed", key, signature, command, log_file)
    print(f"Completed: {key} (log: {log_file.relative_to(ROOT)})", flush=True)
    return True


def split_args(dataset: str, splits: int, seed: int) -> list[str]:
    return [
        f"dataset_name={dataset}",
        f"n_runs={splits}",
        f"seed={seed}",
        "training_nodes=0.1",
        "validation_nodes=0.1",
        "test_nodes=0.1",
        "training_split_type=non-stratified",
        "validation_split_type=non-stratified",
        "test_split_type=non-stratified",
    ]


def main() -> None:
    args = parse_args()
    unknown_datasets = set(args.datasets) - set(DEFAULT_DATASETS)
    unknown_models = set(args.models) - set(DEFAULT_MODELS)
    if unknown_datasets:
        raise SystemExit(f"Unsupported citation datasets: {sorted(unknown_datasets)}")
    if unknown_models:
        raise SystemExit(f"Unsupported paper models: {sorted(unknown_models)}")
    if args.splits < 2:
        raise SystemExit("--splits must be at least 2 to report sample standard deviation")
    for value in args.budgets:
        if not 0 < float(value) <= 0.20:
            raise SystemExit(f"Budget must be in (0, 0.20], got {value}")

    initialize_workspace()
    python = str(ROOT / ".venv" / "bin" / "python")
    if not Path(python).is_file():
        raise SystemExit(f"Python environment not found: {python}. Run the repository setup first.")
    jobs = 0

    for dataset in args.datasets:
        split_command = [
            python,
            str(ROOT / "bin" / "make_splits.py"),
            "with",
            *split_args(dataset, args.splits, args.seed),
            "recreate_splits=false",
        ]
        if run_job(f"splits-{dataset}", split_command, args):
            jobs += 1
        if args.max_jobs is not None and jobs >= args.max_jobs:
            return

        for model in args.models:
            train_command = [
                python,
                str(ROOT / "bin" / "vanilla_train.py"),
                "with",
                *split_args(dataset, args.splits, args.seed),
                f"model_name={model}",
                "inductive=True",
                "wandb_flag=False",
                f"device={args.device}",
                "retrain_models=False",
                "save_models=True",
            ]
            if run_job(f"train-{dataset}-{model}", train_command, args):
                jobs += 1
            if args.max_jobs is not None and jobs >= args.max_jobs:
                return

            for method, (attack_name, overrides) in METHOD_CONFIGS.items():
                for epsilon in args.budgets:
                    attack_command = [
                        python,
                        str(ROOT / "bin" / "make_attack.py"),
                        "with",
                        *split_args(dataset, args.splits, args.seed),
                        f"model_name={model}",
                        f"attack_name={attack_name}",
                        "inductive=True",
                        f"epsilon={epsilon}",
                        "wandb_flag=False",
                        "debug_active=False",
                        f"device={args.device}",
                        "overwrite_n_edges=None",
                        *overrides,
                    ]
                    key = f"attack-{dataset}-{model}-{method}-eps-{epsilon}"
                    if run_job(key, attack_command, args):
                        jobs += 1
                    if args.max_jobs is not None and jobs >= args.max_jobs:
                        return

    write_results()
    print(f"\nExpanded reproduction complete. Results: {OUT / 'expanded_summary.csv'}")


def write_results() -> None:
    artifacts = DATA / "logs"
    name_pattern = re.compile(
        r"^(EvAttackAccelerated|PRBCD)-[0-9a-f]+-eps_(\d+_\d+)-"
        r"([A-Za-z0-9_]+)-[0-9a-f]+-ind-([a-z0-9_]+)-\4-([0-9a-f]+)\.pt--\.pt$"
    )
    per_split: list[dict[str, object]] = []
    import torch

    for artifact in sorted(artifacts.glob("*.pt")):
        match = name_pattern.match(artifact.name)
        if match is None:
            continue
        attack_name, epsilon_token, model, dataset, split_id = match.groups()
        data = torch.load(artifact, map_location="cpu", weights_only=False)
        per_split.append(
            {
                "dataset": dataset,
                "model": model,
                "method": "EvA" if attack_name == "EvAttackAccelerated" else "PRBCD",
                "epsilon": float(epsilon_token.replace("_", ".")),
                "split_id": f"{dataset}-{split_id}",
                "test_accuracy_pct": 100.0 * float(data["pert_acc"]),
                "budget_edges": int(data["n_attack_edges"]),
                "actual_undirected_flips": int(round(float(data["adv_attacked_edges"]) / 2.0)),
                "artifact": artifact.name,
            }
        )
    per_split.sort(key=lambda row: (row["dataset"], row["model"], row["method"], row["epsilon"], row["split_id"]))
    per_fields = [
        "dataset", "model", "method", "epsilon", "split_id",
        "test_accuracy_pct", "budget_edges", "actual_undirected_flips", "artifact",
    ]
    with (OUT / "expanded_per_split.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=per_fields)
        writer.writeheader()
        writer.writerows(per_split)

    grouped: dict[tuple[str, str, str, float], list[float]] = defaultdict(list)
    for row in per_split:
        key = (str(row["dataset"]), str(row["model"]), str(row["method"]), float(row["epsilon"]))
        grouped[key].append(float(row["test_accuracy_pct"]))
    summary = []
    for (dataset, model, method, epsilon), values in sorted(grouped.items()):
        summary.append(
            {
                "dataset": dataset,
                "model": model,
                "method": method,
                "epsilon": epsilon,
                "n_splits": len(values),
                "mean_accuracy_pct": mean(values),
                "sample_sd_pct": stdev(values) if len(values) > 1 else "",
            }
        )
    with (OUT / "expanded_summary.csv").open("w", newline="") as stream:
        fields = ["dataset", "model", "method", "epsilon", "n_splits", "mean_accuracy_pct", "sample_sd_pct"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
