#!/usr/bin/env python3
from pathlib import Path
import csv
import json
import platform
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "GNNSetup"))
sys.path.insert(0, str(ROOT / "Eva"))

from gnn_setup.setups.data import load_dataset_split
from gnn_setup.setups.models import load_trained_model
from gnn_setup.utils.configs_manager import refine_model_configs

OUT = ROOT / "our_work" / "reproduction"
LOGS = ROOT / "data" / "logs"
SPLITS = ROOT / "data" / "splits"
MODELS = ROOT / "data" / "models"
DATA = ROOT / "data" / "dataset"

EPSILONS = [0.01, 0.02, 0.05, 0.10, 0.15]
METHODS = ["EvA", "PRBCD"]
PAPER = {
    "EvA": {0.01: (74.80, 1.50), 0.02: (68.97, 1.58), 0.05: (52.95, 1.91), 0.10: (41.99, 2.06), 0.15: (37.65, 2.74)},
    "PRBCD": {0.01: (76.44, 1.64), 0.02: (73.17, 1.39), 0.05: (66.48, 2.13), 0.10: (58.51, 1.77), 0.15: (52.67, 2.09)},
}

with (ROOT / "conf" / "general-config.yaml").open() as f:
    general = yaml.safe_load(f)
with (ROOT / "conf" / "data-configs.yaml").open() as f:
    default_dataset = yaml.safe_load(f)["configs"]["default"]
with (ROOT / "conf" / "model-configs.yaml").open() as f:
    default_models = yaml.safe_load(f)["configs"]

clean_accuracy = {}

split_files = sorted(SPLITS.glob("cora_ml-*.pt"))

# Load the dataset once for a direct clean-model evaluation and artifact aggregation.
from gnn_setup.setups.data import load_dataset

dataset, dataset_info = load_dataset("cora_ml", str(DATA), device="cpu")
for split_file in split_files:
    split_name = split_file.name
    split_match = re.search(r"cora_ml-(.+)\.pt$", split_name)
    if not split_match:
        continue
    split_id = split_match.group(1)
    split = load_dataset_split("cora_ml", split_name, str(DATA), str(SPLITS), device="cpu")
    model_configs = refine_model_configs("GCN", default_models, None, split["dataset_info"])
    instance = load_trained_model(
        "GCN", model_configs, dataset, split["dataset_info"],
        split["training_idx"], split["validation_idx"], split["unlabeled_idx"], split["test_idx"],
        split_name, inductive=True, model_root=str(MODELS), device="cpu"
    )
    if instance is None:
        raise RuntimeError(f"Could not load GCN model for split {split_name}")
    clean_accuracy[split_id] = float(instance["accuracy"]) * 100.0

rows = []
for artifact in sorted(LOGS.glob("*.pt")):
    name = artifact.name
    if name.startswith("EvAttackAccelerated-"):
        method = "EvA"
    elif name.startswith("PRBCD-"):
        method = "PRBCD"
    else:
        continue

    match = re.search(r"-([0-9a-f]{10})\.pt--\.pt$", name)
    if not match:
        continue
    split_id = match.group(1)

    data = torch.load(artifact, map_location="cpu", weights_only=False)
    epsilon = float(data["epsilon"])
    if epsilon not in EPSILONS:
        continue

    budget_edges = int(data["n_attack_edges"])
    actual_flips = int(round(float(data["adv_attacked_edges"]) / 2.0))
    test_accuracy = float(data["pert_acc"])

    rows.append({
        "method": method,
        "epsilon": epsilon,
        "split_id": f"cora_ml-{split_id}",
        "clean_accuracy_pct": clean_accuracy.get(split_id, float("nan")),
        "test_accuracy_pct": test_accuracy * 100.0,
        "budget_edges": budget_edges,
        "actual_undirected_flips": actual_flips,
    })

with (OUT / "per_split_results.csv").open("w", newline="") as f:
    fields = ["method", "epsilon", "split_id", "clean_accuracy_pct", "test_accuracy_pct", "budget_edges", "actual_undirected_flips"]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda r: (r["method"], r["epsilon"], r["split_id"])))

# Paper reference table.
with (OUT / "paper_table8.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["method", "epsilon", "paper_mean_pct", "paper_sd_pct"])
    writer.writeheader()
    for method in METHODS:
        for epsilon in EPSILONS:
            mean, sd = PAPER[method][epsilon]
            writer.writerow({"method": method, "epsilon": epsilon, "paper_mean_pct": mean, "paper_sd_pct": sd})

summary_rows = []
for method in METHODS:
    for epsilon in EPSILONS:
        values = [r["test_accuracy_pct"] for r in rows if r["method"] == method and r["epsilon"] == epsilon]
        if len(values) != 5:
            raise RuntimeError(f"Expected 5 splits for {method} epsilon={epsilon}, found {len(values)}")
        mean = float(np.mean(values))
        sd = float(np.std(values, ddof=1))
        paper_mean, paper_sd = PAPER[method][epsilon]
        summary_rows.append({
            "method": method,
            "epsilon": epsilon,
            "n_splits": len(values),
            "own_mean_pct": mean,
            "own_sample_sd_pct": sd,
            "paper_mean_pct": paper_mean,
            "paper_sd_pct": paper_sd,
            "own_minus_paper_pp": mean - paper_mean,
        })

with (OUT / "summary.csv").open("w", newline="") as f:
    fields = ["method", "epsilon", "n_splits", "own_mean_pct", "own_sample_sd_pct", "paper_mean_pct", "paper_sd_pct", "own_minus_paper_pp"]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(summary_rows)

# Accuracy versus budget plot.
plt.rcParams.update({"font.size": 11})
fig, ax = plt.subplots(figsize=(11, 6.5))
colors = {"EvA": "tab:blue", "PRBCD": "tab:orange"}
markers = {"EvA": "o", "PRBCD": "s"}
for method in METHODS:
    rs = [r for r in summary_rows if r["method"] == method]
    eps = [r["epsilon"] * 100 for r in rs]
    own = [r["own_mean_pct"] for r in rs]
    own_sd = [r["own_sample_sd_pct"] for r in rs]
    paper = [r["paper_mean_pct"] for r in rs]
    paper_sd = [r["paper_sd_pct"] for r in rs]
    ax.errorbar(eps, own, yerr=own_sd, fmt="-" + markers[method], color=colors[method], linewidth=2.5, capsize=4, label=f"{method} — this run")
    ax.errorbar(eps, paper, yerr=paper_sd, fmt="--" + markers[method], color=colors[method], linewidth=2.0, capsize=4, label=f"{method} — paper Table 8")

ax.set_xticks([1, 2, 5, 10, 15])
ax.set_xticklabels(["1%", "2%", "5%", "10%", "15%"])
ax.set_xlabel("Perturbation budget ε (%)")
ax.set_ylabel("Test accuracy (%)")
ax.set_title("CoraML + GCN (inductive): test accuracy vs. edge-flip budget")
ax.set_ylim(30, 90)
ax.grid(True, alpha=0.25)
ax.legend(ncol=2)
fig.text(0.5, 0.01, "Solid = this resource-limited run (mean ± sample SD, n=5); dashed = paper Table 8 (mean ± SD).", ha="center")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(OUT / "accuracy_vs_budget.png", dpi=180)
plt.close(fig)

# Record the run environment.
environment = {
    "os": platform.platform(),
    "python": platform.python_version(),
    "pytorch": torch.__version__,
    "numpy": np.__version__,
    "torch_geometric": __import__("torch_geometric").__version__,
    "cpu": platform.processor() or "unknown",
}
try:
    import torch_sparse
    environment["torch_sparse"] = torch_sparse.__version__
except Exception:
    pass
try:
    import torch_scatter
    environment["torch_scatter"] = torch_scatter.__version__
except Exception:
    pass

with (OUT / "run_environment.json").open("w") as f:
    json.dump(environment, f, indent=2)

print(json.dumps({"rows": len(rows), "summary": summary_rows, "environment": environment}, indent=2))
