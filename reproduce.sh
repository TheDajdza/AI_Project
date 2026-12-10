#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"
RESULTS_DIR=our_work/reproduction

SKIP_SETUP=0
FULL_SEARCH=0
FRESH=0

usage() {
  cat <<'USAGE'
Usage: ./reproduce.sh [options]

Options:
  --skip-setup     Reuse .venv without installing dependencies
  --full-search    Use the paper-sized EvA/PRBCD search settings
  --fresh          Delete generated dataset/split/model/attack files first
  -h, --help       Show this help

Default mode reproduces the resource-limited CPU run recorded in
our_work/reproduction/experimental_record.md: 50 EvA steps, population 32, and
50 PRBCD epochs / 10 fine-tune epochs.
USAGE
}

while (($#)); do
  case "$1" in
    --skip-setup) SKIP_SETUP=1 ;;
    --full-search) FULL_SEARCH=1 ;;
    --fresh) FRESH=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
  shift
done

if (( SKIP_SETUP == 0 )); then
  echo "==> Setting up Python environment"
  if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv .venv
  fi

  .venv/bin/python -m pip install --upgrade pip setuptools wheel
  .venv/bin/pip install torch==2.6.0 torchvision --index-url https://download.pytorch.org/whl/cpu
  .venv/bin/pip install torch_geometric==2.8.1
  .venv/bin/pip install torch_sparse==0.6.18+pt26cpu torch_scatter==2.1.2+pt26cpu -f https://data.pyg.org/whl/torch-2.6.0+cpu.html
  .venv/bin/pip install "torchtyping==0.1.5" ml-collections==0.1.1 seaborn tinydb cvxpy evotorch sacred ogb wandb gmpy2 statsmodels sympy numba numpy==1.26.4 scipy==1.15.3

  (cd GNNSetup && ../.venv/bin/pip install -e .)
  (cd Eva && ../.venv/bin/pip install -e .)
fi

PY=.venv/bin/python
export PYTHONPATH="$ROOT/GNNSetup:$ROOT/Eva"

if (( FRESH == 1)); then
  echo "==> Starting from clean generated experiment data"
  rm -rf data/dataset data/splits data/models data/logs
  rm -f "$RESULTS_DIR"/per_split_results.csv "$RESULTS_DIR"/summary.csv "$RESULTS_DIR"/runtimes.csv "$RESULTS_DIR"/paper_table8.csv "$RESULTS_DIR"/accuracy_vs_budget.png
fi

mkdir -p "$RESULTS_DIR" data/dataset data/splits data/models data/logs

CORA_CACHE=data/dataset/cora_ml/raw/cora_ml.npz
if [[ -e "$CORA_CACHE" ]] && ! .venv/bin/python - "$CORA_CACHE" <<'PY'
import sys
import zipfile

path = sys.argv[1]
required = {
    "adj_data.npy", "adj_indices.npy", "adj_indptr.npy", "adj_shape.npy",
    "attr_data.npy", "attr_indices.npy", "attr_indptr.npy", "attr_shape.npy",
    "labels.npy",
}
try:
    with zipfile.ZipFile(path) as archive:
        names = {name.rsplit("/", 1)[-1] for name in archive.namelist()}
        if not required.issubset(names) or archive.testzip() is not None:
            raise ValueError("invalid CoraML archive")
except (OSError, ValueError, zipfile.BadZipFile):
    sys.exit(1)
PY
then
  echo "==> Removing invalid CoraML cache; PyG will download it again"
  rm -f "$CORA_CACHE"
fi

echo "==> Creating five CoraML non-stratified splits"
$PY bin/make_splits.py with \
  dataset_name=cora_ml n_runs=5 seed=10 recreate_splits=false \
  training_nodes=0.1 validation_nodes=0.1 test_nodes=0.1 \
  training_split_type=non-stratified \
  validation_split_type=non-stratified test_split_type=non-stratified

echo "==> Training five inductive GCN models"
$PY bin/vanilla_train.py with \
  dataset_name=cora_ml model_name=GCN n_runs=5 inductive=True seed=10 \
  wandb_flag=False device=cpu retrain_models=False save_models=True \
  training_nodes=0.1 validation_nodes=0.1 test_nodes=0.1 \
  training_split_type=non-stratified \
  validation_split_type=non-stratified test_split_type=non-stratified

: > "$RESULTS_DIR"/runtimes.csv
printf 'method,epsilon,splits,wall_time_seconds\n' >> "$RESULTS_DIR"/runtimes.csv

run_attack() {
  local method=$1
  local attack_name=$2
  local epsilon=$3
  local extra_args=$4
  local start end elapsed

  echo "==> Running $method at epsilon=$epsilon"
  start=$SECONDS
  # extra_args is intentionally expanded by the caller to Sacred key=value overrides.
  $PY bin/make_attack.py with \
    dataset_name=cora_ml model_name=GCN attack_name="$attack_name" \
    n_runs=5 inductive=True epsilon="$epsilon" wandb_flag=False device=cpu \
    debug_active=False seed=10 overwrite_n_edges=None \
    training_nodes=0.1 validation_nodes=0.1 test_nodes=0.1 \
    training_split_type=non-stratified \
    validation_split_type=non-stratified test_split_type=non-stratified \
    $extra_args
  end=$SECONDS
  elapsed=$((end - start))
  printf '%s,%s,5,%s\n' "$method" "$epsilon" "$elapsed" >> "$RESULTS_DIR"/runtimes.csv
}

if (( FULL_SEARCH == 1)); then
  EVA_ARGS="attack_configs.n_steps=1024 attack_configs.num_population=512 attack_configs.capacity=256"
  PRBCD_ARGS="attack_configs.epochs=500 attack_configs.fine_tune_epochs=100"
else
  EVA_ARGS="attack_configs.n_steps=50 attack_configs.num_population=32 attack_configs.capacity=8"
  PRBCD_ARGS="attack_configs.epochs=50 attack_configs.fine_tune_epochs=10"
fi

for epsilon in 0.01 0.02 0.05 0.1 0.15; do
  run_attack EvA EvAttackAccelerated "$epsilon" "$EVA_ARGS"
  run_attack PRBCD PRBCD "$epsilon" "$PRBCD_ARGS"
done

echo "==> Aggregating split results, summary statistics, and chart"
$PY "$RESULTS_DIR"/aggregate_results.py

echo "==> Reproduction complete"
cat "$RESULTS_DIR"/summary.csv
