# CoraML + GCN reproduction record

## Status and scope

This is a resource-limited reproduction of the paper's inductive CoraML + GCN
comparison between EvA and PRBCD. It is not an exact reproduction: the graph
splits and evaluation protocol follow the paper closely, but the attack search
budgets were reduced for the available CPU-only machine.

The CoraML cache initially contained a zero-byte archive. It was replaced with
the upstream archive, validated, and processed successfully. The orchestrator
now checks the cached NPZ structure and removes an invalid cache so PyG can
download it again. The results below are from the completed rerun.

The reference values below are from Table 8 of
[EvA: Evolutionary Attacks on Graphs](../../original_materials/ICLR-2026-eva-evolutionary-attacks-on-graphs-Paper-Conference.pdf).

## Protocol

- Dataset: CoraML after the repository's largest-connected-component
  preprocessing: 2,810 nodes, 7,981 undirected edges, 1,433 input features,
  and 7 classes.
- Setting: inductive node classification. Training and validation use induced
  subgraphs that exclude test nodes; the attacks are applied after training.
- Splits: five non-stratified/exchangeable node splits, generated with seed 10.
  Each split has 281 training, 281 validation, and 281 test nodes; 1,967 nodes
  remain unlabeled.
- Split-proportion note: the paper describes train, validation, and test as
  10% each, but says the remainder is 60%. Those statements total only 90%.
  Following the requested interpretation, this run uses 10% for each named
  split and the actual 70% remainder as unlabeled.
- GCN: 64 hidden units, learning rate 0.01, weight decay 0.001, patience 200,
  maximum 3,000 epochs; early stopping uses validation performance. The mean
  clean test accuracy across the five saved models is 82.92% (sample SD 1.26).
- Outcome: test accuracy on the 281 held-out test nodes.
- Budgets: epsilon = 0.01, 0.02, 0.05, 0.10, and 0.15. The implementation
  derives an undirected edge budget for each split from the number of feasible
  edges incident to the attacked test nodes; exact budgets and realized flips
  are in [per_split_results.csv](./per_split_results.csv).
- Random seed: 10 for split generation, model training, and each attack
  invocation. Weights & Biases logging was disabled.

## Attack configurations

All settings not listed as reduced are the repository defaults in
`conf/attack-configs.yaml`.

| Method | Configuration used |
|---|---|
| EvA | 50 evolutionary steps, population 32, batch capacity 8; tournament size 2, 30 crossover points, mutation rate 0.02, targeted `idx_mutation`, mutation radius 0.5, `k_hops=2`, smart initialization enabled, debug logging disabled. |
| PRBCD | 50 epochs, 10 fine-tuning epochs, search space 500,000, `WeightOnly` keep heuristic, `tanhMargin` loss, learning-rate factor 100. |

The official configuration uses 1,024 EvA steps, population 512, and capacity
256; PRBCD uses 500 epochs and 100 fine-tuning epochs. Those larger settings
were not run here. Reducing the search was necessary to finish five budgets
over five splits on CPU.

EvA minimizes test accuracy using black-box forward evaluations and does not
use model gradients. In this benchmark, evaluating accuracy requires the test
labels, so the objective feedback is stronger than an attacker would
necessarily have in deployment. PRBCD is the gradient-based comparator and
uses the tanh-margin objective.

## Results

Accuracy is reported as mean +/- sample standard deviation in percent over
five splits. Lower attacked accuracy means a more effective attack.

| Epsilon | EvA: this run | PRBCD: this run | EvA: paper Table 8 | PRBCD: paper Table 8 |
|---:|---:|---:|---:|---:|
| 0.01 | 78.36 +/- 1.19 | 79.36 +/- 1.15 | 74.80 +/- 1.50 | 76.44 +/- 1.64 |
| 0.02 | 75.23 +/- 1.09 | 77.51 +/- 1.39 | 68.97 +/- 1.58 | 73.17 +/- 1.39 |
| 0.05 | 69.89 +/- 1.09 | 74.59 +/- 1.50 | 52.95 +/- 1.91 | 66.48 +/- 2.13 |
| 0.10 | 65.91 +/- 1.84 | 74.02 +/- 3.35 | 41.99 +/- 2.06 | 58.51 +/- 1.77 |
| 0.15 | 64.34 +/- 1.16 | 74.02 +/- 3.38 | 37.65 +/- 2.74 | 52.67 +/- 2.09 |

Both attacks leave lower accuracy as the budget grows overall. EvA decreases at
every tested budget. PRBCD's mean accuracy decreases through epsilon 0.10 and
then stays level at 0.15; the split variability is larger than for EvA at the
highest budgets. EvA is more effective than PRBCD at all five budgets in this
run: its mean test accuracy is 1.00 to 9.68 percentage points lower.

Both methods are substantially less damaging here than in the paper. For
example, at epsilon 0.15 this run's EvA accuracy is 64.34%, compared with
37.65% in Table 8. The reduced search budgets are a material deviation and
likely explain much of this gap; the comparison should not be presented as a
full reproduction of the paper's attack strength.

The plot distinguishes this run (solid lines) from the paper (dashed lines):
[accuracy_vs_budget.png](./accuracy_vs_budget.png). Raw per-split results,
summary values, paper values, and measured attack runtimes are also saved in
this folder.

## Runtime and environment

The measured wall time is for each attack command across all five splits; it
does not include dataset download, split creation, or model training. Model
training time was not separately measured.

| Method | epsilon 0.01 | 0.02 | 0.05 | 0.10 | 0.15 | Total |
|---|---:|---:|---:|---:|---:|---:|
| EvA | 152 s | 152 s | 153 s | 156 s | 159 s | 772 s |
| PRBCD | 138 s | 123 s | 140 s | 140 s | 138 s | 679 s |

Total measured attack time was 1,451 seconds (24 minutes 11 seconds).

- OS/kernel: Linux, kernel 6.8.0-149-generic.
- Python: 3.10.12.
- PyTorch: 2.6.0+cpu; CUDA unavailable.
- PyTorch Geometric: 2.8.1; `torch_sparse` 0.6.18+pt26cpu;
  `torch_scatter` 2.1.2+pt26cpu.
- Evotorch: 0.6.1; NumPy: 1.26.4; SciPy: 1.15.3.
- Hardware: AMD Ryzen 9 5980HX, 8 cores / 16 logical CPUs, 15 GiB RAM,
  no GPU.
- `torchtyping` was updated to 0.1.5 because the repository's pinned 0.1.4
  fails to import with PyTorch 2.6.

## Reproduction commands

The environment is in the local, ignored `.venv` directory. From the
repository root:

```bash
PYTHONPATH=GNNSetup:Eva .venv/bin/python bin/make_splits.py with \
  dataset_name=cora_ml n_runs=5 seed=10 \
  training_nodes=0.1 validation_nodes=0.1 test_nodes=0.1 \
  training_split_type=non-stratified \
  validation_split_type=non-stratified test_split_type=non-stratified

PYTHONPATH=GNNSetup:Eva .venv/bin/python bin/vanilla_train.py with \
  dataset_name=cora_ml model_name=GCN n_runs=5 inductive=True seed=10 \
  wandb_flag=False device=cpu \
  training_nodes=0.1 validation_nodes=0.1 test_nodes=0.1 \
  training_split_type=non-stratified \
  validation_split_type=non-stratified test_split_type=non-stratified
```

For each listed epsilon, the attack command was run with `n_runs=5`, the same
split overrides, `wandb_flag=False`, `device=cpu`, and `debug_active=False`.
EvA additionally used:

```text
attack_name=EvAttackAccelerated
attack_configs.n_steps=50
attack_configs.num_population=32
attack_configs.capacity=8
```

PRBCD additionally used:

```text
attack_name=PRBCD
attack_configs.epochs=50
attack_configs.fine_tune_epochs=10
```

The individual `.pt` attack artifacts, dataset, splits, and model checkpoints
remain under the ignored `data/` directory. The CSV files in this folder are
the portable per-split and aggregate records.
