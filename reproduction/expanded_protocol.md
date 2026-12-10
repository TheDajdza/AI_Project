# Expanded resource-limited reproduction

## Status

The expanded benchmark is running through
[`run_main_reproduction.py`](./run_main_reproduction.py). Its inputs, splits,
checkpoints, and attack artifacts are isolated under the ignored
`expanded_data/` directory. Job logs and resumable status are in
`expanded_logs/` and `expanded_status.jsonl`. The earlier CoraML + GCN
reproduction files and artifacts are not used or overwritten.

## Included scope

This phase targets the paper's main inductive node-classification attack
comparison (the CoraML, CiteSeer, and PubMed results in Tables 8–13):

- Datasets: CoraML, CiteSeer, and PubMed.
- Models: GCN, GAT, APPNP, and GPRGNN.
- Attacks: EvA and PRBCD.
- Budgets: epsilon 0.01, 0.02, 0.05, 0.10, 0.15, and 0.20.
- Splits: five non-stratified/exchangeable splits per dataset, seed 10.
- Split proportions: 10% train, 10% validation, 10% test; the actual
  unlabeled remainder is 70%. The paper says the remainder is 60%, which is
  inconsistent with its other stated proportions.
- Device and reduced search: CPU; EvA uses 50 steps, population 32, capacity
  8; PRBCD uses 50 epochs and 10 fine-tuning epochs. These are resource-limited
  settings, not the paper's full search configuration.

The complete matrix is 720 split-level attack evaluations, plus model
training. Individual method/budget jobs can be resumed by rerunning the same
command; only jobs completed with the same configuration signature are skipped.
If a job fails partway through its five splits, rerunning that job repeats the
job so the final artifact set is complete.

## Results and limitations

After all jobs complete, the runner writes `expanded_per_split.csv` and
`expanded_summary.csv`, reporting per-split test accuracy and mean/sample
standard deviation. These results are our resource-limited measurements;
paper values must be compared separately and must not be presented as our runs.

This phase does not reproduce every paper result. It excludes attack-method
baselines beyond PRBCD, defense and adversarial-training comparisons,
non-citation Amazon datasets, OGBN-Arxiv scalability experiments, targeted
attacks, certification/conformal objectives, and appendix ablations. In
particular, Amazon runs use separate product-data code paths in this
repository and are not covered by the standard `make_attack.py` runner.
