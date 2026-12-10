# EvA: Evolutionary Attacks on Graphs

This repository contains the original EvA implementation and a separate set
of project materials documenting a resource-limited reproduction of one
experiment from the paper.

## Repository organization

| Location | Contents |
|---|---|
| `Eva/`, `GNNSetup/`, `bin/`, `conf/` | Original EvA implementation, graph-learning utilities, experiment entry points, and configurations. These stay at the repository root so the original commands and import paths continue to work. |
| `original_materials/` | Paper PDF and the original, uncompleted presentation canvas supplied for the project. |
| `our_work/presentation/` | The completed presentation canvas made for this project. |
| `our_work/reproduction/` | Our experiment code, measurements, charts, result tables, and explanatory record. |
| `data/` | Local datasets, splits, trained models, and attack artifacts created when running experiments. This directory is ignored by Git and can be large. |
| `reproduce.sh` | Root-level convenience command to run the focused reproduction. |

The original source is not copied into a second folder: it remains at the root
because the code, configuration paths, and editable package installs rely on
that layout.

## What is in our reproduction folder

- `experimental_record.md`: protocol, exact settings, deviations from the
  paper, interpretation, runtime, and environment details.
- `per_split_results.csv`: one row for each of the five splits at each attack
  and budget, including clean/attacked accuracy and edge-flip counts.
- `summary.csv`: mean and sample standard deviation from our five splits,
  alongside the paper's Table 8 values for comparison.
- `paper_table8.csv`: the paper's reference values only; these are not our
  measured results.
- `accuracy_vs_budget.png`: chart comparing our run with the paper.
- `reproduction_results.svg`: table of our measured CoraML + GCN results.
- `paper_table8_cora_ml.svg`: visual table of the paper's CoraML Table 8.
- `runtimes.csv` and `run_environment.json`: measured attack runtimes and
  software/hardware information.
- `aggregate_results.py`: rebuilds the CSV summaries, chart, and environment
  record from local attack artifacts in `data/`.
- `colab_reproduce.ipynb` and `AI_Project-colab.zip`: Colab-oriented notebook
  and its packaged project files.
- `eva_attack_animation.html` and `eva_attack_animation_poster.png`: a
  standalone browser animation explaining the EvA attack process.

## Setup

The provided setup script targets a CPU environment. From the repository root:

```bash
./reproduce.sh --help
./reproduce.sh
```

By default, the script creates `.venv`, installs the experiment dependencies,
and runs the resource-limited CPU reproduction: five non-stratified CoraML
splits, five inductive GCN models, and EvA/PRBCD attacks at epsilon
0.01, 0.02, 0.05, 0.10, and 0.15. It writes results to
`our_work/reproduction/` and local experiment artifacts to `data/`.

Useful options:

```bash
./reproduce.sh --skip-setup  # use an existing .venv
./reproduce.sh --full-search # use paper-sized attack search settings
./reproduce.sh --fresh       # delete generated data and prior result CSVs/charts first
```

`--fresh` removes the generated `data/dataset/`, `data/splits/`,
`data/models/`, and `data/logs/` directories, plus selected generated result
files. Use it only when you intend to rerun from scratch. `--full-search` can
take substantially more compute than the default. The completed run and its
resource limitations are described in
[`experimental_record.md`](our_work/reproduction/experimental_record.md).

## Run individual original experiments

The original entry points use Sacred configuration overrides. Create and
activate an environment using the installation instructions below, then run
commands from the repository root. For example:

```bash
python3 bin/make_splits.py with \
  dataset_name=cora_ml n_runs=5 \
  training_split_type=non-stratified \
  validation_split_type=non-stratified \
  test_split_type=non-stratified

python3 bin/vanilla_train.py with \
  dataset_name=cora_ml model_name=GCN n_runs=5 \
  inductive=True wandb_flag=False device=cpu

python3 bin/make_attack.py with \
  dataset_name=cora_ml model_name=GCN \
  attack_name=EvAttackAccelerated n_runs=5 \
  inductive=True epsilon=0.1 \
  wandb_flag=False device=cpu
```

Available datasets, models, attack names, and configuration defaults are
defined in `conf/`. The command-line entry points are in `bin/`.

## Presentation materials

The completed presentation file is
[`our_work/presentation/Project presentation canvas - completed.pptx`](<our_work/presentation/Project presentation canvas - completed.pptx>).
The original blank canvas is preserved in `original_materials/`. To explain
EvA interactively, open
[`eva_attack_animation.html`](our_work/reproduction/eva_attack_animation.html)
in a browser; use the autoplay timeline or the Back/Next controls.

## Installation details

For manual installation, the original project documents this `uv` workflow.
Choose the PyTorch wheel index and PyG extension wheel matching your CUDA
version (the example below is CUDA 12.4):

```bash
uv venv .venv --python 3.11
source .venv/bin/activate

uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
uv pip install torch_geometric
uv pip install torch_sparse torch_scatter torch_cluster torch_spline_conv \
  -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
uv pip install seaborn ml-collections==0.1.1 tinydb cvxpy evotorch sacred \
  ogb wandb gmpy2 statsmodels sympy numba "setuptools<81"
uv pip install "sparse_smoothing @ git+https://github.com/abojchevski/sparse_smoothing.git"

(cd GNNSetup && uv pip install -e .)
(cd Eva && uv pip install -e .)
```

Set dataset, split, checkpoint, and result directories in
`conf/general-config.yaml` if you do not want the defaults under `data/`.

## Citation

```bibtex
@article{akhondzadeh2025eva,
  title={EvA: Evolutionary Attacks on Graphs},
  author={Akhondzadeh, Mohammad Sadegh and Zargarbashi, Soroush H and Cao, Jimin and Bojchevski, Aleksandar},
  journal={arXiv preprint arXiv:2507.08212},
  year={2025}
}
```

## License

GNU License.
