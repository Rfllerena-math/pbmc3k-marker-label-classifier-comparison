# PBMC 3k: single-cell analysis and model comparison

This project explores approximately 2,700 peripheral blood cells, assigns
marker-derived T, B, and NK labels, and compares classifiers. It is an
exploratory research exercise, not a clinical tool.

**Question:** how well can different classifiers reproduce labels assigned by
a simple marker-expression heuristic? The workflow combines Scanpy quality
control and visualization with leakage-aware scikit-learn model selection.

## Example result

In the saved [results notebook](results.ipynb), a run on PBMC 3k retained
2,638 cells after quality control. Of these, 1,630 received target labels:
1,304 were used for training and 326 were held out for testing. XGBoost was
selected by three-fold training cross-validation (mean macro F1 **0.990**);
the majority-class dummy baseline achieved **0.264**. The selected model's
held-out macro F1 was **0.992**.

This is agreement with the project's marker heuristic, **not** accuracy
against independently annotated cell types. The model may learn the same
markers used to define its targets; results do not establish donor-level
generalization. See [What it does](#what-it-does) and
[Interpretation](#interpretation) below.

## Setup and run

From the workspace root, create a Python environment and install dependencies:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r single_cell/requirements.txt
cd single_cell
OMP_NUM_THREADS=1 ../.venv/bin/python pbmc3k.py
```

The commands use Python 3.12 and Unix-style paths. If already in
`single_cell/`, omit the `cd` command and use the final command directly.

The first run downloads PBMC 3k from Scanpy's dataset source into `data/`.
Internet access and enough space for the data and analysis are required.
From `single_cell/`, use `../.venv/bin/python pbmc3k.py --help` for output
and data directory options. Run tests with
`OMP_NUM_THREADS=1 ../.venv/bin/python -m pytest -q`. On macOS, XGBoost also
requires an OpenMP runtime such as `libomp`.
The project `config.json` supplies the default data and output directories;
CLI options override them, and `--config PATH` selects another JSON config.
Relative config paths are resolved relative to the config file. The results
metrics include the execution `run_date`.
Each command writes a separate timestamped log in the selected output
directory's `logs/` folder, including progress and any execution traceback.
Logs start after options and configuration are parsed.

## What it does

1. Filter cells with fewer than 200 or at least 2,500 detected genes, or at
   least 5% mitochondrial counts; remove genes seen in fewer than three cells.
2. Normalize each cell to 10,000 counts and apply `log1p`. Use highly variable
   genes, PCA, neighbors, Leiden clustering, and UMAP for exploration.
3. Assign labels using the marker sets in `pbmc3k.py`: the highest mean
   log-expression score must be at least 0.5 and 1.5 times the runner-up.
   Cells assigned to competing myeloid, dendritic, or platelet markers, and
   ambiguous cells, are excluded from classification. These heuristics are not
   validated annotations; inspect `cell_annotations.csv` and the UMAP.
4. Split labelled cells into stratified training and held-out test sets.
   Compare logistic regression, linear SVM, random forest, XGBoost, AdaBoost,
   k-nearest neighbors, a small multilayer perceptron, and a dummy baseline
   that always predicts the most frequent training class using stratified
   cross-validation on the training set, selecting by mean macro F1. XGBoost
   uses one-vs-rest binary classifiers. Feature selection and scaling are
   fitted separately within each training fold. Evaluate only the selected
   model on the untouched test split. The additional models increase runtime.

Results are written to `results/`: QC and UMAP plots, cell annotations, model
comparison, held-out predictions and metrics, a confusion matrix, and the
selected fitted model with its gene order. Re-running overwrites these files.
The learning curve shows training and validation macro F1 versus training-set
size, not learning rate (these models have no epoch learning-rate schedule).
The ROC plot shows held-out one-vs-rest AUC for each marker-derived class.
Open [results.ipynb](results.ipynb) for the saved example tables and plots;
rerun the analysis and notebook to inspect newly generated outputs.

## Interpretation

PBMC 3k has no independently verified cell-type labels in
this workflow. The classifier can learn the same marker genes used to create
its labels, so test scores measure agreement with the labeling heuristic, not
biological ground truth. The clustering/UMAP uses all QC-passing cells for
visualization only; it is not used as a model feature or label. The split is
within one dataset, not across donors, so it does not demonstrate
generalization to new people or experiments. For a stronger study, use
independently annotated data and evaluate on held-out donors or datasets.
The initial QC and minimum-cell gene filter also use the complete dataset;
they are not an evaluation of a strictly inductive preprocessing pipeline.
