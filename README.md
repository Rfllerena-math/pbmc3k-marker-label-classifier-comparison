# Biological data: exploratory machine learning

Two end-to-end research exercises use public biological datasets to explore
classification and signal processing. They combine data preparation,
visualization, model comparisons, held-out evaluation, and tests.

| Project | Question and approach | Example result |
| --- | --- | --- |
| [Single-cell PBMC 3k](single_cell/README.md) | Can classifiers reproduce marker-derived T, B, and NK cell labels? Compare eight models using training-only cross-validation. | XGBoost: **0.992 held-out macro F1**, measuring agreement with the marker heuristic, not validated biological accuracy. |
| [PTB-XL ECG](ptb_xl/README.md) | Can wavelet-based models classify diagnostic ECG superclasses and remove added synthetic noise? | Wavelet CNN: **0.884 held-out macro ROC-AUC** across five diagnostic classes. |

These are results from specific runs, not guarantees; see each project's
README for split sizes, baselines, and limitations. The single-cell labels
are generated from markers that the classifier can also use. The ECG
denoising experiment uses recorded signals as references, not verified
noise-free ground truth. Neither project is a medical or clinical tool.

## Explore

- [Single-cell results notebook](single_cell/results.ipynb): quality control,
  marker labels, model comparison, and held-out plots.
- [ECG classification notebook](ptb_xl/results.ipynb): dataset and diagnostic
  classes, training curves, and ROC curves.
- [ECG denoising and logistic baseline notebook](ptb_xl/denoising_results.ipynb):
  reconstruction examples and model comparisons.
- [ECG results guide](ptb_xl/RESULTS.md): generated files and their meaning.

Each project README explains data access, installation, commands, and tests.
Datasets and generated `results/` directories are excluded from version control;
notebooks contain saved example output and can be rerun after generating results.
