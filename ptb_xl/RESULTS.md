# PTB-XL results guide

The three commands produce separate results. Paths below are relative to
`ptb_xl/` and use the default output directories in `config.json`. A run may
produce only the files for the command you executed.

```text
results/
├── history.csv, training_curves.png, test_roc_auc.png
├── test_metrics.json, test_predictions.csv, best_model.pt
├── logs/                          # train.py logs
├── denoising/                    # denoise.py results and logs
├── logistic_classification/      # classify_logistic.py results and logs
├── denoising_smoke/              # optional subset run
└── logistic_smoke/               # optional subset run
smoke_test_results/               # saved classifier smoke test
```

## Wavelet CNN classification: `results/`

Produced by `train.py`:

| File | Contents |
| --- | --- |
| `history.csv` | Per-epoch training and validation loss, learning rate, and validation macro ROC-AUC. |
| `training_curves.png` | Plots of the training history. |
| `test_metrics.json` | Run date, split sizes, best validation loss, test loss, macro ROC-AUC, and per-class ROC-AUC and average precision. |
| `test_predictions.csv` | Held-out ECG IDs, true labels and predicted probabilities for the five diagnostic superclasses. |
| `test_roc_auc.png` | Held-out ROC curves for classes where ROC-AUC is defined. |
| `best_model.pt` | Checkpoint selected by lowest validation loss, including model weights and wavelet settings. |

Folds 1-8 are used for training, fold 9 for checkpoint selection, and fold 10
for testing. A class with only one outcome has undefined ROC-AUC; it is excluded
from the macro average. Open `results.ipynb` to inspect classifier results.

## Synthetic denoising: `results/denoising/`

Produced by `denoise.py`:

| File | Contents |
| --- | --- |
| `comparison.csv` | Mean test MSE, MAE and SNR improvement for each method; `noisy` is the no-denoising baseline. |
| `per_record_metrics.csv` | Those metrics for each test ECG and method. |
| `comparison.png` | Mean SNR improvement by method; higher is better. |
| `reconstruction_example.png` | Reference and reconstructed waveforms for one test ECG. |
| `neural_history.csv` | Training and validation loss by epoch for both neural models. |
| `config.json` | Run date, noise and model settings, split sizes and ECG IDs, and subset settings. This is generated output, not the project input config. |
| `band_regressors.joblib` | Fitted wavelet-band regressors. |
| `raw_cnn.pt`, `wavelet_cnn.pt` | Selected neural model weights. |

Metrics compare predictions against the **recorded reference**, which is not
known to be clean. The added noise is synthetic; results are not evidence of
clinical denoising. `denoising_results.ipynb` reads `results/denoising/` when
its comparison file exists, otherwise it falls back to `denoising_smoke/`.

## Logistic classification: `results/logistic_classification/`

Produced by `classify_logistic.py`:

| File | Contents |
| --- | --- |
| `test_metrics.json` | Run date, split sizes, subset settings, and held-out macro and per-class metrics. |
| `test_predictions.csv` | Held-out ECG IDs, true labels and predicted class probabilities. |
| `models.joblib` | Fitted per-class logistic classifiers and their preprocessing pipelines. |

This is a separate classification baseline, not a denoiser. Compare its AUC
with the wavelet CNN only when both use the same test records.

## Logs, subsets and reruns

Each command creates a new timestamped file in `logs/` inside its selected
output directory. Logs contain options, progress, and execution errors; they
start after configuration and command-line options are parsed.

`smoke_test_results/` is the saved small classifier smoke test described in the
main README. Directories such as `denoising_smoke/` and `logistic_smoke/` are
optional output locations for subset runs. Subset results are not representative
performance estimates.

`--output-dir` changes where a command writes its files. Relative paths in the
project config resolve relative to that config; CLI paths resolve from the
current working directory. Reusing an output directory overwrites files with
the same names, while logs remain separate. Use a different output directory
to preserve results from each experiment. Output folders may also contain
older files from previous runs, so check the logs and run metadata.
