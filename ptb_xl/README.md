# PTB-XL: wavelets and multilabel ECG classification

This is a research baseline, not a medical device or clinical decision tool.

**Questions:** can a wavelet-band CNN classify diagnostic ECG superclasses,
and how do different models perform when removing synthetically added noise?
The workflow uses patient-disjoint recommended folds, a logistic
classification baseline, and a separate denoising comparison.

## Example results

The saved [denoising and baseline notebook](denoising_results.ipynb) reports
an example on 17,084 training, 2,146 validation, and 2,158 test
diagnostic-labelled ECGs:

| Task | Result | Context |
| --- | --- | --- |
| Wavelet CNN classification | **0.884** test macro ROC-AUC | Ten training epochs; checkpoint selected on validation loss. |
| Logistic classification baseline | **0.821** test macro ROC-AUC | Wavelet summary features; same held-out ECG IDs as the CNN run. |
| Synthetic denoising | Raw CNN **9.25 dB** mean test SNR improvement | Gaussian noise with standard deviation 0.1 mV; five neural training epochs. |

These are individual experimental runs, not clinical performance estimates.
The denoising reference is the recorded ECG, not a verified clean signal.
Model capacities and settings were not equally optimized; results do not
establish robustness to other noise strengths or real-world noise.
The [classification notebook](results.ipynb) contains a separate saved run;
rerunning either notebook can update its output.

## Data and curation

The [PTB-XL 1.0.3 dataset](https://physionet.org/content/ptb-xl/1.0.3/)
contains 21,799 ten-second, 12-lead ECGs from 18,869 patients. Records were
curated and technically reviewed; reports may be cardiologist- or
device-generated, and a large fraction were validated by a second cardiologist.
Folds 9 and 10 had at least one human evaluation. The labels are not necessarily
perfect or independent ground truth. Version 1.0.3 removed duplicates.

Download and unpack **version 1.0.3**, including `ptbxl_database.csv`,
`scp_statements.csv`, and the complete `records100/` directory, into
`ptb_xl/data/ptb-xl/`. Follow the dataset's access, license and citation terms.
The [PhysioNet page](https://physionet.org/content/ptb-xl/1.0.3/) provides
download options. The full dataset is large and is not included in this project.
If you extract the official ZIP and its folder is named
`ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3`, either
pass that folder with `--data-dir` or create a relative link from `ptb_xl/`:

```bash
ln -s ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3 data/ptb-xl
```

For example, from `ptb_xl/`, using `curl` and `wget`:

```bash
mkdir -p data/ptb-xl
cd data/ptb-xl
curl -fLO https://physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv
curl -fLO https://physionet.org/files/ptb-xl/1.0.3/scp_statements.csv
wget -r -np -nH --cut-dirs=3 -R 'index.html*' https://physionet.org/files/ptb-xl/1.0.3/records100/
cd ../..
```

## Run

From the workspace root, after downloading the dataset, create a Python 3.12
environment and run the classifier:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r ptb_xl/requirements.txt
cd ptb_xl
../.venv/bin/python train.py --data-dir data/ptb-xl --device cpu
```

These commands use Unix-style paths. If already in `ptb_xl/`, omit `cd` and
install dependencies with `../.venv/bin/python -m pip install -r requirements.txt`.
The explicit CPU option works without Apple GPU support. For Apple silicon,
use `--device mps` if PyTorch's MPS backend is available; `--device cuda`
selects CUDA on supported systems.

`config.json` provides defaults for `train`, `denoise`, and
`classify_logistic`. Command-line options override those values; pass
`--config PATH` to use another JSON config. Relative paths in a config are
resolved relative to that config file. Each run records its `run_date` in the
generated metrics or denoising config.
Each command writes a separate timestamped log in the selected output
directory's `logs/` folder, including progress and any execution traceback.
Logs start after options and configuration are parsed.

Train on the dataset's recommended patient-disjoint folds 1–8, select the
checkpoint by validation loss on fold 9, then evaluate once on fold 10.
Records without a diagnostic superclass are excluded. All available
diagnostic SCP codes are mapped to their superclasses; no likelihood threshold
is used (zero can mean unknown). This is multilabel, not mutually exclusive.
The script checks patient separation and required waveform files.

Each ECG is decomposed into approximation and detail bands using a fixed
three-level `db4` discrete wavelet transform. A separate 1D CNN branch learns
from each band's 12 leads; the branch embeddings are concatenated and mapped
to five logits. Wavelet transforms are fixed preprocessing, while CNN
weights are trained jointly with binary cross-entropy. `train.py --help`
describes the epoch count, batch size, learning rate, and device options.
Waveforms are loaded on demand, so training reads the dataset repeatedly.

Outputs include loss and learning-rate curves, validation macro ROC-AUC by
epoch, held-out per-class ROC curves and AUC, predictions, and a checkpoint.
ROC-AUC is undefined for a class without both positive and negative examples;
the code reports this explicitly and excludes it from the macro average.
Use `results.ipynb` to inspect outputs; it does not train automatically.
See the [results guide](RESULTS.md) for the output directory layout and file
descriptions for all three commands.

For an initial pipeline check, `smoke_test_results/` contains one epoch on
39 real ECGs: the first three examples of each superclass from each of
folds 1, 9 and 10, deduplicated (12/14/13 records). This tiny,
outcome-selected sample is not representative; its metrics are **not a
valid performance estimate**. A full-data run writes separately to `results/`.

Cite Wagner et al., [PTB-XL 1.0.3](https://doi.org/10.13026/kfzx-aw45)
and the [original publication](https://doi.org/10.1038/s41597-020-0495-6).

## Synthetic denoising comparison

The recorded ECG is the **reference**, not a proven clean ECG. Independent
Gaussian noise (default standard deviation 0.1 mV) is added deterministically
per ECG. This tests removal of the added noise; it does not establish clinical
denoising or recovery of an unknown clean signal. Folds 1–8 / 9 / 10 are used
for training / neural checkpoint selection / testing, respectively. All
methods see the same noisy records. Only diagnostic-labelled ECGs are used,
matching the classification project.

```bash
OMP_NUM_THREADS=1 ../.venv/bin/python denoise.py --data-dir data/ptb-xl --device cpu
```

For each DWT band, separate Ridge, random forest, AdaBoost and XGBoost
regressors learn to predict clean coefficients from the noisy coefficient,
its immediate neighbours and lead index. The inverse DWT reconstructs the ECG.
Training samples at most 12,000 coefficient positions per band to keep tree
training practical. The raw-signal residual CNN predicts the complete
waveform directly; the wavelet CNN uses separate time-preserving branches and
inverse DWT. The latter follows the band-branch idea of the existing
`train.py` classifier but has a different reconstruction head and must be
trained separately; the classifier itself cannot reconstruct a waveform.
The neural models minimize MSE, with checkpoint selection based on
validation waveform loss for raw CNN and mean band loss for wavelet CNN.
The tree and linear baselines use fixed settings, not tuned on the test set.
These are illustrative baselines, not equally optimized models.

`results/denoising/` contains per-record and mean MSE, MAE, SNR improvement
(positive is better), an example waveform, learning histories, model files
and configuration including split IDs. All metrics are relative to the
recorded reference; the `noisy` row is the no-denoising baseline. `--help`
describes the tunable options. Per-record training noise is fixed across
epochs, and a single noise strength and random seed do not establish
robustness. Results depend on model capacity, preprocessing and signal
properties; inspect waveform morphology as well as average errors.
Open `denoising_results.ipynb` for a report using the latest full run, or
the subset smoke test if a full run is absent.

If only part of the download is present, `--available-only` explicitly
restricts all splits to available records; `--max-records-per-split N` further
selects a reproducible subset. These options produce **nonrepresentative
smoke tests**, not full-dataset performance estimates:

```bash
OMP_NUM_THREADS=1 ../.venv/bin/python denoise.py --available-only \
  --max-records-per-split 20 --epochs 2 --device cpu --output-dir results/denoising_smoke
```

The logistic regression request is a **separate classification** task: five
binary classifiers predict diagnostic superclasses from per-lead wavelet
summary features, with scaling fitted on training records only.

```bash
OMP_NUM_THREADS=1 ../.venv/bin/python classify_logistic.py
```

Its results are in `results/logistic_classification/`. Compare its AUC with
the existing classifier only when both use the same test records. Logistic
regression is not used to reconstruct continuous waveforms. The classifier
uses the recorded ECG, not the synthetically corrupted denoising input.

On macOS XGBoost requires an OpenMP runtime such as `libomp`; using
`OMP_NUM_THREADS=1` **before launching Python** avoids a crash observed when
XGBoost and PyTorch are loaded together. Run the tests with
`OMP_NUM_THREADS=1 ../.venv/bin/python -m pytest -q`.
