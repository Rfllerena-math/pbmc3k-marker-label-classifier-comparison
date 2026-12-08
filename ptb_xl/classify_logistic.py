"""Fit a separate multilabel logistic regression diagnosis baseline."""

import argparse
import json
import logging
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import wfdb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from denoise import select_splits
from run_logging import log_run
from train import CLASSES, SEED, evaluate_auc, parse_config_args, wavelet_bands


def band_features(signal):
    """Summarize each lead and wavelet band for the logistic classifiers."""
    bands = wavelet_bands(signal)
    return np.concatenate([
        np.concatenate([band.mean(axis=1), band.std(axis=1), np.abs(band).mean(axis=1)])
        for band in bands
    ])


def read_split(split, data_dir):
    """Read recorded ECGs and compute fixed, label-independent band features."""
    feature_rows = []
    for row in split.itertuples():
        record = wfdb.rdrecord(str(data_dir / row.filename_lr))
        if record.fs != 100:
            raise ValueError(f"Expected 100 Hz, got {record.fs} for ECG {row.Index}")
        signal = getattr(record, "p_signal", None)
        if signal is None:
            raise ValueError(f"Expected a single-segment ECG record for {row.Index}")
        feature_rows.append(band_features(signal))
    return np.asarray(feature_rows), split[list(CLASSES)].to_numpy(dtype=int)


def run(data_dir, output_dir, available_only=False, limit=None):
    """Fit five training-only logistic models and report test ROC-AUC."""
    splits = select_splits(data_dir, available_only, limit)
    train_features, train_targets = read_split(splits["train"], data_dir)
    test_features, test_targets = read_split(splits["test"], data_dir)
    models, probabilities = {}, []
    for i, label in enumerate(CLASSES):
        if np.unique(train_targets[:, i]).size != 2:
            raise ValueError(f"Training split needs positive and negative examples for {label}")
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED))
        model.fit(train_features, train_targets[:, i])
        models[label] = model
        probabilities.append(model.predict_proba(test_features)[:, 1])
    probabilities = np.column_stack(probabilities)
    per_class, macro_auc = evaluate_auc(test_targets, probabilities)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"run_date": date.today().isoformat(),
               "model": "wavelet_summary_logistic_regression",
               "split_sizes": {name: len(split) for name, split in splits.items()},
               "available_only": available_only, "record_limit_per_split": limit,
               "test_macro_roc_auc": macro_auc, "test_per_class": per_class}
    (output_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    predictions = pd.DataFrame({"ecg_id": splits["test"].index})
    for i, label in enumerate(CLASSES):
        predictions[f"true_{label}"] = test_targets[:, i]
        predictions[f"prob_{label}"] = probabilities[:, i]
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    joblib.dump(models, output_dir / "models.joblib")
    return metrics


def main():
    """Parse options for the separate classification baseline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ptb-xl"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/logistic_classification"))
    parser.add_argument(
        "--available-only", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--max-records-per-split", type=int)
    args = parse_config_args(parser, "classify_logistic")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    with log_run(args.output_dir, "classify_logistic"):
        logging.info("Options: %s", vars(args))
        metrics = run(args.data_dir, args.output_dir, args.available_only,
                      args.max_records_per_split)
        logging.info("Test macro ROC-AUC: %s", metrics["test_macro_roc_auc"])
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
