import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import wfdb

from train import (
    CLASSES,
    WaveletCNN,
    evaluate_auc,
    load_metadata,
    parse_config_args,
    train,
    wavelet_bands,
)


def test_config_defaults_resolve_paths_and_cli_overrides(tmp_path, monkeypatch):
    config_path = tmp_path / "settings.json"
    config_path.write_text(json.dumps({
        "train": {"data_dir": "configured_data", "epochs": 3}
    }))
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/ptb-xl"))
    parser.add_argument("--epochs", type=int, default=10)
    monkeypatch.setattr(
        "sys.argv",
        ["train.py", "--config", str(config_path), "--epochs", "4"],
    )

    args = parse_config_args(parser, "train")

    assert args.data_dir == tmp_path / "configured_data"
    assert args.epochs == 4


def test_wavelet_branches_and_gradients():
    signal = np.random.default_rng(42).normal(size=(1000, 12))
    bands = wavelet_bands(signal)
    assert len(bands) == 4
    model = WaveletCNN()
    result = model([torch.from_numpy(band).unsqueeze(0) for band in bands])
    assert result.shape == (1, 5)
    result.sum().backward()
    assert all(next(branch.parameters()).grad is not None for branch in model.branches)
    with pytest.raises(ValueError, match="1000x12"):
        wavelet_bands(np.zeros((999, 12)))


def make_dataset(path):
    """Build a tiny WFDB fixture with multiple labels and patient-safe folds."""
    rows = []
    rng = np.random.default_rng(42)
    for fold in (1, 9, 10):
        for i in range(6):
            number = fold * 100 + i
            name = f"record_{number}"
            signal = rng.normal(0, 0.1, size=(1000, 12))
            wfdb.wrsamp(name, fs=100, units=["mV"] * 12,
                        sig_name=[f"lead{x}" for x in range(12)],
                        p_signal=signal, fmt=["16"] * 12, write_dir=str(path))
            codes = {CLASSES[i % 5]: 100}
            if i == 0:
                codes["MI"] = 0
            rows.append({"ecg_id": number, "patient_id": number, "strat_fold": fold,
                         "filename_lr": name, "scp_codes": str(codes)})
    pd.DataFrame(rows).to_csv(path / "ptbxl_database.csv", index=False)
    pd.DataFrame({"diagnostic": [1] * 5, "diagnostic_class": CLASSES},
                 index=CLASSES).to_csv(path / "scp_statements.csv")


def test_end_to_end_and_multilabel_mapping(tmp_path):
    make_dataset(tmp_path)
    metadata = load_metadata(tmp_path)
    assert list(metadata.loc[100, ["NORM", "MI"]]) == [1, 1]
    metrics = train(tmp_path, tmp_path / "output", 1, 3, 0.001, torch.device("cpu"))
    predictions = pd.read_csv(tmp_path / "output" / "test_predictions.csv")
    assert metrics["split_sizes"] == {"train": 6, "validation": 6, "test": 6}
    date.fromisoformat(metrics["run_date"])
    assert len(predictions) == 6
    assert set(predictions.ecg_id) == set(metadata[metadata.strat_fold == 10].index)
    assert json.loads((tmp_path / "output" / "test_metrics.json").read_text()) == metrics
    assert (tmp_path / "output" / "training_curves.png").exists()
    assert (tmp_path / "output" / "test_roc_auc.png").exists()


def test_undefined_auc_is_explicit():
    metrics, average = evaluate_auc(np.zeros((3, 5)), np.zeros((3, 5)))
    assert average is None
    assert all(item["roc_auc"] is None for item in metrics.values())


def test_reject_patient_across_folds(tmp_path):
    make_dataset(tmp_path)
    path = tmp_path / "ptbxl_database.csv"
    metadata = pd.read_csv(path)
    metadata.loc[6, "patient_id"] = metadata.loc[0, "patient_id"]
    metadata.to_csv(path, index=False)
    with pytest.raises(ValueError, match="patient appears"):
        load_metadata(tmp_path)
