import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
import torch

import classify_logistic
import denoise
import train
from classify_logistic import run as classify
from denoise import NoisyECGs, reconstruct, record_metrics, run, select_splits
from test_train import make_dataset
from train import wavelet_bands


@pytest.mark.parametrize(
    ("module", "function_name", "result", "log_prefix"),
    [
        (train, "train", {"test_macro_roc_auc": 0.75}, "train"),
        (denoise, "run", pd.DataFrame({"mse": [0.1]}), "denoise"),
        (classify_logistic, "run", {"test_macro_roc_auc": 0.75}, "classify_logistic"),
    ],
)
def test_cli_writes_separate_logs_for_success_and_failure(
    tmp_path, monkeypatch, module, function_name, result, log_prefix
):
    monkeypatch.setattr("sys.argv", [f"{log_prefix}.py", "--output-dir", str(tmp_path)])
    monkeypatch.setattr(module, function_name, lambda *args: result)

    module.main()
    logs = list((tmp_path / "logs").glob(f"{log_prefix}-*.log"))
    assert len(logs) == 1
    assert f"Completed {log_prefix}" in logs[0].read_text()

    def fail(*args):
        raise ValueError("example failure")

    monkeypatch.setattr(module, function_name, fail)
    with pytest.raises(ValueError, match="example failure"):
        module.main()
    logs_after_failure = set((tmp_path / "logs").glob(f"{log_prefix}-*.log"))
    assert len(logs_after_failure) == 2
    failure_log = (logs_after_failure - set(logs)).pop().read_text()
    assert f"Failed {log_prefix}" in failure_log
    assert "ValueError: example failure" in failure_log


def test_wavelet_roundtrip_and_noise_is_repeatable(tmp_path):
    make_dataset(tmp_path)
    split = select_splits(tmp_path)["test"]
    dataset = NoisyECGs(split, tmp_path, 0.1)
    first, second = dataset[0], dataset[0]
    np.testing.assert_array_equal(first["noisy"], second["noisy"])
    clean = first["clean"].numpy()
    np.testing.assert_allclose(reconstruct(wavelet_bands(clean.T)), clean, atol=1e-6)
    metrics = record_metrics(clean, first["noisy"].numpy(), first["noisy"].numpy())
    assert metrics["snr_improvement_db"] == pytest.approx(0)


def test_missing_records_require_explicit_subset(tmp_path):
    make_dataset(tmp_path)
    (tmp_path / "record_100.dat").unlink()
    with pytest.raises(FileNotFoundError, match="missing"):
        select_splits(tmp_path)
    assert len(select_splits(tmp_path, available_only=True)["train"]) == 5


def test_denoising_comparison_and_logistic_baseline(tmp_path):
    make_dataset(tmp_path)
    output = tmp_path / "denoising"
    summary = run(tmp_path, output, epochs=1, batch_size=3, max_band_samples=72, estimators=2)
    assert set(summary.index) == {
        "noisy", "ridge", "random_forest", "adaboost", "xgboost", "raw_cnn", "wavelet_cnn"
    }
    per_record = pd.read_csv(output / "per_record_metrics.csv")
    assert len(per_record) == 7 * 6
    assert all(per_record.groupby("model").ecg_id.nunique() == 6)
    assert (output / "reconstruction_example.png").exists()
    denoising_config = json.loads((output / "config.json").read_text())
    assert denoising_config["split_sizes"]["test"] == 6
    date.fromisoformat(denoising_config["run_date"])
    assert torch.load(output / "wavelet_cnn.pt", weights_only=True)
    metrics = classify(tmp_path, tmp_path / "classification")
    assert metrics["split_sizes"]["test"] == 6
    date.fromisoformat(metrics["run_date"])
    assert metrics["test_macro_roc_auc"] is not None
    assert (tmp_path / "classification" / "models.joblib").exists()
