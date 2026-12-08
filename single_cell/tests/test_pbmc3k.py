import argparse
import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import csr_matrix

import pbmc3k
from pbmc3k import MARKERS, compare_models, marker_labels, model_candidates, parse_config_args


def test_cli_writes_separate_logs_for_success_and_failure(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["pbmc3k.py", "--output-dir", str(tmp_path)])
    monkeypatch.setattr(pbmc3k, "run", lambda *args: None)

    pbmc3k.main()
    logs = list((tmp_path / "logs").glob("pbmc3k-*.log"))
    assert len(logs) == 1
    assert "Completed pbmc3k" in logs[0].read_text()

    def fail(*args):
        raise ValueError("example failure")

    monkeypatch.setattr(pbmc3k, "run", fail)
    with pytest.raises(ValueError, match="example failure"):
        pbmc3k.main()
    logs_after_failure = set((tmp_path / "logs").glob("pbmc3k-*.log"))
    assert len(logs_after_failure) == 2
    failure_log = (logs_after_failure - set(logs)).pop().read_text()
    assert "Failed pbmc3k" in failure_log
    assert "ValueError: example failure" in failure_log


def test_config_defaults_resolve_paths_and_cli_overrides(tmp_path, monkeypatch):
    config_path = tmp_path / "settings.json"
    config_path.write_text(json.dumps({"data_dir": "configured_data"}))
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    monkeypatch.setattr(
        "sys.argv",
        ["pbmc3k.py", "--config", str(config_path), "--output-dir", "custom_results"],
    )

    args = parse_config_args(parser)

    assert args.data_dir == tmp_path / "configured_data"
    assert args.output_dir == Path("custom_results")


def test_marker_labels_exclude_ambiguous_and_competing_cells():
    genes = [gene for group in MARKERS.values() for gene in group]
    data = np.zeros((4, len(genes)))
    data[0, genes.index("CD3D")] = 4
    data[1, genes.index("MS4A1")] = 4
    data[1, genes.index("NKG7")] = 4
    data[2, genes.index("LYZ")] = 6
    data[3, genes.index("NKG7")] = 4
    adata = AnnData(csr_matrix(data), var=pd.DataFrame(index=genes))

    labels, scores = marker_labels(adata)

    assert labels.tolist() == ["T", "ambiguous", "myeloid", "NK"]
    assert scores.at[adata.obs_names[0], "T"] == 2


def test_marker_labels_reject_missing_marker_group():
    adata = AnnData(np.ones((1, 1)), var=pd.DataFrame(index=["CD3D"]))
    with pytest.raises(ValueError, match="No marker genes found for B"):
        marker_labels(adata)


def test_model_comparison_saves_only_held_out_predictions(tmp_path):
    rng = np.random.default_rng(42)
    labels = np.repeat(["T", "B", "NK"], 10)
    x = rng.uniform(0, 0.1, size=(len(labels), 6))
    for index in range(len(labels)):
        x[index, index // 10] += 3
    adata = AnnData(
        csr_matrix(x),
        obs=pd.DataFrame({"marker_label": labels}, index=[f"cell{i}" for i in range(30)]),
        var=pd.DataFrame(index=[f"gene{i}" for i in range(6)]),
    )

    comparison, metrics = compare_models(adata, tmp_path)

    predictions = pd.read_csv(tmp_path / "test_predictions.csv")
    assert set(comparison["model"]) == {
        "logistic_regression", "linear_svm", "random_forest",
        "xgboost", "adaboost", "knn", "neural_network", "dummy_baseline",
    }
    baseline = comparison.set_index("model").loc["dummy_baseline"]
    assert baseline["mean_cv_macro_f1"] < metrics["test_macro_f1"]
    assert baseline["mean_cv_accuracy"] == pytest.approx(0.25)
    assert metrics["test_cells"] == len(predictions) == 6
    date.fromisoformat(metrics["run_date"])
    assert set(predictions["marker_label"]) == {"T", "B", "NK"}
    assert metrics["test_macro_f1"] > 0.9
    assert (tmp_path / "selected_model.joblib").exists()
    assert set(metrics["test_roc_auc_one_vs_rest"]) == {"T", "B", "NK"}
    assert all(value > 0.9 for value in metrics["test_roc_auc_one_vs_rest"].values())
    assert (tmp_path / "learning_curve.png").exists()
    assert (tmp_path / "test_roc_auc.png").exists()


def test_dummy_baseline_predicts_training_majority_independent_of_features():
    features = csr_matrix([[1, 0], [1, 1], [0, 1], [0, 2]])
    labels = np.array(["T", "T", "T", "B"])
    model = model_candidates(2)["dummy_baseline"].fit(features, labels)

    assert model.predict(csr_matrix([[0, 10], [10, 0]])).tolist() == ["T", "T"]


@pytest.mark.parametrize("name", ["xgboost", "adaboost", "knn", "neural_network"])
def test_new_candidates_predict_string_labels_and_scores(name, tmp_path):
    features = csr_matrix(np.repeat(np.eye(3), 10, axis=0))
    labels = np.repeat(["T", "B", "NK"], 10)
    candidates = model_candidates(features.shape[1])
    assert candidates is not None
    model = candidates[name].fit(features, labels)

    assert set(model.predict(features)) == set(labels)
    assert model.predict_proba(features).shape == (len(labels), len(model.classes_))
    assert set(model.classes_) == set(labels)
    model_path = tmp_path / "model.joblib"
    joblib.dump(model, model_path)
    restored = joblib.load(model_path)
    np.testing.assert_array_equal(restored.predict(features), model.predict(features))
