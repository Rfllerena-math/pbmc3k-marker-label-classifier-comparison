"""Explore PBMC 3k and compare classifiers for marker-derived labels."""

import argparse
import json
import logging
from datetime import date
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    classification_report,
    f1_score,
    roc_curve,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    learning_curve,
    train_test_split,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from run_logging import log_run


MARKERS = {
    "T": ("CD3D", "CD3E"),
    "B": ("MS4A1", "CD79A"),
    "NK": ("NKG7", "GNLY"),
    "myeloid": ("CD14", "LYZ", "S100A8"),
    "dendritic": ("FCER1A", "CD1C"),
    "platelet": ("PPBP", "PF4"),
}
TARGET_LABELS = ("T", "B", "NK")
SEED = 42


def parse_config_args(parser):
    """Apply project JSON defaults before command-line overrides."""
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.json")
    )
    initial_args, _ = parser.parse_known_args()
    config_path = initial_args.config.resolve()
    config = json.loads(config_path.read_text())
    if not isinstance(config, dict):
        raise ValueError(f"Expected a JSON object in {config_path}")
    allowed = {action.dest for action in parser._actions} - {"help", "config"}
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"Unknown config option(s): {', '.join(sorted(unknown))}")
    for key in ("data_dir", "output_dir"):
        if key in config:
            path = Path(config[key])
            config[key] = path if path.is_absolute() else config_path.parent / path
    parser.set_defaults(**config)
    return parser.parse_args()


def marker_labels(adata):
    """Assign a label only when a marker group has a clear lead."""
    scores = {}
    for label, genes in MARKERS.items():
        present = [gene for gene in genes if gene in adata.var_names]
        missing = sorted(set(genes) - set(present))
        if missing:
            logging.warning("%s markers missing from data: %s", label, ", ".join(missing))
        if not present:
            raise ValueError(f"No marker genes found for {label}")
        values = adata[:, present].X
        scores[label] = np.asarray(values.mean(axis=1)).ravel()

    score_frame = pd.DataFrame(scores, index=adata.obs_names)
    values = score_frame.to_numpy()
    order = np.argsort(values, axis=1)
    winner = order[:, -1]
    best = values[np.arange(len(values)), winner]
    runner_up = values[np.arange(len(values)), order[:, -2]]
    confident = (best >= 0.5) & (best >= 1.5 * runner_up)
    labels = np.where(confident, score_frame.columns.to_numpy()[winner], "ambiguous")
    return pd.Series(labels, index=adata.obs_names, name="marker_label"), score_frame


def model_candidates(n_genes):
    """Create feature-selected, scaled classification pipelines."""
    k = min(1000, n_genes)
    classifiers = {
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=SEED),
        "linear_svm": LinearSVC(max_iter=5000, random_state=SEED),
        "random_forest": RandomForestClassifier(
            n_estimators=150, random_state=SEED, n_jobs=-1
        ),
        "xgboost": OneVsRestClassifier(
            XGBClassifier(
                n_estimators=50,
                max_depth=3,
                n_jobs=1,
                random_state=SEED,
                eval_metric="logloss",
            )
        ),
        "adaboost": AdaBoostClassifier(n_estimators=50, random_state=SEED),
        "knn": KNeighborsClassifier(n_neighbors=3),
        "neural_network": MLPClassifier(
            hidden_layer_sizes=(32,), max_iter=300, tol=0.001, random_state=SEED
        ),
        "dummy_baseline": DummyClassifier(strategy="most_frequent"),
    }
    return {
        name: Pipeline(
            [
                ("select", SelectKBest(chi2, k=k)),
                ("scale", StandardScaler(with_mean=False)),
                ("classifier", classifier),
            ]
        )
        for name, classifier in classifiers.items()
    }


def plot_learning_and_roc(model, x_train, y_train, x_test, y_test, cv, output_dir):
    """Plot selected model's CV learning curve and held-out one-vs-rest ROC."""
    sizes, train_scores, validation_scores, _, _ = learning_curve(
        model, x_train, y_train, cv=cv, scoring="f1_macro",
        train_sizes=[0.5, 0.75, 1.0], shuffle=True, random_state=SEED,
        error_score="raise", return_times=True,
    )
    fig, ax = plt.subplots()
    ax.plot(sizes, train_scores.mean(axis=1), marker="o", label="Training")
    ax.plot(sizes, validation_scores.mean(axis=1), marker="o", label="Validation")
    ax.set(xlabel="Training cells per fold", ylabel="Macro F1", title="Learning curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "learning_curve.png", dpi=150)
    plt.close(fig)

    scores = (model.predict_proba(x_test) if hasattr(model, "predict_proba")
              else model.decision_function(x_test))
    fig, ax = plt.subplots()
    aucs = {}
    for column, label in enumerate(model.classes_):
        fpr, tpr, _ = roc_curve(y_test == label, scores[:, column])
        aucs[label] = float(auc(fpr, tpr))
        ax.plot(fpr, tpr, label=f"{label} (AUC = {aucs[label]:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="Held-out one-vs-rest ROC")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "test_roc_auc.png", dpi=150)
    plt.close(fig)
    return aucs


def compare_models(adata, output_dir):
    """Select by training CV macro F1 and evaluate once on held-out cells."""
    labelled = adata[adata.obs["marker_label"].isin(TARGET_LABELS)]
    features = labelled.X
    cell_labels = labelled.obs["marker_label"].astype(str).to_numpy()
    counts = pd.Series(cell_labels).value_counts()
    if set(counts.index) != set(TARGET_LABELS) or counts.min() < 5:
        raise ValueError(
            "Need at least five marker-labelled cells in each of T, B, and NK; "
            f"found {counts.to_dict()}"
        )
    train_indices, test_indices = train_test_split(
        np.arange(len(cell_labels)),
        test_size=0.2,
        stratify=cell_labels,
        random_state=SEED,
    )
    train_counts = pd.Series(cell_labels[train_indices]).value_counts()
    folds = min(3, int(train_counts.min()))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    candidates = model_candidates(adata.n_vars)
    rows = []
    for name, model in candidates.items():
        logging.info("Cross-validating %s", name)
        result = cross_validate(
            model,
            features[train_indices],
            cell_labels[train_indices],
            cv=cv,
            scoring={"macro_f1": "f1_macro", "accuracy": "accuracy"},
            error_score="raise",
        )
        rows.append(
            {
                "model": name,
                "mean_cv_macro_f1": result["test_macro_f1"].mean(),
                "std_cv_macro_f1": result["test_macro_f1"].std(),
                "mean_cv_accuracy": result["test_accuracy"].mean(),
            }
        )
    comparison = pd.DataFrame(rows).sort_values(
        "mean_cv_macro_f1", ascending=False, kind="stable"
    )
    comparison.to_csv(output_dir / "model_comparison.csv", index=False)
    best_name = comparison.iloc[0]["model"]
    best_model = candidates[best_name].fit(
        features[train_indices], cell_labels[train_indices]
    )
    predictions = best_model.predict(features[test_indices])
    aucs = plot_learning_and_roc(
        best_model,
        features[train_indices],
        cell_labels[train_indices],
        features[test_indices],
        cell_labels[test_indices],
        cv,
        output_dir,
    )
    report = classification_report(
        cell_labels[test_indices],
        predictions,
        labels=list(TARGET_LABELS),
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "run_date": date.today().isoformat(),
        "selected_model": best_name,
        "selection_metric": "training cross-validation mean macro F1",
        "cross_validation_folds": folds,
        "train_cells": len(train_indices),
        "test_cells": len(test_indices),
        "test_roc_auc_one_vs_rest": aucs,
        "test_macro_f1": f1_score(
            cell_labels[test_indices],
            predictions,
            labels=list(TARGET_LABELS),
            average="macro",
        ),
        "classification_report": report,
    }
    (output_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    pd.DataFrame(
        {
            "cell": labelled.obs_names[test_indices],
            "marker_label": cell_labels[test_indices],
            "predicted_label": predictions,
        }
    ).to_csv(output_dir / "test_predictions.csv", index=False)
    ConfusionMatrixDisplay.from_predictions(
        cell_labels[test_indices],
        predictions,
        labels=list(TARGET_LABELS),
        cmap="Blues",
    )
    plt.tight_layout()
    plt.savefig(output_dir / "test_confusion_matrix.png", dpi=150)
    plt.close()
    joblib.dump(
        {"model": best_model, "gene_names": adata.var_names.tolist()},
        output_dir / "selected_model.joblib",
    )
    return comparison, metrics


def run(data_dir, output_dir):
    """Run QC, marker annotation, exploratory clustering and model evaluation."""
    data_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    sc.settings.datasetdir = data_dir
    logging.info("Loading PBMC 3k")
    adata = sc.datasets.pbmc3k()
    adata.var_names_make_unique()
    adata.var["mt"] = adata.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, inplace=True)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    for ax, column in zip(
        axes, ("n_genes_by_counts", "total_counts", "pct_counts_mt")
    ):
        ax.hist(adata.obs[column], bins=50)
        ax.set_title(column)
    fig.tight_layout()
    fig.savefig(output_dir / "qc_before_filtering.png", dpi=150)
    plt.close(fig)

    sc.pp.filter_cells(adata, min_genes=200)
    adata = adata[
        (adata.obs["n_genes_by_counts"] < 2500) & (adata.obs["pct_counts_mt"] < 5)
    ].copy()
    sc.pp.filter_genes(adata, min_cells=3)
    if adata.n_obs < 50 or adata.n_vars < 51:
        raise ValueError(f"Too little data after QC: {adata.shape}")
    logging.info("After QC: %d cells, %d genes", adata.n_obs, adata.n_vars)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    labels, scores = marker_labels(adata)
    adata.obs["marker_label"] = labels

    # Clustering is exploratory and never feeds the classifier.
    sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat")
    embedding = adata[:, adata.var["highly_variable"]].copy()
    sc.pp.scale(embedding, max_value=10)
    sc.tl.pca(embedding, n_comps=30, svd_solver="arpack", random_state=SEED)
    sc.pp.neighbors(embedding, n_neighbors=10, n_pcs=30, random_state=SEED)
    sc.tl.leiden(embedding, flavor="igraph", n_iterations=2, random_state=SEED)
    sc.tl.umap(embedding, random_state=SEED)
    adata.obs["leiden"] = embedding.obs["leiden"]
    adata.obsm["X_umap"] = embedding.obsm["X_umap"]
    annotation_columns = [
        "n_genes_by_counts", "total_counts", "pct_counts_mt", "leiden", "marker_label"
    ]
    annotations = pd.DataFrame(
        {column: np.asarray(adata.obs[column]) for column in annotation_columns},
        index=adata.obs_names,
    ).join(scores.add_prefix("score_"))
    annotations.index.name = "cell"
    annotations.to_csv(output_dir / "cell_annotations.csv")
    for color in ("leiden", "marker_label"):
        sc.pl.umap(adata, color=color, show=False)
        fig = plt.gcf()
        fig.savefig(output_dir / f"umap_{color}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    logging.info("Marker labels: %s", labels.value_counts().to_dict())
    comparison, metrics = compare_models(adata, output_dir)
    logging.info("Selected %s; held-out macro F1: %.3f",
                 metrics["selected_model"], metrics["test_macro_f1"])
    print(comparison.to_string(index=False))
    print(f"\nSelected: {metrics['selected_model']}")
    print(f"Held-out macro F1: {metrics['test_macro_f1']:.3f}")
    print(f"Results: {output_dir}")


def main():
    """Parse paths and run the PBMC analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parse_config_args(parser)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    with log_run(args.output_dir, "pbmc3k"):
        logging.info("Options: %s", vars(args))
        run(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
