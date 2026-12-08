"""Train a wavelet-band CNN on PTB-XL diagnostic superclasses."""

import argparse
import ast
import json
import logging
import random
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pywt
import torch
import wfdb
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from torch import nn
from torch.utils.data import DataLoader, Dataset

from run_logging import log_run


CLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
WAVELET = "db4"
LEVEL = 3
SEED = 42


def parse_config_args(parser, section):
    """Apply one section of the project JSON config before CLI overrides."""
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.json")
    )
    initial_args, _ = parser.parse_known_args()
    config_path = initial_args.config.resolve()
    config = json.loads(config_path.read_text())
    if not isinstance(config, dict) or not isinstance(config.get(section), dict):
        raise ValueError(f"Expected a JSON object section named {section!r} in {config_path}")
    settings = config[section]
    allowed = {action.dest for action in parser._actions} - {"help", "config"}
    unknown = set(settings) - allowed
    if unknown:
        raise ValueError(f"Unknown {section} config option(s): {', '.join(sorted(unknown))}")
    for key in ("data_dir", "output_dir"):
        if key in settings:
            path = Path(settings[key])
            settings[key] = path if path.is_absolute() else config_path.parent / path
    parser.set_defaults(**settings)
    return parser.parse_args()


def load_metadata(data_dir):
    """Map diagnostic SCP statements to multilabel targets and check patient folds."""
    database = pd.read_csv(data_dir / "ptbxl_database.csv", index_col="ecg_id")
    statements = pd.read_csv(data_dir / "scp_statements.csv", index_col=0)
    diagnostic = statements[statements["diagnostic"] == 1]["diagnostic_class"].dropna()
    targets = []
    for raw in database["scp_codes"]:
        codes = ast.literal_eval(raw)
        if not isinstance(codes, dict):
            raise ValueError(f"SCP codes must be a dictionary: {raw!r}")
        mapped = {diagnostic[code] for code in codes if code in diagnostic.index}
        targets.append([int(name in mapped) for name in CLASSES])
    target_frame = pd.DataFrame(targets, index=database.index, columns=CLASSES)
    database = database.join(target_frame)
    database = database.loc[database[list(CLASSES)].sum(axis=1) > 0].copy()
    if not database["strat_fold"].isin(range(1, 11)).all():
        raise ValueError("Invalid or missing recommended fold")
    if (database.groupby("patient_id")["strat_fold"].nunique() > 1).any():
        raise ValueError("A patient appears in more than one fold")
    if database["patient_id"].isna().any():
        raise ValueError("Missing patient IDs")
    return database


def wavelet_bands(signal):
    """Return fixed db4 DWT bands as channels-by-time arrays for 12 ECG leads."""
    if signal.shape != (1000, 12) or not np.isfinite(signal).all():
        raise ValueError(f"Expected finite 1000x12 waveform, got {signal.shape}")
    return [
        np.asarray(band, dtype=np.float32)
        for band in pywt.wavedec(signal.T, WAVELET, level=LEVEL, axis=-1)
    ]


class ECGDataset(Dataset):
    """Load one 100 Hz ECG and its five superclass labels on demand."""

    def __init__(self, metadata, data_dir):
        """Store the selected split and dataset root."""
        self.metadata = metadata
        self.data_dir = data_dir

    def __len__(self):
        """Return the number of ECGs in the split."""
        return len(self.metadata)

    def __getitem__(self, index):
        """Load a WFDB waveform and compute its four wavelet bands."""
        row = self.metadata.iloc[index]
        path = self.data_dir / row["filename_lr"]
        record = wfdb.rdrecord(str(path))
        if record.fs != 100:
            raise ValueError(f"Expected 100 Hz in {path}, got {record.fs}")
        bands = [torch.from_numpy(band) for band in wavelet_bands(record.p_signal)]
        target = torch.tensor(row[list(CLASSES)].to_numpy(dtype=np.float32))
        return bands, target


class WaveletCNN(nn.Module):
    """Learn a CNN embedding per DWT band and jointly predict five logits."""

    def __init__(self):
        """Create four separate 12-lead convolutional branches and a head."""
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(12, 16, kernel_size=7, padding=3),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(16, 32, kernel_size=5, padding=2),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
            )
            for _ in range(LEVEL + 1)
        )
        self.head = nn.Linear(32 * (LEVEL + 1), len(CLASSES))

    def forward(self, bands):
        """Concatenate per-band features and return unnormalized class logits."""
        if len(bands) != len(self.branches):
            raise ValueError(f"Expected {len(self.branches)} wavelet bands")
        return self.head(torch.cat([branch(band) for branch, band in zip(self.branches, bands)], dim=1))


def epoch(model, loader, device, optimizer=None):
    """Run one training or evaluation epoch and return loss and probabilities."""
    training = optimizer is not None
    model.train(training)
    criterion = nn.BCEWithLogitsLoss()
    total, targets, probabilities = 0.0, [], []
    with torch.set_grad_enabled(training):
        for bands, target in loader:
            bands = [band.to(device) for band in bands]
            target = target.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(bands)
            loss = criterion(logits, target)
            if training:
                loss.backward()
                optimizer.step()
            total += loss.item() * len(target)
            targets.append(target.detach().cpu().numpy())
            probabilities.append(torch.sigmoid(logits).detach().cpu().numpy())
    return total / len(loader.dataset), np.concatenate(targets), np.concatenate(probabilities)


def evaluate_auc(targets, probabilities):
    """Compute per-class ROC-AUC and average precision where both outcomes exist."""
    metrics = {}
    for i, label in enumerate(CLASSES):
        y = targets[:, i]
        if np.unique(y).size < 2:
            logging.warning("AUC undefined for %s: only one outcome present", label)
            metrics[label] = {"roc_auc": None, "average_precision": None}
        else:
            metrics[label] = {
                "roc_auc": float(roc_auc_score(y, probabilities[:, i])),
                "average_precision": float(average_precision_score(y, probabilities[:, i])),
            }
    valid = [item["roc_auc"] for item in metrics.values() if item["roc_auc"] is not None]
    return metrics, float(np.mean(valid)) if valid else None


def save_plots(history, targets, probabilities, output_dir):
    """Plot train/validation loss, learning rate, validation AUC and test ROC."""
    history = pd.DataFrame(history)
    history.to_csv(output_dir / "history.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(history["epoch"], history["train_loss"], label="Train")
    axes[0].plot(history["epoch"], history["val_loss"], label="Validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Binary cross-entropy")
    axes[0].legend()
    axes[1].plot(history["epoch"], history["learning_rate"])
    axes[1].set(title="Learning rate used", xlabel="Epoch", ylabel="Learning rate")
    axes[2].plot(history["epoch"], history["val_macro_auc"])
    axes[2].set(title="Validation macro ROC-AUC", xlabel="Epoch", ylabel="AUC")
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots()
    for i, label in enumerate(CLASSES):
        if np.unique(targets[:, i]).size < 2:
            continue
        fpr, tpr, _ = roc_curve(targets[:, i], probabilities[:, i])
        score = roc_auc_score(targets[:, i], probabilities[:, i])
        ax.plot(fpr, tpr, label=f"{label} (AUC = {score:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(title="Held-out test ROC", xlabel="False positive rate", ylabel="True positive rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "test_roc_auc.png", dpi=150)
    plt.close(fig)


def train(data_dir, output_dir, epochs, batch_size, learning_rate, device):
    """Train with folds 1–8, select on fold 9, and evaluate once on fold 10."""
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("Epochs, batch size and learning rate must be positive")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    metadata = load_metadata(data_dir)
    splits = {
        "train": metadata[metadata.strat_fold.between(1, 8)],
        "validation": metadata[metadata.strat_fold == 9],
        "test": metadata[metadata.strat_fold == 10],
    }
    for name, split in splits.items():
        if split.empty:
            raise ValueError(f"No diagnostic-labelled records in {name} split")
        for filename in split.filename_lr:
            path = data_dir / filename
            for suffix in (".hea", ".dat"):
                if not Path(str(path) + suffix).is_file():
                    raise FileNotFoundError(f"Missing PTB-XL waveform file: {path}{suffix}")
    output_dir.mkdir(parents=True, exist_ok=True)
    loaders = {
        name: DataLoader(ECGDataset(split, data_dir), batch_size=batch_size, shuffle=name == "train")
        for name, split in splits.items()
    }
    model = WaveletCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2)
    checkpoint = output_dir / "best_model.pt"
    best_loss = float("inf")
    history = []
    for number in range(1, epochs + 1):
        current_learning_rate = optimizer.param_groups[0]["lr"]
        train_loss, _, _ = epoch(model, loaders["train"], device, optimizer)
        validation_loss, validation_targets, validation_probabilities = epoch(
            model, loaders["validation"], device
        )
        _, validation_auc = evaluate_auc(
            validation_targets, validation_probabilities
        )
        if not np.isfinite(train_loss) or not np.isfinite(validation_loss):
            raise ValueError("Non-finite training or validation loss")
        history.append({
            "epoch": number,
            "train_loss": train_loss,
            "val_loss": validation_loss,
            "learning_rate": current_learning_rate,
            "val_macro_auc": validation_auc,
        })
        logging.info("Epoch %d: train %.4f, validation %.4f, validation AUC %s",
                     number, train_loss, validation_loss, validation_auc)
        if validation_loss < best_loss:
            best_loss = validation_loss
            torch.save({"model_state": model.state_dict(), "classes": CLASSES,
                        "wavelet": WAVELET, "level": LEVEL, "epoch": number}, checkpoint)
        scheduler.step(validation_loss)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["model_state"])
    test_loss, test_y, test_prob = epoch(model, loaders["test"], device)
    per_class, macro_auc = evaluate_auc(test_y, test_prob)
    metrics = {
        "run_date": date.today().isoformat(),
        "split_sizes": {name: len(split) for name, split in splits.items()},
        "best_validation_loss": best_loss, "test_loss": test_loss,
        "test_macro_roc_auc": macro_auc, "test_per_class": per_class,
    }
    (output_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    predictions = pd.DataFrame({"ecg_id": splits["test"].index})
    for i, label in enumerate(CLASSES):
        predictions[f"true_{label}"] = test_y[:, i].astype(int)
        predictions[f"prob_{label}"] = test_prob[:, i]
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    save_plots(history, test_y, test_prob, output_dir)
    return metrics


def main():
    """Parse training options and report held-out results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ptb-xl"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = parse_config_args(parser, "train")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    with log_run(args.output_dir, "train"):
        logging.info("Options: %s", vars(args))
        metrics = train(args.data_dir, args.output_dir, args.epochs, args.batch_size,
                        args.learning_rate, torch.device(args.device))
        logging.info("Test macro ROC-AUC: %s", metrics["test_macro_roc_auc"])
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
