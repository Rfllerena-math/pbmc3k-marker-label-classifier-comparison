"""Compare wavelet-band regressors and neural networks on synthetic ECG noise."""

import argparse
import json
import logging
import os
import sys
from datetime import date
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import pywt
import torch
import wfdb
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from torch import nn
from torch.utils.data import DataLoader, Dataset
from xgboost import XGBRegressor

from run_logging import log_run
from train import LEVEL, SEED, WAVELET, load_metadata, parse_config_args, wavelet_bands

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def select_splits(data_dir, available_only=False, limit=None):
    """Select patient-separated folds, optionally using an explicit available subset."""
    metadata = load_metadata(data_dir)
    if limit is not None and limit < 1:
        raise ValueError("Record limit must be positive")
    available = metadata.filename_lr.map(
        lambda name: (data_dir / f"{name}.hea").is_file()
        and (data_dir / f"{name}.dat").is_file()
    )
    if not available.all():
        if not available_only:
            raise FileNotFoundError(
                f"{(~available).sum()} records missing; download the full dataset or "
                "explicitly pass --available-only for a nonrepresentative experiment"
            )
        logging.warning("Excluding %d records with unavailable waveforms", (~available).sum())
        metadata = metadata[available]
    splits = {
        "train": metadata[metadata.strat_fold.between(1, 8)],
        "validation": metadata[metadata.strat_fold == 9],
        "test": metadata[metadata.strat_fold == 10],
    }
    if limit is not None:
        splits = {name: split.sample(n=min(limit, len(split)), random_state=SEED)
                  for name, split in splits.items()}
    if any(split.empty for split in splits.values()):
        raise ValueError("Each split needs at least one available diagnostic-labelled record")
    return splits


class NoisyECGs(Dataset):
    """Provide deterministic Gaussian-corrupted and recorded ECGs with their DWT bands."""

    def __init__(self, metadata, data_dir, noise_std):
        """Store the split and corruption strength in millivolts."""
        if noise_std <= 0 or not np.isfinite(noise_std):
            raise ValueError("Noise standard deviation must be finite and positive")
        self.metadata, self.data_dir, self.noise_std = metadata, data_dir, noise_std

    def __len__(self):
        """Return the number of records."""
        return len(self.metadata)

    def __getitem__(self, index):
        """Read a record and create repeatable per-record independent Gaussian noise."""
        row = self.metadata.iloc[index]
        record = wfdb.rdrecord(str(self.data_dir / row.filename_lr))
        if record.fs != 100:
            raise ValueError(f"Expected 100 Hz, got {record.fs} for ECG {row.name}")
        p_signal = getattr(record, "p_signal", None)
        if p_signal is None:
            raise ValueError(f"ECG {row.name} is a multi-record segment, not a single signal record")
        clean = np.asarray(p_signal, dtype=np.float32)
        clean_bands = wavelet_bands(clean)
        rng = np.random.default_rng(np.random.SeedSequence([SEED, int(row.name)]))
        noisy = clean + rng.normal(0, self.noise_std, clean.shape).astype(np.float32)
        return {
            "id": int(row.name),
            "clean": torch.from_numpy(clean.T.copy()),
            "noisy": torch.from_numpy(noisy.T.copy()),
            "clean_bands": [torch.from_numpy(b) for b in clean_bands],
            "noisy_bands": [torch.from_numpy(b) for b in wavelet_bands(noisy)],
        }


def reconstruct(bands):
    """Invert the DWT into the original 12-by-1000 ECG shape."""
    return np.asarray(pywt.waverec(bands, WAVELET, axis=-1)[..., :1000], dtype=np.float32)


def coefficient_features(band):
    """Use neighboring coefficients and the lead index to predict each coefficient."""
    padded = np.pad(band, ((0, 0), (1, 1)), mode="edge")
    lead = np.broadcast_to(np.arange(band.shape[0])[:, None], band.shape)
    return np.stack((padded[:, :-2], padded[:, 1:-1], padded[:, 2:], lead), axis=-1).reshape(-1, 4)


def fit_band_regressors(dataset, max_samples, estimators):
    """Fit an independent scalar coefficient regressor for each DWT band and method."""
    if sys.platform == "darwin" and os.environ.get("OMP_NUM_THREADS") != "1":
        raise RuntimeError(
            "On macOS, set OMP_NUM_THREADS=1 before starting Python to avoid "
            "an OpenMP crash when mixing PyTorch and XGBoost."
        )
    if max_samples < 12:
        raise ValueError("--max-band-samples must be at least 12")
    rng = np.random.default_rng(SEED)
    indices = rng.permutation(len(dataset))[:max(1, max_samples // 12)]
    per_record = min(16, max(1, max_samples // (len(indices) * 12)))
    features, targets = [[] for _ in range(LEVEL + 1)], [[] for _ in range(LEVEL + 1)]
    for index in indices:
        record = dataset[int(index)]
        for band_index, (noisy, clean) in enumerate(zip(record["noisy_bands"], record["clean_bands"])):
            noisy, clean = noisy.numpy(), clean.numpy()
            count = min(per_record, noisy.shape[1])
            positions = rng.choice(noisy.shape[1], count, replace=False)
            rows = (np.arange(12)[:, None] * noisy.shape[1] + positions).ravel()
            features[band_index].append(coefficient_features(noisy)[rows])
            targets[band_index].append(clean.reshape(-1)[rows])
    factories = {
        "ridge": lambda: Ridge(alpha=1.0),
        "random_forest": lambda: RandomForestRegressor(
            n_estimators=estimators, min_samples_leaf=2, n_jobs=-1, random_state=SEED),
        "adaboost": lambda: AdaBoostRegressor(n_estimators=estimators, random_state=SEED),
        "xgboost": lambda: XGBRegressor(
            n_estimators=estimators, max_depth=4, n_jobs=2, random_state=SEED),
    }
    models = {}
    for name, factory in factories.items():
        logging.info("Training four %s wavelet-band regressors", name)
        models[name] = []
        for x_parts, y_parts in zip(features, targets):
            model = factory()
            model.fit(np.concatenate(x_parts), np.concatenate(y_parts))
            models[name].append(model)
    return models


def predict_regressors(models, noisy_bands):
    """Predict all coefficients separately per band and invert the DWT."""
    bands = []
    for model, band in zip(models, noisy_bands):
        values = band.numpy()
        bands.append(model.predict(coefficient_features(values)).reshape(values.shape))
    return reconstruct(bands)


class RawDenoiser(nn.Module):
    """Predict a clean 12-lead signal directly with a small 1D residual CNN."""

    def __init__(self):
        """Initialize the convolutional residual correction."""
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(12, 32, 7, padding=3), nn.ReLU(),
                                 nn.Conv1d(32, 32, 5, padding=2), nn.ReLU(),
                                 nn.Conv1d(32, 12, 5, padding=2))

    def forward(self, noisy):
        """Add the learned correction to the noisy signal."""
        return noisy + self.net(noisy)


class WaveletDenoiser(nn.Module):
    """Use one convolutional correction branch per wavelet band."""

    def __init__(self):
        """Initialize separate time-preserving CNN branches."""
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Sequential(nn.Conv1d(12, 16, 5, padding=2), nn.ReLU(),
                          nn.Conv1d(16, 12, 5, padding=2))
            for _ in range(LEVEL + 1)
        )

    def forward(self, bands):
        """Predict each denoised band without changing its length."""
        return [band + branch(band) for branch, band in zip(self.branches, bands)]


def neural_epoch(model, loader, device, wavelet, optimizer=None):
    """Train or evaluate neural denoisers using only their corresponding split."""
    model.train(optimizer is not None)
    total = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            if optimizer is not None:
                optimizer.zero_grad()
            if wavelet:
                inputs = [b.to(device) for b in batch["noisy_bands"]]
                targets = [b.to(device) for b in batch["clean_bands"]]
                outputs = model(inputs)
                loss = torch.stack([nn.functional.mse_loss(a, b) for a, b in zip(outputs, targets)]).mean()
            else:
                outputs = model(batch["noisy"].to(device))
                loss = nn.functional.mse_loss(outputs, batch["clean"].to(device))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite neural loss")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total += loss.item() * len(batch["id"])
    return total / len(loader.dataset)


def fit_neural(train_data, val_data, epochs, batch_size, device):
    """Fit raw and wavelet CNNs, selecting each checkpoint on validation loss."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("Epochs and batch size must be positive")
    torch.manual_seed(SEED)
    loaders = [DataLoader(d, batch_size=batch_size, shuffle=(i == 0)) for i, d in
               enumerate((train_data, val_data))]
    result, histories = {}, []
    for name, wavelet, model in (("raw_cnn", False, RawDenoiser()),
                                  ("wavelet_cnn", True, WaveletDenoiser())):
        model = model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        best = float("inf")
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        for epoch in range(1, epochs + 1):
            train_loss = neural_epoch(model, loaders[0], device, wavelet, optimizer)
            val_loss = neural_epoch(model, loaders[1], device, wavelet)
            logging.info("%s epoch %d: train %.6f, validation %.6f",
                         name, epoch, train_loss, val_loss)
            histories.append({"model": name, "epoch": epoch, "train_loss": train_loss,
                              "validation_loss": val_loss})
            if val_loss < best:
                best = val_loss
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        model.load_state_dict(best_state)
        model.eval()
        result[name] = model
    return result, pd.DataFrame(histories)


def neural_predict(model, record, wavelet, device):
    """Reconstruct one ECG from a trained raw or wavelet CNN."""
    with torch.no_grad():
        if wavelet:
            inputs = [b.unsqueeze(0).to(device) for b in record["noisy_bands"]]
            bands = [b.squeeze(0).cpu().numpy() for b in model(inputs)]
            return reconstruct(bands)
        return model(record["noisy"].unsqueeze(0).to(device)).squeeze(0).cpu().numpy()


def record_metrics(clean, noisy, prediction):
    """Compute waveform error and per-record SNR improvement in decibels."""
    mse = float(np.mean((clean - prediction) ** 2))
    noise_mse = float(np.mean((clean - noisy) ** 2))
    if mse == 0 or noise_mse == 0:
        raise ValueError("SNR improvement is undefined for a perfect reconstruction or zero noise")
    return {"mse": mse, "mae": float(np.mean(np.abs(clean - prediction))),
            "snr_improvement_db": float(10 * np.log10(noise_mse / mse))}


def run(data_dir, output_dir, noise_std=0.1, epochs=5, batch_size=16,
        max_band_samples=12000, estimators=30, available_only=False, limit=None, device="cpu"):
    """Train all denoisers and compare their reconstructions on identical test ECGs."""
    if estimators < 1:
        raise ValueError("Number of estimators must be positive")
    splits = select_splits(data_dir, available_only, limit)
    datasets = {name: NoisyECGs(split, data_dir, noise_std) for name, split in splits.items()}
    output_dir.mkdir(parents=True, exist_ok=True)
    regressors = fit_band_regressors(datasets["train"], max_band_samples, estimators)
    neural, history = fit_neural(datasets["train"], datasets["validation"], epochs, batch_size, device)
    rows = []
    example = None
    for record in datasets["test"]:
        clean, noisy = record["clean"].numpy(), record["noisy"].numpy()
        predictions = {"noisy": noisy}
        predictions.update({name: predict_regressors(model, record["noisy_bands"])
                            for name, model in regressors.items()})
        predictions.update({name: neural_predict(model, record, name == "wavelet_cnn", device)
                            for name, model in neural.items()})
        for name, prediction in predictions.items():
            rows.append({"ecg_id": record["id"], "model": name,
                         **record_metrics(clean, noisy, prediction)})
        if example is None:
            example = (record["id"], clean, predictions)
    if example is None:
        raise ValueError("No test records available for reconstruction plotting")
    per_record = pd.DataFrame(rows)
    summary = per_record.groupby("model")[["mse", "mae", "snr_improvement_db"]].mean().sort_values("mse")
    per_record.to_csv(output_dir / "per_record_metrics.csv", index=False)
    summary.to_csv(output_dir / "comparison.csv")
    history.to_csv(output_dir / "neural_history.csv", index=False)
    joblib.dump(regressors, output_dir / "band_regressors.joblib")
    for name, model in neural.items():
        torch.save(model.state_dict(), output_dir / f"{name}.pt")
    config = {"run_date": date.today().isoformat(),
              "noise_std_mv": noise_std, "seed": SEED, "wavelet": WAVELET, "level": LEVEL,
              "split_sizes": {name: len(split) for name, split in splits.items()},
              "split_ids": {name: split.index.tolist() for name, split in splits.items()},
              "available_only": available_only, "record_limit_per_split": limit,
              "max_band_samples": max_band_samples, "estimators": estimators,
              "epochs": epochs, "batch_size": batch_size}
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(11, 5))
    sample_id, clean, predictions = example
    t = np.arange(1000) / 100
    ax.plot(t, clean[1], label="Recorded reference", linewidth=2)
    for name, signal in predictions.items():
        ax.plot(t, signal[1], label=name, alpha=0.7)
    ax.set(title=f"Test ECG {sample_id}, lead II (index 1)", xlabel="Time (s)", ylabel="mV")
    ax.legend(ncol=3, fontsize="small")
    fig.tight_layout()
    fig.savefig(output_dir / "reconstruction_example.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots()
    summary["snr_improvement_db"].plot.bar(ax=ax)
    ax.set(ylabel="Mean SNR improvement (dB)", title="Held-out denoising comparison")
    fig.tight_layout()
    fig.savefig(output_dir / "comparison.png", dpi=150)
    plt.close(fig)
    return summary


def main():
    """Parse denoising experiment settings and print held-out metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ptb-xl"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/denoising"))
    parser.add_argument("--noise-std", type=float, default=0.1, help="Gaussian noise std in mV")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-band-samples", type=int, default=12000)
    parser.add_argument("--estimators", type=int, default=30)
    parser.add_argument(
        "--available-only", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--max-records-per-split", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = parse_config_args(parser, "denoise")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    with log_run(args.output_dir, "denoise"):
        logging.info("Options: %s", vars(args))
        summary = run(args.data_dir, args.output_dir, args.noise_std, args.epochs, args.batch_size,
                      args.max_band_samples, args.estimators, args.available_only,
                      args.max_records_per_split, args.device)
        logging.info("Denoising comparison:\n%s", summary)
        print(summary)


if __name__ == "__main__":
    main()
