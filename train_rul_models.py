"""Train and compare 30-cycle-window RUL models on CMAPSS FD001.

Run after `prepare_cmapss.py` with dependencies from requirements-cmapss.txt.
"""
from pathlib import Path
import json
import random
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ModuleNotFoundError:
    torch = None
    nn = None
    DataLoader = TensorDataset = None
    TORCH_AVAILABLE = False


ROOT = Path(__file__).resolve().parent / "Dataset(CMAPSS)" / "prepared"
WINDOW = 30
CAP = 125
SEED = 42
SENSORS = [f"sensor_{i:02d}" for i in range(1, 22)]
INPUTS = ["setting_1", "setting_2", "setting_3", *SENSORS]


def windowed(df: pd.DataFrame, stride: int = 1):
    """Return windows ending at selected rows; each window stays within engine."""
    X, y, groups, ends = [], [], [], []
    for unit, engine in df.sort_values(["unit", "cycle"]).groupby("unit", sort=True):
        arr = engine[INPUTS].to_numpy(dtype=np.float32)
        targets = engine["rul"].to_numpy(dtype=np.float32)
        cycles = engine["cycle"].to_numpy(dtype=np.int32)
        for end in range(WINDOW - 1, len(engine), stride):
            X.append(arr[end - WINDOW + 1:end + 1])
            y.append(targets[end])
            groups.append(unit)
            ends.append(cycles[end])
    return np.asarray(X, dtype=np.float32), np.asarray(y), np.asarray(groups), np.asarray(ends)


def window_stats(X):
    """Compact tabular features from each 30 x 24 window."""
    n, t, f = X.shape
    x = np.arange(t, dtype=np.float32)
    xc = x - x.mean()
    denom = float(np.sum(xc * xc))
    slope = np.einsum("ntf,t->nf", X, xc) / denom
    return np.concatenate([
        X[:, -1, :], X.mean(axis=1), X.std(axis=1), slope,
        X[:, -1, :] - X[:, 0, :],
    ], axis=1)


if TORCH_AVAILABLE:
    class CNN(nn.Module):
        def __init__(self, channels: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(channels, 32, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(64, 64, kernel_size=3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
                nn.Flatten(), nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.15), nn.Linear(32, 1),
            )

        def forward(self, x):
            return self.net(x).squeeze(-1)



def score(y, p):
    return {"rmse": float(np.sqrt(mean_squared_error(y, p))), "r2": float(r2_score(y, p))}


def fit_cnn(X_normalized, targets, epochs=50):
    """Fit a CNN on normalized arrays shaped as samples x channels x time."""
    model = CNN(X_normalized.shape[1]).to(torch.device("cpu"))
    dataset = TensorDataset(torch.from_numpy(X_normalized), torch.from_numpy(targets.astype(np.float32)))
    loader = DataLoader(dataset, batch_size=256, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
    return model


def main():
    print("Loading prepared FD001 data...", flush=True)
    data_path = ROOT / "train_FD001_prepared.csv"
    if not data_path.exists():
        raise SystemExit(
            f"Prepared data not found: {data_path}\n"
            "Run prepare_cmapss.py from the project root first."
        )

    train = pd.read_csv(data_path)
    X, y, groups, ends = windowed(train, stride=3)
    print(f"Built {len(X):,} windows of {WINDOW} cycles; splitting by engine...", flush=True)
    engine_ids = np.unique(groups)
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_eng_idx, va_eng_idx = next(split.split(engine_ids, groups=engine_ids))
    fit_engines, val_engines = set(engine_ids[tr_eng_idx]), set(engine_ids[va_eng_idx])
    fit_mask = np.isin(groups, list(fit_engines))

    # One realistic pre-failure observation per held-out engine. The cutoff is
    # chosen before failure and the target follows the same cap used in training.
    rng = np.random.default_rng(SEED)
    val_df = train[train.unit.isin(val_engines)]
    val_rows = []
    for unit, engine in val_df.groupby("unit", sort=True):
        max_cycle = int(engine.cycle.max())
        cutoff = int(np.floor(max_cycle * rng.uniform(0.65, 0.90)))
        val_rows.append(engine[engine.cycle <= cutoff].tail(1))
    val_rows = pd.concat(val_rows, ignore_index=True)
    val_windows, y_val, val_units, val_cycles = windowed(val_df, stride=1)
    # Select each engine's window at the previously selected cutoff.
    cutoff_by_unit = {int(r.unit): int(r.cycle) for r in val_rows.itertuples()}
    keep = np.array([int(u) in cutoff_by_unit and int(c) == cutoff_by_unit[int(u)] for u, c in zip(val_units, val_cycles)])
    X_val, y_val, val_units, val_cycles = val_windows[keep], y_val[keep], val_units[keep], val_cycles[keep]
    if len(X_val) != len(val_engines):
        raise RuntimeError("Expected exactly one validation window per held-out engine")

    # Random Forest on compact statistics derived strictly from each 30-cycle window.
    X_stats = window_stats(X)
    Xv_stats = window_stats(X_val)
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.7,
                               n_jobs=-1, random_state=SEED)
    print("Training Random Forest...", flush=True)
    rf.fit(X_stats[fit_mask], y[fit_mask])
    rf_pred = np.clip(rf.predict(Xv_stats), 0, CAP)

    # 1D CNN is optional so the Random Forest remains runnable without PyTorch.
    cnn_pred = None
    cnn_path = ROOT / "fd001_cnn_1d.pt"
    if TORCH_AVAILABLE:
        x_mean = X[fit_mask].mean(axis=(0, 1), keepdims=True)
        x_std = X[fit_mask].std(axis=(0, 1), keepdims=True)
        x_std[x_std < 1e-6] = 1.0
        X_norm = (X - x_mean) / x_std
        Xv_norm = (X_val - x_mean) / x_std
        epochs = 50
        print(f"Training 1D CNN for {epochs} epochs...", flush=True)
        model = fit_cnn(X_norm[fit_mask].transpose(0, 2, 1), y[fit_mask], epochs)
        model.eval()
        with torch.no_grad():
            cnn_pred = model(torch.from_numpy(Xv_norm.transpose(0, 2, 1))).cpu().numpy()
        cnn_pred = np.clip(cnn_pred, 0, CAP)
    else:
        print("PyTorch is not installed; skipping the 1D CNN. The Random Forest will still run. "
              f"To enable the CNN in this interpreter, run: & \"{sys.executable}\" -m pip install torch",
              flush=True)

    # Fit final deployable models on all training engines and predict the last
    # observed window for every official test engine.
    print("Preparing predictions for the official FD001 test engines...", flush=True)
    test_df = pd.read_csv(ROOT / "test_FD001_prepared.csv")
    test_all, test_y_all, test_units_all, test_cycles_all = windowed(test_df, stride=1)
    endpoint_cycle = test_df.groupby("unit").cycle.max().to_dict()
    endpoint_mask = np.array([
        int(cycle) == int(endpoint_cycle[unit])
        for unit, cycle in zip(test_units_all, test_cycles_all)
    ])
    X_test = test_all[endpoint_mask]
    y_test = test_y_all[endpoint_mask]
    test_units = test_units_all[endpoint_mask]
    if len(X_test) != test_df.unit.nunique():
        raise RuntimeError("Expected exactly one official test prediction per engine")

    final_rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.7,
                                     n_jobs=-1, random_state=SEED)
    final_rf.fit(X_stats, y)
    rf_test_pred = np.clip(final_rf.predict(window_stats(X_test)), 0, CAP)

    cnn_test_pred = None
    if TORCH_AVAILABLE:
        final_mean = X.mean(axis=(0, 1), keepdims=True)
        final_std = X.std(axis=(0, 1), keepdims=True)
        final_std[final_std < 1e-6] = 1.0
        final_model = fit_cnn(((X - final_mean) / final_std).transpose(0, 2, 1), y, epochs)
        final_model.eval()
        X_test_norm = ((X_test - final_mean) / final_std).transpose(0, 2, 1)
        with torch.no_grad():
            cnn_test_pred = final_model(torch.from_numpy(X_test_norm)).numpy()
        cnn_test_pred = np.clip(cnn_test_pred, 0, CAP)

    rf_path = ROOT / "fd001_random_forest.joblib"
    print("Saving fitted models and validation report...", flush=True)
    # Persist the final models trained on all available training engines.
    joblib.dump(final_rf, rf_path)
    if TORCH_AVAILABLE:
        torch.save({"state_dict": final_model.state_dict(), "input_channels": len(INPUTS),
                    "window_cycles": WINDOW, "mean": final_mean.reshape(-1), "std": final_std.reshape(-1),
                    "input_columns": INPUTS, "rul_cap": CAP}, cnn_path)

    observation_rows = []
    for idx, (unit, cycle, actual, rf_p) in enumerate(zip(val_units, val_cycles, y_val, rf_pred)):
        row = {"unit": int(unit), "cycle": int(cycle), "actual_rul": int(actual),
               "random_forest_prediction": round(float(rf_p), 3)}
        if cnn_pred is not None:
            row["cnn_prediction"] = round(float(cnn_pred[idx]), 3)
        observation_rows.append(row)
    model_results = {
        "random_forest": {"parameters": {"n_estimators": 300, "min_samples_leaf": 2, "max_features": 0.7},
                          "window_features": ["last value", "mean", "standard deviation", "linear trend", "first-to-last change"],
                          "metrics": score(y_val, rf_pred)},
    }
    if cnn_pred is not None:
        model_results["cnn_1d"] = {
            "architecture": "Conv1D(32)-pool-Conv1D(64)-pool-Conv1D(64)-global-average-pool-dense",
            "epochs": epochs, "metrics": score(y_val, cnn_pred),
        }
    official_test = {
        "n_engines": int(len(y_test)),
        "target": "capped endpoint RUL reconstructed from official RUL_FD001.txt labels",
        "models": {"random_forest": {"metrics": score(y_test, rf_test_pred)}},
        "predictions": [],
    }
    if cnn_test_pred is not None:
        official_test["models"]["cnn_1d"] = {"metrics": score(y_test, cnn_test_pred)}
    for idx, unit in enumerate(test_units):
        pred_row = {"unit": int(unit), "actual_rul_capped": int(y_test[idx]),
                    "random_forest_prediction": round(float(rf_test_pred[idx]), 3)}
        if cnn_test_pred is not None:
            pred_row["cnn_prediction"] = round(float(cnn_test_pred[idx]), 3)
        official_test["predictions"].append(pred_row)
    results = {
        "dataset": "FD001", "window_cycles": WINDOW, "input_channels": INPUTS,
        "target": f"capped RUL: min(true RUL, {CAP})",
        "training_window_stride": 3,
        "validation": "engine-group 80/20 holdout; one simulated pre-failure window per held-out engine at 65-90% of observed training trajectory; seed 42",
        "train_engines": sorted(map(int, fit_engines)),
        "validation_observations": observation_rows,
        "models": model_results,
        "official_test": official_test,
        "saved_models": {"random_forest": rf_path.name, **({"cnn_1d": cnn_path.name} if cnn_pred is not None else {})},
        "notes": "Validation is held out by engine and uses synthetic pre-failure cutoffs. Metrics are not official test-set scores. If the CNN is omitted, install PyTorch to train it.",
    }
    out_path = ROOT / "fd001_window_model_report.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n30-cycle RUL model results (FD001)")
    print(f"Windows: {len(X):,}; training engines: {len(fit_engines)}; held-out engines: {len(val_engines)}")
    rf_metrics = model_results["random_forest"]["metrics"]
    print(f"Random Forest: RMSE {rf_metrics['rmse']:.2f} cycles, R2 {rf_metrics['r2']:.2f}")
    if "cnn_1d" in model_results:
        cnn_metrics = model_results["cnn_1d"]["metrics"]
        print(f"1D CNN ({epochs} epochs): RMSE {cnn_metrics['rmse']:.2f} cycles, R2 {cnn_metrics['r2']:.2f}")
        winner = "Random Forest" if rf_metrics["rmse"] < cnn_metrics["rmse"] else "1D CNN"
        print(f"{winner} performed better on this validation split.")
        print("These are simulated validation results, not scores on the official test set.")
    else:
        print("1D CNN was skipped because PyTorch is not installed in this Python environment.")
    print("Official FD001 test subset (100 engines; capped endpoint RUL):")
    for model_name, model_result in official_test["models"].items():
        test_metrics = model_result["metrics"]
        print(f"{model_name}: RMSE {test_metrics['rmse']:.2f} cycles, R2 {test_metrics['r2']:.2f}")
    print(json.dumps({"windows": int(len(X)), "fit_windows": int(fit_mask.sum()),
                      "validation_engines": int(len(y_val)), "metrics": {k: v["metrics"] for k, v in results["models"].items()},
                      "models": [str(rf_path)] + ([str(cnn_path)] if cnn_pred is not None else []),
                      "report": str(out_path)}, indent=2))


if __name__ == "__main__":
    main()
