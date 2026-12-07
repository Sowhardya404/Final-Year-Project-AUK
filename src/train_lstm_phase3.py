"""Reproducible Phase 3 LSTM baseline for NASA C-MAPSS FD001."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import cast

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from preprocessing import REMOVED_SENSORS, SEQ_LEN, SENSOR_COLUMNS, read_raw

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "Dataset(CMAPSS)"
PROCESSED = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models" / "phase3"
RESULTS = ROOT / "results" / "phase3"
SEED = 42
MAX_EPOCHS = 100
PATIENCE = 10
BATCH_SIZE = 128


def set_seeds() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)


class BaselineLSTM(nn.Module):
    """Requested LSTM(64) -> Dropout -> Dense(32, ReLU) -> scalar output."""
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=len(SENSOR_COLUMNS), hidden_size=64, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.hidden = nn.Linear(64, 32)
        self.output = nn.Linear(32, 1)
    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.output(torch.relu(self.hidden(self.dropout(h[-1])))).squeeze(-1)


def add_rul(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.sort_values(["unit_id", "time_cycles"]).copy()
    max_cycle = frame.groupby("unit_id").time_cycles.transform("max")
    frame["RUL"] = max_cycle - frame.time_cycles
    frame["RUL_capped"] = frame.RUL.clip(upper=125)
    return frame


def windowed(frame: pd.DataFrame, scaler: StandardScaler, final_only: bool = False):
    xs, ys, engines, ends = [], [], [], []
    for engine, group in frame.sort_values(["unit_id", "time_cycles"]).groupby("unit_id", sort=True):
        group = group.sort_values("time_cycles")
        vals = scaler.transform(group[SENSOR_COLUMNS]).astype(np.float32)
        cycles = group.time_cycles.to_numpy(dtype=np.int32)
        target = group.RUL_capped.to_numpy(dtype=np.float32)
        if len(group) < SEQ_LEN:
            raise ValueError(f"Engine {engine} has fewer than {SEQ_LEN} observations")
        ends_to_use = [len(group) - 1] if final_only else range(SEQ_LEN - 1, len(group))
        for end in ends_to_use:
            start = end - SEQ_LEN + 1
            xs.append(vals[start:end + 1]); ys.append(target[end]); engines.append(int(cast(int, engine))); ends.append(int(cast(int, cycles[end])))
            assert len(set(cycles[start:end + 1])) == SEQ_LEN
    return np.asarray(xs), np.asarray(ys), np.asarray(engines), np.asarray(ends)


def metrics(y, pred):
    return {"MAE": float(mean_absolute_error(y, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
            "R2": float(r2_score(y, pred))}


def save_plots(history, y_test, p_test, test_ids):
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["loss"], label="Training MSE"); ax.plot(history["val_loss"], label="Validation MSE")
    ax.set(title="LSTM training and validation loss", xlabel="Epoch", ylabel="MSE loss"); ax.legend(); fig.tight_layout(); fig.savefig(RESULTS / "loss_curves.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 6)); ax.scatter(y_test, p_test, alpha=.75, label="Official test engines")
    lim = [min(float(np.min(y_test)), float(np.min(p_test))), max(float(np.max(y_test)), float(np.max(p_test)))]
    ax.plot(lim, lim, "r--", label="Ideal prediction"); ax.set(title="Actual vs predicted RUL — test", xlabel="Actual RUL (cycles)", ylabel="Predicted RUL (cycles)"); ax.legend(); fig.tight_layout(); fig.savefig(RESULTS / "actual_vs_predicted.png", dpi=160); plt.close(fig)
    residual = p_test - y_test
    fig, ax = plt.subplots(figsize=(8, 5)); sns.histplot(residual, bins=20, kde=True, ax=ax); ax.axvline(0, color="red", linestyle="--", label="Zero error"); ax.set(title="Test prediction residual distribution", xlabel="Predicted − actual RUL (cycles)", ylabel="Engine count"); ax.legend(); fig.tight_layout(); fig.savefig(RESULTS / "residual_distribution.png", dpi=160); plt.close(fig)
    order = np.argsort(test_ids)[:20]
    fig, ax = plt.subplots(figsize=(11, 5)); ax.plot(test_ids[order], y_test[order], "o-", label="Actual"); ax.plot(test_ids[order], p_test[order], "s--", label="Predicted"); ax.set(title="Actual and predicted RUL for first 20 test engines", xlabel="Test engine ID", ylabel="RUL (cycles)"); ax.legend(); fig.tight_layout(); fig.savefig(RESULTS / "selected_engine_predictions.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5)); ax.bar(test_ids, residual, color=np.where(residual >= 0, "tab:orange", "tab:blue")); ax.axhline(0, color="black", linewidth=1); ax.set(title="Test prediction error by engine", xlabel="Test engine ID", ylabel="Predicted − actual RUL (cycles)"); fig.tight_layout(); fig.savefig(RESULTS / "prediction_error_by_engine.png", dpi=160); plt.close(fig)


def main():
    set_seeds(); MODEL_DIR.mkdir(parents=True, exist_ok=True); RESULTS.mkdir(parents=True, exist_ok=True)
    phase2_meta = json.loads((PROCESSED / "preprocessing_metadata.json").read_text(encoding="utf-8"))
    development_ids = np.asarray(phase2_meta["training_engine_ids"], dtype=int)
    calibration_ids = np.asarray(phase2_meta["calibration_engine_ids"], dtype=int)
    train_ids, val_ids = train_test_split(development_ids, test_size=0.2, random_state=SEED, shuffle=True)
    train_ids, val_ids = np.sort(train_ids), np.sort(val_ids)
    assert len(train_ids) == 64 and len(val_ids) == 16
    assert not set(train_ids) & set(val_ids)
    assert not (set(train_ids) | set(val_ids)) & set(calibration_ids)
    train_raw = add_rul(read_raw(RAW / "train_FD001.txt"))
    test_raw = read_raw(RAW / "test_FD001.txt")
    endpoint = pd.read_csv(RAW / "RUL_FD001.txt", header=None).iloc[:, 0].to_numpy(dtype=np.float32)
    train_frame = train_raw[train_raw.unit_id.isin(train_ids)].copy()
    val_frame = train_raw[train_raw.unit_id.isin(val_ids)].copy()
    cal_frame = train_raw[train_raw.unit_id.isin(calibration_ids)].copy()
    scaler = StandardScaler().fit(train_frame[SENSOR_COLUMNS])
    assert int(scaler.n_samples_seen_) == len(train_frame)
    X_train, y_train, e_train, _ = windowed(train_frame, scaler)
    X_val_all, y_val_all, _, _ = windowed(val_frame, scaler)
    # Metrics use one final observed window for each held-out validation engine.
    X_val, y_val, e_val, end_val = windowed(val_frame, scaler, final_only=True)
    # Keep calibration separate; transform only, never fit or train on it.
    X_cal, y_cal, e_cal, end_cal = windowed(cal_frame, scaler, final_only=True)
    test_frame = test_raw.copy(); test_frame["RUL_capped"] = 0.0
    test_ids = np.sort(test_frame.unit_id.unique())
    assert len(test_ids) == 100 and len(endpoint) == 100
    X_test, _, e_test, end_test = windowed(test_frame, scaler, final_only=True)
    y_test = endpoint.copy()
    assert not (set(e_train) | set(e_val)) & set(calibration_ids)
    assert set(e_test) == set(test_ids)
    assert X_train.ndim == 3 and X_train.shape[1:] == (30, 15) and y_train.shape == (len(X_train),)
    assert X_val.shape == (16, 30, 15) and y_val.shape == (16,)
    assert X_test.shape == (100, 30, 15) and y_test.shape == (100,)
    assert all(np.isfinite(a).all() for a in [X_train, y_train, X_val, y_val, X_cal, y_cal, X_test, y_test])
    # Verify saved test sequences align with final raw cycles and official RUL order.
    assert np.array_equal(e_test, test_ids) and np.array_equal(end_test, test_frame.groupby("unit_id").time_cycles.max().reindex(test_ids).to_numpy())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BaselineLSTM().to(device); optimizer = torch.optim.Adam(model.parameters()); loss_fn = nn.MSELoss()
    loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    history = {"loss": [], "val_loss": [], "mean_absolute_error": [], "val_mean_absolute_error": []}
    best_loss, best_epoch, stale, best_weights = float("inf"), 0, 0, None
    start = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train(); train_sse = train_abs = n = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device); optimizer.zero_grad()
            pred = model(xb); loss = loss_fn(pred, yb); loss.backward(); optimizer.step()
            train_sse += float(loss.item()) * len(yb); train_abs += float(torch.abs(pred-yb).sum().item()); n += len(yb)
        model.eval()
        with torch.no_grad():
            vp = model(torch.from_numpy(X_val_all).to(device)); vy = torch.from_numpy(y_val_all).to(device)
            vloss = float(loss_fn(vp, vy).item()); vmae = float(torch.abs(vp-vy).mean().item())
        history["loss"].append(train_sse/n); history["mean_absolute_error"].append(train_abs/n)
        history["val_loss"].append(vloss); history["val_mean_absolute_error"].append(vmae)
        print(f"Epoch {epoch:03d}: loss={train_sse/n:.4f} val_loss={vloss:.4f} val_mae={vmae:.4f}")
        if vloss < best_loss:
            best_loss, best_epoch, stale = vloss, epoch, 0
            best_weights = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= PATIENCE: break
    if best_weights is None:
        raise RuntimeError("Training did not produce a best model checkpoint")
    model.load_state_dict(best_weights)
    duration = time.perf_counter() - start
    model.eval()
    with torch.no_grad():
        val_pred = model(torch.from_numpy(X_val).to(device)).cpu().numpy()
        test_pred = model(torch.from_numpy(X_test).to(device)).cpu().numpy()
    assert len(test_pred) == 100 and np.isfinite(test_pred).all()
    report = {"validation": metrics(y_val, val_pred), "test": metrics(y_test, test_pred)}
    torch.save({"state_dict": model.state_dict(), "input_shape": [30, 15], "architecture": "LSTM(64)-Dropout(0.2)-Dense(32,ReLU)-Dense(1)", "seed": SEED}, MODEL_DIR / "fd001_baseline_lstm.pt")
    joblib.dump(scaler, MODEL_DIR / "standard_scaler_inner_train.joblib")
    pd.DataFrame(history).to_csv(RESULTS / "training_history.csv", index_label="epoch")
    pd.DataFrame({"engine_id": e_val, "end_cycle": end_val, "actual_rul_capped": y_val, "predicted_rul": val_pred}).to_csv(RESULTS / "validation_predictions.csv", index=False)
    pd.DataFrame({"engine_id": e_test, "end_cycle": end_test, "actual_rul": y_test, "predicted_rul": test_pred}).to_csv(RESULTS / "test_predictions.csv", index=False)
    # Export final calibration windows only for future calibration work; no predictions are made here.
    np.savez_compressed(PROCESSED / "phase3_calibration_final_windows.npz", X=X_cal, y=y_cal, engine_ids=e_cal, ending_cycles=end_cal)
    config = {"seed": SEED, "input_shape": [30, 15], "architecture": ["LSTM(64)", "Dropout(0.2)", "Dense(32, relu)", "Dense(1, linear)"], "framework": "PyTorch",
              "optimizer": "Adam", "loss": "MSE", "metric": "MAE", "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS,
              "early_stopping": {"monitor": "val_loss", "patience": PATIENCE, "restore_best_weights": True},
              "development_train_engine_ids": train_ids.tolist(), "validation_engine_ids": val_ids.tolist(),
              "calibration_engine_ids_untouched": calibration_ids.tolist(), "scaler_fit_engine_ids": train_ids.tolist(),
              "scaler_fit_observations": int(scaler.n_samples_seen_), "retained_sensors": SENSOR_COLUMNS,
              "removed_sensors": REMOVED_SENSORS, "rul_cap": 125, "sequence_length": 30,
              "best_epoch": best_epoch, "epochs_ran": len(history["loss"]), "training_duration_seconds": duration,
              "metrics": report, "note": "Validation metrics use final windows of complete engines; their labels are zero. Interpret as requested endpoint sanity check, not censored endpoint simulation."}
    (RESULTS / "phase3_report.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    save_plots(history, y_test, test_pred, e_test)
    print(json.dumps({"best_epoch": best_epoch, "epochs_ran": len(history["loss"]), "training_duration_seconds": duration,
                      "training_windows": len(X_train), "validation_endpoint_count": len(X_val), "test_count": len(X_test), "metrics": report,
                      "validation_target_note": config["note"], "model": str(MODEL_DIR / "fd001_baseline_lstm.pt")}, indent=2))


if __name__ == "__main__":
    main()
