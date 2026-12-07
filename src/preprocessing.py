"""Leakage-safe preprocessing for NASA C-MAPSS FD001 (Phase 2 only)."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "Dataset(CMAPSS)"
PROCESSED = ROOT / "data" / "processed"
SCALER_DIR = ROOT / "models" / "scaler"
RESULTS = ROOT / "results" / "preprocessing"
SEED, SEQ_LEN, RUL_CAP = 42, 30, 125
RAW_COLUMNS = ["unit_id", "time_cycles", "setting_1", "setting_2", "setting_3"] + [f"sensor_{i}" for i in range(1, 22)]
REMOVED_SENSORS = ["sensor_1", "sensor_5", "sensor_10", "sensor_16", "sensor_18", "sensor_19"]
SENSOR_COLUMNS = [c for c in RAW_COLUMNS[5:] if c not in REMOVED_SENSORS]
KEEP_COLUMNS = RAW_COLUMNS[:5] + SENSOR_COLUMNS


def read_raw(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=r"\s+", header=None, names=RAW_COLUMNS)


def labelled_train(raw: pd.DataFrame) -> pd.DataFrame:
    data = raw.sort_values(["unit_id", "time_cycles"]).copy()
    maxima = data.groupby("unit_id")["time_cycles"].transform("max")
    data["RUL"] = maxima - data["time_cycles"]
    data["RUL_capped"] = data["RUL"].clip(upper=RUL_CAP)
    return data


def make_windows(data: pd.DataFrame, feature_cols: list[str], target_col: str = "RUL_capped"):
    windows, targets, engines, ends = [], [], [], []
    for engine, group in data.sort_values(["unit_id", "time_cycles"]).groupby("unit_id", sort=True):
        values = group[feature_cols].to_numpy(dtype=np.float32)
        labels = group[target_col].to_numpy(dtype=np.float32)
        cycles = group["time_cycles"].to_numpy(dtype=np.int32)
        for end in range(SEQ_LEN - 1, len(group)):
            start = end - SEQ_LEN + 1
            windows.append(values[start:end + 1])
            targets.append(labels[end])
            engines.append(int(engine))
            ends.append(int(cycles[end]))
    return (np.asarray(windows, dtype=np.float32), np.asarray(targets, dtype=np.float32),
            np.asarray(engines, dtype=np.int32), np.asarray(ends, dtype=np.int32))


def run_preprocessing() -> dict:
    for folder in (PROCESSED, SCALER_DIR, RESULTS):
        folder.mkdir(parents=True, exist_ok=True)
    train_raw = read_raw(RAW / "train_FD001.txt")
    test_raw = read_raw(RAW / "test_FD001.txt")
    endpoint = pd.read_csv(RAW / "RUL_FD001.txt", header=None, names=["RUL_endpoint"])["RUL_endpoint"]
    train = labelled_train(train_raw)
    engine_ids = np.sort(train.unit_id.unique())
    fit_ids, cal_ids = train_test_split(engine_ids, test_size=0.2, random_state=SEED, shuffle=True)
    fit_ids, cal_ids = np.sort(fit_ids), np.sort(cal_ids)
    fit_frame = train[train.unit_id.isin(fit_ids)].copy()
    cal_frame = train[train.unit_id.isin(cal_ids)].copy()
    scaler = StandardScaler()
    scaler.fit(fit_frame[SENSOR_COLUMNS])
    before_stats = fit_frame[SENSOR_COLUMNS].describe().loc[["mean", "std"]]
    for frame in (fit_frame, cal_frame):
        frame[SENSOR_COLUMNS] = pd.DataFrame(scaler.transform(frame[SENSOR_COLUMNS]), index=frame.index, columns=SENSOR_COLUMNS)
    test = test_raw.sort_values(["unit_id", "time_cycles"]).copy()
    test[SENSOR_COLUMNS] = pd.DataFrame(scaler.transform(test[SENSOR_COLUMNS]), index=test.index, columns=SENSOR_COLUMNS)
    # Test rows contain incomplete histories; only final observed windows are used.
    test_windows, test_engines, test_ends = [], [], []
    ordered_test_ids = np.sort(test.unit_id.unique())
    if len(ordered_test_ids) != len(endpoint) or len(ordered_test_ids) != 100:
        raise ValueError("Expected exactly 100 test engines and 100 endpoint RUL labels")
    for engine in ordered_test_ids:
        group = test[test.unit_id == engine].sort_values("time_cycles")
        if len(group) < SEQ_LEN:
            raise ValueError(f"Test engine {engine} has fewer than {SEQ_LEN} cycles")
        final = group.tail(SEQ_LEN)
        test_windows.append(final[SENSOR_COLUMNS].to_numpy(dtype=np.float32))
        test_engines.append(int(engine)); test_ends.append(int(final.time_cycles.iloc[-1]))
    test_windows = np.asarray(test_windows, dtype=np.float32)
    test_targets = endpoint.to_numpy(dtype=np.float32)

    train_seq, train_y, train_engine, train_end = make_windows(fit_frame, SENSOR_COLUMNS)
    cal_seq, cal_y, cal_engine, cal_end = make_windows(cal_frame, SENSOR_COLUMNS)
    assert len(train_ids := np.unique(train_engine)) == 80
    assert len(np.unique(cal_engine)) == 20 and not set(train_ids) & set(cal_engine)
    # NASA train/test engine numbers are reused from 1..100; cohort separation
    # is guaranteed by constructing test windows only from test_raw, not by IDs.
    assert set(test_engines) == set(test_raw.unit_id.unique())
    assert train_seq.shape[1:] == (SEQ_LEN, 15) and cal_seq.shape[1:] == (SEQ_LEN, 15)
    assert test_windows.shape == (100, SEQ_LEN, 15)
    assert np.isfinite(train_seq).all() and np.isfinite(cal_seq).all() and np.isfinite(test_windows).all()
    # Independently verify hand-computable engine endpoints.
    for engine in (1, 2):
        rows = train[train.unit_id == engine]
        assert int(rows.iloc[0].RUL) == int(rows.time_cycles.max() - rows.time_cycles.iloc[0])
        assert int(rows.iloc[-1].RUL) == 0
    assert np.array_equal(test_targets, endpoint.to_numpy(dtype=np.float32))

    arrays = {"X_train": train_seq, "y_train": train_y, "train_engine_ids": train_engine, "train_end_cycles": train_end,
              "X_calibration": cal_seq, "y_calibration": cal_y, "calibration_engine_ids": cal_engine, "calibration_end_cycles": cal_end,
              "X_test": test_windows, "y_test": test_targets, "test_engine_ids": np.asarray(test_engines), "test_end_cycles": np.asarray(test_ends)}
    for name, array in arrays.items(): np.save(PROCESSED / f"{name}.npy", array)
    pd.Series(fit_ids, name="unit_id").to_csv(PROCESSED / "training_engine_ids.csv", index=False)
    pd.Series(cal_ids, name="unit_id").to_csv(PROCESSED / "calibration_engine_ids.csv", index=False)
    joblib.dump(scaler, SCALER_DIR / "standard_scaler_fd001.joblib")
    metadata = {"random_seed": SEED, "sequence_length": SEQ_LEN, "rul_cap": RUL_CAP,
                "retained_sensors": SENSOR_COLUMNS, "removed_sensors": REMOVED_SENSORS,
                "training_engine_ids": fit_ids.tolist(), "calibration_engine_ids": cal_ids.tolist(),
                "scaler": {"class": "StandardScaler", "fit_engine_ids": fit_ids.tolist(), "with_mean": True, "with_std": True},
                "window_target": "RUL_capped at final cycle", "test_target": "unchanged RUL_FD001 endpoint labels"}
    (PROCESSED / "preprocessing_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    train[["unit_id", "time_cycles", "RUL", "RUL_capped"]].to_csv(PROCESSED / "training_rul_labels.csv", index=False)

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9, 5)); ax.hist(train.RUL, bins=40, alpha=.55, label="Original RUL"); ax.hist(train.RUL_capped, bins=40, alpha=.55, label="Capped RUL"); ax.set(title="Original vs capped training RUL", xlabel="Cycles", ylabel="Observations"); ax.legend(); fig.tight_layout(); fig.savefig(RESULTS / "rul_distributions.png", dpi=150); plt.close(fig)
    transformed = pd.DataFrame(fit_frame[SENSOR_COLUMNS].to_numpy(), columns=SENSOR_COLUMNS)
    selected = SENSOR_COLUMNS[:3]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, col in zip(axes, selected):
        sns.histplot(train_raw.loc[train_raw.unit_id.isin(fit_ids), col], stat="density", ax=ax, label="Before", color="tab:blue", alpha=.35)
        sns.histplot(fit_frame[col], stat="density", ax=ax, label="After scaling", color="tab:orange", alpha=.45)
        ax.set_title(col); ax.legend()
    fig.suptitle("Selected sensor distributions before and after scaling"); fig.tight_layout(); fig.savefig(RESULTS / "sensor_scaling_distributions.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4)); ax.bar(["Training", "Calibration"], [len(fit_ids), len(cal_ids)]); ax.set(title="Engine-level split (not row-level)", ylabel="Number of engines"); fig.tight_layout(); fig.savefig(RESULTS / "engine_split.png", dpi=150); plt.close(fig)
    counts = pd.Series(train_engine).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(12, 4)); counts.plot.bar(ax=ax); ax.set(title="Generated training windows per engine", xlabel="Engine ID", ylabel="Windows"); fig.tight_layout(); fig.savefig(RESULTS / "windows_per_engine.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4)); ax.imshow(train_seq[0].T, aspect="auto", cmap="coolwarm"); ax.set(title="Example training window (scaled sensor readings)", xlabel="Cycle within window", ylabel="Sensor feature index"); fig.tight_layout(); fig.savefig(RESULTS / "sample_window.png", dpi=150); plt.close(fig)
    return {"train_shape": train_seq.shape, "calibration_shape": cal_seq.shape, "test_shape": test_windows.shape,
            "training_windows": len(train_seq), "calibration_windows": len(cal_seq), "training_engine_ids": fit_ids.tolist(),
            "calibration_engine_ids": cal_ids.tolist(), "test_targets_shape": test_targets.shape,
            "before_stats": before_stats.to_dict(), "after_stats": transformed.describe().loc[["mean", "std"]].to_dict()}


if __name__ == "__main__":
    print(json.dumps(run_preprocessing(), indent=2))
