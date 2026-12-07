"""Prepare NASA CMAPSS turbofan data and evaluate a leakage-safe FD001 baseline.

Run with: python prepare_cmapss.py
Outputs are written under Dataset(CMAPSS)/prepared/.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge


ROOT = Path(__file__).resolve().parent / "Dataset(CMAPSS)"
OUT = ROOT / "prepared"
OUT.mkdir(exist_ok=True)
COLS = ["unit", "cycle", "setting_1", "setting_2", "setting_3"] + [f"sensor_{i:02d}" for i in range(1, 22)]
RUL_CAP = 125


def read_cycles(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLS, engine="python")
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add causal trailing five-cycle means/stds; no future observations used."""
    df = df.sort_values(["unit", "cycle"]).copy()
    sensor_cols = [c for c in COLS if c.startswith("sensor_")]
    for c in sensor_cols:
        grp = df.groupby("unit", sort=False)[c]
        df[f"{c}_mean5"] = grp.transform(lambda s: s.rolling(5, min_periods=1).mean())
        df[f"{c}_std5"] = grp.transform(lambda s: s.rolling(5, min_periods=2).std()).fillna(0)
    return df


def metrics(y, pred):
    return {"rmse": float(np.sqrt(mean_squared_error(y, pred))), "r2": float(r2_score(y, pred))}


def main():
    exploration = {}
    prepared = {}
    raw = {}
    for fd in range(1, 5):
        tag = f"FD{fd:03d}"
        train = read_cycles(ROOT / f"train_{tag}.txt")
        test = read_cycles(ROOT / f"test_{tag}.txt")
        endpoint_rul = pd.read_csv(ROOT / f"RUL_{tag}.txt", header=None, names=["rul"])["rul"]
        if test.unit.nunique() != len(endpoint_rul):
            raise ValueError(f"{tag}: test engine count and RUL label count differ")

        max_train = train.groupby("unit").cycle.max()
        train["rul_raw"] = train.unit.map(max_train) - train.cycle
        train["rul"] = train["rul_raw"].clip(upper=RUL_CAP)
        # Test RUL_FDxxx labels correspond to each engine's final observed cycle.
        test_end = test.groupby("unit").cycle.max()
        endpoint_map = dict(zip(test_end.index, endpoint_rul.to_numpy()))
        test["rul_raw"] = test.unit.map(endpoint_map) + test.unit.map(test_end) - test.cycle
        test["rul"] = test["rul_raw"].clip(upper=RUL_CAP)

        train = add_features(train)
        test = add_features(test)
        train.to_csv(OUT / f"train_{tag}_prepared.csv", index=False)
        test.to_csv(OUT / f"test_{tag}_prepared.csv", index=False)
        prepared[tag] = (train, test)
        raw[tag] = (read_cycles(ROOT / f"train_{tag}.txt"), read_cycles(ROOT / f"test_{tag}.txt"))
        tr_raw, te_raw = raw[tag]
        sensor_cols = [c for c in COLS if c.startswith("sensor_")]
        constant = [c for c in sensor_cols if tr_raw[c].nunique() == 1]
        exploration[tag] = {
            "train_engines": int(train.unit.nunique()), "test_engines": int(test.unit.nunique()),
            "train_rows": int(len(train)), "test_rows": int(len(test)),
            "train_cycle_range": [int(train.cycle.min()), int(train.cycle.max())],
            "train_cycles_per_engine": {"min": int(max_train.min()), "median": float(max_train.median()), "max": int(max_train.max())},
            "settings_count": int(tr_raw[["setting_1", "setting_2", "setting_3"]].drop_duplicates().shape[0]),
            "constant_sensors_in_train": constant,
            "missing_values_raw": int(tr_raw.isna().sum().sum() + te_raw.isna().sum().sum()),
            "train_rul_raw": {"min": int(train.rul_raw.min()), "median": float(train.rul_raw.median()), "max": int(train.rul_raw.max())},
            "test_endpoint_rul": {"min": int(endpoint_rul.min()), "median": float(endpoint_rul.median()), "max": int(endpoint_rul.max())},
        }
    (OUT / "exploration_summary.json").write_text(json.dumps(exploration, indent=2), encoding="utf-8")

    # Baseline: train on all cycle rows from 80% of engines, validate on
    # held-out engines' final cycles. Capped target is the common piecewise RUL.
    train, _ = prepared["FD001"]
    features = ["cycle"] + [c for c in COLS if c.startswith("setting_") or c.startswith("sensor_")]
    features += [c for c in train.columns if c.endswith("_mean5") or c.endswith("_std5")]
    engine_ids = train.unit.drop_duplicates().to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    fit_idx, val_idx = next(splitter.split(engine_ids, groups=engine_ids))
    fit_engines, val_engines = set(engine_ids[fit_idx]), set(engine_ids[val_idx])
    fit = train[train.unit.isin(fit_engines)]
    # Simulate test engines ending before failure, instead of using their
    # failure row (whose training RUL is always zero).
    rng = np.random.default_rng(42)
    val_parts = []
    for unit in sorted(val_engines):
        engine = train[train.unit == unit]
        cutoff = int(np.floor(engine.cycle.max() * rng.uniform(0.65, 0.90)))
        val_parts.append(engine[engine.cycle <= cutoff].tail(1))
    val_end = pd.concat(val_parts, ignore_index=True)
    # A simple, interpretable standardized Ridge baseline.
    model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    model.fit(fit[features], fit["rul"])
    pred = np.clip(model.predict(val_end[features]), 0, RUL_CAP)
    result = {
        "dataset": "FD001", "model": "StandardScaler + Ridge(alpha=10)",
        "target": f"piecewise RUL = min(true RUL, {RUL_CAP})",
        "split": "80/20 engine-group holdout; random_state=42; one simulated pre-failure cutoff per held-out engine at 65–90% of its trajectory",
        "train_engines": sorted(map(int, fit_engines)), "validation_engines": sorted(map(int, val_engines)),
        "n_features": len(features), "feature_columns": features,
        "metrics": metrics(val_end["rul"], pred),
        "validation_predictions": [{"unit": int(u), "actual_rul": int(y), "predicted_rul": round(float(p), 2)} for u, y, p in zip(val_end.unit, val_end.rul, pred)],
        "note": "Metrics are against capped RUL; the held-out set is engine-level and is not the official test set. Official test RUL labels are retained in the prepared test table for later final evaluation.",
    }
    (OUT / "fd001_baseline_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"exploration": exploration, "baseline": {k: result[k] for k in ["model", "split", "n_features", "metrics"]}}, indent=2))


if __name__ == "__main__":
    main()
