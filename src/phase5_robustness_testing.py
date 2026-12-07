"""Phase 5 robustness study using frozen Phase 3 weights and Phase 4 quantiles."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from phase4_conformal import BaselineLSTM, predict_mc, ROOT, DATA, CHECKPOINT

OUT = ROOT / "results" / "phase5"
SEED = 42
PASSES = 50


def sensor_dropout(clean: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Randomly replace the requested fraction of individual readings by 0."""
    rng = np.random.default_rng(seed)
    corrupted = clean.copy()
    corrupted[rng.random(clean.shape) < fraction] = 0.0
    return corrupted


def sensor_drift(clean: np.ndarray, bias: float) -> np.ndarray:
    """Add a gradual bias ramp to seven retained (degrading) sensors."""
    corrupted = clean.copy()
    selected = (0, 1, 2, 4, 7, 11, 14)
    ramp = np.linspace(0.0, bias, clean.shape[1], dtype=np.float32)
    corrupted[:, :, selected] += ramp[None, :, None]
    return corrupted


def stuck_sensors(clean: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Freeze selected channels independently for each engine at cycle-1 reading."""
    rng = np.random.default_rng(seed)
    corrupted = clean.copy()
    for engine in range(len(clean)):
        channels = rng.choice(clean.shape[2], size=count, replace=False)
        corrupted[engine][:, channels] = clean[engine, 0, channels][None, :]
    return corrupted


def condition_shift(clean: np.ndarray, offset: float, scale: float, seed: int) -> np.ndarray:
    """Apply random signed sensor-wise offsets and variance scaling."""
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(len(clean), 1, clean.shape[2]))
    offsets = signs * offset
    return (clean.copy() * scale) + offsets.astype(np.float32)


def scores(y, prediction, mc_std, q_standard, q_adaptive, q_safety):
    lower_standard = np.maximum(0.0, prediction - q_standard)
    upper_standard = prediction + q_standard
    lower_adaptive = np.maximum(0.0, prediction - q_adaptive * mc_std)
    upper_adaptive = prediction + q_adaptive * mc_std
    lower_safety = np.maximum(0.0, prediction - q_safety)
    low = y <= 40
    return {
        "mae_cycles": float(np.mean(np.abs(y - prediction))),
        "rmse_cycles": float(np.sqrt(np.mean((y - prediction) ** 2))),
        "mean_mc_std_cycles": float(np.mean(mc_std)),
        "standard_90_coverage": float(np.mean((y >= lower_standard) & (y <= upper_standard))),
        "adaptive_90_coverage": float(np.mean((y >= lower_adaptive) & (y <= upper_adaptive))),
        "low_rul_adaptive_coverage": float(np.mean((y[low] >= lower_adaptive[low]) & (y[low] <= upper_adaptive[low]))),
        "adaptive_90_average_width": float(np.mean(upper_adaptive - lower_adaptive)),
        "safe_95_coverage": float(np.mean(y >= lower_safety)),
        "safe_95_unsafe_count": int(np.sum(y < lower_safety)),
        "standard_lower_min": float(lower_standard.min()),
        "adaptive_lower_min": float(lower_adaptive.min()),
        "safety_lower_min": float(lower_safety.min()),
    }


def plot_results(df: pd.DataFrame):
    plt.style.use("seaborn-v0_8-whitegrid")
    categories = ["Sensor Dropout", "Sensor Drift", "Stuck Sensor", "Condition Shift"]
    levels = ["Clean", "Mild", "Moderate", "Severe"]
    colors = {"Sensor Dropout": "tab:blue", "Sensor Drift": "tab:orange", "Stuck Sensor": "tab:green", "Condition Shift": "tab:red"}

    fig, axs = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    for ax, metric, title, ylabel in zip(axs.flat, ("rmse_cycles", "mae_cycles", "rmse_cycles", "mae_cycles"),
                                         ("RMSE by fault mode", "MAE by fault mode", "RMSE degradation", "MAE degradation"),
                                         ("Cycles", "Cycles", "% increase vs clean", "% increase vs clean")):
        for category in categories:
            subset = df[df.category == category].set_index("severity_label").reindex(levels)
            vals = subset[metric].to_numpy(dtype=float)
            if "degradation" in title:
                baseline = float(df.loc[df.condition == "Clean", metric].iloc[0])
                vals = 100 * (vals - baseline) / baseline
            ax.plot(levels, vals, marker="o", label=category, color=colors[category])
        ax.set(title=title, ylabel=ylabel); ax.grid(True, alpha=.35)
        if "degradation" in title: ax.axhline(0, color="black", linewidth=.8)
    axs[0, 0].legend(fontsize=8); fig.suptitle("Accuracy degradation across fault severity tiers"); fig.tight_layout(); fig.savefig(OUT / "accuracy_degradation_by_fault.png", dpi=220); plt.close(fig)

    fig, axs = plt.subplots(1, 4, figsize=(17, 5), sharey=True)
    for ax, category in zip(axs, categories):
        subset = df[df.category == category].set_index("severity_label").reindex(levels)
        x = np.arange(len(levels)); width = .24
        for j, (metric, label, target) in enumerate((("standard_90_coverage", "Standard 90%", .90), ("adaptive_90_coverage", "Adaptive 90%", .90), ("safe_95_coverage", "Safe lower bound 95%", .95))):
            ax.plot(x, subset[metric], marker="o", linewidth=1.5, label=label)
            ax.axhline(target, linestyle="--", linewidth=.9, alpha=.6)
        ax.set_xticks(x, levels, rotation=25); ax.set_title(category); ax.set_ylim(0, 1.02); ax.grid(True, axis="y", alpha=.3)
    axs[0].set_ylabel("Empirical coverage"); axs[-1].legend(fontsize=8, loc="lower left"); fig.suptitle("Coverage reliability by fault category (dashed: nominal target)"); fig.tight_layout(); fig.savefig(OUT / "coverage_degradation_by_fault.png", dpi=220); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
    for category in categories:
        subset = df[df.category == category].set_index("severity_label").reindex(levels)
        axs[0].plot(levels, subset.mean_mc_std_cycles, marker="o", label=category, color=colors[category])
        axs[1].plot(levels, subset.adaptive_90_average_width, marker="o", label=category, color=colors[category])
    axs[0].set(title="MC Dropout uncertainty", ylabel="Mean predictive standard deviation (cycles)")
    axs[1].set(title="Adaptive conformal width", ylabel="Average interval width (cycles)")
    for ax in axs: ax.set_xlabel("Severity tier"); ax.grid(True, alpha=.35); ax.legend(fontsize=8)
    fig.suptitle("Does model uncertainty respond to sensor corruption?"); fig.tight_layout(); fig.savefig(OUT / "uncertainty_self_awareness.png", dpi=220); plt.close(fig)

    heat = df[["rmse_cycles", "adaptive_90_coverage", "safe_95_coverage"]].copy()
    heat.iloc[:, 0] = (heat.iloc[:, 0] - heat.iloc[:, 0].min()) / max(heat.iloc[:, 0].max() - heat.iloc[:, 0].min(), 1e-9)
    heat.iloc[:, 1] = 1.0 - heat.iloc[:, 1]  # normalize as loss (zero is best)
    heat.iloc[:, 2] = 1.0 - heat.iloc[:, 2]
    fig, ax = plt.subplots(figsize=(9, 8)); im = ax.imshow(heat.to_numpy(), aspect="auto", cmap="magma", vmin=0, vmax=1)
    ax.set_yticks(np.arange(len(df)), df.condition); ax.set_xticks(np.arange(3), ["RMSE (min-max)", "Adaptive coverage loss", "Safety coverage loss"])
    ax.set_title("Normalized robustness summary (lower is better)"); fig.colorbar(im, ax=ax, label="Normalized degradation"); fig.tight_layout(); fig.savefig(OUT / "robustness_summary_heatmap.png", dpi=220); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    clean = np.load(DATA / "X_test.npy").astype(np.float32)
    y = np.load(DATA / "y_test.npy").astype(np.float64)
    engine_ids = np.load(DATA / "test_engine_ids.npy")
    assert clean.shape == (100, 30, 15) and y.shape == (100,)
    clean_snapshot = clean.copy()
    qfile = ROOT / "results" / "phase4" / "phase4_metrics.json"
    qdata = json.loads(qfile.read_text(encoding="utf-8"))
    q_standard = float(qdata["intervals"]["standard_90"]["quantile"])
    q_adaptive = float(qdata["intervals"]["adaptive_90"]["normalized_quantile"])
    q_safety = float(qdata["safety"]["95"]["error_quantile"])
    assert all(np.isfinite(v) for v in (q_standard, q_adaptive, q_safety))

    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = BaselineLSTM(); model.load_state_dict(checkpoint["state_dict"]); model.eval()
    scenarios = [("Clean", "Clean", clean.copy())]
    for frac, label, seed in ((.10, "Mild", 101), (.20, "Moderate", 102), (.40, "Severe", 103)):
        scenarios.append((f"Sensor Dropout {int(frac*100)}%", "Sensor Dropout", sensor_dropout(clean, frac, SEED+seed)))
    for bias, label, seed in ((.5, "Mild", 201), (1.0, "Moderate", 202), (1.5, "Severe", 203)):
        scenarios.append((f"Sensor Drift {label}", "Sensor Drift", sensor_drift(clean, bias)))
    for n, label, seed in ((2, "Mild", 301), (3, "Moderate", 302), (6, "Severe", 303)):
        scenarios.append((f"Stuck Sensor {label} ({n} sensors)", "Stuck Sensor", stuck_sensors(clean, n, SEED+seed)))
    for offset, scale, label, seed in ((.25, 1.10, "Mild", 401), (.50, 1.25, "Moderate", 402), (.80, 1.40, "Severe", 403)):
        scenarios.append((f"Condition Shift {label}", "Condition Shift", condition_shift(clean, offset, scale, SEED+seed)))
    assert len(scenarios) == 13 and np.array_equal(clean, clean_snapshot), "Clean test array was mutated"

    rows, full = [], {"seed": SEED, "mc_dropout_passes": PASSES, "phase3_checkpoint_retrained": False,
                     "phase4_quantiles_recalibrated": False, "calibrated_quantiles": {"standard_90": q_standard, "adaptive_90_normalized": q_adaptive, "safety_lower_95": q_safety}, "conditions": {}}
    for idx, (condition, category, corrupted) in enumerate(scenarios):
        assert np.isfinite(corrupted).all()
        pred, std = predict_mc(model, corrupted, seed_offset=5000 + idx*100)
        assert np.isfinite(pred).all() and np.isfinite(std).all()
        result = scores(y, pred, std, q_standard, q_adaptive, q_safety)
        severity_label = "Clean" if category == "Clean" else next((level for level in ("Mild", "Moderate", "Severe") if level in condition), "Clean")
        if category == "Sensor Dropout":
            severity_label = {"10%": "Mild", "20%": "Moderate", "40%": "Severe"}[condition.rsplit(" ", 1)[-1]]
        result.update({"condition": condition, "category": category, "severity_label": severity_label})
        rows.append(result); full["conditions"][condition] = result
        assert np.isfinite(np.asarray([v for v in result.values() if isinstance(v, (int, float))], dtype=float)).all()
        for name in ("standard_90_coverage", "adaptive_90_coverage", "low_rul_adaptive_coverage", "safe_95_coverage"):
            assert 0.0 <= result[name] <= 1.0
        assert result["standard_lower_min"] >= 0 and result["adaptive_lower_min"] >= 0 and result["safety_lower_min"] >= 0
        assert np.array_equal(clean, clean_snapshot)

    df = pd.DataFrame(rows)
    cleanrow = df.loc[df.condition == "Clean"].iloc[0]
    phase3 = json.loads((ROOT / "results" / "phase3" / "phase3_report.json").read_text(encoding="utf-8"))
    # MC-dropout average is used as the point estimate; compare with modest stochastic tolerance.
    clean_rmse, clean_mae = float(cleanrow.rmse_cycles), float(cleanrow.mae_cycles)
    assert abs(clean_rmse - float(phase3["metrics"]["test"]["RMSE"])) < 1.0, (clean_rmse, phase3["metrics"]["test"]["RMSE"])
    assert abs(clean_mae - float(phase3["metrics"]["test"]["MAE"])) < 1.0, (clean_mae, phase3["metrics"]["test"]["MAE"])
    assert cleanrow.standard_90_coverage == qdata["intervals"]["standard_90"]["overall"]["coverage"]
    baseline_rmse = clean_rmse
    df["rmse_increase_percent"] = 100.0 * (df.rmse_cycles - baseline_rmse) / baseline_rmse
    full["baseline_checks"] = {"phase3_rmse": float(phase3["metrics"]["test"]["RMSE"]), "phase3_mae": float(phase3["metrics"]["test"]["MAE"]),
        "phase5_clean_rmse": clean_rmse, "phase5_clean_mae": clean_mae, "phase4_standard_90_coverage": float(cleanrow.standard_90_coverage),
        "clean_array_unchanged": True}
    # Percent degradation relative to Phase 3 published baseline, not MC mean's own RMSE.
    df["rmse_increase_percent"] = 100.0 * (df.rmse_cycles - float(phase3["metrics"]["test"]["RMSE"])) / float(phase3["metrics"]["test"]["RMSE"])
    columns = ["condition", "category", "severity_label", "mae_cycles", "rmse_cycles", "rmse_increase_percent", "mean_mc_std_cycles",
               "standard_90_coverage", "adaptive_90_coverage", "low_rul_adaptive_coverage", "adaptive_90_average_width", "safe_95_coverage", "safe_95_unsafe_count"]
    df[columns].to_csv(OUT / "phase5_comparison_table.csv", index=False)
    full["baseline_checks"]["all_condition_outputs_finite"] = bool(np.isfinite(df.select_dtypes(include=[np.number]).to_numpy()).all())
    full["baseline_checks"]["all_coverage_rates_in_unit_interval"] = True
    full["baseline_checks"]["clean_array_unchanged"] = bool(np.array_equal(clean, clean_snapshot))
    (OUT / "phase5_robustness_results.json").write_text(json.dumps(full, indent=2, allow_nan=False), encoding="utf-8")
    plot_results(df)
    print(df[columns].to_string(index=False))
    print("\nWrote Phase 5 metrics, comparison CSV, and four plots to", OUT)


if __name__ == "__main__":
    main()
