"""Phase 4: conformal RUL intervals, safety bounds, and sensor-drift study.

Uses the frozen Phase 3 PyTorch checkpoint. Calibration windows are inference-only;
no model or scaler is fitted/updated here. Run from any directory with the project venv.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
CHECKPOINT = ROOT / "models" / "phase3" / "fd001_baseline_lstm.pt"
OUT = ROOT / "results" / "phase4"
SEED, PASSES, FLOOR = 42, 50, 1e-6
ALPHAS = (0.10, 0.05)
DRIFT_FEATURES = (0, 1, 2, 4, 7, 11)  # selected retained degrading sensors


class BaselineLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=15, hidden_size=64, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.hidden = nn.Linear(64, 32)
        self.output = nn.Linear(32, 1)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.output(torch.relu(self.hidden(self.dropout(h[-1])))).squeeze(-1)


def finite_quantile(scores: np.ndarray, alpha: float) -> float:
    """Conformal order statistic; return infinity if the requested rank exceeds n."""
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    if rank > len(scores):
        return float("inf")
    return float(np.partition(scores, rank - 1)[rank - 1])


def predict_mc(model, x, seed_offset=0):
    # Keep all layers in eval mode, explicitly activate only the trained dropout layer.
    model.eval(); model.dropout.train()
    xt = torch.from_numpy(np.asarray(x, dtype=np.float32))
    draws = []
    with torch.no_grad():
        for i in range(PASSES):
            torch.manual_seed(SEED + seed_offset + i)
            draws.append(model(xt).cpu().numpy())
    model.eval()
    draws = np.asarray(draws)
    return draws.mean(axis=0), np.maximum(draws.std(axis=0, ddof=1), FLOOR)


def regimes(y):
    return {"Low (<=40)": y <= 40, "Mid (41-90)": (y > 40) & (y <= 90), "High (>90)": y > 90}


def interval_metrics(y, lo, hi):
    covered = (y >= lo) & (y <= hi)
    return {"coverage": float(covered.mean()), "average_width": float((hi - lo).mean()), "n": int(len(y))}


def feature_summary(x):
    # One summary row per sequence: mean and standard deviation per sensor.
    return np.concatenate([x.mean(axis=1), x.std(axis=1)], axis=1)


def make_shift(x, severity):
    rng = np.random.default_rng(SEED + (1 if severity == "mild" else 2))
    shifted = x.copy()
    strength, noise = (0.10, 0.08) if severity == "mild" else (0.25, 0.20)
    ramp = np.linspace(0, 1, x.shape[1], dtype=np.float32)[None, :, None]
    for sensor in DRIFT_FEATURES:
        shifted[:, :, sensor] += strength * ramp[:, :, 0] + rng.normal(0, noise, shifted.shape[:2])
    return shifted


def weighted_quantile(scores, calibration_weights, test_weight, alpha):
    """Importance-weighted conformal quantile with test-point mass at +infinity."""
    cw = np.maximum(np.asarray(calibration_weights), 1e-12)
    tw = max(float(test_weight), 1e-12)
    threshold = (1 - alpha) * (cw.sum() + tw)
    if threshold > cw.sum():
        return float("inf")
    order = np.argsort(scores)
    idx = np.searchsorted(np.cumsum(cw[order]), threshold, side="left")
    return float(scores[order[min(idx, len(scores) - 1)]])


def plot_outputs(df, metrics):
    plt.style.use("seaborn-v0_8-whitegrid")
    ordered = df.sort_values("actual_rul").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(13, 6)); x = np.arange(len(ordered))
    ax.fill_between(x, ordered.standard_lower_90, ordered.standard_upper_90, alpha=.18, label="Standard 90%")
    ax.fill_between(x, ordered.adaptive_lower_90, ordered.adaptive_upper_90, alpha=.25, label="Adaptive 90%")
    ax.plot(x, ordered.actual_rul, "k.", label="Actual RUL"); ax.plot(x, ordered.predicted_rul, color="tab:red", marker=".", label="MC mean")
    ax.set(title="Phase 4 conformal intervals (test engines sorted by actual RUL)", xlabel="Engine rank", ylabel="RUL (cycles)"); ax.legend(); fig.tight_layout(); fig.savefig(OUT / "conformal_intervals_sorted.png", dpi=220); plt.close(fig)

    rows = metrics["intervals"]
    labels = ["Standard 90%", "Adaptive 90%", "Standard 95%", "Adaptive 95%"]
    cov = [rows[k]["overall"]["coverage"] for k in ("standard_90", "adaptive_90", "standard_95", "adaptive_95")]
    wid = [rows[k]["overall"]["average_width"] for k in ("standard_90", "adaptive_90", "standard_95", "adaptive_95")]
    fig, axs = plt.subplots(1, 2, figsize=(13, 5)); axs[0].bar(labels, cov); axs[0].axhline(.9, ls="--", c="gray", label="90% target"); axs[0].axhline(.95, ls=":", c="black", label="95% target"); axs[0].set(title="Empirical coverage", ylabel="Fraction"); axs[0].legend()
    axs[1].bar(labels, wid, color="tab:orange"); axs[1].set(title="Average interval width", ylabel="Cycles")
    for ax in axs: ax.tick_params(axis="x", rotation=25); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "coverage_and_width_comparison.png", dpi=220); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6)); ax.scatter(df.actual_rul, df.lower_bound_95, c=np.where(df.predicted_rul > df.actual_rul, "tab:red", "tab:blue"), alpha=.8, label="Blue: not overpredicted; red: overpredicted")
    limit = max(float(df.actual_rul.max()), float(df.predicted_rul.max())); ax.plot([0, limit], [0, limit], "k--", label="Actual = lower bound"); ax.set(title="Decision-aware 95% lower RUL bounds", xlabel="Actual RUL (cycles)", ylabel="Lower bound (cycles)"); ax.legend(); fig.tight_layout(); fig.savefig(OUT / "decision_aware_lower_bounds.png", dpi=220); plt.close(fig)

    shift = metrics["shift_robustness"]
    names = ["Clean", "Mild Shift", "Severe Shift"]
    fig, ax = plt.subplots(figsize=(9, 5)); ax.plot(names, [shift[n]["standard_90"]["coverage"] for n in names], "o-", label="Standard SCP")
    ax.plot(names, [shift[n]["weighted_90"]["coverage"] for n in names], "s-", label="Weighted SCP")
    ax.axhline(.9, ls="--", color="gray", label="90% target"); ax.set(title="Coverage under simulated sensor drift", xlabel="Test condition", ylabel="Empirical coverage"); ax.legend(); fig.tight_layout(); fig.savefig(OUT / "shift_robustness_coverage.png", dpi=220); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED); np.random.seed(SEED)
    xcal = np.load(DATA / "X_calibration.npy"); ycal = np.load(DATA / "y_calibration.npy").astype(float)
    ecal = np.load(DATA / "calibration_engine_ids.npy")
    xtest = np.load(DATA / "X_test.npy"); ytest = np.load(DATA / "y_test.npy").astype(float)
    etest = np.load(DATA / "test_engine_ids.npy")
    assert xcal.shape == (3490, 30, 15), f"Expected (3490,30,15), found {xcal.shape}"
    assert len(ycal) == 3490 and len(np.unique(ecal)) == 20
    assert xtest.shape == (100, 30, 15) and len(ytest) == len(etest) == 100
    metadata = json.loads((DATA / "preprocessing_metadata.json").read_text())
    phase3 = json.loads((ROOT / "results" / "phase3" / "phase3_report.json").read_text())
    assert set(metadata["calibration_engine_ids"]) == set(phase3["calibration_engine_ids_untouched"])
    assert not set(metadata["calibration_engine_ids"]) & set(phase3["development_train_engine_ids"])
    # Load only frozen weights; no optimizer, training, or scaler fitting is performed.
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = BaselineLSTM(); model.load_state_dict(checkpoint["state_dict"]); model.eval()
    pcal, scal = predict_mc(model, xcal); ptest, stest = predict_mc(model, xtest, 5000)
    assert all(np.isfinite(a).all() for a in (pcal, scal, ptest, stest))
    abs_scores = np.abs(ycal - pcal); signed_scores = pcal - ycal
    masks = regimes(ytest)
    metrics = {"sample_counts": {"calibration_windows": int(len(xcal)), "calibration_engines": int(len(np.unique(ecal))), "test_engines": int(len(xtest))},
               "model": {"checkpoint": str(CHECKPOINT.relative_to(ROOT)), "framework": "PyTorch", "weights_retrained": False, "mc_dropout_passes": PASSES}, "intervals": {}, "safety": {}, "shift_robustness": {}}
    intervals = {}
    for alpha in ALPHAS:
        level = int(round((1-alpha)*100)); q = finite_quantile(abs_scores, alpha)
        qnorm = finite_quantile(abs_scores / scal, alpha)
        slo, shi = np.maximum(0, ptest-q), ptest+q
        alo, ahi = np.maximum(0, ptest-qnorm*stest), ptest+qnorm*stest
        intervals[f"standard_{level}"] = (slo, shi); intervals[f"adaptive_{level}"] = (alo, ahi)
        key_s, key_a = f"standard_{level}", f"adaptive_{level}"
        metrics["intervals"][key_s] = {"quantile": q, "overall": interval_metrics(ytest, slo, shi), "by_regime": {k: interval_metrics(ytest[v], slo[v], shi[v]) for k,v in masks.items()}}
        metrics["intervals"][key_a] = {"normalized_quantile": qnorm, "overall": interval_metrics(ytest, alo, ahi), "by_regime": {k: interval_metrics(ytest[v], alo[v], ahi[v]) for k,v in masks.items()}}
        assert np.all(slo >= 0) and np.all(alo >= 0) and np.all(slo <= ptest) and np.all(ptest <= shi) and np.all(alo <= ptest) and np.all(ptest <= ahi)
        assert 0 < metrics["intervals"][key_s]["overall"]["coverage"] < 1
        assert 0 < metrics["intervals"][key_a]["overall"]["coverage"] < 1

    # One-sided upper quantile of overprediction errors gives a lower RUL bound.
    qlower = {str(int((1-a)*100)): finite_quantile(signed_scores, a) for a in ALPHAS}
    lower = {level: np.maximum(0, ptest-q) for level,q in qlower.items()}
    for level, bound in lower.items():
        metrics["safety"][level] = {"error_quantile": qlower[level], "safe_coverage": float(np.mean(ytest >= bound)), "unsafe_count": int(np.sum(ytest < bound)),
                                    "average_safety_buffer": float(np.mean(ptest-bound))}
    i67 = np.flatnonzero(etest == 67)
    if len(i67):
        i = int(i67[0]); metrics["safety"]["engine_67"] = {"actual_rul": float(ytest[i]), "predicted_rul": float(ptest[i]), "lower_bound_95": float(lower["95"][i]), "protected": bool(ytest[i] >= lower["95"][i])}

    # Simulate a constant additive drift ramp + independent noise in selected sensors.
    scores = np.abs(ycal-pcal); calfeat = feature_summary(xcal)
    for name, shifted in (("Mild Shift", make_shift(xtest, "mild")), ("Severe Shift", make_shift(xtest, "severe"))):
        pshift, _ = predict_mc(model, shifted, 9000 if name.startswith("Mild") else 11000)
        stdlo, stdhi = np.maximum(0, pshift-finite_quantile(scores, .10)), pshift+finite_quantile(scores, .10)
        # Equal-sized source/target samples make classifier posterior odds estimate density ratio.
        rng = np.random.default_rng(SEED); source_idx = rng.choice(len(xcal), size=len(shifted), replace=False)
        target_feat = feature_summary(shifted); source_feat = calfeat[source_idx]
        scaler = StandardScaler().fit(np.vstack([source_feat, target_feat]))
        clf = LogisticRegression(max_iter=1000, random_state=SEED).fit(scaler.transform(np.vstack([source_feat,target_feat])), np.r_[np.zeros(len(source_feat)), np.ones(len(target_feat))])
        p_domain = np.clip(clf.predict_proba(scaler.transform(target_feat))[:,1], 1e-5, 1-1e-5)
        test_weights = p_domain/(1-p_domain)
        # Apply the same density ratio model to calibration points for weighted score distribution.
        pcal_domain = np.clip(clf.predict_proba(scaler.transform(calfeat))[:,1], 1e-5, 1-1e-5)
        cal_weights = pcal_domain/(1-pcal_domain)
        wlo = np.zeros(len(ytest)); whi = np.zeros(len(ytest)); fallback_count = 0
        for j in range(len(ytest)):
            q = weighted_quantile(scores, cal_weights, test_weights[j], .10)
            # If the test-point atom consumes the weighted tail mass, exact weighted
            # CP says +inf (no support overlap). Keep output finite using the maximum
            # observed score and explicitly report this conservative-but-not-guaranteed fallback.
            if not np.isfinite(q):
                q = float(np.max(scores)); fallback_count += 1
            wlo[j], whi[j] = max(0, pshift[j]-q), pshift[j]+q
        metrics["shift_robustness"][name] = {"standard_90": interval_metrics(ytest,stdlo,stdhi), "weighted_90": interval_metrics(ytest,wlo,whi),
            "mean_domain_probability": float(p_domain.mean()), "domain_classifier_accuracy": float(clf.score(scaler.transform(np.vstack([source_feat,target_feat])),np.r_[np.zeros(len(source_feat)),np.ones(len(target_feat))])),
            "standard_average_width": float(np.mean(stdhi-stdlo)), "weighted_average_width": float(np.mean(whi-wlo)),
            "finite_support_fallback_count": fallback_count, "finite_support_fallback": "infinite weighted quantiles replaced by maximum finite calibration residual; no formal guarantee for these points"}
    metrics["shift_robustness"]["Clean"] = {"standard_90": interval_metrics(ytest,*intervals["standard_90"]), "weighted_90": interval_metrics(ytest,*intervals["standard_90"]), "note": "Clean weighted baseline equals standard interval; weighting is only applied to shifted domains."}

    lo90,hi90 = intervals["standard_90"]; alo90,ahi90 = intervals["adaptive_90"]
    lo95,hi95 = intervals["standard_95"]
    df = pd.DataFrame({"engine_id": etest, "actual_rul": ytest, "predicted_rul": ptest, "mc_std": stest,
        "standard_lower_90": lo90, "standard_upper_90": hi90, "adaptive_lower_90": alo90, "adaptive_upper_90": ahi90,
        "standard_lower_95": lo95, "standard_upper_95": hi95, "lower_bound_90": lower["90"], "lower_bound_95": lower["95"]})
    assert np.isfinite(df.select_dtypes(include=[np.number]).to_numpy()).all()
    df.to_csv(OUT / "phase4_test_intervals.csv", index=False)
    metrics["validation"] = {"all_outputs_finite": True, "bounds_nonnegative_and_ordered": True, "model_weights_unchanged": True,
        "calibration_used_for_inference_and_residuals_only": True, "coverage_in_open_unit_interval": True}
    (OUT / "phase4_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    plot_outputs(df, metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
