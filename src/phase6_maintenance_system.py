"""Phase 6: academic maintenance triage and cost simulation for FD001.

DISCLAIMER: action thresholds (30 and 50 cycles), the 30-cycle horizon, and costs
(₹10,000 / ₹1,00,000) are proposed demonstration parameters for academic simulation,
not certified aviation maintenance standards or operational maintenance advice.
The Phase 3 checkpoint and Phase 4 calibration quantiles are read-only.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from phase4_conformal import ROOT, DATA, CHECKPOINT, BaselineLSTM, predict_mc
from phase5_robustness_testing import sensor_dropout, condition_shift

OUT = ROOT / "results" / "phase6"
PREVENTIVE_COST = 10_000
BREAKDOWN_COST = 100_000
HORIZON = 30
DISCLAIMER = ("Threshold values (30 and 50 cycles), the 30-cycle planning horizon, and costs "
              "(₹10,000 preventive maintenance and ₹1,00,000 unexpected breakdown) are "
              "proposed demonstration parameters for academic simulation, not certified aviation maintenance standards.")
ACTION_LABELS = ("Normal Monitoring", "Schedule Inspection", "Urgent Maintenance Review")


def recommend_maintenance(predicted_rul: float, lower_bound: float, upper_bound: float | None = None) -> str:
    """Choose triage using only the conservative lower RUL bound.

    Upper bound is accepted for convenient interval-oriented calling/reporting but
    does not affect the rule. Demonstration thresholds are not aviation standards.
    """
    del predicted_rul, upper_bound
    if lower_bound > 50:
        return "Normal Monitoring"
    if lower_bound >= 30:
        return "Schedule Inspection"
    return "Urgent Maintenance Review"


def triage_counts(values: np.ndarray) -> dict[str, int]:
    actions = [recommend_maintenance(0.0, float(v)) for v in values]
    return {label: actions.count(label) for label in ACTION_LABELS}


def simulate_policy(actual, trigger, preventive_cost=PREVENTIVE_COST, breakdown_cost=BREAKDOWN_COST, horizon=HORIZON):
    """Flagged engines receive early maintenance; only unflagged near-failures break down."""
    trigger = np.asarray(trigger, dtype=bool)
    preventive = int(trigger.sum())
    breakdown = int(np.sum((~trigger) & (actual <= horizon)))
    total = preventive * preventive_cost + breakdown * breakdown_cost
    unused = float(np.mean(actual[trigger])) if preventive else 0.0
    return {"preventive_interventions": preventive, "unexpected_breakdowns": breakdown,
            "preventive_cost_inr": int(preventive * preventive_cost), "breakdown_cost_inr": int(breakdown * breakdown_cost),
            "total_fleet_cost_inr": int(total), "average_cost_per_engine_inr": float(total / len(actual)),
            "average_premature_rul_lost_cycles": unused}


def make_plots(triage, policy_df, sensitivity, threshold_points):
    plt.style.use("seaborn-v0_8-whitegrid")
    triage_order = ["Point Prediction", "Standard Conformal", "Adaptive Conformal", "Safety Lower Bound 95%"]
    fig, ax = plt.subplots(figsize=(11, 6)); x = np.arange(len(triage_order)); width = .24
    for idx, action in enumerate(ACTION_LABELS):
        vals = [triage[name][action] for name in triage_order]
        bars = ax.bar(x + (idx-1)*width, vals, width, label=action)
        ax.bar_label(bars, padding=2, fontsize=8)
    ax.set_xticks(x, triage_order, rotation=12); ax.set_ylabel("Number of engines")
    ax.set_title("Maintenance triage distribution (demonstration thresholds)"); ax.legend(); ax.grid(axis="y", alpha=.3); fig.tight_layout(); fig.savefig(OUT / "engine_triage_distribution.png", dpi=220); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6)); x = np.arange(len(policy_df)); width = .62
    pm = policy_df.preventive_cost_inr.to_numpy(); bd = policy_df.breakdown_cost_inr.to_numpy()
    ax.bar(x, pm, width, label="Preventive maintenance"); ax.bar(x, bd, width, bottom=pm, label="Unexpected breakdown")
    for i, total in enumerate(policy_df.total_fleet_cost_inr): ax.text(i, total, f"₹{total:,.0f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, policy_df.policy, rotation=15); ax.set_ylabel("Fleet cost (₹)"); ax.set_title("Simulated fleet cost by policy")
    ax.legend(); ax.grid(axis="y", alpha=.3); fig.tight_layout(); fig.savefig(OUT / "policy_cost_comparison.png", dpi=220); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    for _, row in threshold_points.iterrows():
        ax.scatter(row.total_fleet_cost_inr, row.average_premature_rul_lost_cycles, s=65, label=f"{row.policy}, threshold {row.threshold}")
        ax.annotate(f"{row.policy.split()[0]}-{row.threshold}", (row.total_fleet_cost_inr, row.average_premature_rul_lost_cycles), fontsize=7, xytext=(4,4), textcoords="offset points")
    ax.set_xlabel("Total fleet cost (₹)"); ax.set_ylabel("Average unused RUL cycles among interventions"); ax.set_title("Cost vs. conservativeness trade-off"); ax.grid(True, alpha=.35); fig.tight_layout(); fig.savefig(OUT / "cost_vs_conservativeness_tradeoff.png", dpi=220); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for policy, group in sensitivity.groupby("policy"):
        ax.plot(group.breakdown_multiplier, group.total_fleet_cost_inr, marker="o", label=policy)
    ax.set_xticks([5, 10, 20], ["5x (₹50k)", "10x (₹100k)", "20x (₹200k)"])
    ax.set_xlabel("Unexpected breakdown cost multiplier"); ax.set_ylabel("Total fleet cost (₹)")
    ax.set_title("Cost sensitivity: point vs. uncertainty-aware policies"); ax.legend(); ax.grid(True, alpha=.35); fig.tight_layout(); fig.savefig(OUT / "cost_sensitivity_analysis.png", dpi=220); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Explicit demo checks requested by the project brief.
    demo = {"Engine A": recommend_maintenance(80, 70, 90), "Engine B": recommend_maintenance(35, 20, 50)}
    assert demo == {"Engine A": "Normal Monitoring", "Engine B": "Urgent Maintenance Review"}

    source = ROOT / "results" / "phase4" / "phase4_test_intervals.csv"
    p4 = pd.read_csv(source)
    p4metrics = json.loads((ROOT / "results" / "phase4" / "phase4_metrics.json").read_text(encoding="utf-8"))
    p5metrics = json.loads((ROOT / "results" / "phase5" / "phase5_robustness_results.json").read_text(encoding="utf-8"))
    required = {"engine_id", "actual_rul", "predicted_rul", "standard_lower_90", "adaptive_lower_90", "lower_bound_95"}
    assert required.issubset(p4.columns) and len(p4) == 100 and not p4[list(required)].isna().any().any()
    actual = p4.actual_rul.to_numpy(float)
    methods = {"Point Prediction": p4.predicted_rul.to_numpy(float),
               "Standard Conformal": p4.standard_lower_90.to_numpy(float),
               "Adaptive Conformal": p4.adaptive_lower_90.to_numpy(float),
               "Safety Lower Bound 95%": p4.lower_bound_95.to_numpy(float)}
    triage = {name: triage_counts(values) for name, values in methods.items()}
    for counts in triage.values():
        assert sum(counts.values()) == 100 and set(counts) == set(ACTION_LABELS)

    point = p4.predicted_rul.to_numpy(float)
    triggers = {"Policy 1 — Reactive": np.zeros(100, dtype=bool),
                "Policy 2 — Point Prediction": point < HORIZON,
                "Policy 3 — Standard Conformal": p4.standard_lower_90.to_numpy(float) < HORIZON,
                "Policy 4a — Adaptive Conformal 90%": p4.adaptive_lower_90.to_numpy(float) < HORIZON,
                "Policy 4b — Safety Lower Bound 95%": p4.lower_bound_95.to_numpy(float) < HORIZON}
    raw_policy = {name: simulate_policy(actual, mask) for name, mask in triggers.items()}
    reactive_cost = raw_policy["Policy 1 — Reactive"]["total_fleet_cost_inr"]
    point_cost = raw_policy["Policy 2 — Point Prediction"]["total_fleet_cost_inr"]
    policies = []
    for name, result in raw_policy.items():
        result.update({"policy": name,
                       "savings_vs_reactive_inr": reactive_cost - result["total_fleet_cost_inr"],
                       "savings_vs_reactive_percent": 100*(reactive_cost-result["total_fleet_cost_inr"])/reactive_cost if reactive_cost else 0.0,
                       "savings_vs_point_inr": point_cost-result["total_fleet_cost_inr"],
                       "savings_vs_point_percent": 100*(point_cost-result["total_fleet_cost_inr"])/point_cost if point_cost else 0.0})
        assert result["total_fleet_cost_inr"] == result["preventive_interventions"]*PREVENTIVE_COST + result["unexpected_breakdowns"]*BREAKDOWN_COST
        policies.append(result)
    policy_df = pd.DataFrame(policies)

    sensitivity = []
    for multiplier in (5, 10, 20):
        # Requested sensitivity scenarios are ₹50k/₹100k/₹200k with PM fixed at ₹10k.
        breakdown_cost = PREVENTIVE_COST * multiplier
        for name in ("Policy 2 — Point Prediction", "Policy 4a — Adaptive Conformal 90%", "Policy 4b — Safety Lower Bound 95%"):
            row = simulate_policy(actual, triggers[name], breakdown_cost=breakdown_cost)
            sensitivity.append({"breakdown_multiplier": multiplier, "breakdown_unit_cost_inr": breakdown_cost, "policy": name, **row})
    sensitivity_df = pd.DataFrame(sensitivity)

    threshold_points = []
    for threshold in (25, 30, 35, 50):
        for name, arr in (("Point", point), ("Adaptive", p4.adaptive_lower_90.to_numpy(float)), ("Safety95", p4.lower_bound_95.to_numpy(float))):
            row = simulate_policy(actual, arr < threshold)
            threshold_points.append({"policy": name, "threshold": threshold, **row})
    threshold_df = pd.DataFrame(threshold_points)

    # Identify point-safe engines (<30 lower bound) escalated by any bound policy.
    escalations = []
    for idx, row in p4.iterrows():
        if row.predicted_rul >= HORIZON:
            methods_below = [m for m in ("standard_lower_90", "adaptive_lower_90", "lower_bound_95") if row[m] < HORIZON]
            if methods_below:
                escalations.append({"engine_id": int(row.engine_id), "actual_rul": float(row.actual_rul), "predicted_rul": float(row.predicted_rul),
                                    "escalated_by": methods_below, "standard_lower_90": float(row.standard_lower_90),
                                    "adaptive_lower_90": float(row.adaptive_lower_90), "lower_bound_95": float(row.lower_bound_95)})

    # Fault resilience: Phase 5 saved summaries, not per-engine arrays; replay exact deterministic injections.
    clean = np.load(DATA / "X_test.npy").astype(np.float32); y = np.load(DATA / "y_test.npy").astype(float)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = BaselineLSTM(); model.load_state_dict(checkpoint["state_dict"]); model.eval()
    quantiles = p4metrics
    qstd = float(quantiles["intervals"]["standard_90"]["quantile"])
    qadapt = float(quantiles["intervals"]["adaptive_90"]["normalized_quantile"])
    qsafety = float(quantiles["safety"]["95"]["error_quantile"])
    fault_specs = [("Sensor Dropout 20%", sensor_dropout(clean, .20, 42+102), 5200),
                   ("Condition Shift Moderate", condition_shift(clean, .50, 1.25, 42+402), 6100)]
    fault_costs = {}
    for name, damaged, seed_offset in fault_specs:
        prediction, std = predict_mc(model, damaged, seed_offset=seed_offset)
        fault_costs[name] = {}
        fault_masks = {"Policy 2 — Point Prediction": prediction < HORIZON,
                       "Policy 4a — Adaptive Conformal 90%": np.maximum(0, prediction-qadapt*std) < HORIZON,
                       "Policy 4b — Safety Lower Bound 95%": np.maximum(0, prediction-qsafety) < HORIZON}
        for policy_name, mask in fault_masks.items():
            result = simulate_policy(y, mask)
            point_or_recommended = "Policy 2 — Point Prediction" if policy_name.startswith("Policy 2") else "Policy 4 — Decision-Aware"
            fault_costs[name][policy_name] = result
        fault_costs[name]["savings_vs_point_inr_adaptive"] = fault_costs[name]["Policy 2 — Point Prediction"]["total_fleet_cost_inr"] - fault_costs[name]["Policy 4a — Adaptive Conformal 90%"]["total_fleet_cost_inr"]
        fault_costs[name]["savings_vs_point_inr_safety95"] = fault_costs[name]["Policy 2 — Point Prediction"]["total_fleet_cost_inr"] - fault_costs[name]["Policy 4b — Safety Lower Bound 95%"]["total_fleet_cost_inr"]

    triage_rows = []
    for method, values in methods.items():
        for position, row in enumerate(p4.itertuples(index=False)):
            triage_rows.append({"engine_id": cast(int, row.engine_id), "method": method, "action": recommend_maintenance(cast(float, row.predicted_rul), cast(float, values[position]))})
    rec = p4[["engine_id", "actual_rul", "predicted_rul", "adaptive_lower_90", "lower_bound_95"]].copy()
    rec["point_action"] = [recommend_maintenance(v, v) for v in point]
    rec["adaptive_action"] = [recommend_maintenance(float(v), float(v)) for v in p4.adaptive_lower_90]
    rec["safety95_action"] = [recommend_maintenance(float(v), float(v)) for v in p4.lower_bound_95]
    rec["simulated_cost_point"] = [PREVENTIVE_COST if triggers["Policy 2 — Point Prediction"][i] else (BREAKDOWN_COST if actual[i] <= HORIZON else 0) for i in range(100)]
    rec["simulated_cost_adaptive"] = [PREVENTIVE_COST if triggers["Policy 4a — Adaptive Conformal 90%"][i] else (BREAKDOWN_COST if actual[i] <= HORIZON else 0) for i in range(100)]
    rec["simulated_cost_safety95"] = [PREVENTIVE_COST if triggers["Policy 4b — Safety Lower Bound 95%"][i] else (BREAKDOWN_COST if actual[i] <= HORIZON else 0) for i in range(100)]
    rec.to_csv(OUT / "phase6_engine_recommendations.csv", index=False)
    policy_df.to_csv(OUT / "phase6_policy_summary.csv", index=False)
    sensitivity_df.to_csv(OUT / "phase6_cost_sensitivity.csv", index=False)

    result_doc = {"disclaimer": DISCLAIMER, "demonstration_parameters": {"normal_above_cycles": 50, "inspection_from_cycles": 30, "urgent_below_cycles": 30,
         "planning_horizon_cycles": HORIZON, "preventive_cost_inr": PREVENTIVE_COST, "breakdown_cost_inr": BREAKDOWN_COST,
         "parameter_status": "proposed demonstration parameters for academic simulation; not certified aviation standards"},
         "demo_cases": demo, "triage_counts": triage, "point_safe_escalations": escalations,
         "policies": raw_policy, "cost_sensitivity": sensitivity, "fault_condition_costs": fault_costs,
         "threshold_tradeoff": threshold_points,
         "source_files": {"phase4_intervals": str(source.relative_to(ROOT)), "phase4_metrics": "results/phase4/phase4_metrics.json", "phase5_results": "results/phase5/phase5_robustness_results.json"},
         "validation": {"all_100_engines_classified": True, "illustrative_cases_pass": True, "cost_equations_pass": True,
             "no_model_retraining": True, "no_recalibration": True, "csv_numeric_values_finite_and_nonnegative_costs": True}}
    (OUT / "phase6_results.json").write_text(json.dumps(result_doc, indent=2, allow_nan=False), encoding="utf-8")
    make_plots(triage, policy_df, sensitivity_df, threshold_df)
    # Validate exported artifacts after writing.
    for csv_path in OUT.glob("*.csv"):
        exported = pd.read_csv(csv_path)
        assert len(exported) > 0 and not exported.isna().any().any()
        numeric = exported.select_dtypes(include=[np.number]).to_numpy()
        assert np.isfinite(numeric).all()
        for cost_column in [c for c in exported.columns if "cost" in c.lower()]:
            assert (exported[cost_column] >= 0).all(), f"Negative cost in {csv_path.name}:{cost_column}"
    json.loads((OUT / "phase6_results.json").read_text(encoding="utf-8"))
    assert len(rec) == 100 and rec.engine_id.nunique() == 100
    print("Engine A/B demo:", json.dumps(demo))
    print("Triage counts:", json.dumps(triage, indent=2))
    print("Policy cost summary:\n", policy_df[["policy", "preventive_interventions", "unexpected_breakdowns", "total_fleet_cost_inr", "savings_vs_reactive_percent", "savings_vs_point_percent", "average_premature_rul_lost_cycles"]].to_string(index=False))
    print("Fault cost results:", json.dumps(fault_costs, indent=2))
    print("Outputs saved to", OUT)


if __name__ == "__main__":
    main()
