"""Interactive demonstration dashboard for the FD001 RUL project.

Academic simulation only: the maintenance action thresholds and costs shown here
are proposed demonstration parameters, not certified aviation maintenance standards.
The Phase 3 PyTorch checkpoint is loaded read-only and is never retrained.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from phase4_conformal import BaselineLSTM, predict_mc  # noqa: E402
from phase5_robustness_testing import sensor_dropout, sensor_drift, stuck_sensors, condition_shift  # noqa: E402
from phase6_maintenance_system import recommend_maintenance  # noqa: E402

DATA = ROOT / "data" / "processed"
MODEL_PATH = ROOT / "models" / "phase3" / "fd001_baseline_lstm.pt"
SCALER_PATH = ROOT / "models" / "scaler" / "standard_scaler_fd001.joblib"
RESULTS = ROOT / "results"
DISCLAIMER = ("Demonstration only: 30- and 50-cycle thresholds, a 30-cycle planning horizon, "
              "₹10,000 preventive maintenance, and ₹1,00,000 unexpected breakdown are proposed "
              "academic simulation parameters—not certified aviation maintenance standards.")
SENSORS = [f"sensor_{i}" for i in (2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]
KEY_SENSORS = ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_11", "sensor_12", "sensor_15"]
INTERVALS = ["Adaptive Conformal 90%", "Adaptive Conformal 95%", "Standard Conformal 90%",
             "Decision-Aware Safety Lower Bound 95%"]
FAULTS = ["None (Clean)", "Sensor Dropout 20%", "Sensor Dropout 40%", "Sensor Drift Moderate",
          "Stuck Sensor (3 sensors)", "Condition Shift Moderate"]


@st.cache_resource
def load_model():
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model = BaselineLSTM()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


@st.cache_resource
def load_scaler():
    return joblib.load(SCALER_PATH)


@st.cache_data
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def load_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data
def load_raw_test(path: str) -> pd.DataFrame:
    columns = ["unit_id", "time_cycles", "setting_1", "setting_2", "setting_3"] + [f"sensor_{i}" for i in range(1, 22)]
    raw = pd.read_csv(path, sep=r"\s+", header=None, names=columns)
    return raw.sort_values(["unit_id", "time_cycles"]).reset_index(drop=True)


@st.cache_data
def load_test_arrays():
    return np.load(DATA / "X_test.npy"), np.load(DATA / "test_engine_ids.npy"), np.load(DATA / "test_end_cycles.npy")


@st.cache_data
def load_test_targets():
    return np.load(DATA / "y_test.npy")


@st.cache_data
def load_phase4_intervals():
    return load_csv(str(RESULTS / "phase4" / "phase4_test_intervals.csv"))


def mc_inference(model, x: np.ndarray, seed_offset: int = 0):
    # Work on a private model copy because MC dropout toggles module training state.
    local = copy.deepcopy(model)
    pred, std = predict_mc(local, np.asarray(x, dtype=np.float32), seed_offset=seed_offset)
    local.eval()
    return float(pred[0]), float(max(std[0], 1e-6))


def corrupt_window(window: np.ndarray, fault: str) -> np.ndarray:
    batch = window[np.newaxis, :, :].astype(np.float32, copy=True)
    if fault == "Sensor Dropout 20%":
        return sensor_dropout(batch, .20, 144)[0]
    if fault == "Sensor Dropout 40%":
        return sensor_dropout(batch, .40, 145)[0]
    if fault == "Sensor Drift Moderate":
        return sensor_drift(batch, 1.0)[0]
    if fault == "Stuck Sensor (3 sensors)":
        return stuck_sensors(batch, 3, 344)[0]
    if fault == "Condition Shift Moderate":
        return condition_shift(batch, .50, 1.25, 444)[0]
    return batch[0]


@st.cache_data(show_spinner="Running 50-pass MC Dropout inference…")
def infer_fault(_model, window: np.ndarray, fault: str, engine_id: int):
    damaged = corrupt_window(window, fault)
    pred, std = mc_inference(_model, damaged[None, ...], seed_offset=12000 + int(engine_id))
    return damaged, pred, std


def interval_values(row: pd.Series, method: str, prediction: float | None = None, sigma: float | None = None):
    pred = float(row.predicted_rul if prediction is None else prediction)
    sd = float(row.mc_std if sigma is None else sigma)
    metrics = load_json(str(RESULTS / "phase4" / "phase4_metrics.json"))
    if method == "Adaptive Conformal 90%":
        q = float(metrics["intervals"]["adaptive_90"]["normalized_quantile"]); return max(0, pred-q*sd), pred+q*sd
    if method == "Adaptive Conformal 95%":
        q = float(metrics["intervals"]["adaptive_95"]["normalized_quantile"]); return max(0, pred-q*sd), pred+q*sd
    if method == "Standard Conformal 90%":
        q = float(metrics["intervals"]["standard_90"]["quantile"]); return max(0, pred-q), pred+q
    q = float(metrics["safety"]["95"]["error_quantile"]); return max(0, pred-q), pred


def action_status(lower: float):
    if lower > 50:
        return "HEALTHY — Normal Monitoring", "#15803d", "The conservative lower bound remains above 50 cycles. Continue routine operation and telemetry logging."
    if lower >= 30:
        return "DEGRADING — Schedule Inspection", "#b45309", "The lower bound is between 30 and 50 cycles. Arrange a planned inspection and prepare parts."
    return "CRITICAL — Urgent Maintenance Review", "#b91c1c", "The lower bound is below 30 cycles. Escalate for immediate engineering review before continued operation."


def score_nasa(y_true, y_pred):
    diff = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.where(diff < 0, np.exp(-diff / 13.0) - 1, np.exp(diff / 10.0) - 1).sum())


def load_robustness_table():
    path = RESULTS / "phase5" / "phase5_comparison_table.csv"
    if path.exists():
        frame = pd.read_csv(path)
    else:
        result = load_json(str(RESULTS / "phase5" / "phase5_robustness_results.json"))
        entries = []
        for name, values in result["conditions"].items():
            entries.append({"condition": name, "category": values["category"], "severity_label": values["severity_label"],
                            "rmse_cycles": values["rmse_cycles"], "mae_cycles": values["mae_cycles"],
                            "standard_90_coverage": values["standard_90_coverage"], "adaptive_90_coverage": values["adaptive_90_coverage"],
                            "safe_95_coverage": values["safe_95_coverage"], "mean_mc_std_cycles": values["mean_mc_std_cycles"],
                            "adaptive_90_average_width": values["adaptive_90_average_width"]})
        frame = pd.DataFrame(entries)
    return frame


def fleet_cost(actual, trigger, preventive, breakdown, horizon):
    trigger = np.asarray(trigger, dtype=bool)
    interventions = int(trigger.sum())
    failures = int(np.sum((~trigger) & (actual <= horizon)))
    total = interventions*preventive + failures*breakdown
    return {"interventions": interventions, "breakdowns": failures, "total": int(total)}


st.set_page_config(page_title="Shift-Robust RUL | FD001", page_icon="✈️", layout="wide", initial_sidebar_state="expanded")
try:
    model = load_model()
    scaler = load_scaler()
    p4 = load_phase4_intervals()
    p4metrics = load_json(str(RESULTS / "phase4" / "phase4_metrics.json"))
    p3metrics = load_json(str(RESULTS / "phase3" / "phase3_report.json"))
    recommendations = load_csv(str(RESULTS / "phase6" / "phase6_engine_recommendations.csv"))
    policy_summary = load_csv(str(RESULTS / "phase6" / "phase6_policy_summary.csv"))
    robustness = load_robustness_table()
    raw = load_raw_test(str(ROOT / "Dataset(CMAPSS)" / "test_FD001.txt"))
    x_test, test_ids, end_cycles = load_test_arrays()
    y_test = load_test_targets()
except Exception as exc:
    st.error(f"Could not load project artifacts: {exc}")
    st.info("Confirm that the project requirements are installed and all Phase 3–6 artifact paths exist.")
    st.stop()

# Fixed Phase 3 benchmark predictions are used for published benchmark metrics.
phase3_predictions = load_csv(str(RESULTS / "phase3" / "test_predictions.csv"))
if "actual_rul" not in phase3_predictions.columns:
    phase3_predictions = phase3_predictions.rename(columns={"actual_rul": "actual_rul"})
y_bench = phase3_predictions["actual_rul"].to_numpy(float)
p_bench = phase3_predictions["predicted_rul"].to_numpy(float)
rmse = float(np.sqrt(mean_squared_error(y_bench, p_bench)))
mae = float(mean_absolute_error(y_bench, p_bench))
r2 = float(r2_score(y_bench, p_bench))
nasa_total = score_nasa(y_bench, p_bench)

st.title("✈️ Shift-Robust, Decision-Aware Uncertainty Quantification for RUL Prediction")
st.caption("Interactive Predictive Maintenance & Conformal Uncertainty Decision System — NASA C-MAPSS FD001")
cols = st.columns(4)
for col, value, label in zip(cols, ("100", f"{rmse:.2f} cycles", "20.0 cycles", "38.9%"),
                             ("Total Test Engines", "Test RMSE", "Adaptive 90% Low-RUL Width", "Fleet Cost Reduction vs. Point Policy")):
    col.metric(label, value, border=True)

with st.sidebar:
    st.title("🎛️ Demo controls")
    st.caption("Choose an engine, interval, and optional sensor fault.")
    presets = {"Healthy Engine (#1)": 1, "Saved by Uncertainty (#40)": 40,
               "High-Variance Outlier (#67)": 67, "Critical Near-Failure (#20)": 20}
    preset_cols = st.columns(2)
    for i, (label, engine) in enumerate(presets.items()):
        if preset_cols[i % 2].button(label, key=f"preset_{engine}", width="stretch"):
            st.session_state.engine_id = engine
    selected_id = st.selectbox("Test Engine ID", list(range(1, 101)), index=0, key="engine_id")
    interval_method = st.selectbox("Active interval method", INTERVALS, index=0)
    reveal_truth = st.checkbox("Reveal Actual RUL (Evaluation Mode)", value=True)
    fault = st.selectbox("Live What-If Sensor Fault", FAULTS, index=0)
    st.caption("Live fault inference runs 50 MC Dropout passes on the selected engine window.")

row = p4.loc[p4.engine_id == selected_id].iloc[0]
position = int(np.where(test_ids == selected_id)[0][0])
clean_window = x_test[position].astype(np.float32)
if fault != "None (Clean)":
    active_window, live_pred, live_std = infer_fault(model, clean_window, fault, selected_id)
    prediction, sigma = live_pred, live_std
else:
    active_window = clean_window.copy()
    prediction, sigma = float(row.predicted_rul), float(row.mc_std)
lower, upper = interval_values(row, interval_method, prediction, sigma)
if interval_method == "Decision-Aware Safety Lower Bound 95%":
    action_lower = lower
else:
    action_lower = lower
action = recommend_maintenance(prediction, action_lower, upper)
badge_text, badge_color, summary = action_status(action_lower)
actual = float(row.actual_rul)

tabs = st.tabs(["1 · Engine Overview", "2 · RUL Prediction", "3 · Uncertainty", "4 · Sensor Monitoring",
                "5 · Model Performance", "6 · Robustness", "7 · Maintenance & Costs"])

with tabs[0]:
    st.subheader("Engine overview")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Selected Engine", f"#{selected_id}")
    c2.metric("Last Observed Cycle", f"{int(end_cycles[position])}")
    c3.metric("Active Condition", "Clean" if fault == "None (Clean)" else fault)
    c4.metric("Decision Lower Bound", f"{action_lower:.1f} cycles")
    if badge_color == "#15803d":
        st.success(badge_text)
    elif badge_color == "#b45309":
        st.warning(badge_text)
    else:
        st.error(badge_text)
    st.write(summary + (f" The selected interval rule is **{interval_method}**."))
    st.caption("The displayed health tier is a simulated decision aid and is not operational aviation guidance.")

with tabs[1]:
    st.subheader("RUL prediction")
    c1,c2,c3 = st.columns(3)
    c1.metric("Phase 3 Point Prediction", f"{float(row.predicted_rul):.1f} cycles", border=True)
    c2.metric("Current MC Mean Prediction", f"{prediction:.1f} cycles", f"{prediction-float(row.predicted_rul):+.1f} vs saved clean", border=True)
    if reveal_truth:
        c3.metric("Actual RUL", f"{actual:.0f} cycles", f"Prediction error {prediction-actual:+.1f}", border=True)
    else:
        c3.metric("Actual RUL", "Hidden")
    fig = go.Figure(go.Indicator(mode="gauge+number", value=float(np.clip(prediction,0,125)), title={"text":"Predicted RUL (cycles)"},
        gauge={"axis":{"range":[0,125]},"bar":{"color":"#087e8b"},"steps":[{"range":[0,30],"color":"#fee2e2"},{"range":[30,50],"color":"#fef3c7"},{"range":[50,125],"color":"#dcfce7"}],
               "threshold":{"line":{"color":"#b91c1c","width":4},"value":30,"thickness":.8}}))
    fig.add_vline(x=50, line_dash="dash", line_color="#b45309", annotation_text="Inspection 50")
    fig.update_layout(height=300, margin=dict(l=20,r=20,t=50,b=20)); st.plotly_chart(fig, width="stretch", key="rul_gauge", alt="Selected engine's predicted remaining life on a 0–125 cycle gauge with 30- and 50-cycle decision bands.")
    st.caption("The yellow band marks the proposed inspection threshold at 50 cycles; red begins below 30 cycles.")

with tabs[2]:
    st.subheader("Conformal uncertainty")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Lower Bound", f"{lower:.1f}", border=True); c2.metric("Upper Bound", f"{upper:.1f}", border=True)
    c3.metric("Interval Width", f"{upper-lower:.1f} cycles", border=True); c4.metric("MC Dropout σ̂", f"{sigma:.2f}", border=True)
    methods_to_show = ["Adaptive Conformal 90%", "Standard Conformal 90%", "Adaptive Conformal 95%", "Decision-Aware Safety Lower Bound 95%"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[prediction], y=["Point prediction"], mode="markers", marker=dict(size=13,color="#152f45"), name="MC mean"))
    for method in methods_to_show:
        lo, hi = interval_values(row, method, prediction, sigma)
        fig.add_trace(go.Scatter(x=[lo,hi], y=[method,method], mode="lines+markers", line=dict(width=8), name=method,
                                 hovertemplate="Bound %{x:.1f} cycles<extra>%{y}</extra>"))
    fig.add_vline(x=30, line_dash="dash", line_color="#b91c1c", annotation_text="Urgent <30")
    fig.add_vline(x=50, line_dash="dash", line_color="#b45309", annotation_text="Inspect ≤50")
    fig.update_layout(height=410, xaxis_title="RUL (cycles)", showlegend=False, margin=dict(l=20,r=20,t=35,b=20)); st.plotly_chart(fig, width="stretch", key="interval_comparison", alt="Prediction intervals compare the point estimate with standard and adaptive conformal bounds and the safety lower bound.")
    with st.expander("How to explain adaptive intervals to the panel"):
        st.write("Split Conformal uses errors on held-out calibration engines to set a correction scale. Adaptive Conformal divides those errors by the model’s MC Dropout spread first, then scales each engine’s interval by its own spread: calmer predictions can receive narrower intervals and more uncertain predictions wider ones. This is an empirical uncertainty visualization; our Phase 5 drift experiment showed MC Dropout can become overconfident under severe sensor drift.")

with tabs[3]:
    st.subheader("Sensor monitoring")
    engine_raw = raw.loc[raw.unit_id == selected_id].copy()
    engine_raw[SENSORS] = scaler.transform(engine_raw[SENSORS])
    selected_sensors = st.multiselect("Sensors to inspect", SENSORS, default=[s for s in KEY_SENSORS if s in SENSORS])
    view = st.radio("Trajectory scale", ["Standardized (model input)", "Raw sensor values"], horizontal=True)
    chart_frame = engine_raw.tail(30).copy() if fault != "None (Clean)" else engine_raw.copy()
    if view == "Raw sensor values":
        # Invert using the saved scaler, without fitting anything.
        shown = chart_frame.copy(); shown[SENSORS] = scaler.inverse_transform(chart_frame[SENSORS])
        y_label = "Raw sensor reading"
    else:
        shown = chart_frame.copy(); y_label = "Standardized sensor reading"
    fig = go.Figure()
    for sensor in selected_sensors:
        fig.add_trace(go.Scatter(x=shown.time_cycles, y=shown[sensor], mode="lines", name=f"{sensor} clean"))
        if fault != "None (Clean)" and sensor in SENSORS:
            sensor_idx = SENSORS.index(sensor)
            fault_values = active_window[:, sensor_idx]
            if view == "Raw sensor values":
                fault_values = scaler.inverse_transform(active_window)[..., sensor_idx]
            fig.add_trace(go.Scatter(x=engine_raw.tail(30).time_cycles, y=fault_values, mode="lines", line=dict(dash="dash"), name=f"{sensor} faulted"))
    fig.update_layout(height=420, xaxis_title="Cycle", yaxis_title=y_label, legend_title="Sensor"); st.plotly_chart(fig, width="stretch", key="sensor_history", alt="Selected sensor trends show the full engine history and overlay simulated faulted readings for the final 30 cycles.")
    current = engine_raw.iloc[-1]
    sensor_table = pd.DataFrame({"Sensor": SENSORS, "Current standardized reading": [float(current[s]) for s in SENSORS], "Healthy reference (training mean)": [0.0]*len(SENSORS)})
    sensor_table["Deviation (σ)" ] = sensor_table["Current standardized reading"]
    sensor_table["Flag"] = np.where(sensor_table["Deviation (σ)"].abs() >= 2, "Potential anomaly", "Within ±2σ")
    st.dataframe(sensor_table[sensor_table.Sensor.isin(selected_sensors)], hide_index=True, width="stretch", alt="Selected engine sensor readings compared with the standardized training mean.")
    with st.expander("Sensor notes"):
        st.write("The saved StandardScaler transforms each retained channel using development-training statistics. A displayed standardized value near zero is near its training mean; deviations are diagnostic context, not validated fault thresholds.")

with tabs[4]:
    st.subheader("Model performance — official FD001 test set")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("RMSE", f"{rmse:.2f} cycles"); c2.metric("MAE", f"{mae:.2f} cycles")
    c3.metric("R²", f"{r2:.3f}"); c4.metric("NASA PHM08 Score", f"{nasa_total:.1f}", f"Mean {nasa_total/len(y_bench):.2f} / engine")
    scatter = phase3_predictions.copy()
    selected = scatter.loc[scatter.engine_id == selected_id]
    fig = px.scatter(scatter, x="actual_rul", y="predicted_rul", hover_data=["engine_id"], opacity=.72, title="Actual vs. predicted RUL — all 100 test engines")
    maximum = max(float(scatter.actual_rul.max()),float(scatter.predicted_rul.max()))
    fig.add_trace(go.Scatter(x=[0,maximum],y=[0,maximum],mode="lines",line=dict(dash="dash",color="gray"),name="Ideal prediction"))
    fig.add_trace(go.Scatter(x=selected.actual_rul,y=selected.predicted_rul,mode="markers",marker=dict(symbol="star",size=20,color="#e63946",line=dict(width=1,color="white")),name=f"Selected Engine #{selected_id}"))
    fig.update_layout(xaxis_title="Actual RUL",yaxis_title="Predicted RUL",height=450); st.plotly_chart(fig,width="stretch",key="test_scatter",alt="Actual versus predicted RUL across the 100 test engines; the selected engine is highlighted as a star.")
    with st.expander("How to explain the NASA PHM08 score"):
        st.write("The NASA score penalizes late predictions exponentially: predicting more remaining life than an engine truly has increases cost faster than an equally sized early prediction. That reflects maintenance risk—late warnings can leave too little time to act.")

with tabs[5]:
    st.subheader("Robustness analysis")
    category = st.selectbox("Fault category", ["All", "Sensor Dropout", "Sensor Drift", "Stuck Sensor", "Condition Shift"])
    filtered = robustness if category == "All" else robustness[robustness.category == category]
    c1,c2 = st.columns(2)
    long_acc = filtered.melt(id_vars=["condition","category","severity_label"],value_vars=["rmse_cycles","mae_cycles"],var_name="Metric",value_name="Cycles")
    with c1:
        fig=px.line(long_acc,x="severity_label",y="Cycles",color="Metric",line_dash="category",markers=True,facet_col="category" if category=="All" else None,title="Accuracy deterioration across severity")
        fig.update_layout(height=390); st.plotly_chart(fig,width="stretch",key="robust_accuracy",alt="Phase 5 RMSE and MAE change by fault severity and selected fault category.")
    coverage_cols=["standard_90_coverage","adaptive_90_coverage","safe_95_coverage"]
    long_cov=filtered.melt(id_vars=["condition","category","severity_label"],value_vars=coverage_cols,var_name="Method",value_name="Coverage")
    with c2:
        fig=px.line(long_cov,x="severity_label",y="Coverage",color="Method",line_dash="category",markers=True,facet_col="category" if category=="All" else None,title="Coverage reliability")
        fig.add_hline(y=.90,line_dash="dash",line_color="gray",annotation_text="90% target"); fig.add_hline(y=.95,line_dash="dot",line_color="black",annotation_text="95% target"); fig.update_yaxes(range=[0,1.02]); fig.update_layout(height=390); st.plotly_chart(fig,width="stretch",key="robust_coverage",alt="Standard and adaptive interval coverage and safety lower-bound coverage by fault severity, with 90% and 95% references.")
    st.dataframe(filtered,hide_index=True,width="stretch",alt="Accuracy and uncertainty coverage metrics across filtered Phase 5 fault conditions.")
    with st.expander("Research takeaway for the panel"):
        st.write("In this project’s fixed test-set simulations, mild 10% dropout was near the clean baseline, while increasing drift caused sharp accuracy and coverage losses. The 95% safety lower bound stayed highly protective in drift and condition-shift trials, but MC Dropout spread decreased under severe drift even while errors rose—evidence that uncertainty alone may miss out-of-distribution sensor behavior and motivates future online shift detection/recalibration.")

with tabs[6]:
    st.subheader("Maintenance recommendation & cost simulation")
    point_action = recommend_maintenance(float(row.predicted_rul), float(row.predicted_rul))
    adaptive_action = recommend_maintenance(prediction, interval_values(row,"Adaptive Conformal 90%",prediction,sigma)[0])
    safe_action = recommend_maintenance(prediction, interval_values(row,"Decision-Aware Safety Lower Bound 95%",prediction,sigma)[0])
    c1,c2,c3=st.columns(3); c1.metric("Point-prediction action",point_action); c2.metric("Adaptive action",adaptive_action); c3.metric("Safety 95% action",safe_action)
    st.warning(DISCLAIMER)
    st.markdown("#### Interactive cost and threshold simulator")
    s1,s2,s3=st.columns(3)
    preventive=s1.slider("Preventive Maintenance Cost (₹)",0,50000,10000,1000)
    breakdown=s2.slider("Unexpected Breakdown Cost (₹)",10000,500000,100000,10000)
    threshold=s3.slider("Urgent Action Threshold (cycles)",5,60,30,1)
    selected_point_flag = prediction < threshold
    selected_adaptive_flag = interval_values(row, "Adaptive Conformal 90%", prediction, sigma)[0] < threshold
    selected_point_cost = preventive if selected_point_flag else (breakdown if actual <= threshold else 0)
    selected_adaptive_cost = preventive if selected_adaptive_flag else (breakdown if actual <= threshold else 0)
    if reveal_truth:
        p_cost, a_cost = st.columns(2)
        p_cost.metric("Selected-engine point-policy simulated cost", f"₹{selected_point_cost:,.0f}", border=True)
        a_cost.metric("Selected-engine adaptive-policy simulated cost", f"₹{selected_adaptive_cost:,.0f}", border=True)
    else:
        st.info("Selected-engine outcome cost is hidden while Actual RUL is hidden; switch on Evaluation Mode to reveal it.")
    policy_signals={"Reactive":np.zeros(100,dtype=bool),"Point Prediction":p4.predicted_rul.to_numpy(float)<threshold,
                    "Standard Conformal":p4.standard_lower_90.to_numpy(float)<threshold,"Adaptive Conformal 90%":p4.adaptive_lower_90.to_numpy(float)<threshold,
                    "Safety Lower Bound 95%":p4.lower_bound_95.to_numpy(float)<threshold}
    costs={name:fleet_cost(p4.actual_rul.to_numpy(float),signal,preventive,breakdown,threshold) for name,signal in policy_signals.items()}
    cost_frame=pd.DataFrame([{"Policy":name,"Preventive maintenance":value["interventions"]*preventive,"Unexpected breakdown":value["breakdowns"]*breakdown,"Total Fleet Cost":value["total"]} for name,value in costs.items()])
    spend=costs["Point Prediction"]["total"]-costs["Adaptive Conformal 90%"]["total"]
    prevented = costs["Point Prediction"]["breakdowns"] - costs["Adaptive Conformal 90%"]["breakdowns"]
    a,b,c,d=st.columns(4); a.metric("Adaptive cost",f"₹{costs['Adaptive Conformal 90%']['total']:,.0f}"); b.metric("Point policy cost",f"₹{costs['Point Prediction']['total']:,.0f}"); c.metric("Savings vs point",f"₹{spend:,.0f}"); d.metric("Breakdowns prevented vs point",str(prevented))
    fig=px.bar(cost_frame,x="Policy",y=["Preventive maintenance","Unexpected breakdown"],barmode="stack",text_auto=True,title="Fleet policy cost comparison")
    fig.update_layout(yaxis_title="Fleet cost (₹)",height=410); st.plotly_chart(fig,width="stretch",key="fleet_costs",alt="Stacked preventive maintenance and unexpected breakdown costs for each fleet policy under the selected simulator assumptions.")
    st.dataframe(cost_frame,hide_index=True,width="stretch",alt="Preventive maintenance and breakdown cost totals for each simulated fleet policy.")
    st.caption("Reference Phase 6 baseline at default assumptions: Reactive ₹25,00,000 · Point ₹5,40,000 · Standard ₹3,50,000 · Adaptive ₹3,30,000.")
    with st.expander("How to explain the cost model"):
        st.write("For each engine, an early intervention costs the preventive amount. Engines not flagged urgently but with actual RUL inside the planning horizon incur the breakdown amount. The simulator compares policies under the same horizon and user-selected costs; it is an illustrative cost model, not a validated airline economics estimate.")

