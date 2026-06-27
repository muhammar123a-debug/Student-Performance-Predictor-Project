import joblib
import pandas as pd
import streamlit as st
import numpy as np
import plotly.graph_objects as go
from pathlib import Path

MODEL_PATH = Path(__file__).with_name("best_models.pkl")
FEATURES = [
    "study_hours_per_day",
    "attendance_percentage",
    "mental_health_rating",
    "sleep_hours",
    "part_time_job",
]

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def encode_part_time_job(value: str) -> int:
    value = str(value).strip().lower()
    if value in {"no", "0", "false"}:
        return 0
    if value in {"yes", "1", "true"}:
        return 1
    raise ValueError("Part-time job must be Yes or No")


def predict_score(study_hours, attendance, mental_health, sleep_hours, part_time_job):
    input_data = {
        "study_hours_per_day": float(study_hours),
        "attendance_percentage": float(attendance),
        "mental_health_rating": float(mental_health),
        "sleep_hours": float(sleep_hours),
        "part_time_job": encode_part_time_job(part_time_job),
    }
    df = pd.DataFrame([input_data], columns=FEATURES)
    return model.predict(df)[0]


def plot_feature_impact(feature_name, feature_range, base_values):
    """Generate a line chart showing impact of a single feature on exam score."""
    predictions = []
    for val in feature_range:
        temp_values = base_values.copy()
        if feature_name == "part_time_job":
            temp_values[feature_name] = int(val)
        else:
            temp_values[feature_name] = val
        
        # Map dictionary keys to function parameters
        pred = predict_score(
            study_hours=temp_values["study_hours_per_day"],
            attendance=temp_values["attendance_percentage"],
            mental_health=temp_values["mental_health_rating"],
            sleep_hours=temp_values["sleep_hours"],
            part_time_job=temp_values["part_time_job"],
        )
        predictions.append(pred)
    
    fig = go.Figure()
    x_label = feature_name.replace("_", " ").title()
    fig.add_trace(go.Scatter(x=feature_range, y=predictions, mode="lines+markers", name=x_label))
    fig.update_layout(
        title=f"Impact of {x_label} on Exam Score",
        xaxis_title=x_label,
        yaxis_title="Predicted Exam Score",
        hovermode="x unified",
        height=400,
    )
    return fig


st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="wide")
st.title("🎓 Student Performance Predictor")
st.write("Analyze how study habits and lifestyle factors impact exam performance.")

model = load_model()

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📊 Input Your Details")
    with st.form("prediction_form"):
        study_hours = st.number_input("Study hours per day", min_value=0.0, max_value=24.0, value=4.0, step=0.1)
        attendance = st.number_input("Attendance percentage", min_value=0.0, max_value=100.0, value=88.0, step=0.1)
        mental_health = st.number_input("Mental health rating (1-10)", min_value=1.0, max_value=10.0, value=7.0, step=0.1)
        sleep_hours = st.number_input("Sleep hours", min_value=0.0, max_value=24.0, value=7.0, step=0.1)
        part_time_job = st.selectbox("Part-time job", ["No", "Yes"])
        submitted = st.form_submit_button("📈 Predict Score", use_container_width=True)

with col2:
    st.subheader("🎯 Prediction Result")
    if submitted:
        try:
            prediction = predict_score(study_hours, attendance, mental_health, sleep_hours, part_time_job)
            
            metric_col1, metric_col2 = st.columns(2)
            with metric_col1:
                st.metric("Predicted Score", f"{prediction:.1f}", delta=None)
            with metric_col2:
                if prediction >= 80:
                    performance = "🟢 Excellent"
                elif prediction >= 70:
                    performance = "🟡 Good"
                else:
                    performance = "🔴 Needs Improvement"
                st.metric("Performance", performance)
            
            st.success(f"✅ Prediction Complete!")
        except Exception as exc:
            st.error(f"❌ Prediction failed: {exc}")
    else:
        st.info("👈 Fill in the form and click Predict Score to get started.")

st.divider()

st.subheader("📉 Feature Impact Analysis")
st.write("See how each factor influences the predicted exam score.")

if submitted:
    base_values = {
        "study_hours_per_day": study_hours,
        "attendance_percentage": attendance,
        "mental_health_rating": mental_health,
        "sleep_hours": sleep_hours,
        "part_time_job": part_time_job,
    }
    
    chart_col1, chart_col2 = st.columns(2)
    
    with chart_col1:
        fig1 = plot_feature_impact("study_hours_per_day", np.linspace(0, 10, 20), base_values)
        st.plotly_chart(fig1, use_container_width=True)
        
        fig2 = plot_feature_impact("mental_health_rating", np.linspace(1, 10, 20), base_values)
        st.plotly_chart(fig2, use_container_width=True)
    
    with chart_col2:
        fig3 = plot_feature_impact("attendance_percentage", np.linspace(0, 100, 20), base_values)
        st.plotly_chart(fig3, use_container_width=True)
        
        fig4 = plot_feature_impact("sleep_hours", np.linspace(0, 12, 20), base_values)
        st.plotly_chart(fig4, use_container_width=True)
else:
    st.info("Make a prediction first to see how each factor affects the exam score.")
