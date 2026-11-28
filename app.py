import streamlit as st
import pandas as pd
import joblib
import os
from datetime import datetime

MODEL_PATH = "models/typesense_xgb_model.pkl"
ENCODER_PATH = "models/label_encoder.pkl"
LOG_FILE = "live_prediction_log.csv"
DATASET_PATH = "dataset.csv"
FEATURE_IMPORTANCE_PATH = "feature_importance.png"

st.set_page_config(
    page_title="TypeSense-AI",
    page_icon="⌨️",
    layout="wide"
)

st.markdown(
    """
    <style>
    .main-title {
        font-size: 44px;
        font-weight: 800;
        color: #14B8A6;
    }
    .subtitle {
        font-size: 18px;
        color: #1E3A8A;
    }
    .card {
        background-color: #F8FAFC;
        padding: 20px;
        border-radius: 14px;
        border-left: 5px solid #14B8A6;
        margin-bottom: 20px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.sidebar.title("TypeSense-AI")
page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Manual Prediction",
        "Prediction History",
        "Dataset Viewer",
        "Model Info",
        "About"
    ]
)

def load_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODER_PATH):
        st.error("Model not found. Train the model first using: python models/train_model.py")
        st.stop()

    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    return model, encoder


def predict_state(input_data):
    model, encoder = load_model()
    pred_encoded = model.predict(input_data)
    pred_label = encoder.inverse_transform(pred_encoded)[0]
    return pred_label


def save_prediction(input_data, pred_label):
    log_row = input_data.copy()
    log_row["prediction"] = pred_label
    log_row["datetime"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if os.path.exists(LOG_FILE):
        old_log = pd.read_csv(LOG_FILE)
        final_log = pd.concat([old_log, log_row], ignore_index=True)
    else:
        final_log = log_row

    final_log.to_csv(LOG_FILE, index=False)


# ---------------- HOME ----------------
if page == "Home":
    st.markdown('<div class="main-title">TypeSense-AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Typing Behavior-Based Cognitive Load and Fatigue Detection</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="card">
        TypeSense-AI is an AI software system that analyzes typing dynamics such as
        typing speed, hold time, flight time, pauses, backspace behavior, and rhythm variability
        to detect cognitive load and fatigue.
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Model", "XGBoost")

    with col2:
        if os.path.exists(DATASET_PATH):
            df = pd.read_csv(DATASET_PATH)
            st.metric("Dataset Rows", len(df))
        else:
            st.metric("Dataset Rows", "Not Found")

    with col3:
        if os.path.exists(LOG_FILE):
            log = pd.read_csv(LOG_FILE)
            st.metric("Predictions Saved", len(log))
        else:
            st.metric("Predictions Saved", 0)

    st.subheader("App Workflow")
    st.write("Typing Data → Feature Extraction → ML Model → Cognitive State Prediction → History Log")


# ---------------- MANUAL PREDICTION ----------------
elif page == "Manual Prediction":
    st.title("Manual Cognitive State Prediction")

    st.sidebar.header("Typing Features")

    WPM = st.sidebar.number_input("WPM", value=40.68)
    avg_hold = st.sidebar.number_input("Average Hold Time", value=0.0921, format="%.6f")
    avg_flight = st.sidebar.number_input("Average Flight Time", value=0.3975, format="%.6f")
    backspace_rate = st.sidebar.number_input("Backspace Rate", value=0.0, format="%.6f")
    pause_rate = st.sidebar.number_input("Pause Rate", value=0.0612, format="%.6f")
    hold_var = st.sidebar.number_input("Hold Variance", value=0.000324, format="%.6f")
    flight_var = st.sidebar.number_input("Flight Variance", value=0.4693, format="%.6f")
    wpm_var = st.sidebar.number_input("WPM Variability", value=0.36, format="%.6f")
    burst_speed = st.sidebar.number_input("Burst Speed", value=2.51, format="%.6f")
    pause_density = st.sidebar.number_input("Pause Density", value=0.12, format="%.6f")
    error_density = st.sidebar.number_input("Error Density", value=0.0, format="%.6f")

    input_data = pd.DataFrame([{
        "WPM": WPM,
        "avg_hold": avg_hold,
        "avg_flight": avg_flight,
        "backspace_rate": backspace_rate,
        "pause_rate": pause_rate,
        "hold_var": hold_var,
        "flight_var": flight_var,
        "wpm_var": wpm_var,
        "burst_speed": burst_speed,
        "pause_density": pause_density,
        "error_density": error_density
    }])

    st.subheader("Input Features")
    st.dataframe(input_data, use_container_width=True)

    if st.button("Predict Cognitive State"):
        pred_label = predict_state(input_data)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Predicted State", pred_label.upper())

        with col2:
            st.metric("WPM", round(WPM, 2))

        with col3:
            st.metric("Pause Rate", round(pause_rate, 4))

        if pred_label == "low":
            st.success("LOW cognitive load detected. Typing appears relaxed and stable.")
        elif pred_label == "medium":
            st.warning("MEDIUM cognitive load detected. Moderate workload may be present.")
        else:
            st.error("HIGH cognitive load detected. Possible fatigue or cognitive stress.")

        st.subheader("Feature Visualization")
        st.bar_chart(input_data.T)

        save_prediction(input_data, pred_label)
        st.success("Prediction saved successfully.")


# ---------------- HISTORY ----------------
elif page == "Prediction History":
    st.title("Prediction History")

    if os.path.exists(LOG_FILE):
        history = pd.read_csv(LOG_FILE)
        st.dataframe(history, use_container_width=True)

        st.subheader("Prediction Distribution")
        st.bar_chart(history["prediction"].value_counts())

        if "WPM" in history.columns:
            st.subheader("WPM Trend")
            st.line_chart(history["WPM"])

        if "pause_rate" in history.columns:
            st.subheader("Pause Rate Trend")
            st.line_chart(history["pause_rate"])

        if "avg_flight" in history.columns:
            st.subheader("Average Flight Time Trend")
            st.line_chart(history["avg_flight"])

        if st.button("Clear History"):
            os.remove(LOG_FILE)
            st.success("History cleared. Refresh the page.")
    else:
        st.info("No prediction history found.")


# ---------------- DATASET VIEWER ----------------
elif page == "Dataset Viewer":
    st.title("Dataset Viewer")

    if os.path.exists(DATASET_PATH):
        df = pd.read_csv(DATASET_PATH)
        st.dataframe(df, use_container_width=True)

        st.subheader("Label Distribution")
        st.bar_chart(df["label"].value_counts())

        st.subheader("Dataset Summary")
        st.write(df.describe())
    else:
        st.error("dataset.csv not found.")


# ---------------- MODEL INFO ----------------
elif page == "Model Info":
    st.title("Model Information")

    st.markdown(
        """
        **Current Model:** XGBoost Classifier  
        **Task:** Multi-class classification  
        **Labels:** low, medium, high  
        **Input:** Typing dynamics and behavioral biomarker features  
        """
    )

    if os.path.exists(FEATURE_IMPORTANCE_PATH):
        st.subheader("Feature Importance")
        st.image(FEATURE_IMPORTANCE_PATH, use_container_width=True)
    else:
        st.info("Feature importance image not found. Train the model first.")


# ---------------- ABOUT ----------------
elif page == "About":
    st.title("About TypeSense-AI")

    st.markdown(
        """
        **TypeSense-AI** is a neuro-symbolic inspired behavioral AI system for detecting
        cognitive load and fatigue using typing dynamics.

        The system uses typing-related behavioral biomarkers such as:

        - Words per minute
        - Key hold time
        - Flight time
        - Backspace rate
        - Pause rate
        - Timing variance
        - Burst speed
        - Pause density
        - Error density

        This project is suitable for:

        - Human-Computer Interaction research
        - Explainable AI experiments
        - Cognitive load detection
        - Fatigue monitoring
        - Student productivity and wellness analysis

        **Note:** This system is not a medical diagnostic tool.
        """
    )

st.caption("TypeSense-AI | From Keystrokes to Cognitive Intelligence")