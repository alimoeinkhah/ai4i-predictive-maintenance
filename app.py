from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# Page settings
st.set_page_config(
    page_title="Predictive Maintenance",
    page_icon="🛠️",
    layout="centered",
)


# Load the trained model
PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "predictive_maintenance_model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()


# Page title and description
st.title("AI Predictive Maintenance")
st.write(
    "Enter the equipment operating conditions to estimate its failure risk."
)


# Equipment input form
with st.form("prediction_form"):
    product_type = st.selectbox(
        "Product type",
        options=["L", "M", "H"],
    )

    air_temperature = st.number_input(
        "Air temperature [K]",
        min_value=295.0,
        max_value=305.0,
        value=303.0,
        step=0.1,
    )

    process_temperature = st.number_input(
        "Process temperature [K]",
        min_value=305.0,
        max_value=315.0,
        value=310.5,
        step=0.1,
    )

    rotational_speed = st.number_input(
        "Rotational speed [rpm]",
        min_value=1000,
        max_value=3000,
        value=1200,
        step=1,
    )

    torque = st.number_input(
        "Torque [Nm]",
        min_value=0.0,
        max_value=80.0,
        value=65.0,
        step=0.1,
    )

    tool_wear = st.number_input(
        "Tool wear [min]",
        min_value=0,
        max_value=260,
        value=230,
        step=1,
    )

    predict_button = st.form_submit_button("Predict Failure Risk")


# Make prediction after the user presses the button
if predict_button:
    new_observation = pd.DataFrame(
        [
            {
                "Type": product_type,
                "Air temperature [K]": air_temperature,
                "Process temperature [K]": process_temperature,
                "Rotational speed [rpm]": rotational_speed,
                "Torque [Nm]": torque,
                "Tool wear [min]": tool_wear,
            }
        ]
    )

    failure_probability = model.predict_proba(new_observation)[0, 1]
    predicted_class = int(model.predict(new_observation)[0])

    st.subheader("Prediction Result")
    st.metric(
        "Failure probability",
        f"{failure_probability:.2%}",
    )

    if predicted_class == 1:
        st.error(
            "HIGH FAILURE RISK — Maintenance inspection is recommended."
        )
    else:
        st.success(
            "LOW FAILURE RISK — Continue normal equipment monitoring."
        )


st.caption(
    "Proof-of-concept model trained on the public AI4I 2020 dataset."
)