"""Load the trained predictive-maintenance model for new predictions."""

from pathlib import Path

import joblib
import pandas as pd


# Locate the project root directory from this file inside "src".
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Construct the path to the saved machine-learning pipeline.
MODEL_PATH = PROJECT_ROOT / "models" / "predictive_maintenance_model.joblib"

# Load the trained preprocessing and prediction pipeline.
model = joblib.load(MODEL_PATH)

print(f"Model loaded successfully from: {MODEL_PATH}")

# Create one synthetic high-risk equipment observation for demonstration.
# These values are not measurements from a real automatic door.
new_observation = pd.DataFrame(
    [
        {
            "Type": "L",
            "Air temperature [K]": 303.0,
            "Process temperature [K]": 310.5,
            "Rotational speed [rpm]": 1200,
            "Torque [Nm]": 65.0,
            "Tool wear [min]": 230,
        }
    ]
)

print("\nNew equipment observation:")
print(new_observation.to_string(index=False))

# Predict the probability of failure for the new observation.
failure_probability = model.predict_proba(new_observation)[0, 1]

# Generate the final class using the model's default 0.50 threshold.
predicted_class = int(model.predict(new_observation)[0])

# Convert the numerical prediction into a readable maintenance message.
if predicted_class == 1:
    risk_message = "HIGH FAILURE RISK - Maintenance inspection recommended."
else:
    risk_message = "LOW FAILURE RISK - Continue normal monitoring."

print(f"\nPredicted failure probability: {failure_probability:.2%}")
print(f"Predicted class: {predicted_class}")
print(f"Risk assessment: {risk_message}")