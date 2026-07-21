"""Interactive command-line tool for predicting equipment failure risk."""

from pathlib import Path

import joblib
import pandas as pd


# Locate the main project directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Locate and load the trained machine-learning pipeline.
MODEL_PATH = PROJECT_ROOT / "models" / "predictive_maintenance_model.joblib"
model = joblib.load(MODEL_PATH)

print("Predictive-maintenance model loaded successfully.")

# Ask for a valid product type.
def get_product_type():
    while True:
        product_type = input("Enter product type (L, M, or H): ").strip().upper()

        if product_type in {"L", "M", "H"}:
            return product_type

        print("Invalid input. Please enter only L, M, or H.")


print("\nEnter the equipment information:")
product_type = get_product_type()

print(f"Product type entered: {product_type}")

# Ask for a valid numerical value.
def get_number(prompt):
    while True:
        try:
            return float(input(prompt))
        except ValueError:
            print("Invalid input. Please enter a numerical value.")


air_temperature = get_number("Enter air temperature [K]: ")
process_temperature = get_number("Enter process temperature [K]: ")
rotational_speed = get_number("Enter rotational speed [rpm]: ")
torque = get_number("Enter torque [Nm]: ")
tool_wear = get_number("Enter tool wear [min]: ")

print("\nAll equipment information was entered successfully.")

# Organize the entered information in the format expected by the model.
equipment_data = pd.DataFrame(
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

# Calculate the failure probability and predicted class.
failure_probability = model.predict_proba(equipment_data)[0, 1]
predicted_class = int(model.predict(equipment_data)[0])

if predicted_class == 1:
    risk_message = "HIGH FAILURE RISK - Maintenance inspection recommended."
else:
    risk_message = "LOW FAILURE RISK - Continue normal monitoring."

print(f"\nPredicted failure probability: {failure_probability:.2%}")
print(f"Predicted class: {predicted_class}")
print(f"Risk assessment: {risk_message}")