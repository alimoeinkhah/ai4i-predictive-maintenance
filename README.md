# ai4i-predictive-maintenance
Machine learning proof of concept for predictive maintenance of industrial equipment.

## Project Overview

This project presents a machine-learning proof of concept for predicting industrial equipment failures. It uses the AI4I 2020 Predictive Maintenance Dataset and a Random Forest classifier to estimate failure probability from equipment operating conditions.

The model uses product type, air temperature, process temperature, rotational speed, torque, and tool wear as input features. It then produces a predicted failure class and a human-readable maintenance risk message.

This project is intended for demonstration and learning purposes. It is not yet validated for deployment on real industrial equipment.

## Key Features

- Inspects the dataset structure, missing values, and class distribution.
- Prevents data leakage by excluding failure-indicator columns.
- Preprocesses categorical and numerical input features.
- Trains a Random Forest classifier with balanced class weights.
- Evaluates the model using a test set and 5-fold cross-validation.
- Reports precision, recall, F1-score, ROC-AUC, and average precision.
- Analyzes feature importance.
- Saves the trained pipeline for future predictions.
- Provides an interactive command-line tool for failure-risk prediction.

## Dataset

The project uses the AI4I 2020 Predictive Maintenance Dataset from the UCI Machine Learning Repository.

The dataset contains 10,000 simulated industrial records and includes operating variables such as temperature, rotational speed, torque, tool wear, and machine-failure status.

Dataset source: [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

## Model Inputs

The model uses the following input features:

- Product type
- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear

Failure-indicator columns and identification columns are excluded to prevent data leakage and unrealistic model performance.

## Model Performance

The model was evaluated on an unseen test set containing 2,000 records.

| Metric | Result |
|---|---:|
| Accuracy | 97.9% |
| Precision | 69.2% |
| Recall | 66.2% |
| F1-score | 67.7% |
| ROC-AUC | 97.0% |
| Average Precision | 75.6% |

Five-fold cross-validation was also performed to verify that the results were not caused by a single favorable train-test split.

## Installation

Create and activate a Python virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the required libraries:

```powershell
pip install -r requirements.txt
```

## Run the Interactive Prediction Tool

Run the following command from the main project directory:

```powershell
python .\src\predict_cli.py
```

The program asks the user to enter:

1. Product type
2. Air temperature
3. Process temperature
4. Rotational speed
5. Torque
6. Tool wear

It then calculates the predicted failure probability and displays a maintenance-risk message.

Example output:

```text
Predicted failure probability: 88.00%
Predicted class: 1
Risk assessment: HIGH FAILURE RISK - Maintenance inspection recommended.
```

## Limitations

- The dataset contains simulated rather than real industrial measurements.
- The current model is a proof of concept and is not ready for direct industrial deployment.
- Approximately one-third of the failures in the test set were not detected.
- Real-world implementation would require equipment-specific data, additional validation, monitoring, and periodic model retraining.

## Future Improvements

- Optimize the decision threshold to improve failure detection.
- Compare the Random Forest model with other machine-learning algorithms.
- Build a simple web-based user interface.
- Connect the prediction system to real sensor data.
- Add automatic notifications and maintenance alerts.
- Validate the model using real industrial equipment data.

## Disclaimer

This project was developed for educational and demonstration purposes. Its predictions should not be used as the sole basis for real maintenance or safety decisions.
