AI4I Predictive Maintenance

An end-to-end machine-learning proof of concept for predicting industrial equipment failure and presenting the results through an interactive web application.

Live Demo

Try the deployed application:

Open the Predictive Maintenance Web App

Project Overview

This project uses the AI4I 2020 Predictive Maintenance Dataset and a Random Forest classifier to estimate equipment failure probability from operating conditions.

The model receives product type, air temperature, process temperature, rotational speed, torque, and tool wear as input. It produces:

Predicted failure probability

Predicted failure class

Human-readable maintenance risk assessment

The complete workflow includes data inspection, preprocessing, model training, evaluation, model saving, command-line prediction, and deployment through a Streamlit web application.

This project is intended for demonstration and learning purposes. It has not been validated for deployment on real industrial equipment.

Key Features

Inspects the dataset structure, missing values, and class distribution.

Prevents data leakage by excluding identification and failure-indicator columns.

Preprocesses categorical and numerical features.

Trains a Random Forest classifier using balanced class weights.

Evaluates the model on an unseen test set and through 5-fold cross-validation.

Reports precision, recall, F1-score, ROC-AUC, and average precision.

Analyzes feature importance.

Saves the trained machine-learning pipeline for future predictions.

Provides an interactive command-line prediction tool.

Provides a publicly deployed Streamlit web application.

Dataset

The project uses the AI4I 2020 Predictive Maintenance Dataset from the UCI Machine Learning Repository.

The dataset contains 10,000 simulated industrial records and includes operating variables such as temperature, rotational speed, torque, tool wear, and machine-failure status.

Model Inputs

The model uses the following input features:

Product type

Air temperature

Process temperature

Rotational speed

Torque

Tool wear

Failure-indicator and identification columns are excluded to prevent data leakage and unrealistic model performance.

Machine-Learning Workflow

Dataset inspection and exploratory analysis

Feature selection and leakage prevention

Categorical and numerical data preprocessing

Train-test split

Random Forest model training

Test-set and cross-validation evaluation

Feature-importance analysis

Trained pipeline export using Joblib

CLI and Streamlit application development

Deployment on Streamlit Community Cloud

Model Performance

The model was evaluated on an unseen test set containing 2,000 records.

Metric

Result

Accuracy

97.9%

Precision

69.2%

Recall

66.2%

F1-score

67.7%

ROC-AUC

97.0%

Average Precision

75.6%

Five-fold cross-validation was also performed to verify that the results were not caused by a single favorable train-test split.

Technologies Used

Python

Pandas

NumPy

scikit-learn

Joblib

Streamlit

Git and GitHub

Streamlit Community Cloud

Installation

Create a Python virtual environment:

python -m venv .venv

Activate it on Windows PowerShell:

.\.venv\Scripts\Activate.ps1

Install the required libraries:

pip install -r requirements.txt

Run the Streamlit Web Application

From the main project directory, run:

python -m streamlit run app.py

The application opens in the browser and allows users to enter equipment operating conditions and receive a failure-risk prediction.

Run the Command-Line Prediction Tool

From the main project directory, run:

python .\src\predict_cli.py

The program asks the user to enter:

Product type

Air temperature

Process temperature

Rotational speed

Torque

Tool wear

It then calculates the predicted failure probability and displays a maintenance-risk message.

Example output:

Predicted failure probability: 88.00%
Predicted class: 1
Risk assessment: HIGH FAILURE RISK - Maintenance inspection recommended.

Limitations

The dataset contains simulated rather than real industrial measurements.

The model is a proof of concept and is not ready for direct industrial deployment.

Approximately one-third of the failures in the test set were not detected.

Real-world implementation would require equipment-specific sensor data, additional validation, continuous monitoring, and periodic model retraining.

Future Improvements

Optimize the decision threshold to improve failure detection.

Compare the Random Forest model with other machine-learning algorithms.

Connect the prediction system to real sensor data.

Add automatic notifications and maintenance alerts.

Implement model monitoring and scheduled retraining.

Validate the model using real industrial equipment data.

Disclaimer

This project was developed for educational and demonstration purposes. Its predictions should not be used as the sole basis for real maintenance or safety decisions.
