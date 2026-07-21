<div align="center">

# ⚙️ AI4I Predictive Maintenance

### Machine-learning failure-risk prediction for industrial equipment

An end-to-end proof of concept that turns equipment operating data into a clear failure probability, risk level, and maintenance recommendation.

[![Live Demo](https://img.shields.io/badge/Launch_Live_Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://ai4i-predictive-maintenance-jf4vhlxa5dxpcbdsyetbzt.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Deployed-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)

</div>

---

## 📌 Project at a Glance

| Item | Details |
|:---|:---|
| **Objective** | Estimate industrial equipment failure risk from operating conditions |
| **Dataset** | AI4I 2020 Predictive Maintenance Dataset — 10,000 simulated records |
| **Model** | Random Forest Classifier with balanced class weights |
| **Interface** | Interactive Streamlit web application and command-line tool |
| **Deployment** | Streamlit Community Cloud |
| **Status** | Working proof of concept — not yet validated on real industrial equipment |

## 🚀 Live Application

The deployed application allows users to enter equipment operating conditions and immediately receive:

- **Failure probability**
- **Predicted failure class**
- **Risk level**
- **Maintenance recommendation**

<div align="center">

### [Open the Predictive Maintenance Web App →](https://ai4i-predictive-maintenance-jf4vhlxa5dxpcbdsyetbzt.streamlit.app)

</div>

## 🔍 How It Works

```mermaid
flowchart LR
    A[Equipment inputs] --> B[Data preprocessing]
    B --> C[Random Forest model]
    C --> D[Failure probability]
    D --> E[Risk guidance]
```

The model uses six operating inputs:

| Input | Description |
|:---|:---|
| **Product type** | Equipment quality category: L, M, or H |
| **Air temperature** | Ambient air temperature in kelvin |
| **Process temperature** | Process temperature in kelvin |
| **Rotational speed** | Equipment rotational speed in rpm |
| **Torque** | Applied torque in Nm |
| **Tool wear** | Accumulated tool wear in minutes |

Identification columns and individual failure-indicator columns are excluded to prevent data leakage and unrealistic model performance.

## ✨ Key Features

- Complete workflow from dataset inspection to cloud deployment
- Data-quality checks for structure, missing values, and class distribution
- Separate preprocessing for categorical and numerical features
- Leakage prevention before model training
- Random Forest classification with balanced class weights
- Evaluation on an unseen test set and through 5-fold cross-validation
- Feature-importance analysis
- Exported prediction pipeline using Joblib
- Interactive Streamlit web application
- Command-line prediction tool

## 📊 Model Performance

The model was evaluated on an unseen test set containing **2,000 records**.

| Metric | Result |
|:---|---:|
| **Accuracy** | **97.9%** |
| **Precision** | **69.2%** |
| **Recall** | **66.2%** |
| **F1-score** | **67.7%** |
| **ROC-AUC** | **97.0%** |
| **Average Precision** | **75.6%** |

> **Important:** Accuracy is high because failures are rare in the dataset. Recall, F1-score, ROC-AUC, and average precision provide a more informative view of model performance. Five-fold cross-validation was also used to reduce dependence on a single train-test split.

## 🧰 Technology Stack

| Area | Technologies |
|:---|:---|
| **Programming and data** | Python, Pandas, NumPy |
| **Machine learning** | scikit-learn, Random Forest |
| **Model persistence** | Joblib |
| **Application** | Streamlit |
| **Version control** | Git, GitHub |
| **Cloud deployment** | Streamlit Community Cloud |

## 📁 Dataset

This project uses the [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) from the UCI Machine Learning Repository.

The dataset contains **10,000 simulated industrial records** describing product type, temperature, rotational speed, torque, tool wear, and machine-failure status.

## 💻 Run Locally

### 1. Create a virtual environment

```bash
python -m venv .venv
```

### 2. Activate it in Windows PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install the required packages

```bash
pip install -r requirements.txt
```

### 4. Start the Streamlit application

```bash
python -m streamlit run app.py
```

### 5. Optional: run the command-line predictor

```powershell
python .\src\predict_cli.py
```

Example output:

```text
Predicted failure probability: 88.00%
Predicted class: 1
Risk assessment: HIGH FAILURE RISK - Maintenance inspection recommended.
```

## ⚠️ Limitations

- The dataset contains simulated rather than real industrial measurements.
- Approximately one-third of the failures in the test set were not detected.
- The current model has not been validated for safety-critical decisions.
- Real deployment would require equipment-specific sensor data, additional validation, continuous monitoring, and periodic retraining.

## 🛠️ Future Improvements

- Optimize the decision threshold to improve failure detection
- Compare Random Forest with additional machine-learning models
- Connect the application to real sensor data
- Add automatic notifications and maintenance alerts
- Implement model monitoring and scheduled retraining
- Validate the system using real industrial equipment data

---

## Disclaimer

This project was developed for educational and demonstration purposes. It is a **proof of concept**, and its predictions should not be used as the sole basis for real maintenance or safety decisions.

