<div align="center">



# Weather Forecasting Bangalore

### A machine learning project for predicting next-day rainfall using historical Bangalore weather data ☔


![Status](https://img.shields.io/badge/Status-Completed-brightgreen?style=flat-square)
![Domain](https://img.shields.io/badge/Domain-Weather%20Forecasting-blue?style=flat-square)
![Best Accuracy](https://img.shields.io/badge/Best%20Accuracy-~86%25-success?style=flat-square)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Business Problem](#business-problem)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Dataset](#dataset-summary)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Modeling Workflow](#modeling-workflow)
- [Model Performance](#model-performance)
- [Screenshots and Visual Results](#screenshots-and-visual-results)
- [Project Structure](#project-structure)

---

## Overview

**Rain Forecasting Bangalore** is a machine learning project that predicts whether it will rain the next day in Bangalore using historical daily weather observations.

The project combines:

- Statistical and visual exploratory data analysis
- Time-series weather pattern inspection
- Feature engineering with lag and rolling-window variables
- XGBoost classification for structured weather data
- LSTM sequence modeling for temporal rainfall patterns
- Model evaluation using accuracy, precision, recall, F1-score, confusion matrices, and training curves

The final notebook results show that both **XGBoost** and **LSTM** models can reach approximately **85-86% accuracy**, with XGBoost offering stronger interpretability through feature importance and LSTM offering a sequence-based modeling approach.

---

## Business Problem

Rain prediction is valuable for agriculture, transportation, event planning, city operations, and public safety. Even a simple next-day rainfall forecast can support better decision-making in areas such as:

| Area | Impact |
| --- | --- |
| Agriculture | Helps farmers plan irrigation, pesticide use, and harvesting |
| Urban planning | Supports drainage, flood preparedness, and traffic planning |
| Public services | Helps prepare for weather-related disruptions |
| Logistics | Improves delivery and transport scheduling |
| Daily life | Helps individuals plan travel and outdoor activities |

This project frames rainfall forecasting as a **binary classification problem**:

```text
Input  : Historical weather features
Output : RainTomorrow = 0 or 1
```

---

## Key Features

| Feature | Description |
| --- | --- |
| 🌦️ Weather Data Analysis | Studies daily Bangalore weather observations from 1981 to 2024 |
| 📊 EDA Visuals | Includes time-series plots, target distribution, heatmaps, and decomposition analysis |
| 🧩 Feature Engineering | Adds lag features and rolling statistics to capture historical weather behavior |
| 🚀 XGBoost Modeling | Trains a high-performing gradient boosting classifier for tabular features |
| 🧠 LSTM Modeling | Builds a stacked recurrent neural network for sequence-based rainfall prediction |
| 📈 Model Evaluation | Compares models using classification reports, accuracy, confusion matrices, and training curves |
| 💾 Saved Artifacts | Stores trained models for reuse and future deployment |
| ⭐ Portfolio Documentation | Clean README structure, visuals, badges, workflow, and results |

---

## Tech Stack

<div align="center">

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)
![Seaborn](https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge)
![XGBoost](https://img.shields.io/badge/XGBoost-FF6600?style=for-the-badge)

</div>

---

### Dataset Summary

| Property | Value |
| --- | --- |
| Location | Bangalore |
| Time range | 1981 to 2024 |
| Total records | 15,706 |
| Prediction target | `RainTomorrow` |
| Problem type | Binary classification |
| Rain tomorrow count | 9,720 |
| No rain tomorrow count | 5,986 |

### Target Classes

| Class | Meaning | Count |
| --- | --- | ---: |
| `0` | No rain tomorrow | 5,986 |
| `1` | Rain tomorrow | 9,720 |

The dataset is moderately imbalanced toward rainy days. Because of this, the project evaluates **precision**, **recall**, and **F1-score** along with accuracy.

### Main Features

| Feature Group | Columns |
| --- | --- |
| Date | `YEAR`, `MO`, `DY` |
| Temperature | `T2M`, `TS`, `T2M_RANGE`, `T2M_MAX`, `T2M_MIN` |
| Rainfall | `PRECTOTCORR`, `RainToday`, `RainTomorrow` |
| Humidity | `RH2M`, `QV2M` |
| Pressure | `PS` |
| Wind speed | `WS2M`, `WS10M`, `WS50M` |
| Wind direction | `WD10M`, `WD50M` |

---

## Exploratory Data Analysis

The EDA notebook explores the dataset from statistical, visual, and time-series perspectives.

### Analysis Performed

- Checked weather variables across the full historical date range
- Visualized temperature, precipitation, and humidity trends
- Studied rainfall class distribution
- Created a correlation heatmap for numerical weather features
- Inspected monthly weather behavior for selected periods
- Applied seasonal decomposition on precipitation
- Used STL decomposition to separate trend, seasonality, and residual behavior
- Checked precipitation autocorrelation for time dependency

### Key EDA Insights

| Area | Insight |
| --- | --- |
| Target distribution | Rainy days are more frequent than non-rainy days |
| Humidity | Humidity-related variables are important rainfall indicators |
| Rain history | `RainToday` is a useful signal for predicting `RainTomorrow` |
| Time dependency | Lag and rolling features help represent recent weather behavior |
| Model choice | Both tabular and sequence-based models are suitable for experimentation |

---

## Modeling Workflow

```mermaid
flowchart LR
    A[Raw Weather Dataset] --> B[Data Cleaning and Exploration]
    B --> C[EDA and Visualization]
    C --> D[Feature Engineering]
    D --> E[Chronological Train Validation Test Split]
    E --> F[XGBoost Model]
    E --> G[LSTM Model]
    F --> H[Evaluation Metrics]
    G --> H
    H --> I[Saved Model Artifacts]
```

### XGBoost Pipeline

The XGBoost workflow is implemented in:

```text
Notebooks/xgboost RainForecast.ipynb
```

#### Steps

1. Load the dataset.
2. Analyze target distribution and correlations.
3. Select weather-based predictor variables.
4. Create lag features for important variables:
   - `RainToday`
   - `QV2M`
   - `RH2M`
   - `WD50M`
   - `WD10M`
5. Create rolling mean and rolling standard deviation features.
6. Split the data chronologically into train, validation, and test sets.
7. Scale features using `RobustScaler`.
8. Train an `XGBClassifier`.
9. Evaluate using classification report, confusion matrix, feature importance, and log-loss curves.
10. Save the trained model to `Models/xgb_model.pkl`.

#### XGBoost Configuration

| Parameter | Value |
| --- | --- |
| `n_estimators` | 200 |
| `max_depth` | 8 |
| `learning_rate` | 0.1 |
| `subsample` | 0.8 |
| `colsample_bytree` | 0.8 |
| `random_state` | 42 |


### LSTM Pipeline

The main LSTM workflow is implemented in:

```text
Notebooks/LSTMRain.ipynb
```

#### Steps

1. Load the weather dataset.
2. Identify features correlated with `RainTomorrow`.
3. Select sequence-focused features:
   - `RainToday`
   - `QV2M`
   - `RH2M`
   - `WD50M`
   - `WD10M`
   - `T2M_MIN`
4. Split data chronologically to avoid future leakage.
5. Scale features using `MinMaxScaler`.
6. Convert labels to categorical format.
7. Compute class weights for imbalance handling.
8. Create sequences with a sequence length of `7`.
9. Experiment with seasonal sequence generation using a `90`-day seasonal cycle.
10. Train a stacked LSTM model.
11. Evaluate the model using classification metrics and visual plots.
12. Save trained LSTM model artifacts.

#### LSTM Architecture

| Layer | Configuration |
| --- | --- |
| LSTM | 128 units, returns sequences |
| Dropout | 0.3 |
| LSTM | 64 units |
| Dropout | 0.3 |
| Dense | 32 units, ReLU activation |
| Output | 2 units, sigmoid activation |

---

## Model Performance

### Performance Summary

| Model | Approach | Reported Accuracy | Notes |
| --- | --- | ---: | --- |
| XGBoost | Tabular model with lag and rolling features | ~86% | Strong accuracy and interpretable feature importance |
| LSTM | Sequence model with class weighting | ~85-86% | Captures temporal weather patterns |
| LSTM experiment | Additional class-weighted sequence experiment | ~82% | Useful for comparing imbalance strategies |

### XGBoost Classification Report

| Class | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| No rain | 0.86 | 0.79 | 0.82 | 1,245 |
| Rain | 0.87 | 0.92 | 0.89 | 1,885 |
| Weighted average | 0.86 | 0.86 | 0.86 | 3,130 |

### LSTM Classification Report

| Class | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| No rain | 0.85 | 0.79 | 0.82 | 1,031 |
| Rain | 0.87 | 0.91 | 0.89 | 1,571 |
| Weighted average | 0.86 | 0.86 | 0.86 | 2,602 |

### Result Interpretation

- XGBoost and LSTM both achieve strong performance near **86% accuracy**.
- XGBoost performs well on engineered tabular features and is easier to interpret.
- LSTM is useful for learning temporal dependencies and experimenting with seasonal sequences.
- Both models show stronger recall for rainy days than non-rainy days.
- Since the dataset is imbalanced, F1-score and recall are more informative than accuracy alone.

---

## Screenshots and Visual Results

### EDA: Weather Time-Series Trends

![Weather time-series trends](Results/plots/eda_time_series_weather.png)

### EDA: Correlation Heatmap

![Correlation heatmap](Results/plots/eda_correlation_heatmap.png)

### EDA: RainTomorrow Distribution

![RainTomorrow distribution](Results/plots/eda_rain_tomorrow_distribution.png)

### XGBoost: Confusion Matrix

![XGBoost confusion matrix](Results/plots/xgboost_confusion_matrix.png)

### XGBoost: Feature Importance

![XGBoost feature importance](Results/plots/xgboost_feature_importance.png)

### XGBoost: Training and Validation Log Loss

![XGBoost log-loss curve](Results/plots/xgboost_logloss_curve.png)

### LSTM: Training Curves

![LSTM training curves](Results/plots/lstm_training_curves.png)

### LSTM: Confusion Matrix

![LSTM confusion matrix](Results/plots/lstm_confusion_matrix.png)


---

## Project Structure

```text
Rain Forecasting Banglore/
|-- Data/
|   `-- BangloreDATA.csv
|-- Models/
|   |-- lstm_model.pkl
|   |-- lstm_model2.pkl
|   `-- xgb_model.pkl
|-- Notebooks/
|   |-- EDA_RainDATA.ipynb
|   |-- LSTMRain.ipynb
|   |-- LSTMRain_without_test .ipynb
|   `-- xgboost RainForecast.ipynb
|-- Results/
|   `-- plots/
|       |-- eda_time_series_weather.png
|       |-- eda_correlation_heatmap.png
|       |-- eda_rain_tomorrow_distribution.png
|       |-- xgboost_confusion_matrix.png
|       |-- xgboost_feature_importance.png
|       |-- xgboost_logloss_curve.png
|       |-- lstm_training_curves.png
|       `-- lstm_confusion_matrix.png
|-- requirements.txt
|-- test.py
|-- gitignore.txt
`-- README.md
```

---

<div align="center">

**Built with Python, Machine Learning, and Weather Data**

</div>
