# Cancer Risk Prediction

A machine learning project that predicts cancer risk levels as **Low, Medium, or High** based on demographic, lifestyle, environmental, and medical features.

The project explores multiple classification algorithms, addresses class imbalance using SMOTE and class weighting, and optimizes model hyperparameters using Optuna. A Streamlit application provides an interactive interface for individual and batch predictions.

## Project Overview

Cancer risk can be influenced by several factors, including age, lifestyle habits, environmental exposure, and medical history.

This project uses supervised machine learning to identify patterns in patient-related data and classify records into three risk categories:

- **Low Risk**
- **Medium Risk**
- **High Risk**

The primary objective is to build and evaluate a multiclass classification model while addressing challenges such as severe class imbalance and potential data leakage.

> **Disclaimer:** This project is developed for educational and research purposes only. It is not a clinically validated medical tool and must not be used for cancer diagnosis, screening, or treatment decisions.

## Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Imbalanced Data Handling | SMOTE, Class Weighting |
| Hyperparameter Optimization | Optuna |
| Model Serialization | Joblib |
| Application Development | Streamlit |

## Dataset

The project uses approximately **2,000 patient records** containing demographic, lifestyle, environmental, and medical information.

### Feature Categories

| Category | Features |
|---|---|
| Demographic | Age, Gender, BMI |
| Lifestyle | Smoking, Alcohol Use, Obesity, Physical Activity |
| Dietary | Red Meat Intake, Processed Food Intake, Fruit and Vegetable Intake, Calcium Intake |
| Environmental | Air Pollution, Occupational Hazards |
| Medical and Genetic | Family History, BRCA Mutation, H. pylori Infection |
| Target | Risk Level |

### Target Distribution

The dataset contains three target classes:

| Risk Level | Records | Percentage |
|---|---:|---:|
| Medium | 1,574 | 78.7% |
| Low | 324 | 16.2% |
| High | 102 | 5.1% |
| **Total** | **2,000** | **100%** |

The dataset has a significant class imbalance, with Medium-risk records dominating the distribution.

## Project Workflow

The project follows these major steps:

1. **Data Collection and Understanding:** Examined the dataset structure, features, and target distribution.
2. **Exploratory Data Analysis:** Analyzed feature distributions, relationships, correlations, and risk-level patterns.
3. **Data Preprocessing:** Prepared the input features and handled unnecessary columns.
4. **Data Leakage Prevention:** Removed `Overall_Risk_Score` because it is strongly associated with the target and could introduce target leakage.
5. **Class Imbalance Handling:** Experimented with SMOTE and class weighting to improve minority-class performance.
6. **Model Training:** Implemented and compared Random Forest and XGBoost classifiers.
7. **Hyperparameter Optimization:** Used Optuna with stratified cross-validation to optimize model performance using Macro F1.
8. **Model Evaluation:** Compared models using accuracy, precision, recall, F1-score, and confusion matrices.
9. **Application Development:** Integrated the selected model into a Streamlit application.

## Model Experimentation

Several model configurations were evaluated to understand the impact of class imbalance handling and hyperparameter optimization.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Random Forest (No Leakage) | 0.84 | 0.64 |
| Optuna-Tuned Random Forest | 0.83 | 0.65 |
| Optuna-Tuned Random Forest (High Recall Focus) | 0.80 | 0.65 |
| XGBoost with SMOTE | 0.85 | 0.68 |
| Class-Weighted XGBoost | 0.64 | 0.54 |
| **Optuna-Tuned Class-Weighted XGBoost** | **0.88** | **0.72** |

The Optuna-tuned, class-weighted XGBoost model achieved the best overall performance among the evaluated configurations.

### Final Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 88% |
| Macro F1 | 0.72 |
| Weighted F1 | 0.87 |
| Low Risk Recall | 0.78 |
| Medium Risk Recall | 0.92 |
| High Risk Recall | 0.45 |

**Why Macro F1?**

Accuracy alone can be misleading when a dataset is imbalanced. Macro F1 calculates the F1-score independently for each class and gives every class equal importance.

This makes it useful for evaluating performance across Low, Medium, and High-risk categories.

## Handling Class Imbalance

The dataset contains significantly fewer High-risk records than Medium-risk records.

Two approaches were explored:

### 1. SMOTE

Synthetic Minority Over-sampling Technique generates synthetic examples for minority classes to improve their representation during model training.

### 2. Class Weighting

Class weighting assigns greater importance to underrepresented classes during model training, encouraging the classifier to pay more attention to minority classes.

Both approaches were experimented with to understand their impact on classification performance.

## Hyperparameter Optimization with Optuna

Optuna was used to search for better model hyperparameters.

The optimization process involved:

- TPE sampler for hyperparameter search.
- Stratified K-Fold cross-validation.
- Macro F1 as the optimization objective.
- Multiple trials to identify promising configurations.

The final selected model was an Optuna-tuned, class-weighted XGBoost classifier.

## Streamlit Application

The project includes an interactive Streamlit application with two prediction modes.

### 1. Individual Prediction

Users can enter patient-related feature values through an interactive interface and receive a predicted risk category.

### 2. Batch Prediction

Users can upload a CSV file containing multiple records and obtain predictions for the uploaded dataset.

The application loads the trained model using Joblib and displays predictions along with the model's output probabilities.

**Note:** Model output probabilities are not clinically calibrated probabilities of developing cancer.

## Installation and Setup

### Prerequisites

- Python 3.9 or later
- pip
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/pik1989/Cancer-Risk-Prediction.git

cd Cancer-Risk-Prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

## Project Structure

```text
Cancer-Risk-Prediction/
│
├── app.py
├── requirements.txt
│
├── notebooks/
│   └── Model_Development.ipynb
│
├── models/
│   └── model_XGB.pkl
│
├── data/
│   └── dataset.csv
│
└── README.md
```

*Note: The structure above is illustrative. Adjust the folder and file names to match the actual repository.*

## Key Learnings

- Performed exploratory data analysis on a multiclass healthcare-related dataset.
- Identified and addressed potential target leakage.
- Understood the challenges of severe class imbalance.
- Experimented with SMOTE and class weighting.
- Compared Random Forest and XGBoost classifiers.
- Applied Optuna for hyperparameter optimization.
- Evaluated models using class-wise precision, recall, and F1-score.
- Integrated a trained machine learning model into a Streamlit application.
- Implemented individual and batch prediction workflows.

## Future Improvements

- Explore additional feature engineering techniques.
- Experiment with alternative imbalance-handling strategies.
- Improve minority-class prediction performance.
- Evaluate model calibration and prediction reliability.
- Add explainability using SHAP.
- Improve application usability and input validation.
- Validate the model on independent, representative datasets.

## Author

**Kota Shashidhar Reddy**

- GitHub: [@codedbyshashi](https://github.com/codedbyshashi)