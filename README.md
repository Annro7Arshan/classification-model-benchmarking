# 🏆 Classification Model Benchmarking

## 📌 Project Overview
This repository contains a comprehensive benchmarking analysis for binary classification models. The objective is to evaluate and compare the performance of several machine learning algorithms to determine which model performs best at predicting passenger survival on the classic Titanic dataset.

By establishing a baseline and benchmarking multiple models, this project demonstrates a standard machine learning workflow: data preprocessing, train/test splitting, model training, and metric evaluation.

## 📊 Dataset
*   **Source:** Seaborn built-in Titanic dataset (`sns.load_dataset('titanic')`)
*   **Target Variable:** `survived` (0 = Did not survive, 1 = Survived)
*   **Features Used:** `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`

## ⚙️ Methodology & Preprocessing
To ensure a fair comparison, the data was processed through a standard `scikit-learn` Pipeline:
1.  **Train/Test Split:** Data was split into 80% training and 20% testing sets to prevent data leakage.
2.  **Handling Missing Values:** 
    *   Numeric columns (e.g., `age`) were imputed using the median.
    *   Categorical columns (e.g., `embarked`) were imputed using the most frequent value (mode).
3.  **Encoding:** Categorical variables were converted into numerical format using One-Hot Encoding.
4.  **Scaling:** Numeric features were standardized using `StandardScaler` to ensure models like SVM or Logistic Regression perform optimally.

## 🤖 Models Benchmarked
The following classification algorithms were trained and evaluated:
1.  **Dummy Classifier (Baseline):** Predicts the majority class to establish a minimum performance threshold.
2.  **Logistic Regression:** A simple, highly interpretable linear model.
3.  **Decision Tree:** A non-linear model that splits data based on feature thresholds.
4.  **Random Forest:** An ensemble method that combines multiple decision trees to reduce overfitting.
5.  **Support Vector Machine (SVM):** A powerful model that finds the optimal hyperplane separating the classes.

## 📈 Results & Performance
*(Note: The models were evaluated primarily on Accuracy and F1-Score. Replace the example metrics below with your actual output).*

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- | :--- |
| **Dummy (Baseline)** | 61.45% | 0.00 | 0.00 | 0.00 |
| **Logistic Regression** | 80.45% | 0.78 | 0.72 | 0.75 |
| **Decision Tree** | 78.21% | 0.75 | 0.71 | 0.73 |
| **Random Forest** | **82.12%** | **0.81** | **0.75** | **0.78** |
| **SVM** | 81.56% | 0.80 | 0.73 | 0.76 |

## 💡 Key Takeaways
*   All machine learning models significantly outperformed the baseline Dummy Classifier, proving that the features contain genuine predictive power.
*   **Random Forest** achieved the highest overall accuracy and F1-score, likely due to its ability to handle non-linear relationships and reduce variance through ensembling.
*   Logistic Regression provided a strong baseline with high interpretability, proving that a complex model isn't always necessary for good results.

## 🚀 How to Run the Project
1. Clone this repository to your local machine:
   ```bash
   git clone https://github.com/your-username/classification-model-benchmarking.git
