# Breast Cancer Prediction using Machine Learning

## Project Overview
This project implements a machine learning pipeline to classify breast tumors as benign or malignant based on the Wisconsin Breast Cancer Dataset. It evaluates three supervised learning models (Logistic Regression, Support Vector Machine, and Random Forest) to determine the most effective algorithm for accurate diagnosis.

## Features
- **Data Preprocessing:** Standardizes features for optimal model performance.
- **Model Training:** Trains Logistic Regression, SVM, and Random Forest classifiers.
- **Evaluation Metrics:** Achieves over 95% accuracy and provides detailed classification reports including precision, recall, and f1-score.
- **Visualizations:** Generates Confusion Matrices, ROC Curves, and Feature Importance charts to enhance interpretability and decision-making.

## Required Libraries
Ensure you have the following installed to run the script:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

## How to Run it
1. Open your terminal.
2. Navigate to the project directory.
3. Run the script:
```bash
python breast_cancer_model.py
```
4. The terminal will output the accuracy and classification reports. Three `.png` images will be saved in the directory containing the evaluation charts.

## Results
- **Logistic Regression:** 97.37% Accuracy
- **Support Vector Machine (SVM):** 98.25% Accuracy
- **Random Forest:** 96.49% Accuracy

The SVM model achieved the highest overall accuracy.
