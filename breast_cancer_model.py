import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc

def main():
    print("Loading Wisconsin Breast Cancer Dataset...")
    # 1. Load the Wisconsin Breast Cancer Dataset
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target

    print("Preprocessing data...")
    # 2. Data Preprocessing
    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Standardize the features (Crucial for SVM and Logistic Regression)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 3. Model Training and Evaluation function
    def train_and_evaluate(model, name, X_train, X_test, y_train, y_test):
        # Train
        model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_test)
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]
        else:
            y_proba = model.decision_function(X_test)
        
        # Accuracy
        acc = accuracy_score(y_test, y_pred)
        print(f"\n{'-'*30}\n{name}\n{'-'*30}")
        print(f"Accuracy: {acc * 100:.2f}%")
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Classification Report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=data.target_names))
        
        return acc, cm, y_proba

    # Initialize models
    log_reg = LogisticRegression(random_state=42)
    svm_model = SVC(probability=True, random_state=42)
    rf_model = RandomForestClassifier(random_state=42)

    # Train and Collect Results
    results = {}
    print("\nTraining models and evaluating...")
    results['Logistic Regression'] = train_and_evaluate(log_reg, "Logistic Regression", X_train_scaled, X_test_scaled, y_train, y_test)
    results['SVM'] = train_and_evaluate(svm_model, "SVM", X_train_scaled, X_test_scaled, y_train, y_test)
    results['Random Forest'] = train_and_evaluate(rf_model, "Random Forest", X_train_scaled, X_test_scaled, y_train, y_test)

    # 4. Visualizations
    print("\nGenerating visualizations...")
    
    # Plot Confusion Matrices
    plt.figure(figsize=(18, 5))
    for i, (name, (acc, cm, y_proba)) in enumerate(results.items(), 1):
        plt.subplot(1, 3, i)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                    xticklabels=data.target_names, yticklabels=data.target_names)
        plt.title(f'{name} Confusion Matrix\nAccuracy: {acc*100:.2f}%')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')

    plt.tight_layout()
    plt.savefig('confusion_matrices.png')
    print(" -> Confusion matrices saved as 'confusion_matrices.png'")
    # plt.show() # Uncomment to display the plot directly if running interactively

    # Plot ROC Curves
    plt.figure(figsize=(8, 6))
    for name, (acc, cm, y_proba) in results.items():
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {roc_auc:.3f})')

    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc="lower right")
    plt.savefig('roc_curves.png')
    print(" -> ROC curves saved as 'roc_curves.png'")
    # plt.show()

    # Plot Feature Importance (from Random Forest)
    plt.figure(figsize=(10, 8))
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    # Plot top 10 features
    sns.barplot(x=importances[indices][:10], y=X.columns[indices][:10], hue=X.columns[indices][:10], palette="viridis", legend=False)
    plt.title("Top 10 Important Features - Random Forest")
    plt.xlabel("Feature Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    print(" -> Feature importance saved as 'feature_importance.png'")
    # plt.show()
    
    print("\nDone! Check the current directory for the generated visualization images.")

if __name__ == "__main__":
    main()
