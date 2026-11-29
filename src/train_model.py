import os
import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

def train_and_evaluate_model():
    """
    Loads the master dataset, splits into train/test sets, trains an XGBoost
    classifier, evaluates out-of-sample accuracy and ROC-AUC, and generates
    publication-ready SHAP summary and beeswarm interpretability plots.
    """
    master_path = os.path.join("data", "houston_grid_equity_master.csv")
    
    if not os.path.exists(master_path):
        raise FileNotFoundError(f"Could not find {master_path}. Run merge_grid_data.py first!")
        
    print(f"Loading master dataset from {master_path}...")
    df = pd.read_csv(master_path)
    
    # Define feature matrix (X) and target variable (y)
    feature_cols = [
        "median_income", 
        "median_home_value", 
        "median_building_age", 
        "total_population", 
        "overhead_line_ratio", 
        "substation_dist_km", 
        "vegetation_risk_index"
    ]
    
    X = df[feature_cols]
    y = df["high_vulnerability_zone"]
    
    # 1. Train/Test Split (80% training, 20% testing for rigorous evaluation)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    print(f"Training model on {len(X_train)} samples; evaluating on {len(X_test)} test samples...")
    
    # Initialize and train the XGBoost classifier
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # 2. Model Evaluation Metrics
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    
    print("\n--- Out-of-Sample Test Performance ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # 3. Compute SHAP Values on the Test Set (or entire dataset for global view)
    print("Computing SHAP values for model interpretability...")
    explainer = shap.Explainer(model, X)
    shap_values = explainer(X)
    
    os.makedirs("outputs", exist_ok=True)
    
    # Plot A: SHAP Feature Importance Bar Plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X, plot_type="bar", show=False)
    plt.title("Grid Equity Model - SHAP Feature Importance", fontsize=14, fontweight="bold")
    plt.tight_layout()
    bar_path = os.path.join("outputs", "shap_feature_importance.png")
    plt.savefig(bar_path, dpi=300)
    plt.close()
    
    # Plot B: SHAP Beeswarm Plot (Shows direction of feature effects)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X, show=False)
    plt.title("Grid Equity Model - SHAP Beeswarm Plot", fontsize=14, fontweight="bold")
    plt.tight_layout()
    beeswarm_path = os.path.join("outputs", "shap_beeswarm_plot.png")
    plt.savefig(beeswarm_path, dpi=300)
    plt.close()
    
    print(f"\nSuccess! Plots saved to outputs/:")
    print(f" - {bar_path}")
    print(f" - {beeswarm_path}")

if __name__ == "__main__":
    train_and_evaluate_model()