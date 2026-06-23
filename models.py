import pandas as pd
import numpy as np
import sqlite3
import os
import joblib
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, confusion_matrix, precision_recall_fscore_support
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neural_network import MLPRegressor
import xgboost as xgb

class MLPAutoencoder:
    """A simple Multi-Layer Perceptron Autoencoder wrapper using scikit-learn's MLPRegressor."""
    def __init__(self, hidden_layer_sizes=(16, 8, 16), threshold_percentile=99, random_state=42):
        self.model = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes, 
            max_iter=150, 
            activation='relu',
            solver='adam',
            random_state=random_state,
            early_stopping=True
        )
        self.threshold_percentile = threshold_percentile
        self.threshold = None
        
    def fit(self, X):
        self.model.fit(X, X)
        reconstructions = self.model.predict(X)
        errors = np.mean((X - reconstructions) ** 2, axis=1)
        self.threshold = np.percentile(errors, self.threshold_percentile)
        print(f"Autoencoder training complete. Threshold (at {self.threshold_percentile}th percentile): {self.threshold:.4f}")
        return self
        
    def decision_function(self, X):
        reconstructions = self.model.predict(X)
        errors = np.mean((X - reconstructions) ** 2, axis=1)
        return errors
        
    def predict(self, X):
        errors = self.decision_function(X)
        return (errors > self.threshold).astype(int)

def train_and_evaluate_models():
    db_path = "data/fraud_detection.db"
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database '{db_path}' not found. Please run etl.py first.")
        
    conn = sqlite3.connect(db_path)
    
    # Load dynamic features list from metadata
    cursor = conn.cursor()
    cursor.execute("SELECT value FROM metadata WHERE key = 'mappings'")
    metadata = json.loads(cursor.fetchone()[0])
    
    features_list = metadata['features']
    dataset_key = metadata['dataset_key']
    
    # Load transactions
    df = pd.read_sql("SELECT * FROM transactions", conn)
    conn.close()
    
    print(f"Loaded {len(df)} transactions from SQLite for dataset '{dataset_key}'.")
    print("Features list:", features_list)
    
    X_raw = df[features_list]
    y = df['is_fraud']
    
    # Chronological Split (Train 80%, Test 20%)
    split_idx = int(len(df) * 0.8)
    X_train_raw = X_raw.iloc[:split_idx].copy()
    y_train = y.iloc[:split_idx].copy()
    X_test_raw = X_raw.iloc[split_idx:].copy()
    y_test = y.iloc[split_idx:].copy()
    
    print(f"Train set: {len(X_train_raw)} (Fraud: {y_train.sum()} - {y_train.mean()*100:.2f}%)")
    print(f"Test set: {len(X_test_raw)} (Fraud: {y_test.sum()} - {y_test.mean()*100:.2f}%)")
    
    # Standard scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)
    
    models = {}
    metrics_summary = {}
    
    # ------------------ SUPERVISED MODELS ------------------
    print("\n--- Training Supervised Models ---")
    
    # 1. Logistic Regression
    print("Training Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    lr.fit(X_train, y_train)
    models['logistic_regression'] = lr
    
    # 2. Random Forest
    print("Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    models['random_forest'] = rf
    
    # 3. XGBoost
    print("Training XGBoost...")
    pos_count = y_train.sum()
    scale_pos_weight = (len(y_train) - pos_count) / pos_count if pos_count > 0 else 1.0
    xgb_model = xgb.XGBClassifier(
        n_estimators=100, 
        max_depth=6, 
        scale_pos_weight=scale_pos_weight,
        random_state=42, 
        n_jobs=-1
    )
    xgb_model.fit(X_train, y_train)
    models['xgboost'] = xgb_model
    
    # ------------------ UNSUPERVISED MODELS ------------------
    print("\n--- Training Unsupervised Anomaly Detection Models ---")
    
    X_train_normal = X_train[y_train == 0]
    # Estimate contamination from the real data
    emp_rate = y_train.mean()
    contamination = max(0.005, min(0.05, emp_rate if emp_rate > 0 else 0.01))
    
    # 1. Isolation Forest
    print("Training Isolation Forest...")
    iso_forest = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)
    iso_forest.fit(X_train_normal)
    models['isolation_forest'] = iso_forest
    
    # 2. One-Class SVM
    print("Training One-Class SVM...")
    oc_svm = OneClassSVM(nu=contamination, kernel='rbf', gamma='scale')
    oc_svm.fit(X_train_normal)
    models['one_class_svm'] = oc_svm
    
    # 3. Autoencoder
    print("Training Autoencoder...")
    autoencoder = MLPAutoencoder(hidden_layer_sizes=(16, 8, 16), threshold_percentile=int(100 - (contamination*100)))
    autoencoder.fit(X_train_normal)
    models['autoencoder'] = autoencoder
    
    # ------------------ EVALUATION ------------------
    print("\n--- Evaluating Models ---")
    
    for name, model in models.items():
        if name in ['logistic_regression', 'random_forest', 'xgboost']:
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]
        elif name == 'isolation_forest':
            preds = model.predict(X_test)
            y_pred = np.where(preds == -1, 1, 0)
            y_prob = -model.decision_function(X_test)
            y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min() + 1e-9)
        elif name == 'one_class_svm':
            preds = model.predict(X_test)
            y_pred = np.where(preds == -1, 1, 0)
            y_prob = -model.decision_function(X_test)
            y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min() + 1e-9)
        elif name == 'autoencoder':
            y_pred = model.predict(X_test)
            y_prob = model.decision_function(X_test)
            y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min() + 1e-9)
            
        # Calculate metrics
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary', zero_division=0)
        auc = roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else 0.5
        cm = confusion_matrix(y_test, y_pred)
        
        metrics_summary[name] = {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': auc,
            'confusion_matrix': cm.tolist()
        }
        
        print(f"\nModel: {name.upper()}")
        print(f"ROC-AUC: {auc:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")
        print("Confusion Matrix:")
        print(cm)
        
    # Save cache
    os.makedirs("models", exist_ok=True)
    save_data = {
        'models': models,
        'scaler': scaler,
        'features': features_list,
        'metrics_summary': metrics_summary,
        'dataset_key': dataset_key
    }
    joblib.dump(save_data, "models/fraud_detection_models.joblib")
    print(f"\nModels and Scaler successfully saved for dataset '{dataset_key}'.")
    
    summary_df = pd.DataFrame(metrics_summary).T.drop(columns=['confusion_matrix'])
    print("\n=== MODEL COMPARISON SUMMARY ===")
    print(summary_df)

if __name__ == "__main__":
    train_and_evaluate_models()
