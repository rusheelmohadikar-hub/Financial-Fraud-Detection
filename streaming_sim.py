import pandas as pd
import numpy as np
import sqlite3
import random
from datetime import datetime
import os
import joblib
import json

def generate_live_transaction(force_fraud=None):
    """
    Selects a random transaction from the SQLite database to simulate real-time streaming.
    If force_fraud is True, selects a fraud transaction.
    """
    conn = sqlite3.connect("data/fraud_detection.db")
    cursor = conn.cursor()
    
    if force_fraud is True:
        cursor.execute("SELECT * FROM transactions WHERE is_fraud = 1 ORDER BY RANDOM() LIMIT 1")
    elif force_fraud is False:
        cursor.execute("SELECT * FROM transactions WHERE is_fraud = 0 ORDER BY RANDOM() LIMIT 1")
    else:
        cursor.execute("SELECT * FROM transactions ORDER BY RANDOM() LIMIT 1")
        
    row = cursor.fetchone()
    
    # Get column names
    cursor.execute("PRAGMA table_info(transactions)")
    cols = [col[1] for col in cursor.fetchall()]
    conn.close()
    
    if not row:
        return {
            "step": 1, "type": "PAYMENT", "branch": "UNKNOWN", "amount": 100.0,
            "date_of_transaction": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "is_fraud_ground_truth": 0
        }
        
    tx = dict(zip(cols, row))
    
    # Track original label and mock date
    tx['is_fraud_ground_truth'] = int(tx['is_fraud'])
    tx['date_of_transaction'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    if 'step' in tx:
        tx['step'] = random.randint(10, 999)
        
    return tx

def extract_realtime_features(tx, db_conn):
    """Queries SQLite to dynamically build the engineered features based on metadata config."""
    t_curr = pd.to_datetime(tx['date_of_transaction'])
    amt_curr = tx['amount']
    
    cursor = db_conn.cursor()
    
    # Load metadata mappings and configuration
    cursor.execute("SELECT value FROM metadata WHERE key = 'mappings'")
    metadata = json.loads(cursor.fetchone()[0])
    
    config = metadata['config']
    encodings = metadata['encodings']
    
    features = {
        'amount': amt_curr
    }
    
    # 1. Base time features
    hour = t_curr.hour
    features['hour_sin'] = np.sin(2 * np.pi * hour / 24.0)
    features['hour_cos'] = np.cos(2 * np.pi * hour / 24.0)
    features['day_of_week'] = t_curr.dayofweek
    
    if 'step' in tx:
        features['step'] = tx['step']
        
    # 2. Dynamic Categorical Encodings
    for col in config['cat_cols']:
        map_key = col + '_map'
        col_map = encodings.get(map_key, {})
        val = str(tx.get(col, 'UNKNOWN'))
        features[col + '_encoded'] = col_map.get(val, col_map.get('UNKNOWN', 0))
        
    # 3. Dynamic Numerical Columns
    for col in config['numeric_cols']:
        features[col] = float(tx.get(col, 0))
        
    # 4. Conditional Feature Engineering
    # Discrepancy Checks
    if config['has_balances']:
        balance_diff_orig = float(tx.get('oldbalanceOrg', 0)) - float(tx.get('newbalanceOrig', 0)) - amt_curr
        balance_diff_dest = float(tx.get('newbalanceDest', 0)) - float(tx.get('oldbalanceDest', 0)) - amt_curr
        features['balance_diff_orig'] = balance_diff_orig
        features['balance_diff_dest'] = balance_diff_dest
        
    # Customer Velocity Checks
    if config['has_velocity'] and 'nameOrig' in tx:
        cust_id = tx['nameOrig']
        cursor.execute("""
            SELECT date_of_transaction, amount 
            FROM transactions 
            WHERE nameOrig = ? 
            ORDER BY date_of_transaction DESC 
            LIMIT 1
        """, (cust_id,))
        prev_tx = cursor.fetchone()
        
        if prev_tx:
            prev_t = pd.to_datetime(prev_tx[0])
            t_diff = (t_curr - prev_t).total_seconds()
            t_diff = max(0.1, t_diff)
            amt_vel = amt_curr / (t_diff / 3600.0)
        else:
            t_diff = 86400.0
            amt_vel = amt_curr / t_diff
            
        t_limit_24h = (t_curr - pd.Timedelta(hours=24)).strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute("""
            SELECT amount 
            FROM transactions 
            WHERE nameOrig = ? AND date_of_transaction >= ?
        """, (cust_id, t_limit_24h))
        txs_24h = cursor.fetchall()
        
        count_24h = len(txs_24h) + 1
        avg_amt_24h = np.mean([x[0] for x in txs_24h] + [amt_curr])
        
        features['time_diff'] = t_diff
        features['amount_velocity'] = amt_vel
        features['cust_tx_count_24h'] = count_24h
        features['cust_avg_amount_24h'] = avg_amt_24h
        
    # Graph Centrality
    if config['has_graph'] and 'nameOrig' in tx and 'nameDest' in tx:
        cust_id = tx['nameOrig']
        dest_id = tx['nameDest']
        
        cursor.execute("SELECT COUNT(DISTINCT nameDest) FROM transactions WHERE nameOrig = ?", (cust_id,))
        orig_sharing = cursor.fetchone()[0]
        orig_sharing = max(1, orig_sharing + (1 if orig_sharing == 0 else 0))
        
        cursor.execute("SELECT COUNT(DISTINCT nameOrig) FROM transactions WHERE nameDest = ?", (dest_id,))
        dest_sharing = cursor.fetchone()[0]
        dest_sharing = max(1, dest_sharing + (1 if dest_sharing == 0 else 0))
        
        features['orig_sharing_coeff'] = orig_sharing
        features['dest_sharing_coeff'] = dest_sharing
    elif 'nameDest' in tx:
        # Fallback sharing coefficient for destination account if only destination is present
        dest_id = tx['nameDest']
        cursor.execute("SELECT COUNT(*) FROM transactions WHERE nameDest = ?", (dest_id,))
        dest_sharing = cursor.fetchone()[0]
        features['dest_sharing_coeff'] = max(1, dest_sharing + 1)
        
    return features

def score_transaction(tx, models_dict, scaler, features_list, db_conn):
    """Calculates features, scales, and scores the streamed transaction."""
    features = extract_realtime_features(tx, db_conn)
    
    # Form input dataframe for scaler (ensure columns order matches FEATURES list)
    features_df = pd.DataFrame([features])[features_list]
    features_scaled = scaler.transform(features_df)
    
    scores = {}
    
    # Supervised
    if 'xgboost' in models_dict:
        scores['xgboost'] = float(models_dict['xgboost'].predict_proba(features_scaled)[0, 1])
    if 'random_forest' in models_dict:
        scores['random_forest'] = float(models_dict['random_forest'].predict_proba(features_scaled)[0, 1])
    if 'logistic_regression' in models_dict:
        scores['logistic_regression'] = float(models_dict['logistic_regression'].predict_proba(features_scaled)[0, 1])
        
    # Unsupervised (Scale outputs to 0-1)
    if 'isolation_forest' in models_dict:
        if_score = -models_dict['isolation_forest'].decision_function(features_scaled)[0]
        scores['isolation_forest'] = float(np.clip((if_score + 0.5) / 1.0, 0, 1))
    if 'autoencoder' in models_dict:
        ae_score = models_dict['autoencoder'].decision_function(features_scaled)[0]
        scores['autoencoder'] = float(np.clip(ae_score * 5.0, 0, 1))
    if 'one_class_svm' in models_dict:
        oc_score = -models_dict['one_class_svm'].decision_function(features_scaled)[0]
        scores['one_class_svm'] = float(np.clip((oc_score + 0.5) / 1.0, 0, 1))
        
    return features, scores

def insert_streamed_transaction(tx, is_fraud_pred, db_conn):
    """Appends the processed transaction back into the SQLite DB dynamically."""
    row_dict = {}
    for k, v in tx.items():
        if k not in ['features', 'risk_scores', 'is_fraud_pred', 'is_fraud_ground_truth']:
            row_dict[k] = v
            
    # Add all features
    for k, v in tx['features'].items():
        row_dict[k] = v
        
    row_dict['is_fraud'] = is_fraud_pred
    
    # Query database columns to filter only existing fields
    cursor = db_conn.cursor()
    cursor.execute("PRAGMA table_info(transactions)")
    table_cols = [c[1] for c in cursor.fetchall()]
    
    insert_dict = {k: v for k, v in row_dict.items() if k in table_cols}
    
    columns = ', '.join(insert_dict.keys())
    placeholders = ', '.join(['?'] * len(insert_dict))
    sql = f"INSERT INTO transactions ({columns}) VALUES ({placeholders})"
    
    cursor.execute(sql, list(insert_dict.values()))
    db_conn.commit()

if __name__ == "__main__":
    if not os.path.exists("models/fraud_detection_models.joblib"):
        print("Model file not found. Please train models first.")
    else:
        saved_data = joblib.load("models/fraud_detection_models.joblib")
        models = saved_data['models']
        scaler = saved_data['scaler']
        features = saved_data['features']
        
        conn = sqlite3.connect("data/fraud_detection.db")
        tx = generate_live_transaction()
        print(f"Generated Live TX: {tx}")
        
        feats, scores = score_transaction(tx, models, scaler, features, conn)
        print("\n--- Features ---")
        for k, v in feats.items():
            print(f"  {k}: {v}")
            
        print("\n--- Model Risk Scores ---")
        for model_name, score in scores.items():
            print(f"  {model_name}: {score:.4f}")
            
        conn.close()
