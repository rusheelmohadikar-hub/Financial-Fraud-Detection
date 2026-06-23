import pandas as pd
import numpy as np
import sqlite3
import os
import networkx as nx
import json
import sys

DATASETS_CONFIG = {
    'fraud_detection_excel': {
        'file_name': 'Fraud Detection.xlsx',
        'file_type': 'excel',
        'mappings': {
            'Acct type': 'acct_type',
            'Date of transaction': 'date_of_transaction',
            'Time of day': 'time_of_day',
            'isFraud - Copy': 'is_fraud',
            'DayOfWeek(new)': 'day_of_week_str'
        },
        'critical_cols': ['nameOrig', 'nameDest', 'amount', 'date_of_transaction', 'is_fraud'],
        'target_col': 'is_fraud',
        'cat_cols': ['type', 'branch', 'acct_type'],
        'numeric_cols': ['oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest', 'unusuallogin', 'isFlaggedFraud'],
        'time_col': 'date_of_transaction',
        'has_balances': True,
        'has_velocity': True,
        'has_graph': True
    },
    'credit_card_fraud': {
        'file_name': 'credit_card_fraud_dataset.csv',
        'file_type': 'csv',
        'mappings': {
            'TransactionID': 'tx_id',
            'TransactionDate': 'date_of_transaction',
            'Amount': 'amount',
            'MerchantID': 'nameDest',
            'TransactionType': 'type',
            'Location': 'branch',
            'IsFraud': 'is_fraud'
        },
        'critical_cols': ['tx_id', 'nameDest', 'amount', 'date_of_transaction', 'is_fraud'],
        'target_col': 'is_fraud',
        'cat_cols': ['type', 'branch'],
        'numeric_cols': [],
        'time_col': 'date_of_transaction',
        'has_balances': False,
        'has_velocity': False,
        'has_graph': False
    },
    'synthetic_fraud1': {
        'file_name': 'synthetic_fraud_dataset1.csv',
        'file_type': 'csv',
        'mappings': {
            'Transaction_ID': 'tx_id',
            'User_ID': 'nameOrig',
            'Transaction_Amount': 'amount',
            'Transaction_Type': 'type',
            'Date': 'date_of_transaction',
            'Account_Balance': 'oldbalanceOrg',
            'Device_Type': 'device_type',
            'Location': 'branch',
            'Merchant_Category': 'merchant_category',
            'Previous_Fraudulent_Activity': 'previous_fraud_activity',
            'Daily_Transaction_Count': 'daily_tx_count',
            'Card_Type': 'card_type',
            'Card_Age': 'card_age',
            'Fraud_Label': 'is_fraud'
        },
        'critical_cols': ['tx_id', 'nameOrig', 'amount', 'date_of_transaction', 'is_fraud'],
        'target_col': 'is_fraud',
        'cat_cols': ['type', 'device_type', 'branch', 'merchant_category', 'card_type'],
        'numeric_cols': ['oldbalanceOrg', 'previous_fraud_activity', 'daily_tx_count', 'card_age'],
        'time_col': 'date_of_transaction',
        'has_balances': False,
        'has_velocity': True,
        'has_graph': False
    },
    'financial_fraud_dataset': {
        'file_name': 'financial_fraud_detection_dataset.csv',
        'file_type': 'csv',
        'mappings': {
            'Transaction_ID': 'tx_id',
            'Customer_ID': 'nameOrig',
            'Transaction_Date': 'date_of_transaction',
            'Transaction_Amount': 'amount',
            'Merchant_Category': 'merchant_category',
            'Payment_Method': 'type',
            'Device_Type': 'device_type',
            'Location': 'branch',
            'Is_International': 'is_international',
            'Previous_Transactions': 'previous_transactions',
            'Average_Spend': 'avg_spend',
            'Account_Age_Days': 'account_age_days',
            'Suspicious_Keyword': 'suspicious_keyword',
            'Fraudulent': 'is_fraud'
        },
        'critical_cols': ['tx_id', 'nameOrig', 'amount', 'date_of_transaction', 'is_fraud'],
        'target_col': 'is_fraud',
        'cat_cols': ['merchant_category', 'type', 'device_type', 'branch', 'suspicious_keyword'],
        'numeric_cols': ['is_international', 'previous_transactions', 'avg_spend', 'account_age_days'],
        'time_col': 'date_of_transaction',
        'has_balances': False,
        'has_velocity': True,
        'has_graph': False
    }
}

def run_etl(dataset_key='fraud_detection_excel'):
    print(f"Starting ETL Process for dataset: {dataset_key}...")
    
    if dataset_key not in DATASETS_CONFIG:
        raise ValueError(f"Unknown dataset key: {dataset_key}")
        
    config = DATASETS_CONFIG[dataset_key]
    file_path = os.path.join("data", config['file_name'])
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file '{file_path}' not found. Please place it in the data folder.")
        
    # 1. Load File
    if config['file_type'] == 'excel':
        df = pd.read_excel(file_path)
    else:
        df = pd.read_csv(file_path)
        
    # 2. Rename & Standardize Columns
    df = df.rename(columns=config['mappings'])
    
    # 3. Clean categorical NaN and standardize types
    for col in config['cat_cols']:
        df[col] = df[col].fillna('UNKNOWN').astype(str)
        
    for col in config['numeric_cols']:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        
    # Drop rows where target label or critical parameters are missing
    df = df.dropna(subset=config['critical_cols'])
    df['is_fraud'] = df['is_fraud'].astype(int)
    
    # 4. Parse Date and Sort Sequentially
    df['timestamp_dt'] = pd.to_datetime(df['date_of_transaction'], format='mixed')
    df = df.sort_values(by='timestamp_dt').reset_index(drop=True)
    
    # 5. Extract Time-based Features
    df['hour'] = df['timestamp_dt'].dt.hour
    df['day_of_week'] = df['timestamp_dt'].dt.dayofweek
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24.0)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24.0)
    
    # 6. Categorical Label Encodings
    encodings = {}
    for col in config['cat_cols']:
        categories = sorted(df[col].unique().tolist())
        col_map = {c: i for i, c in enumerate(categories)}
        df[col + '_encoded'] = df[col].map(col_map)
        encodings[col + '_map'] = col_map
        
    # 7. List of Features for Model Training
    # Standard time features + category encodings + numerical columns
    features = ['hour_sin', 'hour_cos', 'day_of_week', 'amount']
    features += [col + '_encoded' for col in config['cat_cols']]
    features += config['numeric_cols']
    
    # 8. Conditional Feature Engineering
    # Discrepancy Checks
    if config['has_balances']:
        df['balance_diff_orig'] = df['oldbalanceOrg'] - df['newbalanceOrig'] - df['amount']
        df['balance_diff_dest'] = df['newbalanceDest'] - df['oldbalanceDest'] - df['amount']
        features += ['balance_diff_orig', 'balance_diff_dest']
        
    # Sequential Velocity Checks
    if config['has_velocity']:
        time_diffs = []
        amount_velocities = []
        tx_count_24h = []
        avg_amt_24h = []
        
        cust_hist = {}
        for idx, row in df.iterrows():
            cust_id = row['nameOrig']
            t_curr = row['timestamp_dt']
            amt_curr = row['amount']
            
            if cust_id not in cust_hist:
                cust_hist[cust_id] = []
                
            history = cust_hist[cust_id]
            
            if len(history) == 0:
                t_diff = 86400.0
                amt_vel = amt_curr / t_diff
            else:
                prev = history[-1]
                t_diff = (t_curr - prev['timestamp']).total_seconds()
                t_diff = max(0.1, t_diff)
                amt_vel = amt_curr / (t_diff / 3600.0)
                
            limit_24h = t_curr - pd.Timedelta(hours=24)
            tx_24h = [h for h in history if h['timestamp'] >= limit_24h]
            count_24h = len(tx_24h) + 1
            avg_24h = np.mean([h['amount'] for h in tx_24h] + [amt_curr])
            
            time_diffs.append(t_diff)
            amount_velocities.append(amt_vel)
            tx_count_24h.append(count_24h)
            avg_amt_24h.append(avg_24h)
            
            history.append({'timestamp': t_curr, 'amount': amt_curr})
            
        df['time_diff'] = time_diffs
        df['amount_velocity'] = amount_velocities
        df['cust_tx_count_24h'] = tx_count_24h
        df['cust_avg_amount_24h'] = avg_amt_24h
        
        features += ['time_diff', 'amount_velocity', 'cust_tx_count_24h', 'cust_avg_amount_24h']
        
    # Graph centrality (Degree of resource sharing)
    if config['has_graph']:
        G = nx.Graph()
        for _, row in df.iterrows():
            G.add_edge(row['nameOrig'], row['nameDest'])
            
        df['orig_sharing_coeff'] = df['nameOrig'].map(lambda x: G.degree(x) if x in G else 1)
        df['dest_sharing_coeff'] = df['nameDest'].map(lambda x: G.degree(x) if x in G else 1)
        
        features += ['orig_sharing_coeff', 'dest_sharing_coeff']
    elif 'nameDest' in df.columns:
        # Simple destination frequency count if only merchant is available (e.g. credit card dataset)
        freq = df['nameDest'].value_counts().to_dict()
        df['dest_sharing_coeff'] = df['nameDest'].map(lambda x: freq.get(x, 1))
        features += ['dest_sharing_coeff']
        
    # 9. Clean up NaN values from final feature vector
    df = df.dropna(subset=features + ['is_fraud'])
    
    # 10. Write output to SQLite DB
    print(f"Writing {len(df)} rows to SQLite 'transactions' table...")
    conn = sqlite3.connect("data/fraud_detection.db")
    df_db = df.drop(columns=['timestamp_dt'])
    df_db.to_sql("transactions", conn, if_exists="replace", index=False)
    
    # Write metadata map for streaming and UI
    metadata = {
        'dataset_key': dataset_key,
        'features': features,
        'encodings': encodings,
        'config': {
            'has_balances': config['has_balances'],
            'has_velocity': config['has_velocity'],
            'has_graph': config['has_graph'],
            'cat_cols': config['cat_cols'],
            'numeric_cols': config['numeric_cols'],
            'mappings': config['mappings']
        }
    }
    
    cursor = conn.cursor()
    cursor.execute("DROP TABLE IF EXISTS metadata")
    cursor.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)")
    cursor.execute("INSERT INTO metadata (key, value) VALUES (?, ?)", ('mappings', json.dumps(metadata)))
    
    conn.commit()
    conn.close()
    
    print("ETL complete.")
    print(f"Rows processed: {len(df)} | Fraud records: {df['is_fraud'].sum()} ({df['is_fraud'].mean()*100:.2f}%)")

if __name__ == "__main__":
    key = sys.argv[1] if len(sys.argv) > 1 else 'fraud_detection_excel'
    run_etl(key)
