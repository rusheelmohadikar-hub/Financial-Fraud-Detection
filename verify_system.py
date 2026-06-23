import os
import sys
import sqlite3
import joblib

def run_verification():
    print("=========================================")
    print("[FinShield System Verification Script]")
    print("=========================================\n")
    
    # 1. Check file structure
    required_files = [
        "requirements.txt",
        "etl.py",
        "models.py",
        "streaming_sim.py",
        "app.py",
        "utils/email_alert.py",
        "utils/styling.py"
    ]
    
    print("Checking project files:")
    all_files_exist = True
    for f in required_files:
        exists = os.path.exists(f)
        status = "[FOUND]" if exists else "[MISSING]"
        print(f"  - {f}: {status}")
        if not exists:
            all_files_exist = False
            
    if not all_files_exist:
        print("\nVerification Failed: Some files are missing.")
        sys.exit(1)
        
    raw_excel_path = "data/Fraud Detection.xlsx"
    print(f"\nChecking raw dataset '{raw_excel_path}':")
    if os.path.exists(raw_excel_path):
        print(f"  - {raw_excel_path}: [FOUND]")
    else:
        print(f"  - {raw_excel_path}: [MISSING]")
        print("\nVerification Failed: Raw Excel dataset is missing.")
        sys.exit(1)
        
    import etl
    import models
    import streaming_sim
    
    print(f"\n--- Running Verification ---")
    
    # 2. Run ETL
    print("\n1. Running ETL Pipeline...")
    try:
        etl.run_etl('fraud_detection_excel')
        print("[OK] ETL pipeline successful.")
    except Exception as e:
        print(f"[ERROR] Error during ETL pipeline: {str(e)}")
        sys.exit(1)
        
    # 3. Train Models
    print("\n2. Training Machine Learning Models...")
    try:
        models.train_and_evaluate_models()
        print("[OK] Model training successful.")
    except Exception as e:
        print(f"[ERROR] Error during model training: {str(e)}")
        sys.exit(1)
        
    # 4. Check SQLite
    print("\n3. Verifying SQLite Database...")
    db_path = "data/fraud_detection.db"
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM transactions")
        count = cursor.fetchone()[0]
        conn.close()
        print(f"[OK] SQLite Database verified: Contains {count} processed rows.")
    except Exception as e:
        print(f"[ERROR] SQLite verification failed: {str(e)}")
        sys.exit(1)
        
    # 5. Check joblib cache
    print("\n4. Verifying Cache Assets...")
    models_path = "models/fraud_detection_models.joblib"
    try:
        saved_data = joblib.load(models_path)
        assert saved_data['dataset_key'] == 'fraud_detection_excel'
        print(f"[OK] Cache assets verified.")
    except Exception as e:
        print(f"[ERROR] Cache verification failed: {str(e)}")
        sys.exit(1)
        
    # 6. Run Inference Test
    print("\n5. Running Real-Time Inference Test...")
    try:
        tx = streaming_sim.generate_live_transaction()
        conn = sqlite3.connect(db_path)
        feats, scores = streaming_sim.score_transaction(
            tx, 
            saved_data['models'], 
            saved_data['scaler'], 
            saved_data['features'], 
            conn
        )
        conn.close()
        location = tx.get('branch', 'UNKNOWN')
        amount = tx.get('amount', 0.0)
        print(f"[OK] Real-Time Inference Passed. Scored transaction from {location} for amount ${amount:.2f}.")
        print(f"   XGBoost Risk Score: {scores['xgboost']*100:.1f}%")
        print(f"   Autoencoder Anomaly Score: {scores['autoencoder']:.4f}")
    except Exception as e:
        print(f"[ERROR] Inference test failed: {str(e)}")
        sys.exit(1)
            
    print("\n=========================================")
    print("All Verification Checks Passed Successfully!")
    print("FinShield is fully ready to run.")
    print("=========================================")

if __name__ == "__main__":
    run_verification()
