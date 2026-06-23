import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)

CITIES = {
    "New York": (40.7128, -74.0060),
    "Los Angeles": (34.0522, -118.2437),
    "Chicago": (41.8781, -87.6298),
    "Houston": (29.7604, -95.3698),
    "London": (51.5074, -0.1278),
    "Tokyo": (35.6762, 139.6503),
    "Mumbai": (19.0760, 72.8777)
}
CITY_NAMES = list(CITIES.keys())

DEVICES = ["iOS_iPhone14", "Android_SamsungS23", "Windows_Chrome", "MacOS_Safari", "Android_Pixel7"]

def generate_customer_profiles(num_customers=500):
    profiles = {}
    for i in range(1, num_customers + 1):
        cust_id = f"C_{i:04d}"
        home_city = random.choice(CITY_NAMES)
        primary_device = random.choice(DEVICES)
        ip_base = f"{random.randint(24, 220)}.{random.randint(10, 250)}.{random.randint(1, 254)}"
        profiles[cust_id] = {
            "home_city": home_city,
            "primary_device": primary_device,
            "ip_base": ip_base
        }
    return profiles

def generate_transaction_data(num_records=15000, num_customers=500):
    print(f"Generating {num_records} transaction records...")
    profiles = generate_customer_profiles(num_customers)
    
    # Base lists for transactions
    tx_ids = list(range(1000001, 1000001 + num_records))
    
    # Establish a timeline (e.g., last 30 days)
    start_time = datetime.now() - timedelta(days=30)
    
    data = []
    
    # Keep track of last transaction details per customer to generate sequential patterns
    last_customer_tx = {}
    last_customer_tx_time = {}
    
    for i in range(num_records):
        tx_id = tx_ids[i]
        
        # Pick a random customer
        cust_id = f"C_{random.randint(1, num_customers):04d}"
        profile = profiles[cust_id]
        
        # Establish timestamp
        if cust_id in last_customer_tx_time:
            # Add between 5 minutes and 36 hours from the last transaction
            time_gap = random.randint(300, 129600)
            tx_time = last_customer_tx_time[cust_id] + timedelta(seconds=time_gap)
        else:
            # Random starting timestamp in the first 5 days of the 30-day window
            time_gap = random.randint(0, 432000)
            tx_time = start_time + timedelta(seconds=time_gap)
            
        # Standard variables
        merchant_id = f"M_{random.randint(100, 999):03d}"
        device = profile["primary_device"]
        city = profile["home_city"]
        ip = f"{profile['ip_base']}.{random.randint(1, 254)}"
        
        # Base normal transaction values
        is_fraud = 0
        amount = round(float(np.random.lognormal(mean=3.5, sigma=1.0)), 2)
        # Add a minimum transaction amount
        amount = max(1.50, amount)
        
        # Hour of transaction
        hour = tx_time.hour
        
        # Simulate various fraud categories
        fraud_type = random.random()
        
        # Scenario 1: Midnight anomaly (large transfer in early hours)
        if fraud_type < 0.015 and (hour >= 2 and hour <= 5):
            is_fraud = 1
            amount = round(float(random.uniform(500.0, 5000.0)), 2)
            device = random.choice([d for d in DEVICES if d != profile["primary_device"]])
            ip = f"{random.randint(24, 220)}.{random.randint(10, 250)}.{random.randint(1, 254)}.{random.randint(1, 254)}"
            
        # Scenario 2: Location/Velocity fraud (card cloning/clash)
        elif fraud_type >= 0.015 and fraud_type < 0.030 and cust_id in last_customer_tx_time:
            prev_tx = last_customer_tx[cust_id]
            # Force this transaction to happen very quickly in a distant location
            time_gap_seconds = random.randint(60, 900) # 1 to 15 mins
            tx_time = last_customer_tx_time[cust_id] + timedelta(seconds=time_gap_seconds)
            
            is_fraud = 1
            amount = round(float(random.uniform(100.0, 1500.0)), 2)
            # Pick a city that is different from the previous city
            city = random.choice([c for c in CITY_NAMES if c != prev_tx["city"]])
            device = random.choice([d for d in DEVICES if d != profile["primary_device"]])
            ip = f"{random.randint(24, 220)}.{random.randint(10, 250)}.{random.randint(1, 254)}.{random.randint(1, 254)}"
            
        # Scenario 3: Account Takeover (ATO)
        elif fraud_type >= 0.030 and fraud_type < 0.040:
            is_fraud = 1
            amount = round(float(random.uniform(1200.0, 8000.0)), 2)
            # ATO uses an unusual device and IP range
            device = random.choice([d for d in DEVICES if d != profile["primary_device"]])
            ip = f"{random.randint(221, 254)}.{random.randint(1, 254)}.{random.randint(1, 254)}.{random.randint(1, 254)}"
            city = random.choice(CITY_NAMES)
            
        # Scenario 4: Fraud Ring / Mule Network (multiple accounts feeding one merchant)
        elif fraud_type >= 0.040 and fraud_type < 0.045:
            # We target a specific mule merchant
            is_fraud = 1
            merchant_id = "M_MULE_999"
            amount = round(float(random.uniform(400.0, 1000.0)), 2)
            # Shared device and IP address among different compromised accounts
            device = "Windows_Chrome_Mule"
            ip = "198.51.100.42"
            city = "Chicago"
            
        # Adjust coordinate based on city
        lat, lon = CITIES[city]
        # Add slight jitter to coordinates for realism
        lat += random.uniform(-0.05, 0.05)
        lon += random.uniform(-0.05, 0.05)
        
        # Save record
        record = {
            "transaction_id": tx_id,
            "customer_id": cust_id,
            "merchant_id": merchant_id,
            "amount": amount,
            "timestamp": tx_time.strftime("%Y-%m-%d %H:%M:%S"),
            "city": city,
            "latitude": round(lat, 5),
            "longitude": round(lon, 5),
            "device_id": device,
            "ip_address": ip,
            "is_fraud": is_fraud
        }
        
        data.append(record)
        # Update last transaction details
        last_customer_tx[cust_id] = record
        last_customer_tx_time[cust_id] = tx_time

    df = pd.DataFrame(data)
    # Sort by timestamp
    df['timestamp_dt'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values(by='timestamp_dt').drop(columns=['timestamp_dt'])
    
    # Introduce some missing values to test preprocessing robustness
    # We will randomly set 0.5% of device_ids and ip_addresses to null
    for col in ['device_id', 'ip_address']:
        mask = np.random.rand(len(df)) < 0.005
        df.loc[mask, col] = np.nan
        
    return df

if __name__ == "__main__":
    df = generate_transaction_data()
    # Save raw transactions
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/raw_transactions.csv", index=False)
    print("Synthetic raw transaction data generated and saved to 'data/raw_transactions.csv'.")
    print(f"Total Transactions: {len(df)}")
    print(f"Fraud Transactions: {df['is_fraud'].sum()} ({df['is_fraud'].mean()*100:.2f}%)")
