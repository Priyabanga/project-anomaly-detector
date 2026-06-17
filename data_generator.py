import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

def generate_claims_data(n_normal=100, n_anomalous=15):
    random.seed(42)
    np.random.seed(42)
    
    claim_types = ["Medical", "Vehicle", "Property", "Life", "Travel"]
    locations = ["Mumbai", "Delhi", "Bangalore", "Chennai", "Hyderabad", "Pune"]
    
    data = []
    claim_ids = set()
    
    # Generate normal claims
    for i in range(n_normal):
        claim_id = f"CLM-2024-{str(i+1).zfill(4)}"
        claim_ids.add(claim_id)
        
        claim_type = random.choice(claim_types)
        
        # Normal amount ranges per type
        amount_ranges = {
            "Medical": (5000, 200000),
            "Vehicle": (10000, 300000),
            "Property": (20000, 500000),
            "Life": (100000, 1000000),
            "Travel": (2000, 50000)
        }
        
        min_amt, max_amt = amount_ranges[claim_type]
        amount = round(random.uniform(min_amt, max_amt), 2)
        
        incident_date = datetime.now() - timedelta(days=random.randint(1, 25))
        submission_date = incident_date + timedelta(days=random.randint(1, 5))
        
        data.append({
            "claim_id": claim_id,
            "policy_number": f"POL-{random.randint(10000, 99999)}",
            "claim_type": claim_type,
            "amount": amount,
            "location": random.choice(locations),
            "incident_date": incident_date.strftime("%Y-%m-%d"),
            "submission_date": submission_date.strftime("%Y-%m-%d"),
            "days_to_submit": (submission_date - incident_date).days,
            "claimant_age": random.randint(22, 65),
            "is_anomaly": 0,
            "anomaly_reason": ""
        })
    
    # Generate anomalous claims
    anomalies = [
        # Duplicate claim IDs
        {
            "claim_id": "CLM-2024-0001",  # duplicate
            "policy_number": f"POL-{random.randint(10000, 99999)}",
            "claim_type": "Medical",
            "amount": 45000,
            "location": "Mumbai",
            "incident_date": "2024-03-01",
            "submission_date": "2024-03-03",
            "days_to_submit": 2,
            "claimant_age": 35,
            "is_anomaly": 1,
            "anomaly_reason": "Duplicate claim ID"
        },
        # Missing policy number
        {
            "claim_id": "CLM-2024-0201",
            "policy_number": "",
            "claim_type": "Vehicle",
            "amount": 75000,
            "location": "Delhi",
            "incident_date": "2024-03-05",
            "submission_date": "2024-03-06",
            "days_to_submit": 1,
            "claimant_age": 42,
            "is_anomaly": 1,
            "anomaly_reason": "Missing policy number"
        },
        # Extremely high amount
        {
            "claim_id": "CLM-2024-0202",
            "policy_number": "POL-55123",
            "claim_type": "Medical",
            "amount": 9500000,  # 95 lakh medical claim
            "location": "Bangalore",
            "incident_date": "2024-03-10",
            "submission_date": "2024-03-11",
            "days_to_submit": 1,
            "claimant_age": 28,
            "is_anomaly": 1,
            "anomaly_reason": "Unusually high amount"
        },
        # Submitted after 30 days
        {
            "claim_id": "CLM-2024-0203",
            "policy_number": "POL-44231",
            "claim_type": "Property",
            "amount": 150000,
            "location": "Chennai",
            "incident_date": "2024-01-01",
            "submission_date": "2024-03-15",  # 73 days late
            "days_to_submit": 73,
            "claimant_age": 55,
            "is_anomaly": 1,
            "anomaly_reason": "Submitted 73 days after incident"
        },
        # Round amount suspiciously exact
        {
            "claim_id": "CLM-2024-0204",
            "policy_number": "POL-33421",
            "claim_type": "Vehicle",
            "amount": 500000.00,  # exactly 5 lakh
            "location": "Hyderabad",
            "incident_date": "2024-03-12",
            "submission_date": "2024-03-12",  # same day
            "days_to_submit": 0,
            "claimant_age": 31,
            "is_anomaly": 1,
            "anomaly_reason": "Round amount + same day submission"
        },
        # Very young claimant with life insurance
        {
            "claim_id": "CLM-2024-0205",
            "policy_number": "POL-22341",
            "claim_type": "Life",
            "amount": 1000000,
            "location": "Pune",
            "incident_date": "2024-03-08",
            "submission_date": "2024-03-09",
            "days_to_submit": 1,
            "claimant_age": 19,  # 19 year old life claim
            "is_anomaly": 1,
            "anomaly_reason": "Unusually young claimant for life claim"
        },
    ]
    
    # Add remaining random anomalies
    for i in range(n_anomalous - len(anomalies)):
        anomalies.append({
            "claim_id": f"CLM-2024-{str(200 + i).zfill(4)}",
            "policy_number": f"POL-{random.randint(10000, 99999)}",
            "claim_type": random.choice(claim_types),
            "amount": round(random.uniform(800000, 5000000), 2),
            "location": random.choice(locations),
            "incident_date": "2024-03-01",
            "submission_date": "2024-03-01",
            "days_to_submit": 0,
            "claimant_age": random.randint(18, 80),
            "is_anomaly": 1,
            "anomaly_reason": "High amount with same-day submission"
        })
    
    data.extend(anomalies)
    df = pd.DataFrame(data)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv("claims_data.csv", index=False)
    print(f"Generated {len(df)} claims ({n_normal} normal, {n_anomalous} anomalous)")
    print("Saved to claims_data.csv")
    return df

if __name__ == "__main__":
    generate_claims_data()