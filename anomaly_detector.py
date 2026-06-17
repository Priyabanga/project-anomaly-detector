import os
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder, StandardScaler
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# 1. LLM for explanation
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.1
)

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a senior insurance claims fraud analyst.
Given a flagged claim, explain in 2-3 sentences why it is suspicious.
Be specific about the values. Keep it concise and actionable."""),
    ("human", """Flagged claim details:
{claim_details}

Flags triggered: {flags}

Explain why this claim is suspicious and what action to take.""")
])

chain = prompt | llm | StrOutputParser()

# 2. Rule-based checks
def apply_rules(df):
    flags = []
    
    for idx, row in df.iterrows():
        row_flags = []
        
        # Duplicate claim ID
        if df["claim_id"].duplicated().iloc[idx] or \
           df[df["claim_id"] == row["claim_id"]].index[0] != idx:
            row_flags.append("DUPLICATE_CLAIM_ID")
        
        # Missing mandatory fields
        if not row["policy_number"] or str(row["policy_number"]).strip() == "":
            row_flags.append("MISSING_POLICY_NUMBER")
        
        if not row["claim_type"] or str(row["claim_type"]).strip() == "":
            row_flags.append("MISSING_CLAIM_TYPE")
        
        # Late submission
        if row["days_to_submit"] > 30:
            row_flags.append(f"LATE_SUBMISSION_{row['days_to_submit']}_DAYS")
        
        # Same day submission
        if row["days_to_submit"] == 0:
            row_flags.append("SAME_DAY_SUBMISSION")
        
        # Round amount
        if row["amount"] % 10000 == 0 and row["amount"] > 100000:
            row_flags.append("SUSPICIOUS_ROUND_AMOUNT")
        
        # Very high amount
        if row["amount"] > 1000000:
            row_flags.append(f"HIGH_AMOUNT_RS_{int(row['amount'])}")
        
        flags.append(row_flags)
    
    return flags

# 3. ML-based detection
def apply_isolation_forest(df):
    # Features for ML model
    features = ["amount", "days_to_submit", "claimant_age"]
    
    # Encode categorical
    le_type = LabelEncoder()
    le_loc = LabelEncoder()
    
    df_ml = df.copy()
    df_ml["claim_type_enc"] = le_type.fit_transform(df["claim_type"].fillna("Unknown"))
    df_ml["location_enc"] = le_loc.fit_transform(df["location"].fillna("Unknown"))
    
    features_ext = features + ["claim_type_enc", "location_enc"]
    X = df_ml[features_ext].fillna(0)
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Isolation Forest
    model = IsolationForest(
        contamination=0.1,  # expect ~10% anomalies
        random_state=42,
        n_estimators=100
    )
    
    predictions = model.fit_predict(X_scaled)
    scores = model.score_samples(X_scaled)
    
    # -1 = anomaly, 1 = normal
    return predictions, scores

# 4. LLM explanation
def get_llm_explanation(row, flags):
    claim_details = f"""
    Claim ID: {row['claim_id']}
    Claim Type: {row['claim_type']}
    Amount: Rs {row['amount']:,.2f}
    Location: {row['location']}
    Days to Submit: {row['days_to_submit']}
    Claimant Age: {row['claimant_age']}
    Incident Date: {row['incident_date']}
    Submission Date: {row['submission_date']}
    """
    
    flags_str = ", ".join(flags) if flags else "Statistical anomaly detected by ML model"
    
    explanation = chain.invoke({
        "claim_details": claim_details,
        "flags": flags_str
    })
    
    return explanation

# 5. Main detection function
def detect_anomalies(df, use_llm=True):
    print(f"Analyzing {len(df)} claims...")
    
    # Apply rules
    print("Running rule-based checks...")
    rule_flags = apply_rules(df)
    
    # Apply ML
    print("Running Isolation Forest ML model...")
    ml_predictions, ml_scores = apply_isolation_forest(df)
    
    # Combine results
    results = []
    
    for idx, row in df.iterrows():
        flags = rule_flags[idx]
        ml_anomaly = ml_predictions[idx] == -1
        ml_score = ml_scores[idx]
        
        is_flagged = len(flags) > 0 or ml_anomaly
        
        if is_flagged:
            detection_method = []
            if len(flags) > 0:
                detection_method.append("Rules")
            if ml_anomaly:
                detection_method.append("ML")
            
            # Get LLM explanation for flagged claims
            if use_llm:
                print(f"  Getting LLM explanation for {row['claim_id']}...")
                explanation = get_llm_explanation(row, flags)
            else:
                explanation = "LLM explanation disabled"
            
            # Determine severity
            if "DUPLICATE_CLAIM_ID" in flags or \
               "MISSING_POLICY_NUMBER" in flags or \
               any("HIGH_AMOUNT" in f for f in flags):
                severity = "HIGH"
            elif "LATE_SUBMISSION" in " ".join(flags) or \
                 "SUSPICIOUS_ROUND_AMOUNT" in flags:
                severity = "MEDIUM"
            else:
                severity = "LOW"
            
            results.append({
                "claim_id": row["claim_id"],
                "claim_type": row["claim_type"],
                "amount": row["amount"],
                "location": row["location"],
                "days_to_submit": row["days_to_submit"],
                "detection_method": " + ".join(detection_method),
                "rule_flags": ", ".join(flags) if flags else "None",
                "ml_anomaly_score": round(ml_score, 4),
                "severity": severity,
                "llm_explanation": explanation
            })
    
    results_df = pd.DataFrame(results)
    print(f"\nDetected {len(results_df)} anomalies out of {len(df)} claims")
    return results_df

if __name__ == "__main__":
    df = pd.read_csv("claims_data.csv")
    results = detect_anomalies(df)
    results.to_csv("anomaly_report.csv", index=False)
    print(results[["claim_id", "severity", 
                   "detection_method", "rule_flags"]].to_string())