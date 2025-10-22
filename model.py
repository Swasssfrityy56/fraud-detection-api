import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

def predict_fraud(df):
    """
    Process CSV and detect fraudulent transactions using Isolation Forest
    """
    # Save original dataframe
    original_df = df.copy()
    
    # Expected columns - adjust based on your CSV structure
    # Common fraud detection features
    feature_columns = []
    
    # Automatically detect numeric columns for analysis
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_columns) == 0:
        raise ValueError("No numeric columns found in CSV for analysis")
    
    # Use numeric columns as features
    features = df[numeric_columns].copy()
    
    # Handle missing values
    features = features.fillna(features.mean())
    
    # Standardize features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # Initialize Isolation Forest model
    # contamination is the expected proportion of outliers/frauds (adjust as needed)
    model = IsolationForest(
        contamination=0.1,  # Expect 10% fraud
        random_state=42,
        n_estimators=100
    )
    
    # Predict (-1 for anomaly/fraud, 1 for normal)
    predictions = model.fit_predict(features_scaled)
    
    # Get anomaly scores
    scores = model.score_samples(features_scaled)
    
    # Add predictions to original dataframe
    original_df['is_fraud'] = (predictions == -1).astype(int)
    original_df['anomaly_score'] = scores
    original_df['risk_level'] = original_df['anomaly_score'].apply(classify_risk)
    
    return original_df

def classify_risk(score):
    """Classify transaction risk based on anomaly score"""
    if score < -0.5:
        return 'High Risk'
    elif score < -0.2:
        return 'Medium Risk'
    else:
        return 'Low Risk'
