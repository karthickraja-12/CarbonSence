"""
anomaly_engine.py - Multivariate Anomaly Detection & Explainability
=================================================================

This module provides advanced anomaly detection that considers multiple 
features (Emissions, Fuel Types, Temporal data) simultaneously. It also
includes an 'Explainer' to identify the root cause of each anomaly.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import logging

logger = logging.getLogger(__name__)

class MultivariateAnomalyDetector:
    """
    Detects anomalies across multiple dimensions and explains which
    feature contributed most to the anomaly score.
    """
    
    def __init__(self, contamination=0.03, random_state=42):
        self.model = IsolationForest(contamination=contamination, random_state=random_state)
        self.scaler = StandardScaler()
        self.feature_names = []
        self.is_fitted = False
        self.means = None
        self.stds = None

    def fit_detect(self, df, feature_cols):
        """
        Fits the model on the provided features and returns anomaly labels.
        
        Args:
            df: DataFrame containing the data
            feature_cols: List of column names to use for detection
        
        Returns:
            anomalies: DataFrame containing only the anomalous rows with explanations
        """
        if len(df) < 5:
            logger.warning("Insufficient data for anomaly detection")
            return pd.DataFrame()

        self.feature_names = feature_cols
        X = df[feature_cols].fillna(0).values
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        self.means = self.scaler.mean_
        self.stds = self.scaler.scale_
        
        # Fit and Predict
        # 1 = normal, -1 = anomaly
        labels = self.model.fit_predict(X_scaled)
        self.is_fitted = True
        
        # Extract anomalies
        anomaly_mask = labels == -1
        anomalies_df = df[anomaly_mask].copy()
        
        if len(anomalies_df) == 0:
            return pd.DataFrame()

        # Explain each anomaly
        explanations = []
        severities = []
        
        # Get decision function scores (further from 0 = more anomalous)
        scores = self.model.decision_function(X_scaled[anomaly_mask])
        
        for i, (idx, row) in enumerate(anomalies_df.iterrows()):
            # Calculate z-scores for this specific point to find the 'extreme' feature
            point_scaled = X_scaled[df.index == idx][0]
            
            # The culprit is the feature with the highest absolute scaled value (furthest from mean)
            culprit_idx = np.argmax(np.abs(point_scaled))
            culprit_feature = self.feature_names[culprit_idx]
            deviation_pct = (point_scaled[culprit_idx]) * 100 # Rough estimate of deviation
            
            reason = self._generate_reason(culprit_feature, point_scaled[culprit_idx])
            explanations.append(reason)
            
            # Severity based on score (decision_function returns negative for anomalies)
            # Scores typically range from -0.5 to 0.0 for anomalies
            score = abs(scores[i])
            if score > 0.2:
                severities.append("High")
            elif score > 0.1:
                severities.append("Medium")
            else:
                severities.append("Low")
                
        anomalies_df['Reason'] = explanations
        anomalies_df['Severity'] = severities
        anomalies_df['Score'] = [round(float(s), 3) for s in scores]
        
        return anomalies_df

    def _generate_reason(self, feature, z_score):
        """Helper to generate a human-readable reason"""
        direction = "spike" if z_score > 0 else "drop"
        intensity = "Significant" if abs(z_score) > 3 else "Unusual"
        return f"{intensity} {feature} {direction}"

def detect_anomalies(df, feature_cols=None):
    """Convenience function to run the detector"""
    if feature_cols is None:
        # Default to Emission and common fuel columns
        potential_fuels = ['Diesel', 'LPG', 'DG1', 'DG2', 'Other']
        feature_cols = ['Emission'] + [c for c in potential_fuels if c in df.columns]
    
    detector = MultivariateAnomalyDetector()
    return detector.fit_detect(df, feature_cols)
