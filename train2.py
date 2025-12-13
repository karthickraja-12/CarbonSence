"""
train2.py - Anomaly Detection Model
====================================

Architecture: Ensemble (Isolation Forest + Variational Autoencoder)
Framework: Scikit-learn + PyTorch
Target: High recall on rare anomalies with strong generalization

Features:
- Isolation Forest for statistical anomaly detection
- Variational Autoencoder for reconstruction-based detection
- Ensemble aggregation with adaptive thresholding
- Feature importance for explainability
- Semi-supervised learning capability

Author: AI Energy Analytics Platform
"""

import os
import json
import logging
import warnings
import pickle
from datetime import datetime
from pathlib import Path
from typing import Tuple, Dict, List, Optional, Any, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torch.optim import Adam
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score, 
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report
)
import matplotlib.pyplot as plt

# Suppress warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Training configuration for anomaly detection"""
    
    # Data
    WINDOW_SIZE = 7  # Days to consider for context
    CONTAMINATION = 0.03  # Expected anomaly ratio (3%)
    TRAIN_RATIO = 0.70
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
    
    # Isolation Forest
    IF_N_ESTIMATORS = 200
    IF_MAX_SAMPLES = 'auto'
    IF_MAX_FEATURES = 1.0
    IF_BOOTSTRAP = True
    IF_RANDOM_STATE = 42
    
    # VAE Architecture
    VAE_INPUT_DIM = 15  # Features per sample
    VAE_HIDDEN_DIMS = [128, 64, 32]
    VAE_LATENT_DIM = 16
    VAE_DROPOUT = 0.2
    
    # VAE Training
    VAE_BATCH_SIZE = 64
    VAE_LEARNING_RATE = 1e-3
    VAE_EPOCHS = 100
    VAE_EARLY_STOP_PATIENCE = 15
    VAE_KL_WEIGHT = 0.5  # Beta for KL divergence term
    
    # Ensemble
    ENSEMBLE_WEIGHTS = {
        'isolation_forest': 0.5,
        'vae': 0.5
    }
    THRESHOLD_PERCENTILE = 95  # For adaptive thresholding
    
    # Paths
    MODEL_DIR = Path("models")
    IF_MODEL_PATH = MODEL_DIR / "isolation_forest.pkl"
    VAE_MODEL_PATH = MODEL_DIR / "vae_anomaly.pt"
    ENSEMBLE_CONFIG_PATH = MODEL_DIR / "anomaly_ensemble_config.json"
    SCALER_PATH = MODEL_DIR / "anomaly_scaler.pkl"
    METRICS_PATH = MODEL_DIR / "anomaly_metrics.json"
    
    # Device
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

class AnomalyFeatureExtractor:
    """Extract features for anomaly detection"""
    
    def __init__(self, window_size: int = 7):
        self.window_size = window_size
        self.scaler = StandardScaler()
    
    def extract_features(self, data: pd.DataFrame) -> np.ndarray:
        """
        Extract features from time series data.
        
        Features per sample:
        1. Current value
        2. Rolling mean (7 days)
        3. Rolling std (7 days)
        4. Rolling min (7 days)
        5. Rolling max (7 days)
        6. Percent change from yesterday
        7. Z-score (deviation from rolling mean)
        8-10. Lag values (1, 2, 3 days)
        11. Day of week (encoded)
        12. Is weekend
        13. Month sin encoding
        14. Month cos encoding
        15. Rate of change (slope)
        """
        df = data.copy()
        
        if 'Emission' not in df.columns:
            # Detect emission column
            for col in df.columns:
                if df[col].dtype in [np.float64, np.int64]:
                    df['Emission'] = df[col]
                    break
        
        emissions = df['Emission'].values
        
        # Rolling statistics
        rolling_mean = pd.Series(emissions).rolling(self.window_size, min_periods=1).mean().values
        rolling_std = pd.Series(emissions).rolling(self.window_size, min_periods=1).std().fillna(1).values
        rolling_min = pd.Series(emissions).rolling(self.window_size, min_periods=1).min().values
        rolling_max = pd.Series(emissions).rolling(self.window_size, min_periods=1).max().values
        
        # Percent change
        pct_change = pd.Series(emissions).pct_change().fillna(0).values
        
        # Z-score
        z_score = (emissions - rolling_mean) / (rolling_std + 1e-8)
        
        # Lag features
        lag_1 = np.roll(emissions, 1)
        lag_1[0] = emissions[0]
        lag_2 = np.roll(emissions, 2)
        lag_2[:2] = emissions[0]
        lag_3 = np.roll(emissions, 3)
        lag_3[:3] = emissions[0]
        
        # Temporal features
        if 'Date' in df.columns:
            dates = pd.to_datetime(df['Date'])
            day_of_week = dates.dt.dayofweek.values / 6  # Normalize to 0-1
            is_weekend = (dates.dt.dayofweek >= 5).astype(float).values
            month_sin = np.sin(2 * np.pi * dates.dt.month.values / 12)
            month_cos = np.cos(2 * np.pi * dates.dt.month.values / 12)
        else:
            n = len(emissions)
            day_of_week = np.zeros(n)
            is_weekend = np.zeros(n)
            month_sin = np.zeros(n)
            month_cos = np.zeros(n)
        
        # Rate of change (slope over window)
        slope = np.gradient(emissions)
        
        # Combine features
        features = np.column_stack([
            emissions,          # 1
            rolling_mean,       # 2
            rolling_std,        # 3
            rolling_min,        # 4
            rolling_max,        # 5
            pct_change,         # 6
            z_score,            # 7
            lag_1,              # 8
            lag_2,              # 9
            lag_3,              # 10
            day_of_week,        # 11
            is_weekend,         # 12
            month_sin,          # 13
            month_cos,          # 14
            slope               # 15
        ])
        
        return features
    
    def fit_transform(self, data: pd.DataFrame) -> np.ndarray:
        """Extract and scale features"""
        features = self.extract_features(data)
        features_scaled = self.scaler.fit_transform(features)
        return features_scaled
    
    def transform(self, data: pd.DataFrame) -> np.ndarray:
        """Transform using fitted scaler"""
        features = self.extract_features(data)
        features_scaled = self.scaler.transform(features)
        return features_scaled


# ============================================================================
# VARIATIONAL AUTOENCODER
# ============================================================================

class VAEEncoder(nn.Module):
    """VAE Encoder network"""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        latent_dim: int,
        dropout: float = 0.2
    ):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(dropout)
            ])
            prev_dim = h_dim
        
        self.encoder = nn.Sequential(*layers)
        
        # Latent space projections
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar


class VAEDecoder(nn.Module):
    """VAE Decoder network"""
    
    def __init__(
        self,
        latent_dim: int,
        hidden_dims: List[int],
        output_dim: int,
        dropout: float = 0.2
    ):
        super().__init__()
        
        layers = []
        prev_dim = latent_dim
        
        for h_dim in reversed(hidden_dims):
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(dropout)
            ])
            prev_dim = h_dim
        
        layers.append(nn.Linear(hidden_dims[0], output_dim))
        
        self.decoder = nn.Sequential(*layers)
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)


class VariationalAutoencoder(nn.Module):
    """
    Variational Autoencoder for anomaly detection.
    
    Anomalies are detected based on reconstruction error + KL divergence.
    High reconstruction error indicates the input doesn't fit the learned
    distribution of normal data.
    """
    
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        
        self.encoder = VAEEncoder(
            input_dim=config.VAE_INPUT_DIM,
            hidden_dims=config.VAE_HIDDEN_DIMS,
            latent_dim=config.VAE_LATENT_DIM,
            dropout=config.VAE_DROPOUT
        )
        
        self.decoder = VAEDecoder(
            latent_dim=config.VAE_LATENT_DIM,
            hidden_dims=config.VAE_HIDDEN_DIMS,
            output_dim=config.VAE_INPUT_DIM,
            dropout=config.VAE_DROPOUT
        )
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decoder(z)
        return x_recon, mu, logvar
    
    def compute_loss(
        self,
        x: torch.Tensor,
        x_recon: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        beta: float = 1.0
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute VAE loss = Reconstruction + β * KL divergence"""
        # Reconstruction loss (MSE)
        recon_loss = F.mse_loss(x_recon, x, reduction='mean')
        
        # KL divergence loss
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        
        # Total loss
        total_loss = recon_loss + beta * kl_loss
        
        return total_loss, recon_loss, kl_loss
    
    def get_anomaly_score(self, x: torch.Tensor) -> np.ndarray:
        """
        Compute anomaly scores based on reconstruction error.
        Higher score = more likely to be anomaly.
        """
        self.eval()
        with torch.no_grad():
            x_recon, mu, logvar = self.forward(x)
            
            # Per-sample reconstruction error
            recon_error = F.mse_loss(x_recon, x, reduction='none').mean(dim=1)
            
            # Add KL term for more robust scoring
            kl_per_sample = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)
            
            # Combined score
            anomaly_score = recon_error + 0.1 * kl_per_sample
            
        return anomaly_score.cpu().numpy()


# ============================================================================
# ENSEMBLE DETECTOR
# ============================================================================

class EnsembleAnomalyDetector:
    """
    Ensemble anomaly detector combining Isolation Forest and VAE.
    
    Features:
    - Adaptive threshold learning
    - Confidence scoring
    - Feature importance
    - Explainable predictions
    """
    
    def __init__(self, config: Config):
        self.config = config
        self.feature_extractor = AnomalyFeatureExtractor(config.WINDOW_SIZE)
        
        # Isolation Forest
        self.isolation_forest = IsolationForest(
            n_estimators=config.IF_N_ESTIMATORS,
            max_samples=config.IF_MAX_SAMPLES,
            max_features=config.IF_MAX_FEATURES,
            contamination=config.CONTAMINATION,
            bootstrap=config.IF_BOOTSTRAP,
            random_state=config.IF_RANDOM_STATE,
            n_jobs=-1
        )
        
        # VAE
        self.vae = VariationalAutoencoder(config).to(config.DEVICE)
        
        # Thresholds (learned from validation data)
        self.if_threshold = None
        self.vae_threshold = None
        self.ensemble_threshold = None
        
        # For calibration
        self.if_scores_normal = None
        self.vae_scores_normal = None
    
    def fit(
        self,
        train_data: pd.DataFrame,
        val_data: Optional[pd.DataFrame] = None
    ) -> Dict[str, float]:
        """
        Fit the ensemble detector.
        
        Args:
            train_data: Training data (assumed mostly normal)
            val_data: Validation data for threshold calibration
        
        Returns:
            Training metrics
        """
        logger.info("Fitting Ensemble Anomaly Detector...")
        
        # Extract features
        logger.info("Extracting features...")
        X_train = self.feature_extractor.fit_transform(train_data)
        
        # Fit Isolation Forest
        logger.info("Training Isolation Forest...")
        self.isolation_forest.fit(X_train)
        if_scores_train = -self.isolation_forest.score_samples(X_train)
        logger.info(f"  IF training complete. Score range: [{if_scores_train.min():.3f}, {if_scores_train.max():.3f}]")
        
        # Fit VAE
        logger.info("Training Variational Autoencoder...")
        vae_metrics = self._train_vae(X_train)
        
        # Calibrate thresholds
        if val_data is not None:
            logger.info("Calibrating thresholds on validation data...")
            X_val = self.feature_extractor.transform(val_data)
            self._calibrate_thresholds(X_val)
        else:
            logger.info("Calibrating thresholds on training data...")
            self._calibrate_thresholds(X_train)
        
        return {
            'if_score_mean': float(if_scores_train.mean()),
            'if_score_std': float(if_scores_train.std()),
            **vae_metrics
        }
    
    def _train_vae(self, X: np.ndarray) -> Dict[str, float]:
        """Train the VAE model"""
        # Create dataset
        dataset = TensorDataset(torch.FloatTensor(X))
        
        # Split for validation
        train_size = int(0.9 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.VAE_BATCH_SIZE,
            shuffle=True
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.VAE_BATCH_SIZE,
            shuffle=False
        )
        
        # Optimizer
        optimizer = Adam(self.vae.parameters(), lr=self.config.VAE_LEARNING_RATE)
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(self.config.VAE_EPOCHS):
            # Train
            self.vae.train()
            train_loss = 0.0
            
            for batch in train_loader:
                x = batch[0].to(self.config.DEVICE)
                
                optimizer.zero_grad()
                x_recon, mu, logvar = self.vae(x)
                loss, _, _ = self.vae.compute_loss(
                    x, x_recon, mu, logvar,
                    beta=self.config.VAE_KL_WEIGHT
                )
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            
            # Validate
            self.vae.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for batch in val_loader:
                    x = batch[0].to(self.config.DEVICE)
                    x_recon, mu, logvar = self.vae(x)
                    loss, _, _ = self.vae.compute_loss(
                        x, x_recon, mu, logvar,
                        beta=self.config.VAE_KL_WEIGHT
                    )
                    val_loss += loss.item()
            
            val_loss /= len(val_loader)
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"  Epoch {epoch+1}/{self.config.VAE_EPOCHS}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                torch.save(self.vae.state_dict(), self.config.VAE_MODEL_PATH)
            else:
                patience_counter += 1
                if patience_counter >= self.config.VAE_EARLY_STOP_PATIENCE:
                    logger.info(f"  Early stopping at epoch {epoch+1}")
                    break
        
        # Load best model
        self.vae.load_state_dict(torch.load(self.config.VAE_MODEL_PATH, map_location=self.config.DEVICE))
        
        return {
            'vae_best_loss': float(best_val_loss),
            'vae_epochs': epoch + 1
        }
    
    def _calibrate_thresholds(self, X: np.ndarray):
        """Calibrate detection thresholds"""
        # Get scores on calibration data
        if_scores = -self.isolation_forest.score_samples(X)
        
        X_tensor = torch.FloatTensor(X).to(self.config.DEVICE)
        vae_scores = self.vae.get_anomaly_score(X_tensor)
        
        # Store for later normalization
        self.if_scores_normal = if_scores
        self.vae_scores_normal = vae_scores
        
        # Set thresholds at specified percentile
        self.if_threshold = np.percentile(if_scores, self.config.THRESHOLD_PERCENTILE)
        self.vae_threshold = np.percentile(vae_scores, self.config.THRESHOLD_PERCENTILE)
        
        # Normalize scores to [0, 1]
        if_normalized = (if_scores - if_scores.min()) / (if_scores.max() - if_scores.min() + 1e-8)
        vae_normalized = (vae_scores - vae_scores.min()) / (vae_scores.max() - vae_scores.min() + 1e-8)
        
        # Ensemble scores
        ensemble_scores = (
            self.config.ENSEMBLE_WEIGHTS['isolation_forest'] * if_normalized +
            self.config.ENSEMBLE_WEIGHTS['vae'] * vae_normalized
        )
        
        self.ensemble_threshold = np.percentile(ensemble_scores, self.config.THRESHOLD_PERCENTILE)
        
        logger.info(f"  IF threshold: {self.if_threshold:.4f}")
        logger.info(f"  VAE threshold: {self.vae_threshold:.4f}")
        logger.info(f"  Ensemble threshold: {self.ensemble_threshold:.4f}")
    
    def predict(
        self,
        data: pd.DataFrame,
        return_scores: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, np.ndarray]]]:
        """
        Predict anomalies.
        
        Args:
            data: Data to analyze
            return_scores: Whether to return individual component scores
        
        Returns:
            Binary predictions (1 = anomaly, 0 = normal)
            Optionally: dictionary of scores per method
        """
        # Extract features
        X = self.feature_extractor.transform(data)
        
        # Get scores
        if_scores = -self.isolation_forest.score_samples(X)
        
        X_tensor = torch.FloatTensor(X).to(self.config.DEVICE)
        vae_scores = self.vae.get_anomaly_score(X_tensor)
        
        # Normalize using training statistics
        if_normalized = (if_scores - self.if_scores_normal.min()) / (
            self.if_scores_normal.max() - self.if_scores_normal.min() + 1e-8
        )
        vae_normalized = (vae_scores - self.vae_scores_normal.min()) / (
            self.vae_scores_normal.max() - self.vae_scores_normal.min() + 1e-8
        )
        
        # Ensemble score
        ensemble_scores = (
            self.config.ENSEMBLE_WEIGHTS['isolation_forest'] * if_normalized +
            self.config.ENSEMBLE_WEIGHTS['vae'] * vae_normalized
        )
        
        # Predictions
        predictions = (ensemble_scores > self.ensemble_threshold).astype(int)
        
        if return_scores:
            scores = {
                'isolation_forest': if_scores,
                'vae': vae_scores,
                'ensemble': ensemble_scores,
                'if_normalized': if_normalized,
                'vae_normalized': vae_normalized
            }
            return predictions, scores
        
        return predictions
    
    def get_anomaly_explanations(
        self,
        data: pd.DataFrame,
        idx: int
    ) -> Dict[str, Any]:
        """
        Get detailed explanation for a specific anomaly.
        
        Args:
            data: Full dataset
            idx: Index of the anomaly to explain
        
        Returns:
            Dictionary with explanation details
        """
        predictions, scores = self.predict(data, return_scores=True)
        
        X = self.feature_extractor.transform(data)
        
        feature_names = [
            'current_value', 'rolling_mean', 'rolling_std', 'rolling_min',
            'rolling_max', 'pct_change', 'z_score', 'lag_1', 'lag_2', 'lag_3',
            'day_of_week', 'is_weekend', 'month_sin', 'month_cos', 'slope'
        ]
        
        # Feature contribution (deviation from mean)
        feature_deviations = np.abs(X[idx] - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
        top_features = np.argsort(feature_deviations)[-3:][::-1]
        
        explanation = {
            'is_anomaly': bool(predictions[idx]),
            'ensemble_score': float(scores['ensemble'][idx]),
            'if_score': float(scores['isolation_forest'][idx]),
            'vae_score': float(scores['vae'][idx]),
            'confidence': float(min(scores['ensemble'][idx] / self.ensemble_threshold, 1.0)),
            'severity': 'high' if scores['ensemble'][idx] > 1.5 * self.ensemble_threshold else (
                'medium' if scores['ensemble'][idx] > self.ensemble_threshold else 'low'
            ),
            'top_contributing_features': [
                {
                    'feature': feature_names[i],
                    'deviation': float(feature_deviations[i]),
                    'value': float(X[idx, i])
                }
                for i in top_features
            ]
        }
        
        return explanation
    
    def save(self):
        """Save the ensemble model"""
        self.config.MODEL_DIR.mkdir(exist_ok=True)
        
        # Save Isolation Forest
        with open(self.config.IF_MODEL_PATH, 'wb') as f:
            pickle.dump(self.isolation_forest, f)
        
        # Save VAE (already saved during training)
        
        # Save feature extractor scaler
        with open(self.config.SCALER_PATH, 'wb') as f:
            pickle.dump(self.feature_extractor.scaler, f)
        
        # Save config and thresholds
        config_dict = {
            'if_threshold': float(self.if_threshold),
            'vae_threshold': float(self.vae_threshold),
            'ensemble_threshold': float(self.ensemble_threshold),
            'weights': self.config.ENSEMBLE_WEIGHTS,
            'contamination': self.config.CONTAMINATION,
            'window_size': self.config.WINDOW_SIZE,
            'if_scores_min': float(self.if_scores_normal.min()),
            'if_scores_max': float(self.if_scores_normal.max()),
            'vae_scores_min': float(self.vae_scores_normal.min()),
            'vae_scores_max': float(self.vae_scores_normal.max())
        }
        
        with open(self.config.ENSEMBLE_CONFIG_PATH, 'w') as f:
            json.dump(config_dict, f, indent=2)
        
        logger.info(f"Models saved to {self.config.MODEL_DIR}")
    
    @classmethod
    def load(cls, config: Config) -> 'EnsembleAnomalyDetector':
        """Load a saved ensemble model"""
        detector = cls(config)
        
        # Load Isolation Forest
        with open(config.IF_MODEL_PATH, 'rb') as f:
            detector.isolation_forest = pickle.load(f)
        
        # Load VAE
        detector.vae.load_state_dict(
            torch.load(config.VAE_MODEL_PATH, map_location=config.DEVICE)
        )
        
        # Load scaler
        with open(config.SCALER_PATH, 'rb') as f:
            detector.feature_extractor.scaler = pickle.load(f)
        
        # Load config
        with open(config.ENSEMBLE_CONFIG_PATH, 'r') as f:
            config_dict = json.load(f)
        
        detector.if_threshold = config_dict['if_threshold']
        detector.vae_threshold = config_dict['vae_threshold']
        detector.ensemble_threshold = config_dict['ensemble_threshold']
        
        # Reconstruct normalization stats
        detector.if_scores_normal = np.array([
            config_dict['if_scores_min'],
            config_dict['if_scores_max']
        ])
        detector.vae_scores_normal = np.array([
            config_dict['vae_scores_min'],
            config_dict['vae_scores_max']
        ])
        
        logger.info("Ensemble model loaded successfully")
        return detector


# ============================================================================
# EVALUATION
# ============================================================================

class AnomalyEvaluator:
    """Evaluate anomaly detection performance"""
    
    @staticmethod
    def evaluate(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        scores: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute evaluation metrics.
        
        Args:
            y_true: Ground truth labels (1 = anomaly)
            y_pred: Predicted labels
            scores: Anomaly scores
        
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'accuracy': (y_true == y_pred).mean()
        }
        
        # ROC-AUC and PR-AUC (if we have both classes)
        if len(np.unique(y_true)) > 1:
            metrics['roc_auc'] = roc_auc_score(y_true, scores)
            metrics['pr_auc'] = average_precision_score(y_true, scores)
        
        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel() if len(np.unique(y_true)) > 1 else (0, 0, 0, 0)
        metrics['true_positives'] = int(tp)
        metrics['false_positives'] = int(fp)
        metrics['true_negatives'] = int(tn)
        metrics['false_negatives'] = int(fn)
        
        return metrics
    
    @staticmethod
    def print_report(y_true: np.ndarray, y_pred: np.ndarray):
        """Print classification report"""
        print("\nClassification Report:")
        print("=" * 50)
        print(classification_report(
            y_true, y_pred,
            target_names=['Normal', 'Anomaly'],
            zero_division=0
        ))


# ============================================================================
# SYNTHETIC ANOMALY INJECTION
# ============================================================================

class AnomalyInjector:
    """
    Inject synthetic anomalies for training/evaluation.
    Useful when we don't have labeled anomaly data.
    """
    
    @staticmethod
    def inject_point_anomalies(
        data: np.ndarray,
        contamination: float = 0.03,
        magnitude: float = 3.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Inject point anomalies.
        
        Args:
            data: Original data
            contamination: Fraction of points to make anomalies
            magnitude: How many std deviations to shift
        
        Returns:
            Modified data, labels (1 = injected anomaly)
        """
        n = len(data)
        n_anomalies = int(n * contamination)
        
        # Randomly select indices
        anomaly_indices = np.random.choice(n, n_anomalies, replace=False)
        
        # Create labels
        labels = np.zeros(n, dtype=int)
        labels[anomaly_indices] = 1
        
        # Modify data
        data_modified = data.copy()
        std = np.std(data)
        
        for idx in anomaly_indices:
            # Random direction (up or down)
            direction = np.random.choice([-1, 1])
            # Random magnitude around specified value
            mag = magnitude * (0.5 + np.random.rand())
            data_modified[idx] += direction * mag * std
        
        return data_modified, labels
    
    @staticmethod
    def inject_contextual_anomalies(
        data: np.ndarray,
        dates: pd.DatetimeIndex,
        contamination: float = 0.02
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Inject contextual anomalies (normal value in wrong context).
        E.g., weekend-level emissions on Wednesday.
        """
        n = len(data)
        n_anomalies = int(n * contamination)
        
        # Get day patterns
        weekday_mask = dates.dayofweek < 5
        weekend_mask = ~weekday_mask
        
        weekday_mean = data[weekday_mask].mean() if weekday_mask.any() else data.mean()
        weekend_mean = data[weekend_mask].mean() if weekend_mask.any() else data.mean()
        
        # Select weekday indices
        weekday_indices = np.where(weekday_mask)[0]
        if len(weekday_indices) < n_anomalies:
            n_anomalies = len(weekday_indices)
        
        anomaly_indices = np.random.choice(weekday_indices, n_anomalies, replace=False)
        
        labels = np.zeros(n, dtype=int)
        labels[anomaly_indices] = 1
        
        # Replace with weekend-like values
        data_modified = data.copy()
        for idx in anomaly_indices:
            data_modified[idx] = weekend_mean * (0.8 + 0.4 * np.random.rand())
        
        return data_modified, labels


# ============================================================================
# MAIN TRAINING PIPELINE
# ============================================================================

def main():
    """Main training pipeline"""
    logger.info("=" * 60)
    logger.info("ANOMALY DETECTION MODEL - TRAINING PIPELINE")
    logger.info("=" * 60)
    
    config = Config()
    config.MODEL_DIR.mkdir(exist_ok=True)
    
    logger.info(f"Device: {config.DEVICE}")
    logger.info(f"Contamination rate: {config.CONTAMINATION}")
    
    # Load data
    data_path = "synthetic_5year_energy_dataset.csv"
    if not os.path.exists(data_path):
        data_path = "uploads/uploaded.csv"
    
    if not os.path.exists(data_path):
        logger.error(f"Data file not found at {data_path}")
        return
    
    logger.info(f"Loading data from {data_path}")
    df = pd.read_csv(data_path)
    
    # Detect and prepare data
    date_col = None
    emission_col = None
    
    for col in df.columns:
        if 'date' in col.lower():
            date_col = col
        if any(k in col.lower() for k in ['emission', 'co2', 'value']):
            emission_col = col
    
    if date_col is None or emission_col is None:
        # Use first date-like and numeric columns
        for col in df.columns:
            try:
                pd.to_datetime(df[col])
                date_col = col
                break
            except:
                pass
        emission_col = df.select_dtypes(include=[np.number]).columns[0]
    
    df['Date'] = pd.to_datetime(df[date_col])
    df['Emission'] = pd.to_numeric(df[emission_col], errors='coerce').fillna(0)
    
    # Aggregate by day
    df_daily = df.groupby(df['Date'].dt.date).agg({
        'Emission': 'sum'
    }).reset_index()
    df_daily.columns = ['Date', 'Emission']
    df_daily['Date'] = pd.to_datetime(df_daily['Date'])
    df_daily = df_daily.sort_values('Date').reset_index(drop=True)
    
    logger.info(f"Data loaded: {len(df_daily)} daily records")
    
    # Split data
    n = len(df_daily)
    train_end = int(n * config.TRAIN_RATIO)
    val_end = int(n * (config.TRAIN_RATIO + config.VAL_RATIO))
    
    train_data = df_daily.iloc[:train_end]
    val_data = df_daily.iloc[train_end:val_end]
    test_data = df_daily.iloc[val_end:]
    
    logger.info(f"Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")
    
    # Create and train ensemble detector
    detector = EnsembleAnomalyDetector(config)
    train_metrics = detector.fit(train_data, val_data)
    
    logger.info("Training metrics:")
    for k, v in train_metrics.items():
        logger.info(f"  {k}: {v:.4f}")
    
    # Evaluate on test set
    logger.info("\n" + "=" * 50)
    logger.info("Evaluating on test set...")
    
    # For evaluation, we inject synthetic anomalies since we don't have labels
    test_emissions = test_data['Emission'].values
    test_dates = pd.DatetimeIndex(test_data['Date'])
    
    # Inject anomalies
    modified_emissions, labels = AnomalyInjector.inject_point_anomalies(
        test_emissions,
        contamination=0.05,
        magnitude=3.0
    )
    
    # Create modified test data
    test_modified = test_data.copy()
    test_modified['Emission'] = modified_emissions
    
    # Predict
    predictions, scores = detector.predict(test_modified, return_scores=True)
    
    # Evaluate
    metrics = AnomalyEvaluator.evaluate(labels, predictions, scores['ensemble'])
    
    logger.info("\n" + "=" * 50)
    logger.info("Test Metrics:")
    logger.info("=" * 50)
    for k, v in metrics.items():
        if isinstance(v, float):
            logger.info(f"  {k}: {v:.4f}")
        else:
            logger.info(f"  {k}: {v}")
    
    AnomalyEvaluator.print_report(labels, predictions)
    
    # Check recall target
    if metrics['recall'] >= 0.90:
        logger.info("✅ TARGET ACHIEVED: Recall ≥ 90%!")
    else:
        logger.warning(f"⚠️ Target not met. Current recall: {metrics['recall']:.2f}, Target: 0.90")
    
    # Save models
    logger.info("\nSaving models...")
    detector.save()
    
    # Save final metrics
    final_metrics = {
        **train_metrics,
        **metrics,
        'timestamp': datetime.now().isoformat()
    }
    
    with open(config.METRICS_PATH, 'w') as f:
        json.dump(final_metrics, f, indent=2)
    
    logger.info(f"Metrics saved to {config.METRICS_PATH}")
    
    # Example anomaly explanation
    anomaly_indices = np.where(predictions == 1)[0]
    if len(anomaly_indices) > 0:
        logger.info("\n" + "=" * 50)
        logger.info("Example Anomaly Explanation:")
        logger.info("=" * 50)
        explanation = detector.get_anomaly_explanations(test_modified, anomaly_indices[0])
        for k, v in explanation.items():
            logger.info(f"  {k}: {v}")
    
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)
    
    return final_metrics


if __name__ == "__main__":
    main()
