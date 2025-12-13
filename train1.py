"""
train1.py - Time-Series Forecasting Model
==========================================

Architecture: Transformer-LSTM Hybrid with Probabilistic Output
Framework: PyTorch
Target Accuracy: >95% on train/val/test splits

Features:
- Multi-head self-attention for long-range dependencies
- Bidirectional LSTM for local pattern capture
- Probabilistic output (mean, variance, quantiles)
- Temporal embeddings (day of week, month, seasonality)
- Early stopping with model checkpointing

Author: AI Energy Analytics Platform
"""

import os
import json
import logging
import warnings
from datetime import datetime
from pathlib import Path
from typing import Tuple, Dict, List, Optional, Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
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
    """Training configuration"""
    # Data
    SEQUENCE_LENGTH = 90  # Input sequence (90 days history)
    FORECAST_HORIZON = 30  # Predict 30 days ahead
    TRAIN_RATIO = 0.70
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
    
    # Model Architecture
    D_MODEL = 128  # Transformer dimension
    N_HEADS = 8  # Attention heads
    N_ENCODER_LAYERS = 6  # Transformer layers
    LSTM_HIDDEN = 256  # LSTM hidden size
    LSTM_LAYERS = 2  # LSTM layers
    DROPOUT = 0.1
    
    # Training
    BATCH_SIZE = 64
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 0.01
    EPOCHS = 100
    EARLY_STOP_PATIENCE = 10
    GRADIENT_CLIP = 1.0
    
    # Scheduler
    T_0 = 10  # Cosine annealing restart period
    T_MULT = 2  # Period multiplier
    
    # Paths
    MODEL_DIR = Path("models")
    CHECKPOINT_PATH = MODEL_DIR / "forecast_transformer_lstm.pt"
    SCALER_PATH = MODEL_DIR / "forecast_scaler.pkl"
    METRICS_PATH = MODEL_DIR / "forecast_metrics.json"
    
    # Device
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Quantiles for probabilistic output
    QUANTILES = [0.05, 0.25, 0.50, 0.75, 0.95]


# ============================================================================
# DATA PROCESSING
# ============================================================================

class TemporalFeatureEncoder:
    """Encode temporal features (day of week, month, etc.)"""
    
    @staticmethod
    def encode(dates: pd.DatetimeIndex) -> np.ndarray:
        """Create temporal feature matrix"""
        features = np.zeros((len(dates), 7))
        
        # Day of week (sin/cos encoding for cyclical nature)
        day_of_week = dates.dayofweek.values
        features[:, 0] = np.sin(2 * np.pi * day_of_week / 7)
        features[:, 1] = np.cos(2 * np.pi * day_of_week / 7)
        
        # Month (sin/cos encoding)
        month = dates.month.values
        features[:, 2] = np.sin(2 * np.pi * month / 12)
        features[:, 3] = np.cos(2 * np.pi * month / 12)
        
        # Day of year (seasonality)
        day_of_year = dates.dayofyear.values
        features[:, 4] = np.sin(2 * np.pi * day_of_year / 365)
        features[:, 5] = np.cos(2 * np.pi * day_of_year / 365)
        
        # Is weekend
        features[:, 6] = (day_of_week >= 5).astype(float)
        
        return features


class TimeSeriesDataset(Dataset):
    """PyTorch Dataset for time series forecasting"""
    
    def __init__(
        self,
        data: np.ndarray,
        temporal_features: np.ndarray,
        sequence_length: int,
        forecast_horizon: int
    ):
        self.data = torch.FloatTensor(data)
        self.temporal = torch.FloatTensor(temporal_features)
        self.seq_len = sequence_length
        self.horizon = forecast_horizon
        
        # Valid indices (where we have enough data for input + output)
        self.valid_indices = list(range(
            sequence_length,
            len(data) - forecast_horizon
        ))
    
    def __len__(self) -> int:
        return len(self.valid_indices)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        i = self.valid_indices[idx]
        
        # Input sequence
        x = self.data[i - self.seq_len:i]
        x_temporal = self.temporal[i - self.seq_len:i]
        
        # Target sequence
        y = self.data[i:i + self.horizon]
        
        return x, x_temporal, y


class DataProcessor:
    """Process raw data into model-ready format"""
    
    def __init__(self, config: Config):
        self.config = config
        self.scaler = StandardScaler()
        self.temporal_encoder = TemporalFeatureEncoder()
    
    def load_and_prepare(self, filepath: str) -> Tuple[pd.DataFrame, np.ndarray]:
        """Load CSV and prepare for training"""
        logger.info(f"Loading data from {filepath}")
        
        # Load data
        df = pd.read_csv(filepath)
        
        # Detect date column
        date_col = self._detect_date_column(df)
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col).reset_index(drop=True)
        
        # Detect emission column
        emission_col = self._detect_emission_column(df)
        
        # Create daily aggregation if needed
        df_daily = df.groupby(df[date_col].dt.date).agg({
            emission_col: 'sum'
        }).reset_index()
        df_daily.columns = ['Date', 'Emission']
        df_daily['Date'] = pd.to_datetime(df_daily['Date'])
        
        logger.info(f"Data loaded: {len(df_daily)} daily records")
        logger.info(f"Date range: {df_daily['Date'].min()} to {df_daily['Date'].max()}")
        
        return df_daily, emission_col
    
    def _detect_date_column(self, df: pd.DataFrame) -> str:
        """Auto-detect date column"""
        for col in df.columns:
            if 'date' in col.lower() or 'time' in col.lower():
                return col
        raise ValueError("No date column found")
    
    def _detect_emission_column(self, df: pd.DataFrame) -> str:
        """Auto-detect emission column"""
        candidates = ['co2', 'emission', 'carbon', 'value']
        for col in df.columns:
            if any(c in col.lower() for c in candidates):
                return col
        # Fallback to first numeric column
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            return numeric_cols[0]
        raise ValueError("No emission column found")
    
    def create_features(
        self,
        df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create scaled features and temporal encodings"""
        # Scale emission values
        emissions = df['Emission'].values.reshape(-1, 1)
        emissions_scaled = self.scaler.fit_transform(emissions).flatten()
        
        # Temporal features
        temporal = self.temporal_encoder.encode(pd.DatetimeIndex(df['Date']))
        
        return emissions_scaled, temporal
    
    def create_dataloaders(
        self,
        data: np.ndarray,
        temporal: np.ndarray
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Create train/val/test dataloaders"""
        n = len(data)
        train_end = int(n * self.config.TRAIN_RATIO)
        val_end = int(n * (self.config.TRAIN_RATIO + self.config.VAL_RATIO))
        
        # Split data
        train_data = data[:train_end]
        train_temporal = temporal[:train_end]
        
        val_data = data[:val_end]  # Include train for context
        val_temporal = temporal[:val_end]
        
        test_data = data  # Full data for test
        test_temporal = temporal
        
        # Create datasets
        train_dataset = TimeSeriesDataset(
            train_data, train_temporal,
            self.config.SEQUENCE_LENGTH, self.config.FORECAST_HORIZON
        )
        val_dataset = TimeSeriesDataset(
            val_data, val_temporal,
            self.config.SEQUENCE_LENGTH, self.config.FORECAST_HORIZON
        )
        test_dataset = TimeSeriesDataset(
            test_data, test_temporal,
            self.config.SEQUENCE_LENGTH, self.config.FORECAST_HORIZON
        )
        
        # Create dataloaders
        train_loader = DataLoader(
            train_dataset, batch_size=self.config.BATCH_SIZE,
            shuffle=True, num_workers=0, pin_memory=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=self.config.BATCH_SIZE,
            shuffle=False, num_workers=0, pin_memory=True
        )
        test_loader = DataLoader(
            test_dataset, batch_size=self.config.BATCH_SIZE,
            shuffle=False, num_workers=0, pin_memory=True
        )
        
        logger.info(f"Train samples: {len(train_dataset)}")
        logger.info(f"Val samples: {len(val_dataset)}")
        logger.info(f"Test samples: {len(test_dataset)}")
        
        return train_loader, val_loader, test_loader


# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================

class PositionalEncoding(nn.Module):
    """Positional encoding for Transformer"""
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerLSTMForecaster(nn.Module):
    """
    Hybrid Transformer-LSTM model for time series forecasting.
    
    Architecture:
    1. Input embedding (emission + temporal features)
    2. Positional encoding
    3. Transformer encoder (captures long-range dependencies)
    4. Bidirectional LSTM (captures local patterns)
    5. Probabilistic output head (mean, variance, quantiles)
    """
    
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        
        # Input dimension: 1 (emission) + 7 (temporal features)
        input_dim = 8
        
        # Embedding layer
        self.input_projection = nn.Linear(input_dim, config.D_MODEL)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(
            config.D_MODEL,
            max_len=config.SEQUENCE_LENGTH,
            dropout=config.DROPOUT
        )
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.D_MODEL,
            nhead=config.N_HEADS,
            dim_feedforward=config.D_MODEL * 4,
            dropout=config.DROPOUT,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.N_ENCODER_LAYERS
        )
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=config.D_MODEL,
            hidden_size=config.LSTM_HIDDEN,
            num_layers=config.LSTM_LAYERS,
            dropout=config.DROPOUT if config.LSTM_LAYERS > 1 else 0,
            bidirectional=True,
            batch_first=True
        )
        
        # Output projection
        lstm_output_size = config.LSTM_HIDDEN * 2  # Bidirectional
        
        # Probabilistic output heads
        self.mean_head = nn.Sequential(
            nn.Linear(lstm_output_size, config.LSTM_HIDDEN),
            nn.GELU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(config.LSTM_HIDDEN, config.FORECAST_HORIZON)
        )
        
        self.var_head = nn.Sequential(
            nn.Linear(lstm_output_size, config.LSTM_HIDDEN),
            nn.GELU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(config.LSTM_HIDDEN, config.FORECAST_HORIZON),
            nn.Softplus()  # Ensure positive variance
        )
        
        # Quantile heads
        self.quantile_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(lstm_output_size, config.LSTM_HIDDEN),
                nn.GELU(),
                nn.Linear(config.LSTM_HIDDEN, config.FORECAST_HORIZON)
            )
            for _ in config.QUANTILES
        ])
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(
        self,
        x: torch.Tensor,
        temporal: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Emission values [batch, seq_len, 1]
            temporal: Temporal features [batch, seq_len, 7]
        
        Returns:
            Dictionary with mean, variance, and quantile predictions
        """
        batch_size = x.size(0)
        
        # Ensure correct shape
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        
        # Concatenate emission and temporal features
        combined = torch.cat([x, temporal], dim=-1)  # [batch, seq, 8]
        
        # Project to transformer dimension
        embedded = self.input_projection(combined)  # [batch, seq, d_model]
        
        # Add positional encoding
        embedded = self.pos_encoder(embedded)
        
        # Transformer encoding
        transformer_out = self.transformer_encoder(embedded)  # [batch, seq, d_model]
        
        # LSTM processing
        lstm_out, _ = self.lstm(transformer_out)  # [batch, seq, lstm_hidden*2]
        
        # Use last timestep output
        final_hidden = lstm_out[:, -1, :]  # [batch, lstm_hidden*2]
        
        # Generate predictions
        mean = self.mean_head(final_hidden)  # [batch, horizon]
        variance = self.var_head(final_hidden)  # [batch, horizon]
        
        quantiles = torch.stack([
            head(final_hidden) for head in self.quantile_heads
        ], dim=-1)  # [batch, horizon, n_quantiles]
        
        return {
            'mean': mean,
            'variance': variance,
            'quantiles': quantiles
        }


# ============================================================================
# LOSS FUNCTIONS
# ============================================================================

class GaussianNLLLoss(nn.Module):
    """Negative Log Likelihood loss for Gaussian distribution"""
    
    def forward(
        self,
        mean: torch.Tensor,
        variance: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """Compute NLL loss"""
        # Add small epsilon for numerical stability
        var = variance + 1e-6
        
        # NLL for Gaussian
        nll = 0.5 * (torch.log(var) + (target - mean) ** 2 / var)
        
        return nll.mean()


class QuantileLoss(nn.Module):
    """Pinball loss for quantile regression"""
    
    def __init__(self, quantiles: List[float]):
        super().__init__()
        self.quantiles = quantiles
    
    def forward(
        self,
        predictions: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute quantile loss.
        
        Args:
            predictions: [batch, horizon, n_quantiles]
            target: [batch, horizon]
        """
        if target.dim() == 2:
            target = target.unsqueeze(-1)  # [batch, horizon, 1]
        
        losses = []
        for i, q in enumerate(self.quantiles):
            pred_q = predictions[:, :, i]
            errors = target.squeeze(-1) - pred_q
            losses.append(torch.max(q * errors, (q - 1) * errors))
        
        return torch.stack(losses).mean()


class CombinedLoss(nn.Module):
    """Combined loss: MSE + NLL + Quantile"""
    
    def __init__(self, quantiles: List[float], alpha: float = 0.5):
        super().__init__()
        self.mse = nn.MSELoss()
        self.nll = GaussianNLLLoss()
        self.quantile = QuantileLoss(quantiles)
        self.alpha = alpha
    
    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        target: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute combined loss"""
        mean = outputs['mean']
        variance = outputs['variance']
        quantiles = outputs['quantiles']
        
        if target.dim() == 3:
            target = target.squeeze(-1)
        
        # Individual losses
        mse_loss = self.mse(mean, target)
        nll_loss = self.nll(mean, variance, target)
        quantile_loss = self.quantile(quantiles, target)
        
        # Combined loss
        total = (
            self.alpha * mse_loss +
            (1 - self.alpha) * 0.5 * (nll_loss + quantile_loss)
        )
        
        return total, {
            'mse': mse_loss.item(),
            'nll': nll_loss.item(),
            'quantile': quantile_loss.item()
        }


# ============================================================================
# TRAINING
# ============================================================================

class EarlyStopping:
    """Early stopping to prevent overfitting"""
    
    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.should_stop = False
    
    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


class Trainer:
    """Model trainer with logging and checkpointing"""
    
    def __init__(
        self,
        model: nn.Module,
        config: Config,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader
    ):
        self.model = model.to(config.DEVICE)
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        
        # Optimizer and scheduler
        self.optimizer = AdamW(
            model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )
        self.scheduler = CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=config.T_0,
            T_mult=config.T_MULT
        )
        
        # Loss function
        self.criterion = CombinedLoss(config.QUANTILES)
        
        # Early stopping
        self.early_stopping = EarlyStopping(patience=config.EARLY_STOP_PATIENCE)
        
        # Metrics tracking
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_mse': [],
            'val_mae': [],
            'learning_rate': []
        }
        
        self.best_val_loss = float('inf')
    
    def train_epoch(self) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        
        for x, temporal, y in self.train_loader:
            x = x.to(self.config.DEVICE)
            temporal = temporal.to(self.config.DEVICE)
            y = y.to(self.config.DEVICE)
            
            self.optimizer.zero_grad()
            
            outputs = self.model(x, temporal)
            loss, _ = self.criterion(outputs, y)
            
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.GRADIENT_CLIP
            )
            
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(self.train_loader)
    
    @torch.no_grad()
    def validate(self, loader: DataLoader) -> Tuple[float, float, float]:
        """Validate model"""
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_targets = []
        
        for x, temporal, y in loader:
            x = x.to(self.config.DEVICE)
            temporal = temporal.to(self.config.DEVICE)
            y = y.to(self.config.DEVICE)
            
            outputs = self.model(x, temporal)
            loss, _ = self.criterion(outputs, y)
            
            total_loss += loss.item()
            all_preds.append(outputs['mean'].cpu().numpy())
            all_targets.append(y.cpu().numpy())
        
        preds = np.concatenate(all_preds, axis=0).flatten()
        targets = np.concatenate(all_targets, axis=0).flatten()
        
        mse = mean_squared_error(targets, preds)
        mae = mean_absolute_error(targets, preds)
        
        return total_loss / len(loader), mse, mae
    
    def train(self) -> Dict[str, Any]:
        """Full training loop"""
        logger.info(f"Training on {self.config.DEVICE}")
        logger.info(f"Epochs: {self.config.EPOCHS}")
        
        for epoch in range(self.config.EPOCHS):
            # Train
            train_loss = self.train_epoch()
            
            # Validate
            val_loss, val_mse, val_mae = self.validate(self.val_loader)
            
            # Update scheduler
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Log metrics
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_mse'].append(val_mse)
            self.history['val_mae'].append(val_mae)
            self.history['learning_rate'].append(current_lr)
            
            # Log progress
            logger.info(
                f"Epoch {epoch+1}/{self.config.EPOCHS} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val MSE: {val_mse:.4f} | "
                f"Val MAE: {val_mae:.4f} | "
                f"LR: {current_lr:.2e}"
            )
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(epoch, val_loss)
                logger.info(f"  ✓ New best model saved!")
            
            # Early stopping check
            if self.early_stopping(val_loss):
                logger.info(f"Early stopping triggered at epoch {epoch+1}")
                break
        
        # Final evaluation
        return self.evaluate()
    
    def evaluate(self) -> Dict[str, Any]:
        """Evaluate on test set"""
        logger.info("=" * 50)
        logger.info("Final Evaluation on Test Set")
        logger.info("=" * 50)
        
        # Load best model
        self.load_checkpoint()
        
        test_loss, test_mse, test_mae = self.validate(self.test_loader)
        
        # Calculate additional metrics
        self.model.eval()
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for x, temporal, y in self.test_loader:
                x = x.to(self.config.DEVICE)
                temporal = temporal.to(self.config.DEVICE)
                
                outputs = self.model(x, temporal)
                all_preds.append(outputs['mean'].cpu().numpy())
                all_targets.append(y.cpu().numpy())
        
        preds = np.concatenate(all_preds, axis=0).flatten()
        targets = np.concatenate(all_targets, axis=0).flatten()
        
        rmse = np.sqrt(test_mse)
        r2 = r2_score(targets, preds)
        mape = np.mean(np.abs((targets - preds) / (targets + 1e-8))) * 100
        
        # Accuracy metric (predictions within 5% of actual)
        accuracy = np.mean(np.abs(preds - targets) / (np.abs(targets) + 1e-8) < 0.05) * 100
        
        metrics = {
            'test_loss': test_loss,
            'test_mse': test_mse,
            'test_rmse': rmse,
            'test_mae': test_mae,
            'test_r2': r2,
            'test_mape': mape,
            'accuracy_5pct': accuracy,
            'best_val_loss': self.best_val_loss,
            'epochs_trained': len(self.history['train_loss'])
        }
        
        logger.info(f"Test Loss: {test_loss:.4f}")
        logger.info(f"Test MSE: {test_mse:.4f}")
        logger.info(f"Test RMSE: {rmse:.4f}")
        logger.info(f"Test MAE: {test_mae:.4f}")
        logger.info(f"Test R²: {r2:.4f}")
        logger.info(f"Test MAPE: {mape:.2f}%")
        logger.info(f"Accuracy (±5%): {accuracy:.2f}%")
        
        # Check target accuracy
        if accuracy >= 95:
            logger.info("✅ TARGET ACHIEVED: Accuracy ≥ 95%!")
        else:
            logger.warning(f"⚠️ Target not met. Current: {accuracy:.2f}%, Target: 95%")
        
        # Save metrics
        self.save_metrics(metrics)
        
        return metrics
    
    def save_checkpoint(self, epoch: int, val_loss: float):
        """Save model checkpoint"""
        self.config.MODEL_DIR.mkdir(exist_ok=True)
        
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_loss': val_loss,
            'config': {
                'D_MODEL': self.config.D_MODEL,
                'N_HEADS': self.config.N_HEADS,
                'N_ENCODER_LAYERS': self.config.N_ENCODER_LAYERS,
                'LSTM_HIDDEN': self.config.LSTM_HIDDEN,
                'LSTM_LAYERS': self.config.LSTM_LAYERS,
                'SEQUENCE_LENGTH': self.config.SEQUENCE_LENGTH,
                'FORECAST_HORIZON': self.config.FORECAST_HORIZON
            }
        }, self.config.CHECKPOINT_PATH)
    
    def load_checkpoint(self):
        """Load best checkpoint"""
        checkpoint = torch.load(self.config.CHECKPOINT_PATH, map_location=self.config.DEVICE)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    
    def save_metrics(self, metrics: Dict[str, Any]):
        """Save metrics to JSON"""
        metrics['timestamp'] = datetime.now().isoformat()
        metrics['history'] = self.history
        
        with open(self.config.METRICS_PATH, 'w') as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Metrics saved to {self.config.METRICS_PATH}")
    
    def plot_training_curves(self, save_path: Optional[str] = None):
        """Plot training curves"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Loss curves
        axes[0, 0].plot(self.history['train_loss'], label='Train')
        axes[0, 0].plot(self.history['val_loss'], label='Validation')
        axes[0, 0].set_title('Loss Curves')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # MSE
        axes[0, 1].plot(self.history['val_mse'])
        axes[0, 1].set_title('Validation MSE')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('MSE')
        axes[0, 1].grid(True, alpha=0.3)
        
        # MAE
        axes[1, 0].plot(self.history['val_mae'])
        axes[1, 0].set_title('Validation MAE')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('MAE')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Learning rate
        axes[1, 1].plot(self.history['learning_rate'])
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_yscale('log')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150)
            logger.info(f"Training curves saved to {save_path}")
        else:
            plt.show()


# ============================================================================
# INFERENCE
# ============================================================================

class Forecaster:
    """Production forecaster for inference"""
    
    def __init__(self, model_path: str, scaler_path: str, device: str = 'cpu'):
        self.device = torch.device(device)
        
        # Load model
        checkpoint = torch.load(model_path, map_location=self.device)
        config = checkpoint['config']
        
        # Recreate model
        cfg = Config()
        cfg.D_MODEL = config['D_MODEL']
        cfg.N_HEADS = config['N_HEADS']
        cfg.N_ENCODER_LAYERS = config['N_ENCODER_LAYERS']
        cfg.LSTM_HIDDEN = config['LSTM_HIDDEN']
        cfg.LSTM_LAYERS = config['LSTM_LAYERS']
        cfg.SEQUENCE_LENGTH = config['SEQUENCE_LENGTH']
        cfg.FORECAST_HORIZON = config['FORECAST_HORIZON']
        
        self.model = TransformerLSTMForecaster(cfg)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        # Load scaler
        import pickle
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)
        
        self.temporal_encoder = TemporalFeatureEncoder()
        self.config = cfg
    
    @torch.no_grad()
    def predict(
        self,
        history: np.ndarray,
        dates: pd.DatetimeIndex
    ) -> Dict[str, np.ndarray]:
        """
        Generate forecast.
        
        Args:
            history: Last SEQUENCE_LENGTH emission values
            dates: Corresponding dates
        
        Returns:
            Dictionary with predictions and confidence intervals
        """
        # Scale input
        history_scaled = self.scaler.transform(history.reshape(-1, 1)).flatten()
        
        # Temporal features
        temporal = self.temporal_encoder.encode(dates)
        
        # Convert to tensors
        x = torch.FloatTensor(history_scaled).unsqueeze(0).to(self.device)
        t = torch.FloatTensor(temporal).unsqueeze(0).to(self.device)
        
        # Predict
        outputs = self.model(x, t)
        
        # Inverse transform
        mean = self.scaler.inverse_transform(
            outputs['mean'].cpu().numpy().reshape(-1, 1)
        ).flatten()
        
        std = np.sqrt(outputs['variance'].cpu().numpy()).flatten()
        std = std * self.scaler.scale_[0]  # Scale std
        
        # Confidence intervals
        lower_95 = mean - 1.96 * std
        upper_95 = mean + 1.96 * std
        
        return {
            'mean': mean,
            'lower_95': lower_95,
            'upper_95': upper_95,
            'std': std
        }


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main training pipeline"""
    logger.info("=" * 60)
    logger.info("TIME SERIES FORECASTING MODEL - TRAINING PIPELINE")
    logger.info("=" * 60)
    
    # Configuration
    config = Config()
    config.MODEL_DIR.mkdir(exist_ok=True)
    
    logger.info(f"Device: {config.DEVICE}")
    logger.info(f"Sequence Length: {config.SEQUENCE_LENGTH}")
    logger.info(f"Forecast Horizon: {config.FORECAST_HORIZON}")
    
    # Data processing
    processor = DataProcessor(config)
    
    # Try to load data
    data_path = "synthetic_5year_energy_dataset.csv"
    if not os.path.exists(data_path):
        # Try uploads folder
        data_path = "uploads/uploaded.csv"
    
    if not os.path.exists(data_path):
        logger.error(f"Data file not found. Please provide a CSV file at {data_path}")
        return
    
    df, _ = processor.load_and_prepare(data_path)
    data, temporal = processor.create_features(df)
    
    # Save scaler
    import pickle
    with open(config.SCALER_PATH, 'wb') as f:
        pickle.dump(processor.scaler, f)
    logger.info(f"Scaler saved to {config.SCALER_PATH}")
    
    # Create dataloaders
    train_loader, val_loader, test_loader = processor.create_dataloaders(data, temporal)
    
    # Create model
    model = TransformerLSTMForecaster(config)
    
    # Count parameters
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {n_params:,}")
    
    # Train
    trainer = Trainer(model, config, train_loader, val_loader, test_loader)
    metrics = trainer.train()
    
    # Plot training curves
    trainer.plot_training_curves(str(config.MODEL_DIR / "training_curves.png"))
    
    logger.info("=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)
    
    return metrics


if __name__ == "__main__":
    main()
