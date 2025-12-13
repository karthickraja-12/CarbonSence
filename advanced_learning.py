"""
advanced_learning.py - Advanced Learning Systems
=================================================

This module implements advanced learning strategies for the
autonomous AI orchestration system:

1. Sequence Tutor Reinforcement Learning
2. Variational Preference Learning
3. Active Learning Loop

These systems work together to continuously improve the AI's
decision-making capabilities through human feedback and
self-improvement mechanisms.

Author: AI Energy Analytics Platform
"""

from __future__ import annotations

import os
import json
import logging
import pickle
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Callable
from dataclasses import dataclass, field, asdict
from collections import deque
from uuid import uuid4
import threading

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# PyTorch is required for advanced learning
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.distributions import Normal, kl_divergence
    from torch.optim import Adam
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None
    nn = None
    logger.warning("PyTorch not available. Advanced learning features disabled.")


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class LearningConfig:
    """Configuration for advanced learning systems"""
    
    # Sequence Tutor
    SEQUENCE_MAX_LENGTH = 10
    SEQUENCE_DISCOUNT = 0.99
    SEQUENCE_LEARNING_RATE = 1e-4
    SEQUENCE_BASELINE_WEIGHT = 0.9
    
    # Variational Preference
    VAR_LATENT_DIM = 32
    VAR_HIDDEN_DIM = 128
    VAR_LEARNING_RATE = 1e-4
    VAR_KL_WEIGHT = 0.1
    VAR_NUM_SAMPLES = 5
    
    # Active Learning
    ACTIVE_UNCERTAINTY_THRESHOLD = 0.3
    ACTIVE_DISAGREEMENT_THRESHOLD = 0.4
    ACTIVE_QUERY_BATCH_SIZE = 10
    ACTIVE_MIN_CONFIDENCE = 0.6
    ACTIVE_ENSEMBLE_SIZE = 5
    
    # Storage
    MODEL_DIR = Path("models")
    FEEDBACK_DB_PATH = MODEL_DIR / "feedback_db.json"
    PREFERENCES_PATH = MODEL_DIR / "user_preferences.pkl"
    ACTIVE_QUERIES_PATH = MODEL_DIR / "active_queries.json"
    
    # Device
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu") if TORCH_AVAILABLE else None


# ============================================================================
# 1. SEQUENCE TUTOR REINFORCEMENT LEARNING
# ============================================================================

@dataclass
class PlanStep:
    """Represents a single step in an execution plan"""
    step_id: str
    action: str
    parameters: Dict[str, Any]
    result: Any = None
    reward: float = 0.0
    log_prob: float = 0.0


@dataclass
class PlanTrajectory:
    """Complete trajectory of a plan execution"""
    trajectory_id: str = field(default_factory=lambda: str(uuid4()))
    query: str = ""
    steps: List[PlanStep] = field(default_factory=list)
    total_reward: float = 0.0
    success: bool = False
    duration_ms: int = 0
    user_rating: Optional[int] = None


# Neural network classes - require PyTorch
# These will fail at runtime if PyTorch is not installed
class SequenceTutorNetwork(nn.Module if TORCH_AVAILABLE else object):
    """
    Neural network for Sequence Tutor RL.
    
    Learns to predict the value/reward of action sequences,
    enabling optimization of entire plans rather than individual actions.
    """
    
    def __init__(self, config: LearningConfig, state_dim: int = 128, action_dim: int = 64):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for SequenceTutorNetwork")
        super().__init__()
        self.config = config
        
        # State encoder
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, config.VAR_HIDDEN_DIM),
            nn.LayerNorm(config.VAR_HIDDEN_DIM),
            nn.GELU(),
            nn.Dropout(0.1)
        )
        
        # Action sequence encoder (LSTM)
        self.action_encoder = nn.LSTM(
            input_size=action_dim,
            hidden_size=config.VAR_HIDDEN_DIM,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )
        
        # Sequence value head
        self.value_head = nn.Sequential(
            nn.Linear(config.VAR_HIDDEN_DIM * 3, config.VAR_HIDDEN_DIM),
            nn.GELU(),
            nn.Linear(config.VAR_HIDDEN_DIM, 1)
        )
        
        # Step-wise advantage head
        self.advantage_head = nn.Sequential(
            nn.Linear(config.VAR_HIDDEN_DIM * 2, config.VAR_HIDDEN_DIM),
            nn.GELU(),
            nn.Linear(config.VAR_HIDDEN_DIM, 1)
        )
    
    def forward(
        self,
        state: torch.Tensor,
        action_sequence: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            state: Initial state [batch, state_dim]
            action_sequence: Action sequence [batch, seq_len, action_dim]
        
        Returns:
            sequence_value: Value of entire sequence [batch, 1]
            step_advantages: Per-step advantages [batch, seq_len, 1]
        """
        # Encode state
        state_features = self.state_encoder(state)  # [batch, hidden]
        
        # Encode action sequence
        seq_output, (h_n, _) = self.action_encoder(action_sequence)
        # seq_output: [batch, seq_len, hidden*2]
        # h_n: [num_layers*2, batch, hidden]
        
        # Combine forward and backward final hidden states
        seq_summary = torch.cat([h_n[-2], h_n[-1]], dim=-1)  # [batch, hidden*2]
        
        # Sequence value
        combined = torch.cat([state_features, seq_summary], dim=-1)
        sequence_value = self.value_head(combined)  # [batch, 1]
        
        # Step-wise advantages
        state_expanded = state_features.unsqueeze(1).expand(-1, seq_output.size(1), -1)
        step_features = torch.cat([state_expanded, seq_output], dim=-1)
        step_advantages = self.advantage_head(step_features)  # [batch, seq_len, 1]
        
        return sequence_value, step_advantages


class SequenceTutor:
    """
    Sequence Tutor Reinforcement Learning System.
    
    Optimizes entire action sequences (plans) rather than individual actions.
    Uses sequence-level rewards to train the planner to produce better plans.
    
    Key features:
    - Evaluates complete plan trajectories
    - Credit assignment across steps
    - Baseline subtraction for variance reduction
    - Human feedback integration
    """
    
    def __init__(self, config: LearningConfig = None):
        self.config = config or LearningConfig()
        self.network = SequenceTutorNetwork(self.config).to(self.config.DEVICE)
        self.optimizer = Adam(
            self.network.parameters(),
            lr=self.config.SEQUENCE_LEARNING_RATE
        )
        
        # Experience buffer
        self.trajectory_buffer: List[PlanTrajectory] = []
        self.baseline = 0.0
        
        # Metrics
        self.training_history = []
    
    def compute_sequence_reward(
        self,
        trajectory: PlanTrajectory,
        verifier_score: float = 0.0
    ) -> float:
        """
        Compute total reward for a plan trajectory.
        
        Components:
        - Task completion (did we achieve the goal?)
        - Efficiency (fewer steps is better)
        - Verifier confidence score
        - User rating (if available)
        """
        reward = 0.0
        
        # 1. Success reward
        if trajectory.success:
            reward += 1.0
        
        # 2. Efficiency bonus (fewer steps = better)
        step_penalty = 0.01 * len(trajectory.steps)
        reward -= step_penalty
        
        # 3. Verifier score
        reward += 0.3 * verifier_score
        
        # 4. Time efficiency
        if trajectory.duration_ms > 0:
            time_bonus = max(0, 1.0 - trajectory.duration_ms / 5000) * 0.1
            reward += time_bonus
        
        # 5. Human rating bonus (if available)
        if trajectory.user_rating is not None:
            rating_bonus = (trajectory.user_rating - 3) * 0.2  # Center at 3
            reward += rating_bonus
        
        return reward
    
    def encode_state(self, query: str, context: Dict[str, Any]) -> torch.Tensor:
        """Encode query and context into state vector"""
        # Simple encoding - in production, use a language model
        state = np.zeros(128)
        
        # Query length features
        state[0] = len(query) / 100
        state[1] = len(query.split()) / 20
        
        # Context features
        if 'current_emissions' in context:
            state[10] = context['current_emissions'] / 200000
        if 'credit_balance' in context:
            state[11] = context['credit_balance'] / 100
        if 'anomaly_count' in context:
            state[12] = context['anomaly_count'] / 10
        
        # Intent hash (simple)
        state[20:24] = [hash(query) % 256 / 255 for _ in range(4)]
        
        return torch.FloatTensor(state).to(self.config.DEVICE)
    
    def encode_actions(self, steps: List[PlanStep]) -> torch.Tensor:
        """Encode action sequence into tensor"""
        max_len = self.config.SEQUENCE_MAX_LENGTH
        action_dim = 64
        
        actions = np.zeros((max_len, action_dim))
        
        for i, step in enumerate(steps[:max_len]):
            # Action type encoding
            action_hash = hash(step.action) % 32
            actions[i, action_hash] = 1.0
            
            # Parameter features
            n_params = len(step.parameters)
            actions[i, 32] = n_params / 10
            
            # Result features (if executed)
            if step.result is not None:
                actions[i, 40] = 1.0  # Has result
                if isinstance(step.result, dict):
                    actions[i, 41] = len(step.result) / 10
        
        return torch.FloatTensor(actions).to(self.config.DEVICE)
    
    def store_trajectory(self, trajectory: PlanTrajectory, verifier_score: float):
        """Store trajectory in buffer for training"""
        trajectory.total_reward = self.compute_sequence_reward(
            trajectory, verifier_score
        )
        self.trajectory_buffer.append(trajectory)
        
        # Update baseline
        self.baseline = (
            self.config.SEQUENCE_BASELINE_WEIGHT * self.baseline +
            (1 - self.config.SEQUENCE_BASELINE_WEIGHT) * trajectory.total_reward
        )
    
    def train_step(self) -> Dict[str, float]:
        """Perform one training step on buffered trajectories"""
        if len(self.trajectory_buffer) < 10:
            return {}
        
        self.network.train()
        
        total_loss = 0.0
        value_loss = 0.0
        policy_loss = 0.0
        
        for trajectory in self.trajectory_buffer[-32:]:  # Last 32 trajectories
            # Encode
            state = self.encode_state(trajectory.query, {})
            actions = self.encode_actions(trajectory.steps)
            
            # Forward pass
            seq_value, step_advantages = self.network(
                state.unsqueeze(0),
                actions.unsqueeze(0)
            )
            
            # Compute advantage (reward - baseline)
            advantage = trajectory.total_reward - self.baseline
            
            # Value loss (MSE)
            v_loss = F.mse_loss(seq_value.squeeze(), torch.tensor(trajectory.total_reward))
            
            # Policy loss (REINFORCE with baseline)
            step_log_probs = torch.tensor([s.log_prob for s in trajectory.steps])
            if len(step_log_probs) > 0:
                p_loss = -(step_log_probs * advantage).mean()
            else:
                p_loss = torch.tensor(0.0)
            
            loss = v_loss + p_loss
            
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            value_loss += v_loss.item()
            policy_loss += p_loss.item() if isinstance(p_loss, torch.Tensor) else p_loss
        
        n = len(self.trajectory_buffer[-32:])
        metrics = {
            'total_loss': total_loss / n,
            'value_loss': value_loss / n,
            'policy_loss': policy_loss / n,
            'baseline': self.baseline,
            'buffer_size': len(self.trajectory_buffer)
        }
        
        self.training_history.append(metrics)
        
        # Trim buffer
        if len(self.trajectory_buffer) > 1000:
            self.trajectory_buffer = self.trajectory_buffer[-500:]
        
        return metrics
    
    def save(self, path: Path = None):
        """Save the model"""
        path = path or self.config.MODEL_DIR / "sequence_tutor.pt"
        torch.save({
            'network_state': self.network.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'baseline': self.baseline,
            'history': self.training_history
        }, path)
        logger.info(f"Sequence Tutor saved to {path}")
    
    def load(self, path: Path = None):
        """Load the model"""
        path = path or self.config.MODEL_DIR / "sequence_tutor.pt"
        if path.exists():
            checkpoint = torch.load(path, map_location=self.config.DEVICE)
            self.network.load_state_dict(checkpoint['network_state'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state'])
            self.baseline = checkpoint['baseline']
            self.training_history = checkpoint.get('history', [])
            logger.info(f"Sequence Tutor loaded from {path}")


# ============================================================================
# 2. VARIATIONAL PREFERENCE LEARNING
# ============================================================================

class PreferenceEncoder(nn.Module if TORCH_AVAILABLE else object):
    """Encode user preferences into latent distribution"""
    
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU()
        )
        
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar


class PreferenceDecoder(nn.Module if TORCH_AVAILABLE else object):
    """Decode latent preferences to response adjustments"""
    
    def __init__(self, latent_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
            nn.Tanh()  # Output adjustments in [-1, 1]
        )
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)


class VariationalPreferenceLearning:
    """
    Variational Preference Learning System.
    
    Learns a distribution over user preferences to handle:
    - Uncertain/conflicting feedback
    - Personalization for different users
    - Preference drift over time
    
    Uses a VAE to encode preferences into a latent space,
    allowing sampling of preference vectors for personalized responses.
    """
    
    def __init__(self, config: LearningConfig = None):
        self.config = config or LearningConfig()
        
        # Preference dimensions
        self.preference_dim = 64  # Features describing preferences
        self.adjustment_dim = 32  # Response adjustment dimensions
        
        # Networks
        self.encoder = PreferenceEncoder(
            self.preference_dim,
            self.config.VAR_HIDDEN_DIM,
            self.config.VAR_LATENT_DIM
        ).to(self.config.DEVICE)
        
        self.decoder = PreferenceDecoder(
            self.config.VAR_LATENT_DIM,
            self.config.VAR_HIDDEN_DIM,
            self.adjustment_dim
        ).to(self.config.DEVICE)
        
        self.optimizer = Adam(
            list(self.encoder.parameters()) + list(self.decoder.parameters()),
            lr=self.config.VAR_LEARNING_RATE
        )
        
        # User preference histories
        self.user_histories: Dict[str, List[Dict]] = {}
        self.user_latents: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        
        # Prior distribution
        self.prior_mu = torch.zeros(self.config.VAR_LATENT_DIM).to(self.config.DEVICE)
        self.prior_logvar = torch.zeros(self.config.VAR_LATENT_DIM).to(self.config.DEVICE)
    
    def encode_feedback(self, feedback: Dict[str, Any]) -> torch.Tensor:
        """Encode feedback into preference features"""
        features = np.zeros(self.preference_dim)
        
        # Rating features
        if 'rating' in feedback:
            features[0] = (feedback['rating'] - 1) / 4  # Normalize 1-5 to 0-1
        
        # Preference type
        pref_types = ['detail_level', 'formality', 'technical_depth', 'brevity']
        for i, ptype in enumerate(pref_types):
            if ptype in feedback:
                features[10 + i] = feedback[ptype]
        
        # Correction indicators
        if 'corrections' in feedback and feedback['corrections']:
            features[20] = 1.0
            features[21] = len(feedback['corrections']) / 10
        
        # Time of day preference
        if 'timestamp' in feedback:
            try:
                hour = datetime.fromisoformat(feedback['timestamp']).hour
                features[30] = np.sin(2 * np.pi * hour / 24)
                features[31] = np.cos(2 * np.pi * hour / 24)
            except:
                pass
        
        return torch.FloatTensor(features).to(self.config.DEVICE)
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick for VAE"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def update_user_preferences(self, user_id: str, feedback: Dict[str, Any]):
        """Update user preference model with new feedback"""
        # Store feedback
        if user_id not in self.user_histories:
            self.user_histories[user_id] = []
        self.user_histories[user_id].append(feedback)
        
        # Encode feedback
        feedback_tensor = self.encode_feedback(feedback)
        
        # Update user's latent distribution
        self._update_latent(user_id, feedback_tensor)
    
    def _update_latent(self, user_id: str, feedback: torch.Tensor):
        """Update user's latent preference distribution"""
        # Get current or initialize
        if user_id in self.user_latents:
            prior_mu, prior_logvar = self.user_latents[user_id]
        else:
            prior_mu = self.prior_mu.clone()
            prior_logvar = self.prior_logvar.clone()
        
        # Encode new feedback
        with torch.no_grad():
            new_mu, new_logvar = self.encoder(feedback.unsqueeze(0))
            new_mu = new_mu.squeeze()
            new_logvar = new_logvar.squeeze()
        
        # Bayesian update (simplified - exponential moving average)
        alpha = 0.3
        updated_mu = alpha * new_mu + (1 - alpha) * prior_mu
        updated_logvar = alpha * new_logvar + (1 - alpha) * prior_logvar
        
        self.user_latents[user_id] = (updated_mu, updated_logvar)
    
    def sample_preference(self, user_id: str) -> torch.Tensor:
        """Sample a preference vector for a user"""
        if user_id in self.user_latents:
            mu, logvar = self.user_latents[user_id]
        else:
            mu, logvar = self.prior_mu, self.prior_logvar
        
        z = self.reparameterize(mu.unsqueeze(0), logvar.unsqueeze(0))
        return z.squeeze()
    
    def get_response_adjustments(
        self,
        user_id: str,
        n_samples: int = None
    ) -> torch.Tensor:
        """
        Get response adjustment vectors for a user.
        
        Returns multiple samples to capture preference uncertainty.
        """
        n_samples = n_samples or self.config.VAR_NUM_SAMPLES
        
        if user_id in self.user_latents:
            mu, logvar = self.user_latents[user_id]
        else:
            mu, logvar = self.prior_mu, self.prior_logvar
        
        # Sample multiple times
        adjustments = []
        for _ in range(n_samples):
            z = self.reparameterize(mu.unsqueeze(0), logvar.unsqueeze(0))
            adj = self.decoder(z)
            adjustments.append(adj)
        
        # Average adjustments
        return torch.stack(adjustments).mean(dim=0).squeeze()
    
    def apply_adjustments(
        self,
        response: Dict[str, Any],
        adjustments: torch.Tensor
    ) -> Dict[str, Any]:
        """Apply preference adjustments to a response"""
        adj = adjustments.detach().cpu().numpy()
        
        # Interpret adjustments
        adjusted = response.copy()
        
        # Detail level adjustment
        detail_adj = float(adj[0])
        if 'message' in adjusted and detail_adj < -0.3:
            # Reduce detail - truncate
            msg = adjusted['message']
            if len(msg) > 500:
                adjusted['message'] = msg[:500] + "..."
        
        # Formality adjustment
        formality_adj = float(adj[1])
        adjusted['_formality'] = 'formal' if formality_adj > 0.3 else 'casual'
        
        # Technical depth
        tech_adj = float(adj[2])
        adjusted['_technical_level'] = 'high' if tech_adj > 0.3 else 'low'
        
        return adjusted
    
    def train_step(self, batch_feedbacks: List[Tuple[str, Dict]]) -> Dict[str, float]:
        """Train on a batch of feedbacks"""
        if len(batch_feedbacks) < 5:
            return {}
        
        self.encoder.train()
        self.decoder.train()
        
        total_loss = 0.0
        recon_loss = 0.0
        kl_loss = 0.0
        
        for user_id, feedback in batch_feedbacks:
            x = self.encode_feedback(feedback).unsqueeze(0)
            
            # Encode
            mu, logvar = self.encoder(x)
            
            # Sample
            z = self.reparameterize(mu, logvar)
            
            # Decode
            recon = self.decoder(z)
            
            # Reconstruction loss (we want adjustments that match feedback patterns)
            target = x[:, :self.adjustment_dim]  # Use first adjustment_dim features
            r_loss = F.mse_loss(recon, target)
            
            # KL divergence from prior
            kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            
            loss = r_loss + self.config.VAR_KL_WEIGHT * kl
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            recon_loss += r_loss.item()
            kl_loss += kl.item()
        
        n = len(batch_feedbacks)
        return {
            'total_loss': total_loss / n,
            'recon_loss': recon_loss / n,
            'kl_loss': kl_loss / n
        }
    
    def save(self, path: Path = None):
        """Save the model"""
        path = path or self.config.MODEL_DIR / "variational_preference.pt"
        torch.save({
            'encoder_state': self.encoder.state_dict(),
            'decoder_state': self.decoder.state_dict(),
            'user_latents': {
                k: (v[0].cpu(), v[1].cpu()) 
                for k, v in self.user_latents.items()
            },
            'user_histories': self.user_histories
        }, path)
        logger.info(f"Variational Preference model saved to {path}")
    
    def load(self, path: Path = None):
        """Load the model"""
        path = path or self.config.MODEL_DIR / "variational_preference.pt"
        if path.exists():
            checkpoint = torch.load(path, map_location=self.config.DEVICE)
            self.encoder.load_state_dict(checkpoint['encoder_state'])
            self.decoder.load_state_dict(checkpoint['decoder_state'])
            self.user_latents = {
                k: (v[0].to(self.config.DEVICE), v[1].to(self.config.DEVICE))
                for k, v in checkpoint['user_latents'].items()
            }
            self.user_histories = checkpoint.get('user_histories', {})
            logger.info(f"Variational Preference model loaded from {path}")


# ============================================================================
# 3. ACTIVE LEARNING LOOP
# ============================================================================

@dataclass
class ActiveQuery:
    """A query selected for human review"""
    query_id: str = field(default_factory=lambda: str(uuid4()))
    input_data: Dict[str, Any] = field(default_factory=dict)
    model_prediction: Any = None
    confidence: float = 0.0
    uncertainty_score: float = 0.0
    disagreement_score: float = 0.0
    selected_at: str = field(default_factory=lambda: datetime.now().isoformat())
    human_label: Any = None
    human_feedback: Optional[Dict] = None
    resolved_at: Optional[str] = None


class UncertaintyEstimator:
    """
    Estimate prediction uncertainty using ensemble methods.
    """
    
    def __init__(self, n_estimators: int = 5):
        self.n_estimators = n_estimators
        self.models: List[RandomForestClassifier] = []
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def fit(self, X: np.ndarray, y: np.ndarray):
        """Fit ensemble models"""
        X_scaled = self.scaler.fit_transform(X)
        
        self.models = []
        for i in range(self.n_estimators):
            # Bootstrap sampling
            indices = np.random.choice(len(X), len(X), replace=True)
            X_boot = X_scaled[indices]
            y_boot = y[indices]
            
            model = RandomForestClassifier(
                n_estimators=50,
                max_depth=10,
                random_state=42 + i
            )
            model.fit(X_boot, y_boot)
            self.models.append(model)
        
        self.is_fitted = True
    
    def predict_with_uncertainty(
        self,
        X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict with uncertainty estimation.
        
        Returns:
            predictions: Mean predictions
            epistemic: Model disagreement (epistemic uncertainty)
            aleatoric: Average model uncertainty (aleatoric)
        """
        if not self.is_fitted or len(self.models) == 0:
            return np.zeros(len(X)), np.ones(len(X)), np.ones(len(X))
        
        X_scaled = self.scaler.transform(X)
        
        all_probs = []
        for model in self.models:
            probs = model.predict_proba(X_scaled)
            all_probs.append(probs)
        
        all_probs = np.array(all_probs)  # [n_models, n_samples, n_classes]
        
        # Mean prediction
        mean_probs = all_probs.mean(axis=0)
        predictions = mean_probs.argmax(axis=1)
        
        # Epistemic uncertainty (model disagreement)
        epistemic = all_probs.std(axis=0).mean(axis=1)
        
        # Aleatoric uncertainty (entropy of mean prediction)
        aleatoric = -np.sum(mean_probs * np.log(mean_probs + 1e-8), axis=1)
        
        return predictions, epistemic, aleatoric


class ActiveLearningLoop:
    """
    Active Learning System.
    
    Selectively requests human feedback on uncertain predictions
    to maximize learning efficiency.
    
    Query strategies:
    1. Uncertainty sampling - high uncertainty predictions
    2. Query by committee - high model disagreement
    3. Expected model change - samples that would most impact the model
    """
    
    def __init__(self, config: LearningConfig = None):
        self.config = config or LearningConfig()
        
        # Uncertainty estimator
        self.uncertainty_estimator = UncertaintyEstimator(
            n_estimators=self.config.ACTIVE_ENSEMBLE_SIZE
        )
        
        # Query pools
        self.pending_queries: List[ActiveQuery] = []
        self.resolved_queries: List[ActiveQuery] = []
        
        # Training buffer
        self.training_buffer: List[Tuple[np.ndarray, Any]] = []
        
        # Metrics
        self.query_stats = {
            'total_queries': 0,
            'resolved_queries': 0,
            'avg_uncertainty_at_query': [],
            'feedback_received': 0
        }
    
    def should_query_human(
        self,
        prediction: Any,
        confidence: float,
        input_features: np.ndarray
    ) -> Tuple[bool, float, float]:
        """
        Determine if this prediction should be sent for human review.
        
        Returns:
            should_query: Boolean
            uncertainty_score: Uncertainty measure
            disagreement_score: Model disagreement measure
        """
        # Get uncertainty estimates
        if self.uncertainty_estimator.is_fitted:
            _, epistemic, aleatoric = self.uncertainty_estimator.predict_with_uncertainty(
                input_features.reshape(1, -1)
            )
            uncertainty = float(epistemic[0])
            disagreement = float(aleatoric[0])
        else:
            # Fallback to confidence-based
            uncertainty = 1.0 - confidence
            disagreement = 0.5
        
        # Decision logic
        should_query = (
            uncertainty > self.config.ACTIVE_UNCERTAINTY_THRESHOLD or
            disagreement > self.config.ACTIVE_DISAGREEMENT_THRESHOLD or
            confidence < self.config.ACTIVE_MIN_CONFIDENCE
        )
        
        # Rate limiting - don't query too often
        if len(self.pending_queries) >= self.config.ACTIVE_QUERY_BATCH_SIZE:
            should_query = False
        
        return should_query, uncertainty, disagreement
    
    def create_query(
        self,
        input_data: Dict[str, Any],
        prediction: Any,
        confidence: float,
        uncertainty: float,
        disagreement: float
    ) -> ActiveQuery:
        """Create a new active learning query"""
        query = ActiveQuery(
            input_data=input_data,
            model_prediction=prediction,
            confidence=confidence,
            uncertainty_score=uncertainty,
            disagreement_score=disagreement
        )
        
        self.pending_queries.append(query)
        self.query_stats['total_queries'] += 1
        self.query_stats['avg_uncertainty_at_query'].append(uncertainty)
        
        logger.info(
            f"Active learning query created: {query.query_id[:8]}... "
            f"(uncertainty={uncertainty:.3f}, disagreement={disagreement:.3f})"
        )
        
        return query
    
    def resolve_query(
        self,
        query_id: str,
        human_label: Any,
        human_feedback: Optional[Dict] = None
    ):
        """Process human response to a query"""
        # Find query
        query = None
        for i, q in enumerate(self.pending_queries):
            if q.query_id == query_id:
                query = self.pending_queries.pop(i)
                break
        
        if query is None:
            logger.warning(f"Query {query_id} not found in pending queries")
            return
        
        # Update query
        query.human_label = human_label
        query.human_feedback = human_feedback
        query.resolved_at = datetime.now().isoformat()
        
        # Move to resolved
        self.resolved_queries.append(query)
        self.query_stats['resolved_queries'] += 1
        self.query_stats['feedback_received'] += 1
        
        # Add to training buffer with higher weight
        self._add_to_training_buffer(query)
        
        logger.info(f"Query {query_id[:8]}... resolved with label: {human_label}")
    
    def _add_to_training_buffer(self, query: ActiveQuery):
        """Add resolved query to training buffer"""
        # Extract features from input_data
        features = self._extract_features(query.input_data)
        label = query.human_label
        
        # Add with higher weight (human-labeled data is valuable)
        for _ in range(3):  # Replicate 3x for higher weight
            self.training_buffer.append((features, label))
        
        # Trim buffer
        if len(self.training_buffer) > 1000:
            self.training_buffer = self.training_buffer[-500:]
    
    def _extract_features(self, input_data: Dict[str, Any]) -> np.ndarray:
        """Extract feature vector from input data"""
        features = np.zeros(50)
        
        # Message features
        if 'message' in input_data:
            msg = input_data['message']
            features[0] = len(msg) / 500
            features[1] = len(msg.split()) / 100
        
        # Context features
        if 'context' in input_data:
            ctx = input_data['context']
            if 'emissions' in ctx:
                features[10] = ctx['emissions'] / 200000
            if 'cost' in ctx:
                features[11] = ctx['cost'] / 500000
        
        return features
    
    def retrain_uncertainty_model(self):
        """Retrain uncertainty estimator with new data"""
        if len(self.training_buffer) < 50:
            logger.info("Insufficient training data for retraining")
            return
        
        X = np.array([x for x, _ in self.training_buffer])
        y = np.array([y for _, y in self.training_buffer])
        
        # Ensure y is categorical
        if y.dtype == object:
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            y = le.fit_transform(y)
        
        self.uncertainty_estimator.fit(X, y)
        logger.info(f"Uncertainty model retrained with {len(X)} samples")
    
    def get_pending_queries(self) -> List[Dict[str, Any]]:
        """Get list of pending queries for human review"""
        return [
            {
                'query_id': q.query_id,
                'input': q.input_data,
                'prediction': q.model_prediction,
                'confidence': q.confidence,
                'uncertainty': q.uncertainty_score,
                'selected_at': q.selected_at
            }
            for q in self.pending_queries
        ]
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get active learning statistics"""
        avg_unc = (
            np.mean(self.query_stats['avg_uncertainty_at_query'])
            if self.query_stats['avg_uncertainty_at_query'] else 0
        )
        
        return {
            'total_queries': self.query_stats['total_queries'],
            'pending_queries': len(self.pending_queries),
            'resolved_queries': self.query_stats['resolved_queries'],
            'feedback_received': self.query_stats['feedback_received'],
            'avg_uncertainty_at_query': avg_unc,
            'training_buffer_size': len(self.training_buffer),
            'model_fitted': self.uncertainty_estimator.is_fitted
        }
    
    def save(self, path: Path = None):
        """Save the active learning state"""
        path = path or self.config.ACTIVE_QUERIES_PATH
        
        state = {
            'pending_queries': [asdict(q) for q in self.pending_queries],
            'resolved_queries': [asdict(q) for q in self.resolved_queries[-100:]],
            'stats': self.query_stats,
            'training_buffer': self.training_buffer[-500:]
        }
        
        with open(path, 'w') as f:
            json.dump(state, f, indent=2, default=str)
        
        logger.info(f"Active learning state saved to {path}")
    
    def load(self, path: Path = None):
        """Load the active learning state"""
        path = path or self.config.ACTIVE_QUERIES_PATH
        
        if path.exists():
            with open(path, 'r') as f:
                state = json.load(f)
            
            self.pending_queries = [
                ActiveQuery(**q) for q in state.get('pending_queries', [])
            ]
            self.resolved_queries = [
                ActiveQuery(**q) for q in state.get('resolved_queries', [])
            ]
            self.query_stats = state.get('stats', self.query_stats)
            self.training_buffer = state.get('training_buffer', [])
            
            logger.info(f"Active learning state loaded from {path}")


# ============================================================================
# INTEGRATED LEARNING MANAGER
# ============================================================================

class AdvancedLearningManager:
    """
    Unified manager for all advanced learning systems.
    
    Coordinates:
    - Sequence Tutor RL
    - Variational Preference Learning
    - Active Learning Loop
    """
    
    def __init__(self, config: LearningConfig = None):
        self.config = config or LearningConfig()
        
        # Initialize all systems
        self.sequence_tutor = SequenceTutor(self.config)
        self.variational_pref = VariationalPreferenceLearning(self.config)
        self.active_learning = ActiveLearningLoop(self.config)
        
        # Background training thread
        self._training_thread: Optional[threading.Thread] = None
        self._stop_training = threading.Event()
        
        logger.info("Advanced Learning Manager initialized")
    
    def process_trajectory(
        self,
        trajectory: PlanTrajectory,
        verifier_score: float
    ):
        """Process a completed plan trajectory"""
        self.sequence_tutor.store_trajectory(trajectory, verifier_score)
    
    def process_feedback(
        self,
        user_id: str,
        feedback: Dict[str, Any]
    ):
        """Process user feedback"""
        # Update preference model
        self.variational_pref.update_user_preferences(user_id, feedback)
        
        # Check if this was an active learning query
        if 'query_id' in feedback:
            self.active_learning.resolve_query(
                feedback['query_id'],
                feedback.get('label'),
                feedback
            )
    
    def should_request_review(
        self,
        prediction: Any,
        confidence: float,
        input_data: Dict[str, Any]
    ) -> Tuple[bool, Optional[ActiveQuery]]:
        """Check if prediction needs human review"""
        features = self.active_learning._extract_features(input_data)
        
        should_query, uncertainty, disagreement = self.active_learning.should_query_human(
            prediction, confidence, features
        )
        
        if should_query:
            query = self.active_learning.create_query(
                input_data, prediction, confidence, uncertainty, disagreement
            )
            return True, query
        
        return False, None
    
    def get_personalized_adjustments(
        self,
        user_id: str
    ) -> Optional[torch.Tensor]:
        """Get personalized response adjustments for a user"""
        if user_id in self.variational_pref.user_histories:
            return self.variational_pref.get_response_adjustments(user_id)
        return None
    
    def train_all(self) -> Dict[str, Any]:
        """Run training for all systems"""
        results = {}
        
        # Sequence Tutor
        st_metrics = self.sequence_tutor.train_step()
        if st_metrics:
            results['sequence_tutor'] = st_metrics
        
        # Variational Preference - collect recent feedbacks
        all_feedbacks = []
        for user_id, history in self.variational_pref.user_histories.items():
            for fb in history[-10:]:  # Last 10 per user
                all_feedbacks.append((user_id, fb))
        
        if all_feedbacks:
            vp_metrics = self.variational_pref.train_step(all_feedbacks)
            if vp_metrics:
                results['variational_pref'] = vp_metrics
        
        # Active Learning - retrain if enough new data
        if len(self.active_learning.resolved_queries) % 10 == 0:
            self.active_learning.retrain_uncertainty_model()
            results['active_learning'] = self.active_learning.get_statistics()
        
        return results
    
    def start_background_training(self, interval_seconds: int = 300):
        """Start background training thread"""
        def train_loop():
            while not self._stop_training.is_set():
                try:
                    results = self.train_all()
                    if results:
                        logger.info(f"Background training complete: {results}")
                except Exception as e:
                    logger.error(f"Background training error: {e}")
                
                self._stop_training.wait(interval_seconds)
        
        self._stop_training.clear()
        self._training_thread = threading.Thread(target=train_loop, daemon=True)
        self._training_thread.start()
        logger.info("Background training started")
    
    def stop_background_training(self):
        """Stop background training"""
        if self._training_thread:
            self._stop_training.set()
            self._training_thread.join(timeout=5)
            logger.info("Background training stopped")
    
    def save_all(self):
        """Save all models"""
        self.config.MODEL_DIR.mkdir(exist_ok=True)
        self.sequence_tutor.save()
        self.variational_pref.save()
        self.active_learning.save()
        logger.info("All advanced learning models saved")
    
    def load_all(self):
        """Load all models"""
        self.sequence_tutor.load()
        self.variational_pref.load()
        self.active_learning.load()
        logger.info("All advanced learning models loaded")


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

def main():
    """Example usage of advanced learning systems"""
    config = LearningConfig()
    config.MODEL_DIR.mkdir(exist_ok=True)
    
    # Initialize manager
    manager = AdvancedLearningManager(config)
    
    # Simulate a trajectory
    trajectory = PlanTrajectory(
        query="What is the forecast for next week?",
        steps=[
            PlanStep(step_id="1", action="forecast_model", parameters={"horizon": 7}),
            PlanStep(step_id="2", action="calculator", parameters={"type": "summary"})
        ],
        success=True,
        duration_ms=250
    )
    
    manager.process_trajectory(trajectory, verifier_score=0.92)
    
    # Simulate feedback
    feedback = {
        'rating': 4,
        'detail_level': 0.7,
        'timestamp': datetime.now().isoformat()
    }
    
    manager.process_feedback("user123", feedback)
    
    # Check if we should request review
    should_review, query = manager.should_request_review(
        prediction="Some response",
        confidence=0.45,
        input_data={'message': "Complex query about trading..."}
    )
    
    if should_review:
        print(f"Human review requested: {query.query_id}")
    
    # Train
    results = manager.train_all()
    print(f"Training results: {results}")
    
    # Get personalized adjustments
    adjustments = manager.get_personalized_adjustments("user123")
    if adjustments is not None:
        print(f"User adjustments: {adjustments[:5]}...")
    
    # Save
    manager.save_all()
    
    print("Advanced learning demo complete!")


if __name__ == "__main__":
    main()
