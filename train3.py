"""
train3.py - Decision & Optimization Model (Reinforcement Learning)
===================================================================

Architecture: Proximal Policy Optimization (PPO) with Custom Reward
Framework: PyTorch + Stable-Baselines3 style implementation
Target: Optimal BUY/SELL/OPTIMIZE decisions for carbon credits

Features:
- Custom environment for energy/carbon trading
- PPO with clipped objective
- Advantage estimation (GAE)
- Multi-objective reward function
- Policy and value networks with shared backbone
- Entropy regularization for exploration
- RLHF-compatible reward model

Author: AI Energy Analytics Platform
"""

import os
import json
import logging
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Tuple, Dict, List, Optional, Any, NamedTuple
from collections import deque
from dataclasses import dataclass
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset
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
    """Training configuration for PPO decision model"""
    
    # Environment
    HISTORY_WINDOW = 30  # Days of history to consider
    FORECAST_WINDOW = 7  # Days of forecast available
    N_FUEL_TYPES = 5  # Diesel, LPG, DG1, DG2, Other
    
    # State space dimensions
    STATE_DIM = (
        HISTORY_WINDOW +  # Emission history
        FORECAST_WINDOW +  # Emission forecast
        N_FUEL_TYPES +  # Current fuel breakdown
        4  # Carbon price, credit balance, compliance limit, day of week
    )
    
    # Action space
    # Discrete: 0=HOLD, 1=BUY_SMALL, 2=BUY_LARGE, 3=SELL_SMALL, 4=SELL_LARGE
    # + 5 continuous actions for fuel adjustments (-50% to +50%)
    N_DISCRETE_ACTIONS = 5
    N_CONTINUOUS_ACTIONS = 5  # Fuel adjustments
    
    # PPO Hyperparameters
    HIDDEN_DIM = 256
    LEARNING_RATE = 3e-4
    GAMMA = 0.99  # Discount factor
    GAE_LAMBDA = 0.95  # GAE lambda
    CLIP_EPSILON = 0.2  # PPO clip
    ENTROPY_COEF = 0.01  # Entropy bonus
    VALUE_COEF = 0.5  # Value loss coefficient
    MAX_GRAD_NORM = 0.5  # Gradient clipping
    
    # Training
    N_EPOCHS = 100
    N_STEPS_PER_EPOCH = 2048  # Steps before update
    BATCH_SIZE = 64
    N_UPDATE_EPOCHS = 10  # Epochs per PPO update
    
    # Reward weights
    REWARD_EMISSION_WEIGHT = -0.3  # Penalize emissions
    REWARD_COST_WEIGHT = 0.4  # Reward cost reduction
    REWARD_COMPLIANCE_WEIGHT = 0.2  # Bonus for staying in compliance
    REWARD_VOLATILITY_PENALTY = -0.05  # Penalize volatile actions
    REWARD_CREDIT_EFFICIENCY = 0.1  # Bonus for optimal credit balance
    
    # Carbon trading parameters
    CREDIT_PRICE = 800  # INR per credit
    COMPLIANCE_LIMIT = 165000  # kg CO2 per year
    OPTIMAL_CREDIT_BUFFER = 0.10  # 10% buffer recommended
    
    # Paths
    MODEL_DIR = Path("models")
    POLICY_PATH = MODEL_DIR / "ppo_policy.pt"
    VALUE_PATH = MODEL_DIR / "ppo_value.pt"
    REWARD_MODEL_PATH = MODEL_DIR / "reward_model.pt"
    METRICS_PATH = MODEL_DIR / "rl_metrics.json"
    
    # Device
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Seed
    SEED = 42


# ============================================================================
# ENVIRONMENT
# ============================================================================

@dataclass
class State:
    """Environment state representation"""
    emission_history: np.ndarray  # [HISTORY_WINDOW]
    emission_forecast: np.ndarray  # [FORECAST_WINDOW]
    fuel_breakdown: np.ndarray  # [N_FUEL_TYPES]
    carbon_price: float
    credit_balance: float
    compliance_limit: float
    day_of_week: int
    
    def to_tensor(self, device: torch.device) -> torch.Tensor:
        """Convert to flat tensor"""
        features = np.concatenate([
            self.emission_history / 10000,  # Normalize
            self.emission_forecast / 10000,
            self.fuel_breakdown / self.fuel_breakdown.sum(),  # Proportions
            np.array([
                self.carbon_price / 1000,
                self.credit_balance / 100,
                self.compliance_limit / 200000,
                self.day_of_week / 6
            ])
        ])
        return torch.FloatTensor(features).to(device)


@dataclass
class Action:
    """Agent action"""
    trading_action: int  # 0-4: HOLD, BUY_SMALL, BUY_LARGE, SELL_SMALL, SELL_LARGE
    fuel_adjustments: np.ndarray  # [-50, 50] for each fuel type


class EnergyTradingEnv:
    """
    Custom environment for energy/carbon trading decisions.
    
    The agent observes:
    - Historical emissions
    - Forecasted emissions
    - Current fuel breakdown
    - Carbon price and credit balance
    
    The agent can:
    - Make trading decisions (buy/sell credits)
    - Adjust fuel consumption levels
    
    Rewards are based on:
    - Emission reduction
    - Cost savings
    - Compliance maintenance
    - Credit efficiency
    """
    
    def __init__(
        self,
        data: pd.DataFrame,
        config: Config,
        training: bool = True
    ):
        self.config = config
        self.training = training
        
        # Prepare data
        self.data = self._prepare_data(data)
        self.n_days = len(self.data)
        
        # State variables
        self.current_step = 0
        self.credit_balance = 50.0  # Starting credits
        self.carbon_price = config.CREDIT_PRICE
        self.total_cost = 0.0
        self.total_emissions = 0.0
        
        # For tracking
        self.episode_rewards = []
        self.episode_emissions = []
        self.episode_costs = []
    
    def _prepare_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare environment data"""
        # Ensure we have required columns
        if 'Date' not in df.columns:
            for col in df.columns:
                try:
                    df['Date'] = pd.to_datetime(df[col])
                    break
                except:
                    pass
        
        if 'Emission' not in df.columns:
            for col in df.columns:
                if df[col].dtype in [np.float64, np.int64, np.float32, np.int32]:
                    df['Emission'] = df[col]
                    break
        
        # Add fuel breakdown if not present (simulate)
        if 'Diesel' not in df.columns:
            total = df['Emission'].values
            df['Diesel'] = total * 0.4          
            df['LPG'] = total * 0.15
            df['DG1'] = total * 0.25
            df['DG2'] = total * 0.15
            df['Other'] = total * 0.05
        
        return df
    
    def reset(self) -> State:
        """Reset environment"""
        self.current_step = self.config.HISTORY_WINDOW
        self.credit_balance = 50.0
        self.carbon_price = self.config.CREDIT_PRICE * (0.9 + 0.2 * np.random.rand())
        self.total_cost = 0.0
        self.total_emissions = 0.0
        
        self.episode_rewards = []
        self.episode_emissions = []
        self.episode_costs = []
        
        return self._get_state()
    
    def _get_state(self) -> State:
        """Get current state"""
        idx = self.current_step
        
        # History
        history_start = max(0, idx - self.config.HISTORY_WINDOW)
        emission_history = self.data['Emission'].values[history_start:idx]
        # Pad if needed
        if len(emission_history) < self.config.HISTORY_WINDOW:
            emission_history = np.pad(
                emission_history,
                (self.config.HISTORY_WINDOW - len(emission_history), 0),
                mode='edge'
            )
        
        # Forecast (use actual future values + noise in training)
        forecast_end = min(idx + self.config.FORECAST_WINDOW, self.n_days)
        emission_forecast = self.data['Emission'].values[idx:forecast_end]
        if len(emission_forecast) < self.config.FORECAST_WINDOW:
            emission_forecast = np.pad(
                emission_forecast,
                (0, self.config.FORECAST_WINDOW - len(emission_forecast)),
                mode='edge'
            )
        
        # Add noise to forecast in training
        if self.training:
            noise = np.random.normal(0, emission_forecast.std() * 0.1, len(emission_forecast))
            emission_forecast = emission_forecast + noise
        
        # Fuel breakdown
        fuel_cols = ['Diesel', 'LPG', 'DG1', 'DG2', 'Other']
        fuel_breakdown = self.data[fuel_cols].iloc[idx].values
        
        # Day of week
        if 'Date' in self.data.columns:
            day_of_week = pd.to_datetime(self.data['Date'].iloc[idx]).dayofweek
        else:
            day_of_week = idx % 7
        
        return State(
            emission_history=emission_history,
            emission_forecast=emission_forecast,
            fuel_breakdown=fuel_breakdown,
            carbon_price=self.carbon_price,
            credit_balance=self.credit_balance,
            compliance_limit=self.config.COMPLIANCE_LIMIT,
            day_of_week=day_of_week
        )
    
    def step(self, action: Action) -> Tuple[State, float, bool, Dict[str, Any]]:
        """
        Execute action and return next state, reward, done, info.
        """
        # Current state for comparison
        current_emission = self.data['Emission'].iloc[self.current_step]
        fuel_cols = ['Diesel', 'LPG', 'DG1', 'DG2', 'Other']
        current_fuel = self.data[fuel_cols].iloc[self.current_step].values
        
        # Apply fuel adjustments
        adjusted_fuel = current_fuel * (1 + action.fuel_adjustments / 100)
        adjusted_fuel = np.clip(adjusted_fuel, 0, None)  # No negative fuel
        
        # Recalculate emission based on fuel adjustment
        # Emission factors: Diesel=2.68, LPG=1.51, DG1=2.68, DG2=2.68, Other=2.0
        emission_factors = np.array([2.68, 1.51, 2.68, 2.68, 2.0])
        new_emission = (adjusted_fuel * emission_factors).sum() / emission_factors.sum()
        new_emission = max(new_emission, current_emission * 0.5)  # Min 50% of original
        
        emission_delta = new_emission - current_emission
        
        # Execute trading action
        trade_amounts = {
            0: 0,    # HOLD
            1: 5,    # BUY_SMALL
            2: 20,   # BUY_LARGE
            3: -5,   # SELL_SMALL
            4: -20   # SELL_LARGE
        }
        trade_amount = trade_amounts.get(action.trading_action, 0)
        
        trade_cost = abs(trade_amount) * self.carbon_price
        if trade_amount > 0:  # Buying
            self.credit_balance += trade_amount
            self.total_cost += trade_cost
        else:  # Selling
            self.credit_balance += trade_amount  # Negative = reduce balance
            self.total_cost -= trade_cost * 0.9  # 10% transaction fee
        
        self.credit_balance = max(0, self.credit_balance)
        
        # Update totals
        self.total_emissions += new_emission
        
        # Calculate reward
        reward = self._compute_reward(
            emission_delta=emission_delta,
            trade_amount=trade_amount,
            trade_cost=trade_cost,
            new_emission=new_emission,
            action=action
        )
        
        # Track for episode
        self.episode_rewards.append(reward)
        self.episode_emissions.append(new_emission)
        self.episode_costs.append(trade_cost)
        
        # Move to next step
        self.current_step += 1
        
        # Check if done
        done = self.current_step >= self.n_days - self.config.FORECAST_WINDOW
        
        # Carbon price fluctuation
        self.carbon_price *= (0.98 + 0.04 * np.random.rand())
        
        # Get next state
        if not done:
            next_state = self._get_state()
        else:
            next_state = self._get_state()  # Final state
        
        info = {
            'emission_delta': emission_delta,
            'trade_amount': trade_amount,
            'trade_cost': trade_cost,
            'credit_balance': self.credit_balance,
            'total_emissions': self.total_emissions,
            'total_cost': self.total_cost
        }
        
        return next_state, reward, done, info
    
    def _compute_reward(
        self,
        emission_delta: float,
        trade_amount: int,
        trade_cost: float,
        new_emission: float,
        action: Action
    ) -> float:
        """
        Compute multi-objective reward.
        
        Components:
        1. Emission reduction reward
        2. Cost efficiency reward  
        3. Compliance bonus
        4. Credit efficiency bonus
        5. Volatility penalty
        """
        cfg = self.config
        
        # 1. Emission reduction (negative delta = good)
        emission_reward = cfg.REWARD_EMISSION_WEIGHT * (emission_delta / 1000)
        
        # 2. Cost efficiency (lower cost = good)
        cost_reward = cfg.REWARD_COST_WEIGHT * (-trade_cost / 10000)
        
        # 3. Compliance bonus
        yearly_projection = self.total_emissions * 365 / max(self.current_step, 1)
        compliance_reward = 0.0
        if yearly_projection < cfg.COMPLIANCE_LIMIT:
            compliance_reward = cfg.REWARD_COMPLIANCE_WEIGHT
        else:
            compliance_reward = -cfg.REWARD_COMPLIANCE_WEIGHT * (
                yearly_projection / cfg.COMPLIANCE_LIMIT - 1
            )
        
        # 4. Credit efficiency (maintain buffer)
        days_remaining = self.n_days - self.current_step
        projected_credits_needed = (yearly_projection - cfg.COMPLIANCE_LIMIT) / 1000
        optimal_balance = max(0, projected_credits_needed * (1 + cfg.OPTIMAL_CREDIT_BUFFER))
        
        balance_diff = abs(self.credit_balance - optimal_balance)
        credit_reward = cfg.REWARD_CREDIT_EFFICIENCY * max(0, 1 - balance_diff / 50)
        
        # 5. Volatility penalty (penalize extreme actions)
        action_volatility = np.abs(action.fuel_adjustments).mean() / 50
        volatility_penalty = cfg.REWARD_VOLATILITY_PENALTY * action_volatility
        
        # Total reward
        total_reward = (
            emission_reward +
            cost_reward +
            compliance_reward +
            credit_reward +
            volatility_penalty
        )
        
        return total_reward


# ============================================================================
# PPO AGENT
# ============================================================================

class RolloutBuffer:
    """Buffer to store rollout data"""
    
    def __init__(self):
        self.states = []
        self.actions_discrete = []
        self.actions_continuous = []
        self.rewards = []
        self.values = []
        self.log_probs_discrete = []
        self.log_probs_continuous = []
        self.dones = []
    
    def add(
        self,
        state: torch.Tensor,
        action_discrete: int,
        action_continuous: np.ndarray,
        reward: float,
        value: float,
        log_prob_discrete: float,
        log_prob_continuous: float,
        done: bool
    ):
        self.states.append(state)
        self.actions_discrete.append(action_discrete)
        self.actions_continuous.append(action_continuous)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs_discrete.append(log_prob_discrete)
        self.log_probs_continuous.append(log_prob_continuous)
        self.dones.append(done)
    
    def clear(self):
        self.__init__()
    
    def get(self) -> Dict[str, torch.Tensor]:
        """Convert to tensors"""
        return {
            'states': torch.stack(self.states),
            'actions_discrete': torch.LongTensor(self.actions_discrete),
            'actions_continuous': torch.FloatTensor(np.array(self.actions_continuous)),
            'rewards': torch.FloatTensor(self.rewards),
            'values': torch.FloatTensor(self.values),
            'log_probs_discrete': torch.FloatTensor(self.log_probs_discrete),
            'log_probs_continuous': torch.FloatTensor(self.log_probs_continuous),
            'dones': torch.FloatTensor(self.dones)
        }


class ActorCritic(nn.Module):
    """
    Combined Actor-Critic network for PPO.
    
    - Shared feature extractor
    - Discrete policy head (trading actions)
    - Continuous policy head (fuel adjustments)
    - Value head (state value)
    """
    
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        
        # Shared feature extractor
        self.feature_extractor = nn.Sequential(
            nn.Linear(config.STATE_DIM, config.HIDDEN_DIM),
            nn.LayerNorm(config.HIDDEN_DIM),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(config.HIDDEN_DIM, config.HIDDEN_DIM),
            nn.LayerNorm(config.HIDDEN_DIM),
            nn.GELU()
        )
        
        # Discrete action head (categorical)
        self.discrete_head = nn.Sequential(
            nn.Linear(config.HIDDEN_DIM, config.HIDDEN_DIM // 2),
            nn.GELU(),
            nn.Linear(config.HIDDEN_DIM // 2, config.N_DISCRETE_ACTIONS)
        )
        
        # Continuous action head (Gaussian)
        self.continuous_mean = nn.Sequential(
            nn.Linear(config.HIDDEN_DIM, config.HIDDEN_DIM // 2),
            nn.GELU(),
            nn.Linear(config.HIDDEN_DIM // 2, config.N_CONTINUOUS_ACTIONS),
            nn.Tanh()  # Output in [-1, 1], scale to [-50, 50]
        )
        self.continuous_log_std = nn.Parameter(
            torch.zeros(config.N_CONTINUOUS_ACTIONS)
        )
        
        # Value head
        self.value_head = nn.Sequential(
            nn.Linear(config.HIDDEN_DIM, config.HIDDEN_DIM // 2),
            nn.GELU(),
            nn.Linear(config.HIDDEN_DIM // 2, 1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
    
    def forward(
        self,
        state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Returns:
            discrete_logits: Logits for discrete actions
            continuous_mean: Mean of continuous actions
            continuous_std: Std of continuous actions
            value: State value
        """
        features = self.feature_extractor(state)
        
        discrete_logits = self.discrete_head(features)
        continuous_mean = self.continuous_mean(features) * 50  # Scale to [-50, 50]
        continuous_std = torch.exp(self.continuous_log_std).expand_as(continuous_mean)
        value = self.value_head(features)
        
        return discrete_logits, continuous_mean, continuous_std, value
    
    def get_action(
        self,
        state: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[int, np.ndarray, float, float, float]:
        """
        Sample action from policy.
        
        Returns:
            action_discrete: Trading action (0-4)
            action_continuous: Fuel adjustments [-50, 50]
            log_prob_discrete: Log probability of discrete action
            log_prob_continuous: Log probability of continuous action
            value: State value estimate
        """
        with torch.no_grad():
            logits, mean, std, value = self.forward(state.unsqueeze(0))
            
            # Discrete action
            probs = F.softmax(logits, dim=-1)
            if deterministic:
                action_discrete = probs.argmax(dim=-1).item()
            else:
                dist = Categorical(probs)
                action_discrete = dist.sample().item()
            
            log_prob_discrete = dist.log_prob(torch.tensor(action_discrete)).item()
            
            # Continuous action
            if deterministic:
                action_continuous = mean.squeeze(0).cpu().numpy()
            else:
                dist = Normal(mean, std)
                action_continuous = dist.sample().squeeze(0).cpu().numpy()
            
            action_continuous = np.clip(action_continuous, -50, 50)
            log_prob_continuous = Normal(mean, std).log_prob(
                torch.FloatTensor(action_continuous).unsqueeze(0).to(state.device)
            ).sum(dim=-1).item()
            
            return (
                action_discrete,
                action_continuous,
                log_prob_discrete,
                log_prob_continuous,
                value.squeeze().item()
            )
    
    def evaluate_actions(
        self,
        states: torch.Tensor,
        actions_discrete: torch.Tensor,
        actions_continuous: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate actions for PPO update.
        
        Returns:
            log_probs_discrete: Log probabilities of discrete actions
            log_probs_continuous: Log probabilities of continuous actions
            entropy: Policy entropy
            values: State values
        """
        logits, mean, std, values = self.forward(states)
        
        # Discrete
        probs = F.softmax(logits, dim=-1)
        dist_discrete = Categorical(probs)
        log_probs_discrete = dist_discrete.log_prob(actions_discrete)
        entropy_discrete = dist_discrete.entropy()
        
        # Continuous
        dist_continuous = Normal(mean, std)
        log_probs_continuous = dist_continuous.log_prob(actions_continuous).sum(dim=-1)
        entropy_continuous = dist_continuous.entropy().sum(dim=-1)
        
        # Combined entropy
        entropy = entropy_discrete + entropy_continuous
        
        return log_probs_discrete, log_probs_continuous, entropy, values.squeeze(-1)


class PPOAgent:
    """
    Proximal Policy Optimization agent for energy trading decisions.
    """
    
    def __init__(self, config: Config):
        self.config = config
        self.device = config.DEVICE
        
        # Networks
        self.policy = ActorCritic(config).to(self.device)
        self.optimizer = Adam(self.policy.parameters(), lr=config.LEARNING_RATE)
        
        # Rollout buffer
        self.buffer = RolloutBuffer()
        
        # Training stats
        self.episode_rewards = []
        self.episode_lengths = []
        self.training_stats = []
    
    def select_action(
        self,
        state: State,
        deterministic: bool = False
    ) -> Tuple[Action, Dict[str, float]]:
        """Select action given state"""
        state_tensor = state.to_tensor(self.device)
        
        (
            action_discrete,
            action_continuous,
            log_prob_discrete,
            log_prob_continuous,
            value
        ) = self.policy.get_action(state_tensor, deterministic)
        
        action = Action(
            trading_action=action_discrete,
            fuel_adjustments=action_continuous
        )
        
        return action, {
            'state_tensor': state_tensor,
            'log_prob_discrete': log_prob_discrete,
            'log_prob_continuous': log_prob_continuous,
            'value': value
        }
    
    def store_transition(
        self,
        state_tensor: torch.Tensor,
        action: Action,
        reward: float,
        value: float,
        log_prob_discrete: float,
        log_prob_continuous: float,
        done: bool
    ):
        """Store transition in buffer"""
        self.buffer.add(
            state=state_tensor,
            action_discrete=action.trading_action,
            action_continuous=action.fuel_adjustments,
            reward=reward,
            value=value,
            log_prob_discrete=log_prob_discrete,
            log_prob_continuous=log_prob_continuous,
            done=done
        )
    
    def compute_gae(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
        next_value: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Generalized Advantage Estimation.
        
        Returns:
            advantages: GAE advantages
            returns: Discounted returns
        """
        cfg = self.config
        n_steps = len(rewards)
        
        advantages = torch.zeros(n_steps)
        last_gae = 0.0
        
        for t in reversed(range(n_steps)):
            if t == n_steps - 1:
                next_val = next_value
            else:
                next_val = values[t + 1]
            
            next_non_terminal = 1.0 - dones[t]
            delta = rewards[t] + cfg.GAMMA * next_val * next_non_terminal - values[t]
            advantages[t] = last_gae = delta + cfg.GAMMA * cfg.GAE_LAMBDA * next_non_terminal * last_gae
        
        returns = advantages + values
        
        return advantages, returns
    
    def update(self, next_value: float) -> Dict[str, float]:
        """
        Perform PPO update.
        
        Returns:
            Dictionary of loss values
        """
        cfg = self.config
        
        # Get rollout data
        data = self.buffer.get()
        
        # Move to device
        states = data['states'].to(self.device)
        actions_discrete = data['actions_discrete'].to(self.device)
        actions_continuous = data['actions_continuous'].to(self.device)
        old_log_probs_discrete = data['log_probs_discrete'].to(self.device)
        old_log_probs_continuous = data['log_probs_continuous'].to(self.device)
        rewards = data['rewards']
        values = data['values']
        dones = data['dones']
        
        # Compute GAE
        advantages, returns = self.compute_gae(rewards, values, dones, next_value)
        advantages = advantages.to(self.device)
        returns = returns.to(self.device)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # PPO epochs
        n_samples = len(states)
        indices = np.arange(n_samples)
        
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy_loss = 0.0
        n_updates = 0
        
        for _ in range(cfg.N_UPDATE_EPOCHS):
            np.random.shuffle(indices)
            
            for start in range(0, n_samples, cfg.BATCH_SIZE):
                end = start + cfg.BATCH_SIZE
                batch_indices = indices[start:end]
                
                # Get batch
                batch_states = states[batch_indices]
                batch_actions_d = actions_discrete[batch_indices]
                batch_actions_c = actions_continuous[batch_indices]
                batch_old_log_probs_d = old_log_probs_discrete[batch_indices]
                batch_old_log_probs_c = old_log_probs_continuous[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # Evaluate actions
                log_probs_d, log_probs_c, entropy, values = self.policy.evaluate_actions(
                    batch_states, batch_actions_d, batch_actions_c
                )
                
                # Combined log probs
                log_probs = log_probs_d + log_probs_c
                old_log_probs = batch_old_log_probs_d + batch_old_log_probs_c
                
                # Policy loss (clipped surrogate)
                ratio = torch.exp(log_probs - old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - cfg.CLIP_EPSILON, 1 + cfg.CLIP_EPSILON) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                value_loss = F.mse_loss(values, batch_returns)
                
                # Entropy loss (negative because we want to maximize entropy)
                entropy_loss = -entropy.mean()
                
                # Total loss
                loss = (
                    policy_loss +
                    cfg.VALUE_COEF * value_loss +
                    cfg.ENTROPY_COEF * entropy_loss
                )
                
                # Optimize
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.MAX_GRAD_NORM)
                self.optimizer.step()
                
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy_loss += entropy_loss.item()
                n_updates += 1
        
        # Clear buffer
        self.buffer.clear()
        
        return {
            'policy_loss': total_policy_loss / n_updates,
            'value_loss': total_value_loss / n_updates,
            'entropy_loss': total_entropy_loss / n_updates
        }
    
    def save(self, path: Path):
        """Save the agent"""
        torch.save({
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'training_stats': self.training_stats,
            'episode_rewards': self.episode_rewards
        }, path)
        logger.info(f"Agent saved to {path}")
    
    def load(self, path: Path):
        """Load the agent"""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.training_stats = checkpoint.get('training_stats', [])
        self.episode_rewards = checkpoint.get('episode_rewards', [])
        logger.info(f"Agent loaded from {path}")


# ============================================================================
# REWARD MODEL (FOR RLHF)
# ============================================================================

class RewardModel(nn.Module):
    """
    Learned reward model for RLHF.
    Trained on human preference data.
    """
    
    def __init__(self, config: Config):
        super().__init__()
        
        # State + action encoding
        self.state_encoder = nn.Sequential(
            nn.Linear(config.STATE_DIM, config.HIDDEN_DIM),
            nn.LayerNorm(config.HIDDEN_DIM),
            nn.GELU()
        )
        
        self.action_encoder = nn.Sequential(
            nn.Linear(config.N_DISCRETE_ACTIONS + config.N_CONTINUOUS_ACTIONS, config.HIDDEN_DIM // 2),
            nn.GELU()
        )
        
        self.reward_head = nn.Sequential(
            nn.Linear(config.HIDDEN_DIM + config.HIDDEN_DIM // 2, config.HIDDEN_DIM),
            nn.GELU(),
            nn.Linear(config.HIDDEN_DIM, 1)
        )
    
    def forward(
        self,
        state: torch.Tensor,
        action_discrete: torch.Tensor,
        action_continuous: torch.Tensor
    ) -> torch.Tensor:
        """Predict reward for state-action pair"""
        state_features = self.state_encoder(state)
        
        # One-hot encode discrete action
        action_onehot = F.one_hot(action_discrete, num_classes=5).float()
        action_combined = torch.cat([action_onehot, action_continuous / 50], dim=-1)
        action_features = self.action_encoder(action_combined)
        
        combined = torch.cat([state_features, action_features], dim=-1)
        reward = self.reward_head(combined)
        
        return reward.squeeze(-1)


class RLHFTrainer:
    """
    Trainer for RLHF reward model.
    Uses preference comparison data.
    """
    
    def __init__(self, config: Config):
        self.config = config
        self.reward_model = RewardModel(config).to(config.DEVICE)
        self.optimizer = Adam(self.reward_model.parameters(), lr=1e-4)
    
    def train_on_preferences(
        self,
        preferred_trajectories: List[Dict],
        rejected_trajectories: List[Dict],
        n_epochs: int = 10
    ):
        """
        Train reward model on preference pairs using Bradley-Terry model.
        
        Loss: -log(sigmoid(r_preferred - r_rejected))
        """
        for epoch in range(n_epochs):
            total_loss = 0.0
            n_comparisons = min(len(preferred_trajectories), len(rejected_trajectories))
            
            for i in range(n_comparisons):
                pref = preferred_trajectories[i]
                rej = rejected_trajectories[i]
                
                # Get rewards
                r_pref = self.reward_model(
                    pref['state'].to(self.config.DEVICE),
                    pref['action_discrete'].to(self.config.DEVICE),
                    pref['action_continuous'].to(self.config.DEVICE)
                )
                
                r_rej = self.reward_model(
                    rej['state'].to(self.config.DEVICE),
                    rej['action_discrete'].to(self.config.DEVICE),
                    rej['action_continuous'].to(self.config.DEVICE)
                )
                
                # Bradley-Terry loss
                loss = -F.logsigmoid(r_pref - r_rej).mean()
                
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
            
            logger.info(f"RLHF Epoch {epoch+1}/{n_epochs} - Loss: {total_loss/n_comparisons:.4f}")
    
    def save(self, path: Path):
        torch.save(self.reward_model.state_dict(), path)


# ============================================================================
# TRAINING LOOP
# ============================================================================

def train(config: Config, env: EnergyTradingEnv, agent: PPOAgent) -> Dict[str, Any]:
    """
    Main PPO training loop.
    
    Returns:
        Training metrics
    """
    logger.info("Starting PPO training...")
    
    best_reward = float('-inf')
    
    for epoch in range(config.N_EPOCHS):
        # Collect rollouts
        state = env.reset()
        episode_reward = 0.0
        episode_length = 0
        n_steps = 0
        
        while n_steps < config.N_STEPS_PER_EPOCH:
            # Select action
            action, info = agent.select_action(state)
            
            # Step environment
            next_state, reward, done, env_info = env.step(action)
            
            # Store transition
            agent.store_transition(
                state_tensor=info['state_tensor'],
                action=action,
                reward=reward,
                value=info['value'],
                log_prob_discrete=info['log_prob_discrete'],
                log_prob_continuous=info['log_prob_continuous'],
                done=done
            )
            
            episode_reward += reward
            episode_length += 1
            n_steps += 1
            
            if done:
                agent.episode_rewards.append(episode_reward)
                agent.episode_lengths.append(episode_length)
                
                state = env.reset()
                episode_reward = 0.0
                episode_length = 0
            else:
                state = next_state
        
        # Compute next value for GAE
        _, next_info = agent.select_action(state)
        next_value = next_info['value']
        
        # PPO update
        losses = agent.update(next_value)
        agent.training_stats.append(losses)
        
        # Logging
        recent_rewards = agent.episode_rewards[-10:] if agent.episode_rewards else [0]
        avg_reward = np.mean(recent_rewards)
        
        logger.info(
            f"Epoch {epoch+1}/{config.N_EPOCHS} | "
            f"Avg Reward: {avg_reward:.3f} | "
            f"Policy Loss: {losses['policy_loss']:.4f} | "
            f"Value Loss: {losses['value_loss']:.4f} | "
            f"Entropy: {-losses['entropy_loss']:.4f}"
        )
        
        # Save best model
        if avg_reward > best_reward:
            best_reward = avg_reward
            agent.save(config.POLICY_PATH)
            logger.info(f"  ✓ New best model saved! Reward: {best_reward:.3f}")
    
    return {
        'best_reward': float(best_reward),
        'final_avg_reward': float(avg_reward),
        'n_episodes': len(agent.episode_rewards),
        'training_stats': agent.training_stats
    }


def evaluate(config: Config, env: EnergyTradingEnv, agent: PPOAgent, n_episodes: int = 10) -> Dict[str, float]:
    """
    Evaluate trained agent.
    
    Returns:
        Evaluation metrics
    """
    logger.info("Evaluating agent...")
    
    total_rewards = []
    total_emissions = []
    total_costs = []
    actions_taken = {i: 0 for i in range(5)}
    
    for ep in range(n_episodes):
        state = env.reset()
        episode_reward = 0.0
        done = False
        
        while not done:
            action, _ = agent.select_action(state, deterministic=True)
            next_state, reward, done, info = env.step(action)
            
            episode_reward += reward
            actions_taken[action.trading_action] += 1
            state = next_state
        
        total_rewards.append(episode_reward)
        total_emissions.append(env.total_emissions)
        total_costs.append(env.total_cost)
    
    metrics = {
        'mean_reward': float(np.mean(total_rewards)),
        'std_reward': float(np.std(total_rewards)),
        'mean_emissions': float(np.mean(total_emissions)),
        'mean_cost': float(np.mean(total_costs)),
        'action_distribution': {
            'HOLD': actions_taken[0],
            'BUY_SMALL': actions_taken[1],
            'BUY_LARGE': actions_taken[2],
            'SELL_SMALL': actions_taken[3],
            'SELL_LARGE': actions_taken[4]
        }
    }
    
    logger.info(f"Evaluation Results:")
    logger.info(f"  Mean Reward: {metrics['mean_reward']:.3f} ± {metrics['std_reward']:.3f}")
    logger.info(f"  Mean Emissions: {metrics['mean_emissions']:.0f} kg")
    logger.info(f"  Mean Cost: ₹{metrics['mean_cost']:.0f}")
    logger.info(f"  Actions: {metrics['action_distribution']}")
    
    return metrics


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main training pipeline"""
    logger.info("=" * 60)
    logger.info("DECISION & OPTIMIZATION MODEL (PPO) - TRAINING PIPELINE")
    logger.info("=" * 60)
    
    # Set seeds
    config = Config()
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    random.seed(config.SEED)
    
    config.MODEL_DIR.mkdir(exist_ok=True)
    
    logger.info(f"Device: {config.DEVICE}")
    logger.info(f"State dimension: {config.STATE_DIM}")
    logger.info(f"Discrete actions: {config.N_DISCRETE_ACTIONS}")
    logger.info(f"Continuous actions: {config.N_CONTINUOUS_ACTIONS}")
    
    # Load data
    data_path = "synthetic_5year_energy_dataset.csv"
    if not os.path.exists(data_path):
        data_path = "uploads/uploaded.csv"
    
    if not os.path.exists(data_path):
        logger.error(f"Data file not found at {data_path}")
        return
    
    logger.info(f"Loading data from {data_path}")
    df = pd.read_csv(data_path)
    
    # Prepare data
    for col in df.columns:
        if 'date' in col.lower():
            df['Date'] = pd.to_datetime(df[col])
            break
    
    for col in df.columns:
        if any(k in col.lower() for k in ['emission', 'co2', 'value']):
            df['Emission'] = pd.to_numeric(df[col], errors='coerce').fillna(0)
            break
    
    # Aggregate daily
    df_daily = df.groupby(df['Date'].dt.date).agg({'Emission': 'sum'}).reset_index()
    df_daily.columns = ['Date', 'Emission']
    df_daily['Date'] = pd.to_datetime(df_daily['Date'])
    
    logger.info(f"Data loaded: {len(df_daily)} daily records")
    
    # Split data
    n = len(df_daily)
    train_end = int(n * 0.8)
    
    train_data = df_daily.iloc[:train_end]
    test_data = df_daily.iloc[train_end:]
    
    logger.info(f"Train: {len(train_data)}, Test: {len(test_data)}")
    
    # Create environment and agent
    env = EnergyTradingEnv(train_data, config, training=True)
    agent = PPOAgent(config)
    
    # Count parameters
    n_params = sum(p.numel() for p in agent.policy.parameters())
    logger.info(f"Policy parameters: {n_params:,}")
    
    # Train
    train_metrics = train(config, env, agent)
    
    # Evaluate
    logger.info("\n" + "=" * 50)
    logger.info("Evaluating on test set...")
    test_env = EnergyTradingEnv(test_data, config, training=False)
    
    # Load best model
    agent.load(config.POLICY_PATH)
    
    eval_metrics = evaluate(config, test_env, agent, n_episodes=10)
    
    # Save final metrics
    final_metrics = {
        **train_metrics,
        **eval_metrics,
        'timestamp': datetime.now().isoformat()
    }
    
    with open(config.METRICS_PATH, 'w') as f:
        json.dump(final_metrics, f, indent=2, default=str)
    
    logger.info(f"\nMetrics saved to {config.METRICS_PATH}")
    
    # Plot training curve
    if agent.episode_rewards:
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(agent.episode_rewards)
        plt.xlabel('Episode')
        plt.ylabel('Total Reward')
        plt.title('Training Reward Curve')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        policy_losses = [s['policy_loss'] for s in agent.training_stats]
        value_losses = [s['value_loss'] for s in agent.training_stats]
        plt.plot(policy_losses, label='Policy Loss')
        plt.plot(value_losses, label='Value Loss')
        plt.xlabel('Update')
        plt.ylabel('Loss')
        plt.title('Training Losses')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(config.MODEL_DIR / 'rl_training_curves.png', dpi=150)
        logger.info(f"Training curves saved to {config.MODEL_DIR / 'rl_training_curves.png'}")
    
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)
    
    return final_metrics


if __name__ == "__main__":
    main()
