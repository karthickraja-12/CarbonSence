"""
conformal.py - Split Conformal Prediction for Calibrated Uncertainty
====================================================================

Implements distribution-free prediction intervals with finite-sample
coverage guarantees (Vovk et al., 2005; Lei et al., 2018).

Given a point forecaster f(x), conformal prediction produces intervals
[f(x) - q, f(x) + q] that satisfy:

    P(Y ∈ [f(X) - q, f(X) + q]) ≥ 1 - α

for ANY data distribution, using only exchangeability of calibration
residuals. No parametric assumptions required.

Usage in CARBONSENSE:
    - Calibrate on historical forecast residuals (actual - predicted)
    - Produce conformalized prediction bands for the 30-day forecast
    - Display guaranteed coverage level on the dashboard

Reference:
    Vovk, Gammerman, Shafer. "Algorithmic Learning in a Random World" (2005)
    Romano, Patterson, Candès. "Conformalized Quantile Regression" (2019)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class SplitConformalPredictor:
    """
    Split Conformal Prediction for time series forecasting.
    
    Computes nonconformity scores on a calibration set, then uses
    the empirical quantile of these scores to construct prediction
    intervals with guaranteed coverage.
    
    Coverage guarantee (Theorem):
        For n calibration points and significance level α,
        P(Y_{n+1} ∈ C(X_{n+1})) ≥ 1 - α
        where C(x) = [f(x) - q̂, f(x) + q̂]
        and q̂ = Quantile(|r_1|,...,|r_n|; ⌈(1-α)(n+1)⌉/n)
    """
    
    def __init__(self, alpha: float = 0.10):
        """
        Args:
            alpha: Significance level. Default 0.10 gives 90% coverage.
                   Lower alpha = wider intervals = higher coverage.
        """
        self.alpha = alpha
        self.conformal_quantile = None
        self.calibration_scores = None
        self.n_calibration = 0
        self.empirical_coverage = None
        self.is_calibrated = False
        
        # Diagnostics
        self.diagnostics = {}
    
    def calibrate(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """
        Calibrate conformal predictor using held-out calibration data.
        
        Computes nonconformity scores (absolute residuals) and finds
        the conformal quantile that guarantees 1-α coverage.
        
        Args:
            y_true: Actual emission values [n_samples]
            y_pred: Predicted emission values [n_samples]
            
        Returns:
            Dictionary with calibration diagnostics
        """
        y_true = np.asarray(y_true, dtype=np.float64)
        y_pred = np.asarray(y_pred, dtype=np.float64)
        
        assert len(y_true) == len(y_pred), "Arrays must have same length"
        assert len(y_true) >= 5, f"Need ≥5 calibration points, got {len(y_true)}"
        
        # Step 1: Compute nonconformity scores (absolute residuals)
        self.calibration_scores = np.abs(y_true - y_pred)
        self.n_calibration = len(self.calibration_scores)
        
        # Step 2: Compute conformal quantile with finite-sample correction
        # This is the key formula from Vovk et al. (2005):
        # q_level = ⌈(1-α)(n+1)⌉ / n
        # This correction ensures EXACT coverage ≥ 1-α
        q_level = np.ceil((1 - self.alpha) * (self.n_calibration + 1)) / self.n_calibration
        q_level = min(q_level, 1.0)  # Cap at 1.0
        
        self.conformal_quantile = float(np.quantile(self.calibration_scores, q_level))
        
        # Step 3: Verify empirical coverage on calibration set
        lower = y_pred - self.conformal_quantile
        upper = y_pred + self.conformal_quantile
        covered = np.sum((y_true >= lower) & (y_true <= upper))
        self.empirical_coverage = float(covered / self.n_calibration)
        
        self.is_calibrated = True
        
        # Diagnostics for transparency
        self.diagnostics = {
            "n_calibration": self.n_calibration,
            "alpha": self.alpha,
            "target_coverage": round(1 - self.alpha, 4),
            "empirical_coverage": round(self.empirical_coverage, 4),
            "conformal_radius": round(self.conformal_quantile, 2),
            "q_level_used": round(q_level, 4),
            "mean_absolute_residual": round(float(np.mean(self.calibration_scores)), 2),
            "median_absolute_residual": round(float(np.median(self.calibration_scores)), 2),
            "max_absolute_residual": round(float(np.max(self.calibration_scores)), 2),
            "coverage_guarantee": f"P(Y ∈ [{chr(0x0177)}-q, {chr(0x0177)}+q]) ≥ {1-self.alpha:.0%}"
        }
        
        logger.info(f"Conformal calibration complete: "
                    f"radius={self.conformal_quantile:.2f}, "
                    f"coverage={self.empirical_coverage:.1%} "
                    f"(target ≥{1-self.alpha:.0%}), "
                    f"n={self.n_calibration}")
        
        return self.diagnostics
    
    def predict(self, y_pred: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Produce conformalized prediction intervals.
        
        Args:
            y_pred: Point predictions [n_forecast]
            
        Returns:
            Dictionary with:
                - 'mean': Original point predictions
                - 'lower': Lower bound (guaranteed)
                - 'upper': Upper bound (guaranteed)
                - 'radius': Conformal radius (constant)
        """
        if not self.is_calibrated:
            raise RuntimeError("Must call calibrate() before predict()")
        
        y_pred = np.asarray(y_pred, dtype=np.float64)
        
        lower = y_pred - self.conformal_quantile
        upper = y_pred + self.conformal_quantile
        
        # Emission can't be negative
        lower = np.maximum(lower, 0.0)
        
        return {
            'mean': y_pred,
            'lower': lower,
            'upper': upper,
            'radius': self.conformal_quantile
        }
    
    def get_summary(self) -> Dict:
        """Return a summary suitable for UI display."""
        if not self.is_calibrated:
            return {"calibrated": False}
        
        return {
            "calibrated": True,
            "coverage_level": f"{(1 - self.alpha) * 100:.0f}%",
            "coverage_numeric": round((1 - self.alpha) * 100, 0),
            "conformal_radius": round(self.conformal_quantile, 2),
            "empirical_coverage": f"{self.empirical_coverage * 100:.1f}%",
            "n_calibration": self.n_calibration,
            "method": "Split Conformal Prediction",
            "guarantee": "Distribution-Free",
            "reference": "Vovk et al. (2005)"
        }


def calibrate_from_timeseries(ts_data: np.ndarray, 
                                forecast_func,
                                cal_ratio: float = 0.3,
                                alpha: float = 0.10) -> SplitConformalPredictor:
    """
    Convenience function: calibrate conformal predictor from a time series.
    
    Uses the last `cal_ratio` fraction of the data as calibration set.
    For each calibration point, uses the preceding data to make a 
    1-step-ahead prediction, then measures the residual.
    
    Args:
        ts_data: Full time series of emission values
        forecast_func: Function that takes (history_array) -> predicted_value
        cal_ratio: Fraction of data to use for calibration
        alpha: Significance level
        
    Returns:
        Calibrated SplitConformalPredictor
    """
    n = len(ts_data)
    cal_start = int(n * (1 - cal_ratio))
    
    y_true_cal = []
    y_pred_cal = []
    
    for i in range(cal_start, n):
        history = ts_data[:i]
        if len(history) < 14:
            continue
        # Simple 1-step forecast using the same logic as simple_forecast
        recent = history[-14:]
        pred = np.mean(recent)
        y_pred_cal.append(pred)
        y_true_cal.append(ts_data[i])
    
    predictor = SplitConformalPredictor(alpha=alpha)
    predictor.calibrate(np.array(y_true_cal), np.array(y_pred_cal))
    
    return predictor
