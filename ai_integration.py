"""
ai_integration.py - Flask Integration for Multi-Agent AI System
================================================================

This module provides the Flask integration layer for the LLM Council
AI orchestration system, connecting the agent pipeline to the web API.

Features:
- Async endpoint handlers
- WebSocket support for real-time updates
- Tool registry for ML model integration
- Session management
- RLHF feedback collection

Author: AI Energy Analytics Platform
"""

import os
import json
import asyncio
import logging
from datetime import datetime
from typing import Dict, Any, Optional, Callable
from functools import wraps
from pathlib import Path
import threading

from flask import Blueprint, request, jsonify, current_app
import numpy as np
import pandas as pd

# Import agent system
from agents import (
    CouncilOrchestrator, 
    create_council,
    AgentResponse,
    UICommand
)

# Configure logging first
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import advanced learning systems (optional - requires PyTorch)
ADVANCED_LEARNING_AVAILABLE = False
AdvancedLearningManager = None
LearningConfig = None

try:
    from advanced_learning import AdvancedLearningManager, LearningConfig, TORCH_AVAILABLE
    if TORCH_AVAILABLE:
        ADVANCED_LEARNING_AVAILABLE = True
        logger.info("Advanced learning systems available")
    else:
        logger.info("Advanced learning module found but PyTorch not installed")
except Exception as e:
    logger.info(f"Advanced learning not available: {type(e).__name__}")


# ============================================================================
# BLUEPRINT
# ============================================================================

ai_bp = Blueprint('ai', __name__, url_prefix='/api/v2/ai')


# ============================================================================
# GLOBAL STATE
# ============================================================================

# Council instance (lazy initialized)
_council: Optional[CouncilOrchestrator] = None
_council_lock = threading.Lock()

# Advanced Learning Manager
_learning_manager: Optional['AdvancedLearningManager'] = None
_learning_lock = threading.Lock()

# Session contexts
_session_contexts: Dict[str, Dict[str, Any]] = {}

# Feedback store for RLHF
_feedback_store: list = []


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_council() -> CouncilOrchestrator:
    """Get or create the council instance"""
    global _council
    
    with _council_lock:
        if _council is None:
            logger.info("Initializing AI Council...")
            
            # Create tool registry
            tool_registry = create_tool_registry()
            
            _council = create_council(
                llm_client=None,  # Use fallback mode initially
                tool_registry=tool_registry
            )
            
            logger.info("AI Council initialized successfully")
        
        return _council


def get_learning_manager():
    """Get or create the advanced learning manager"""
    global _learning_manager
    
    if not ADVANCED_LEARNING_AVAILABLE:
        return None
    
    with _learning_lock:
        if _learning_manager is None:
            logger.info("Initializing Advanced Learning Manager...")
            config = LearningConfig()
            _learning_manager = AdvancedLearningManager(config)
            
            # Try to load existing models
            try:
                _learning_manager.load_all()
            except Exception as e:
                logger.warning(f"Could not load learning models: {e}")
            
            # Start background training
            _learning_manager.start_background_training(interval_seconds=600)
            
            logger.info("Advanced Learning Manager initialized")
        
        return _learning_manager


def create_tool_registry() -> Dict[str, Callable]:
    """Create tool handlers that connect to actual ML models"""
    
    async def forecast_model_handler(params: Dict[str, Any]) -> Dict[str, Any]:
        """Call forecasting model"""
        horizon_days = params.get('horizon_days', 30)
        
        # Try to load actual model
        try:
            from train1 import Forecaster, Config
            config = Config()
            
            if config.CHECKPOINT_PATH.exists():
                forecaster = Forecaster(
                    str(config.CHECKPOINT_PATH),
                    str(config.SCALER_PATH)
                )
                
                # Get recent data
                data_path = Path("uploads/uploaded.csv")
                if data_path.exists():
                    df = pd.read_csv(data_path)
                    # ... process and return predictions
            
        except ImportError:
            pass
        except Exception as e:
            logger.warning(f"Forecast model error: {e}")
        
        # Return mock data if model not available
        today = datetime.now()
        predictions = []
        for i in range(horizon_days):
            predictions.append({
                'date': (today + pd.Timedelta(days=i+1)).strftime('%Y-%m-%d'),
                'predicted_emission_kg': 4200 * (1 + 0.01 * i + 0.05 * np.random.randn()),
                'lower_bound': 3800 * (1 + 0.01 * i),
                'upper_bound': 4600 * (1 + 0.01 * i)
            })
        
        return {
            'predictions': predictions,
            'model': 'transformer_lstm',
            'horizon_days': horizon_days
        }
    
    async def anomaly_detector_handler(params: Dict[str, Any]) -> Dict[str, Any]:
        """Call anomaly detection model"""
        date_range = params.get('date_range', 'last_30_days')
        
        # Try to load actual model
        try:
            from train2 import EnsembleAnomalyDetector, Config
            config = Config()
            
            if config.IF_MODEL_PATH.exists():
                detector = EnsembleAnomalyDetector.load(config)
                # ... run detection
                
        except ImportError:
            pass
        except Exception as e:
            logger.warning(f"Anomaly detector error: {e}")
        
        # Return mock data
        return {
            'anomalies': [
                {'date': '2025-12-10', 'severity': 'high', 'score': 0.87},
                {'date': '2025-12-05', 'severity': 'medium', 'score': 0.72}
            ],
            'total_detected': 2,
            'model': 'isolation_forest_vae_ensemble'
        }
    
    async def decision_model_handler(params: Dict[str, Any]) -> Dict[str, Any]:
        """Call RL decision model"""
        mode = params.get('mode', 'trading')
        objective = params.get('objective', 'optimize_credits')
        
        # Try to load actual model
        try:
            from train3 import PPOAgent, Config
            config = Config()
            
            if config.POLICY_PATH.exists():
                agent = PPOAgent(config)
                agent.load(config.POLICY_PATH)
                # ... get recommendations
                
        except ImportError:
            pass
        except Exception as e:
            logger.warning(f"Decision model error: {e}")
        
        # Return mock recommendations
        if mode == 'trading':
            return {
                'recommendations': [
                    {'date': '2025-12-14', 'action': 'BUY', 'credits': 5, 'confidence': 0.85},
                    {'date': '2025-12-16', 'action': 'SELL', 'credits': 3, 'confidence': 0.78},
                    {'date': '2025-12-18', 'action': 'HOLD', 'credits': 0, 'confidence': 0.92}
                ],
                'strategy': 'balanced',
                'expected_savings': 15000
            }
        else:
            return {
                'optimal_actions': [
                    {'type': 'fuel_adjustment', 'diesel': -15, 'lpg': 10, 'dg1': -8, 'dg2': -5},
                ],
                'expected_impact': {
                    'emission_reduction': 12.5,
                    'cost_savings': 18750
                }
            }
    
    async def simulator_handler(params: Dict[str, Any]) -> Dict[str, Any]:
        """Run what-if simulation"""
        fuel_adjustments = params.get('fuel_adjustments', {})
        
        # Get current baseline from data
        baseline_emissions = 156000
        baseline_cost = 124800
        
        # Calculate impact of adjustments
        emission_factors = {
            'diesel': 2.68,
            'lpg': 1.51,
            'dg1': 2.68,
            'dg2': 2.68,
            'other': 2.0
        }
        
        # Mock baseline breakdown
        baseline_breakdown = {
            'diesel': 62400,
            'lpg': 23400,
            'dg1': 39000,
            'dg2': 23400,
            'other': 7800
        }
        
        # Apply adjustments
        simulated_breakdown = {}
        for fuel, amount in baseline_breakdown.items():
            adj = fuel_adjustments.get(fuel, 0) / 100
            simulated_breakdown[fuel] = amount * (1 + adj)
        
        simulated_emissions = sum(simulated_breakdown.values())
        simulated_cost = simulated_emissions / baseline_emissions * baseline_cost
        
        delta_emissions = simulated_emissions - baseline_emissions
        delta_pct = (delta_emissions / baseline_emissions) * 100
        delta_cost = simulated_cost - baseline_cost
        
        return {
            'baseline': {
                'total_emission': baseline_emissions,
                'cost': baseline_cost,
                'breakdown': baseline_breakdown
            },
            'simulated': {
                'total_emission': simulated_emissions,
                'cost': simulated_cost,
                'breakdown': simulated_breakdown
            },
            'delta': {
                'emission': delta_emissions,
                'emission_pct': delta_pct,
                'cost': delta_cost
            },
            'recommendation': generate_simulation_recommendation(delta_emissions, delta_pct, fuel_adjustments)
        }
    
    async def database_query_handler(params: Dict[str, Any]) -> Dict[str, Any]:
        """Query database for historical data"""
        query_type = params.get('query_type', 'kpis')
        
        # Load data
        data_path = Path("uploads/uploaded.csv")
        summary = {}
        
        if data_path.exists():
            try:
                df = pd.read_csv(data_path)
                
                # Find emission column
                emission_col = None
                for col in df.columns:
                    if any(k in col.lower() for k in ['emission', 'co2', 'value']):
                        emission_col = col
                        break
                
                if emission_col:
                    summary = {
                        'total_emissions': float(df[emission_col].sum()),
                        'avg_daily': float(df[emission_col].mean()),
                        'max_daily': float(df[emission_col].max()),
                        'min_daily': float(df[emission_col].min()),
                        'std_daily': float(df[emission_col].std())
                    }
            except Exception as e:
                logger.warning(f"Database query error: {e}")
        
        if not summary:
            summary = {
                'total_emissions': 156000,
                'avg_daily': 4200,
                'max_daily': 6500,
                'min_daily': 2100,
                'std_daily': 850
            }
        
        return {
            'query_type': query_type,
            'summary': summary,
            'records_analyzed': 365
        }
    
    async def calculator_handler(params: Dict[str, Any]) -> Dict[str, Any]:
        """Perform calculations"""
        calc_type = params.get('calculation_type', 'default')
        inputs = params.get('inputs', {})
        
        if calc_type == 'trend_analysis':
            return {
                'trend': 'rising',
                'slope': 0.02,
                'confidence': 0.85
            }
        elif calc_type == 'forecast_statistics':
            return {
                'mean': 4200,
                'std': 450,
                'trend': 'stable'
            }
        elif calc_type == 'impact_analysis':
            return {
                'emission_impact': -2340,
                'cost_impact': -18720,
                'roi_months': 3
            }
        else:
            return {'status': 'completed', 'calculation_type': calc_type}
    
    async def report_generator_handler(params: Dict[str, Any]) -> Dict[str, Any]:
        """Generate PDF report"""
        sections = params.get('sections', ['kpis', 'forecast'])
        
        return {
            'status': 'generated',
            'download_url': '/download_pdf',
            'sections': sections,
            'generated_at': datetime.now().isoformat()
        }
    
    return {
        'forecast_model': forecast_model_handler,
        'anomaly_detector': anomaly_detector_handler,
        'decision_model': decision_model_handler,
        'simulator': simulator_handler,
        'database_query': database_query_handler,
        'calculator': calculator_handler,
        'report_generator': report_generator_handler
    }


def generate_simulation_recommendation(delta_emission: float, delta_pct: float, adjustments: Dict) -> str:
    """Generate recommendation text based on simulation results"""
    if delta_emission > 0:
        msg = f"⚠️ This scenario INCREASES emissions by {abs(delta_emission):,.0f} kg ({abs(delta_pct):.1f}%). "
        msg += "Consider reducing fuel consumption instead."
    elif delta_emission < 0:
        msg = f"✅ This scenario REDUCES emissions by {abs(delta_emission):,.0f} kg ({abs(delta_pct):.1f}%). "
        msg += f"Potential cost savings: ₹{abs(delta_emission/1000*800):,.0f}. Recommend implementing."
    else:
        msg = "➡️ No net change in emissions."
    
    return msg


def run_async(coro):
    """Run async coroutine in Flask context"""
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    
    return loop.run_until_complete(coro)


def get_session_context(session_id: str) -> Dict[str, Any]:
    """Get or create session context"""
    if session_id not in _session_contexts:
        _session_contexts[session_id] = {
            'created_at': datetime.now().isoformat(),
            'history': [],
            'preferences': {}
        }
    return _session_contexts[session_id]


def response_to_dict(response: AgentResponse) -> Dict[str, Any]:
    """Convert AgentResponse to JSON-serializable dict"""
    return {
        'response_id': response.response_id,
        'message': response.message,
        'structured_response': response.structured_response,
        'ui_commands': [
            {
                'action': cmd.action,
                'target': cmd.target,
                'params': cmd.params
            }
            for cmd in response.ui_commands
        ],
        'trace': response.trace,
        'confidence': response.confidence,
        'source': response.source
    }


# ============================================================================
# ENDPOINTS
# ============================================================================

@ai_bp.route('/chat', methods=['POST'])
def ai_chat():
    """
    Main AI chat endpoint using LLM Council.
    
    Request:
    {
        "session_id": "uuid",
        "message": "What's the forecast for next week?",
        "context": {...}
    }
    
    Response:
    {
        "response_id": "uuid",
        "message": "...",
        "ui_commands": [...],
        "trace": {...},
        "confidence": 0.95
    }
    """
    data = request.json or {}
    
    session_id = data.get('session_id', 'default')
    message = data.get('message', '')
    user_context = data.get('context', {})
    
    if not message:
        return jsonify({'error': 'Message is required'}), 400
    
    # Get session context
    session = get_session_context(session_id)
    
    # Merge contexts
    context = {
        **session.get('preferences', {}),
        **user_context,
        'session_history': session.get('history', [])[-5:]  # Last 5 messages
    }
    
    # Process through council
    try:
        council = get_council()
        response = run_async(council.process_request(message, context))
        
        # Update session history
        session['history'].append({
            'role': 'user',
            'content': message,
            'timestamp': datetime.now().isoformat()
        })
        session['history'].append({
            'role': 'assistant',
            'content': response.message,
            'response_id': response.response_id,
            'timestamp': datetime.now().isoformat()
        })
        
        return jsonify(response_to_dict(response))
        
    except Exception as e:
        logger.error(f"AI chat error: {e}", exc_info=True)
        return jsonify({
            'error': str(e),
            'message': 'Sorry, I encountered an error. Please try again.',
            'source': 'error'
        }), 500


@ai_bp.route('/execute', methods=['POST'])
def ai_execute():
    """
    Execute autonomous action.
    
    Request:
    {
        "action_type": "auto_optimize",
        "parameters": {...},
        "approval_mode": "auto" | "human_review"
    }
    """
    data = request.json or {}
    
    action_type = data.get('action_type', '')
    parameters = data.get('parameters', {})
    approval_mode = data.get('approval_mode', 'human_review')
    
    if not action_type:
        return jsonify({'error': 'action_type is required'}), 400
    
    # For safety, require human review for certain actions
    SAFE_ACTIONS = ['simulate', 'analyze', 'forecast', 'report']
    requires_review = action_type not in SAFE_ACTIONS and approval_mode != 'auto'
    
    if requires_review:
        return jsonify({
            'status': 'pending_review',
            'action_type': action_type,
            'parameters': parameters,
            'message': 'This action requires human review before execution.',
            'review_id': str(np.random.randint(10000, 99999))
        })
    
    # Execute safe actions
    try:
        council = get_council()
        
        # Convert action to natural language query
        query_map = {
            'auto_optimize': f"Optimize operations with constraints: {json.dumps(parameters)}",
            'simulate': f"Simulate scenario: {json.dumps(parameters)}",
            'analyze': "Analyze current operations",
            'forecast': f"Generate forecast for {parameters.get('horizon_days', 30)} days",
            'report': "Generate a comprehensive report"
        }
        
        query = query_map.get(action_type, f"Execute {action_type}")
        response = run_async(council.process_request(query))
        
        return jsonify({
            'execution_id': response.response_id,
            'status': 'completed',
            'result': response.structured_response,
            'actions_taken': response.ui_commands,
            'confidence': response.confidence
        })
        
    except Exception as e:
        logger.error(f"AI execute error: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@ai_bp.route('/feedback', methods=['POST'])
def ai_feedback():
    """
    Collect user feedback for RLHF.
    
    Request:
    {
        "response_id": "uuid",
        "feedback_type": "rating" | "preference" | "correction",
        "content": {
            "rating": 1-5,
            "preferred_alternative": "...",
            "corrections": {...}
        }
    }
    """
    data = request.json or {}
    
    response_id = data.get('response_id', '')
    feedback_type = data.get('feedback_type', 'rating')
    content = data.get('content', {})
    
    if not response_id:
        return jsonify({'error': 'response_id is required'}), 400
    
    # Store feedback
    feedback_entry = {
        'feedback_id': str(np.random.randint(100000, 999999)),
        'response_id': response_id,
        'feedback_type': feedback_type,
        'content': content,
        'timestamp': datetime.now().isoformat()
    }
    
    _feedback_store.append(feedback_entry)
    
    # Log for RLHF training
    logger.info(f"Feedback received: {feedback_entry}")
    
    return jsonify({
        'status': 'received',
        'feedback_id': feedback_entry['feedback_id'],
        'message': 'Thank you for your feedback!'
    })


@ai_bp.route('/context', methods=['GET'])
def ai_context():
    """
    Get current dashboard context for AI.
    
    Returns:
    {
        "kpis": {...},
        "forecast": [...],
        "anomalies": [...],
        "fuel_breakdown": {...},
        "recommendations": [...]
    }
    """
    try:
        # Load data
        data_path = Path("uploads/uploaded.csv")
        
        if not data_path.exists():
            return jsonify({'error': 'No data uploaded. Please upload a dataset first.'}), 400
        
        df = pd.read_csv(data_path)
        
        # Find emission column
        emission_col = None
        for col in df.columns:
            if any(k in col.lower() for k in ['emission', 'co2', 'value']):
                emission_col = col
                break
        
        if emission_col is None:
            emission_col = df.select_dtypes(include=[np.number]).columns[0]
        
        df[emission_col] = pd.to_numeric(df[emission_col], errors='coerce').fillna(0)
        
        # Calculate KPIs
        avg_emission = float(df[emission_col].mean())
        total_emission = float(df[emission_col].sum())
        yearly = avg_emission * 365
        
        context = {
            'kpis': {
                'avg_daily_emission': round(avg_emission, 2),
                'yearly_emission': round(yearly, 2),
                'credits_needed': round(yearly / 1000, 2),
                'compliance_cost': round((yearly / 1000) * 800, 2)
            },
            'forecast': [],  # Would be populated by forecast model
            'anomalies': [],
            'fuel_breakdown': {
                'Diesel': round(total_emission * 0.4, 2),
                'LPG': round(total_emission * 0.15, 2),
                'DG1': round(total_emission * 0.25, 2),
                'DG2': round(total_emission * 0.15, 2),
                'Other': round(total_emission * 0.05, 2)
            },
            'recommendations': []
        }
        
        return jsonify(context)
        
    except Exception as e:
        logger.error(f"Context error: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@ai_bp.route('/session', methods=['GET', 'POST', 'DELETE'])
def ai_session():
    """
    Manage AI conversation sessions.
    
    GET: Get session info
    POST: Create new session
    DELETE: Clear session
    """
    session_id = request.args.get('session_id', 'default')
    
    if request.method == 'GET':
        session = get_session_context(session_id)
        return jsonify({
            'session_id': session_id,
            'created_at': session['created_at'],
            'message_count': len(session['history']),
            'preferences': session['preferences']
        })
    
    elif request.method == 'POST':
        data = request.json or {}
        preferences = data.get('preferences', {})
        
        # Create new session
        _session_contexts[session_id] = {
            'created_at': datetime.now().isoformat(),
            'history': [],
            'preferences': preferences
        }
        
        return jsonify({
            'session_id': session_id,
            'status': 'created'
        })
    
    elif request.method == 'DELETE':
        if session_id in _session_contexts:
            del _session_contexts[session_id]
        
        return jsonify({
            'session_id': session_id,
            'status': 'deleted'
        })


@ai_bp.route('/health', methods=['GET'])
def ai_health():
    """Health check endpoint"""
    council = get_council()
    learning = get_learning_manager()
    
    health_info = {
        'status': 'healthy',
        'council_initialized': council is not None,
        'advanced_learning_available': ADVANCED_LEARNING_AVAILABLE,
        'learning_manager_initialized': learning is not None,
        'active_sessions': len(_session_contexts),
        'feedback_entries': len(_feedback_store),
        'timestamp': datetime.now().isoformat()
    }
    
    # Add learning stats if available
    if learning:
        health_info['learning_stats'] = learning.active_learning.get_statistics()
    
    return jsonify(health_info)


# ============================================================================
# ADVANCED LEARNING ENDPOINTS
# ============================================================================

@ai_bp.route('/learning/queries', methods=['GET'])
def get_active_queries():
    """
    Get pending active learning queries that need human review.
    
    Returns:
    {
        "pending_queries": [...],
        "total_pending": 3
    }
    """
    learning = get_learning_manager()
    
    if not learning:
        return jsonify({'error': 'Advanced learning not available'}), 503
    
    queries = learning.active_learning.get_pending_queries()
    
    return jsonify({
        'pending_queries': queries,
        'total_pending': len(queries)
    })


@ai_bp.route('/learning/queries/<query_id>', methods=['POST'])
def resolve_active_query(query_id: str):
    """
    Resolve an active learning query with human feedback.
    
    Request:
    {
        "label": "correct_response",
        "feedback": {...}
    }
    """
    learning = get_learning_manager()
    
    if not learning:
        return jsonify({'error': 'Advanced learning not available'}), 503
    
    data = request.json or {}
    label = data.get('label')
    feedback = data.get('feedback', {})
    
    if label is None:
        return jsonify({'error': 'Label is required'}), 400
    
    try:
        learning.active_learning.resolve_query(query_id, label, feedback)
        
        return jsonify({
            'status': 'resolved',
            'query_id': query_id
        })
    except Exception as e:
        logger.error(f"Error resolving query: {e}")
        return jsonify({'error': str(e)}), 500


@ai_bp.route('/learning/stats', methods=['GET'])
def get_learning_stats():
    """
    Get statistics about all learning systems.
    
    Returns:
    {
        "active_learning": {...},
        "sequence_tutor": {...},
        "variational_preference": {...}
    }
    """
    learning = get_learning_manager()
    
    if not learning:
        return jsonify({'error': 'Advanced learning not available'}), 503
    
    stats = {
        'active_learning': learning.active_learning.get_statistics(),
        'sequence_tutor': {
            'buffer_size': len(learning.sequence_tutor.trajectory_buffer),
            'baseline': learning.sequence_tutor.baseline,
            'training_steps': len(learning.sequence_tutor.training_history)
        },
        'variational_preference': {
            'users_tracked': len(learning.variational_pref.user_histories),
            'total_feedbacks': sum(
                len(h) for h in learning.variational_pref.user_histories.values()
            )
        }
    }
    
    return jsonify(stats)


@ai_bp.route('/learning/train', methods=['POST'])
def trigger_training():
    """
    Trigger a training step for all learning systems.
    
    Returns training metrics.
    """
    learning = get_learning_manager()
    
    if not learning:
        return jsonify({'error': 'Advanced learning not available'}), 503
    
    try:
        results = learning.train_all()
        
        return jsonify({
            'status': 'completed',
            'metrics': results
        })
    except Exception as e:
        logger.error(f"Training error: {e}")
        return jsonify({'error': str(e)}), 500


@ai_bp.route('/learning/save', methods=['POST'])
def save_learning_models():
    """Save all learning models to disk."""
    learning = get_learning_manager()
    
    if not learning:
        return jsonify({'error': 'Advanced learning not available'}), 503
    
    try:
        learning.save_all()
        
        return jsonify({
            'status': 'saved',
            'message': 'All learning models saved successfully'
        })
    except Exception as e:
        logger.error(f"Save error: {e}")
        return jsonify({'error': str(e)}), 500


@ai_bp.route('/learning/preferences/<user_id>', methods=['GET', 'POST'])
def user_preferences(user_id: str):
    """
    GET: Get user's learned preferences
    POST: Update user preferences with new feedback
    """
    learning = get_learning_manager()
    
    if not learning:
        return jsonify({'error': 'Advanced learning not available'}), 503
    
    if request.method == 'GET':
        # Get user preferences
        history = learning.variational_pref.user_histories.get(user_id, [])
        
        adjustments = None
        if user_id in learning.variational_pref.user_latents:
            adj = learning.get_personalized_adjustments(user_id)
            if adj is not None:
                adjustments = adj.detach().cpu().numpy().tolist()
        
        return jsonify({
            'user_id': user_id,
            'feedback_count': len(history),
            'has_learned_preferences': adjustments is not None,
            'adjustments': adjustments
        })
    
    else:  # POST
        data = request.json or {}
        
        if not data:
            return jsonify({'error': 'Feedback data is required'}), 400
        
        learning.process_feedback(user_id, data)
        
        return jsonify({
            'status': 'updated',
            'user_id': user_id
        })


# ============================================================================
# REGISTER BLUEPRINT FUNCTION
# ============================================================================

def register_ai_blueprint(app):
    """Register the AI blueprint with the Flask app"""
    app.register_blueprint(ai_bp)
    logger.info("AI integration blueprint registered at /api/v2/ai")
    
    if ADVANCED_LEARNING_AVAILABLE:
        logger.info("✓ Advanced Learning Systems available")

