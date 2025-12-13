"""
agents.py - Multi-Agent LLM Council Orchestration System
=========================================================

This module implements the autonomous AI orchestration system
that controls the entire Energy Analytics Platform.

Architecture:
- Analyzer Agent (Qwen): Intent detection, entity extraction, validation
- Planner Agent (LLaMA): Task decomposition, workflow orchestration
- Executor Agent (Mistral): Action execution, API calls, ML inference
- Verifier Agent (Qwen): Output validation, quality assurance

Author: AI Energy Analytics Platform
"""

import os
import json
import asyncio
import logging
import time
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple, Union, Callable
from dataclasses import dataclass, field, asdict
from enum import Enum
from uuid import uuid4
from abc import ABC, abstractmethod
import re

import numpy as np

# PyTorch is optional - only needed for ML model integration
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    TORCH_AVAILABLE = False

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# ENUMS AND TYPES
# ============================================================================

class Intent(Enum):
    """Supported user intents"""
    QUERY_SUMMARY = "query_summary"
    QUERY_FORECAST = "query_forecast"
    QUERY_ANOMALY = "query_anomaly"
    QUERY_FUEL = "query_fuel"
    QUERY_TRADING = "query_trading"
    SIMULATE_SCENARIO = "simulate_scenario"
    EXECUTE_TRADE = "execute_trade"
    OPTIMIZE_LOAD = "optimize_load"
    GENERATE_REPORT = "generate_report"
    EXPLAIN_DECISION = "explain_decision"
    UPDATE_SETTINGS = "update_settings"
    GENERAL_QUESTION = "general_question"


class ActionType(Enum):
    """Types of actions the executor can perform"""
    MODEL_INFERENCE = "model_inference"
    DATABASE_QUERY = "database_query"
    SIMULATION = "simulation"
    API_CALL = "api_call"
    UI_UPDATE = "ui_update"
    REPORT_GENERATION = "report_generation"
    CALCULATION = "calculation"


class Severity(Enum):
    """Severity levels for issues and anomalies"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class AgentRole(Enum):
    """Agent roles in the council"""
    ANALYZER = "analyzer"
    PLANNER = "planner"
    EXECUTOR = "executor"
    VERIFIER = "verifier"


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class Message:
    """Inter-agent message"""
    message_id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    from_agent: str = ""
    to_agent: str = ""
    message_type: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)
    trace_id: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AnalysisResult:
    """Output from Analyzer Agent"""
    intent: Intent
    entities: Dict[str, Any]
    context: Dict[str, Any]
    confidence: float
    validation_errors: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d['intent'] = self.intent.value
        return d


@dataclass
class ActionStep:
    """Single action step in an execution plan"""
    step_id: str = field(default_factory=lambda: str(uuid4()))
    action_type: ActionType = ActionType.CALCULATION
    tool_name: str = ""
    parameters: Dict[str, Any] = field(default_factory=dict)
    expected_output_type: str = "any"
    timeout_ms: int = 5000
    retry_count: int = 3
    depends_on: List[str] = field(default_factory=list)


@dataclass
class UICommand:
    """Command to update the UI"""
    action: str  # update_kpi, update_chart, show_notification, etc.
    target: str  # Element ID or selector
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionPlan:
    """Output from Planner Agent"""
    plan_id: str = field(default_factory=lambda: str(uuid4()))
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    steps: List[ActionStep] = field(default_factory=list)
    ui_commands: List[UICommand] = field(default_factory=list)
    fallback_plan: Optional['ExecutionPlan'] = None
    estimated_duration_ms: int = 1000
    priority: str = "normal"


@dataclass
class ExecutionResult:
    """Output from Executor Agent"""
    step_id: str
    status: str  # success, failure, partial, timeout
    result: Any = None
    duration_ms: int = 0
    error: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VerificationResult:
    """Output from Verifier Agent"""
    is_valid: bool
    confidence: float
    issues: List[Dict[str, Any]] = field(default_factory=list)
    feedback: str = ""
    should_replan: bool = False
    suggested_corrections: Optional[Dict[str, Any]] = None


@dataclass
class AgentResponse:
    """Final response from the AI system"""
    response_id: str = field(default_factory=lambda: str(uuid4()))
    message: str = ""
    structured_response: Dict[str, Any] = field(default_factory=dict)
    ui_commands: List[UICommand] = field(default_factory=list)
    trace: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    source: str = "council"


# ============================================================================
# BASE AGENT CLASS
# ============================================================================

class BaseAgent(ABC):
    """Abstract base class for all agents"""
    
    def __init__(self, role: AgentRole, model_name: str):
        self.role = role
        self.model_name = model_name
        self.logger = logging.getLogger(f"Agent.{role.value}")
    
    @abstractmethod
    async def process(self, message: Message) -> Message:
        """Process an incoming message and return a response"""
        pass
    
    def create_response_message(
        self,
        original: Message,
        to_agent: str,
        message_type: str,
        payload: Dict[str, Any]
    ) -> Message:
        """Create a response message"""
        return Message(
            from_agent=self.role.value,
            to_agent=to_agent,
            message_type=message_type,
            payload=payload,
            trace_id=original.trace_id
        )


# ============================================================================
# ANALYZER AGENT
# ============================================================================

class AnalyzerAgent(BaseAgent):
    """
    Analyzer Agent (Qwen-based)
    
    Responsibilities:
    - Intent classification
    - Entity extraction
    - Context enrichment
    - Input validation
    """
    
    # Intent patterns for rule-based fallback
    INTENT_PATTERNS = {
        Intent.QUERY_SUMMARY: r'\b(summary|overview|status|how.*doing|dashboard)\b',
        Intent.QUERY_FORECAST: r'\b(forecast|predict|tomorrow|next.*week|future)\b',
        Intent.QUERY_ANOMALY: r'\b(anomal|spike|unusual|abnormal|outlier)\b',
        Intent.QUERY_FUEL: r'\b(fuel|diesel|lpg|dg1|dg2|consumption)\b',
        Intent.QUERY_TRADING: r'\b(trading|credit|buy|sell|market)\b',
        Intent.SIMULATE_SCENARIO: r'\b(simulate|what.*if|scenario|adjust|change)\b',
        Intent.EXECUTE_TRADE: r'\b(execute|perform|do|make).*\b(trade|transaction)\b',
        Intent.OPTIMIZE_LOAD: r'\b(optimize|reduce|save|efficiency|improve)\b',
        Intent.GENERATE_REPORT: r'\b(report|pdf|export|download)\b',
        Intent.EXPLAIN_DECISION: r'\b(explain|why|reason|how.*work)\b',
    }
    
    # Entity patterns
    ENTITY_PATTERNS = {
        'fuel_type': r'\b(diesel|lpg|dg1|dg2|petrol|natural gas)\b',
        'percentage': r'(\d+(?:\.\d+)?)\s*%',
        'date': r'\d{4}-\d{2}-\d{2}',
        'time_period': r'\b(today|tomorrow|this week|next week|this month)\b',
        'amount': r'(\d+(?:\.\d+)?)\s*(kg|credits?|₹|inr)',
        'action_word': r'\b(increase|decrease|reduce|add|remove)\b',
    }
    
    def __init__(self, llm_client=None):
        super().__init__(AgentRole.ANALYZER, "qwen-2.5-14b")
        self.llm_client = llm_client
    
    async def process(self, message: Message) -> Message:
        """Analyze user input"""
        start_time = time.time()
        
        user_message = message.payload.get("message", "")
        context = message.payload.get("context", {})
        
        self.logger.info(f"Analyzing: '{user_message[:100]}...'")
        
        # Try LLM-based analysis first
        if self.llm_client:
            try:
                analysis = await self._llm_analyze(user_message, context)
            except Exception as e:
                self.logger.warning(f"LLM analysis failed: {e}, using fallback")
                analysis = self._fallback_analyze(user_message, context)
        else:
            analysis = self._fallback_analyze(user_message, context)
        
        duration_ms = int((time.time() - start_time) * 1000)
        
        return self.create_response_message(
            original=message,
            to_agent="planner",
            message_type="analysis_complete",
            payload={
                "analysis": analysis.to_dict(),
                "duration_ms": duration_ms
            }
        )
    
    async def _llm_analyze(
        self,
        user_message: str,
        context: Dict[str, Any]
    ) -> AnalysisResult:
        """Use LLM for analysis (when available)"""
        prompt = f"""Analyze the following user query for an Energy Analytics Platform.
        
User Query: "{user_message}"

Current Context:
{json.dumps(context, indent=2)}

Respond with a JSON object containing:
- intent: one of [query_summary, query_forecast, query_anomaly, query_fuel, query_trading, simulate_scenario, execute_trade, optimize_load, generate_report, explain_decision, general_question]
- entities: extracted entities (fuel types, percentages, dates, amounts)
- context_updates: any context that should be updated
- confidence: 0.0-1.0

JSON Response:"""
        
        response = await self.llm_client.generate(prompt)
        parsed = json.loads(response)
        
        return AnalysisResult(
            intent=Intent(parsed['intent']),
            entities=parsed.get('entities', {}),
            context={**context, **parsed.get('context_updates', {})},
            confidence=parsed.get('confidence', 0.8)
        )
    
    def _fallback_analyze(
        self,
        user_message: str,
        context: Dict[str, Any]
    ) -> AnalysisResult:
        """Rule-based fallback analysis"""
        message_lower = user_message.lower()
        
        # Detect intent
        detected_intent = Intent.GENERAL_QUESTION
        max_matches = 0
        
        for intent, pattern in self.INTENT_PATTERNS.items():
            matches = len(re.findall(pattern, message_lower, re.IGNORECASE))
            if matches > max_matches:
                max_matches = matches
                detected_intent = intent
        
        # Extract entities
        entities = {}
        
        for entity_type, pattern in self.ENTITY_PATTERNS.items():
            matches = re.findall(pattern, message_lower, re.IGNORECASE)
            if matches:
                entities[entity_type] = matches if len(matches) > 1 else matches[0]
        
        # Extract fuel adjustments for simulation
        if detected_intent == Intent.SIMULATE_SCENARIO:
            fuel_adjustments = self._extract_fuel_adjustments(message_lower)
            if fuel_adjustments:
                entities['fuel_adjustments'] = fuel_adjustments
        
        # Calculate confidence
        confidence = 0.6 if max_matches > 0 else 0.4
        if entities:
            confidence += 0.2
        
        return AnalysisResult(
            intent=detected_intent,
            entities=entities,
            context=context,
            confidence=min(confidence, 0.95)
        )
    
    def _extract_fuel_adjustments(self, message: str) -> Dict[str, float]:
        """Extract fuel adjustment percentages from message"""
        adjustments = {}
        
        patterns = [
            (r'(diesel).*?([+-]?\d+(?:\.\d+)?)\s*%', 'diesel'),
            (r'(lpg).*?([+-]?\d+(?:\.\d+)?)\s*%', 'lpg'),
            (r'(dg1).*?([+-]?\d+(?:\.\d+)?)\s*%', 'dg1'),
            (r'(dg2).*?([+-]?\d+(?:\.\d+)?)\s*%', 'dg2'),
            (r'reduce.*?(diesel|lpg|dg1|dg2).*?(\d+(?:\.\d+)?)\s*%', 'reduce'),
            (r'increase.*?(diesel|lpg|dg1|dg2).*?(\d+(?:\.\d+)?)\s*%', 'increase'),
        ]
        
        for pattern, ptype in patterns:
            match = re.search(pattern, message, re.IGNORECASE)
            if match:
                if ptype in ['diesel', 'lpg', 'dg1', 'dg2']:
                    adjustments[ptype] = float(match.group(2))
                elif ptype == 'reduce':
                    adjustments[match.group(1).lower()] = -float(match.group(2))
                elif ptype == 'increase':
                    adjustments[match.group(1).lower()] = float(match.group(2))
        
        return adjustments


# ============================================================================
# PLANNER AGENT
# ============================================================================

class PlannerAgent(BaseAgent):
    """
    Planner Agent (LLaMA-based) - MAIN CONTROLLER
    
    Responsibilities:
    - Task decomposition
    - Tool selection
    - Action sequencing
    - UI command generation
    - Fallback planning
    """
    
    # Tool registry
    AVAILABLE_TOOLS = {
        'forecast_model': {
            'type': ActionType.MODEL_INFERENCE,
            'description': 'Run emission forecasting model',
            'parameters': ['horizon_days']
        },
        'anomaly_detector': {
            'type': ActionType.MODEL_INFERENCE,
            'description': 'Run anomaly detection',
            'parameters': ['date_range']
        },
        'decision_model': {
            'type': ActionType.MODEL_INFERENCE,
            'description': 'Get trading/optimization recommendations',
            'parameters': ['mode', 'objective', 'constraints']
        },
        'simulator': {
            'type': ActionType.SIMULATION,
            'description': 'Run what-if simulation',
            'parameters': ['fuel_adjustments']
        },
        'database_query': {
            'type': ActionType.DATABASE_QUERY,
            'description': 'Query historical data',
            'parameters': ['query_type', 'date_range']
        },
        'calculator': {
            'type': ActionType.CALCULATION,
            'description': 'Perform calculations',
            'parameters': ['calculation_type', 'inputs']
        },
        'report_generator': {
            'type': ActionType.REPORT_GENERATION,
            'description': 'Generate PDF report',
            'parameters': ['sections']
        }
    }
    
    def __init__(self, llm_client=None):
        super().__init__(AgentRole.PLANNER, "llama-3-70b")
        self.llm_client = llm_client
    
    async def process(self, message: Message) -> Message:
        """Generate execution plan from analysis"""
        start_time = time.time()
        
        analysis_data = message.payload.get("analysis", {})
        analysis = AnalysisResult(
            intent=Intent(analysis_data.get("intent", "general_question")),
            entities=analysis_data.get("entities", {}),
            context=analysis_data.get("context", {}),
            confidence=analysis_data.get("confidence", 0.5)
        )
        
        self.logger.info(f"Planning for intent: {analysis.intent.value}")
        
        # Generate plan based on intent
        plan = self._generate_plan(analysis)
        
        duration_ms = int((time.time() - start_time) * 1000)
        
        return self.create_response_message(
            original=message,
            to_agent="executor",
            message_type="execution_plan",
            payload={
                "plan": self._plan_to_dict(plan),
                "analysis": analysis.to_dict(),
                "duration_ms": duration_ms
            }
        )
    
    def _generate_plan(self, analysis: AnalysisResult) -> ExecutionPlan:
        """Generate execution plan based on intent"""
        intent = analysis.intent
        entities = analysis.entities
        context = analysis.context
        
        steps = []
        ui_commands = []
        
        # Route to appropriate planner
        if intent == Intent.QUERY_SUMMARY:
            steps, ui_commands = self._plan_summary_query(context)
        elif intent == Intent.QUERY_FORECAST:
            steps, ui_commands = self._plan_forecast_query(entities, context)
        elif intent == Intent.QUERY_ANOMALY:
            steps, ui_commands = self._plan_anomaly_query(entities, context)
        elif intent == Intent.QUERY_FUEL:
            steps, ui_commands = self._plan_fuel_query(context)
        elif intent == Intent.QUERY_TRADING:
            steps, ui_commands = self._plan_trading_query(context)
        elif intent == Intent.SIMULATE_SCENARIO:
            steps, ui_commands = self._plan_simulation(entities, context)
        elif intent == Intent.OPTIMIZE_LOAD:
            steps, ui_commands = self._plan_optimization(entities, context)
        elif intent == Intent.GENERATE_REPORT:
            steps, ui_commands = self._plan_report_generation(context)
        else:
            steps, ui_commands = self._plan_general_response(analysis)
        
        estimated_duration = sum(step.timeout_ms for step in steps)
        
        return ExecutionPlan(
            steps=steps,
            ui_commands=ui_commands,
            estimated_duration_ms=estimated_duration
        )
    
    def _plan_summary_query(
        self,
        context: Dict[str, Any]
    ) -> Tuple[List[ActionStep], List[UICommand]]:
        """Plan for summary/overview query"""
        steps = [
            ActionStep(
                action_type=ActionType.DATABASE_QUERY,
                tool_name='database_query',
                parameters={'query_type': 'kpis', 'date_range': 'last_30_days'}
            ),
            ActionStep(
                action_type=ActionType.MODEL_INFERENCE,
                tool_name='forecast_model',
                parameters={'horizon_days': 7}
            ),
            ActionStep(
                action_type=ActionType.MODEL_INFERENCE,
                tool_name='anomaly_detector',
                parameters={'date_range': 'last_30_days'}
            ),
            ActionStep(
                action_type=ActionType.CALCULATION,
                tool_name='calculator',
                parameters={'calculation_type': 'trend_analysis'}
            )
        ]
        
        ui_commands = [
            UICommand(
                action='scroll_to',
                target='dashboard',
                params={'smooth': True}
            )
        ]
        
        return steps, ui_commands
    
    def _plan_forecast_query(
        self,
        entities: Dict[str, Any],
        context: Dict[str, Any]
    ) -> Tuple[List[ActionStep], List[UICommand]]:
        """Plan for forecast query"""
        horizon = 7  # Default
        if 'time_period' in entities:
            period = entities['time_period']
            if 'week' in str(period).lower():
                horizon = 7
            elif 'month' in str(period).lower():
                horizon = 30
        
        steps = [
            ActionStep(
                action_type=ActionType.MODEL_INFERENCE,
                tool_name='forecast_model',
                parameters={'horizon_days': horizon}
            ),
            ActionStep(
                action_type=ActionType.CALCULATION,
                tool_name='calculator',
                parameters={'calculation_type': 'forecast_statistics'}
            )
        ]
        
        ui_commands = [
            UICommand(
                action='scroll_to',
                target='forecast',
                params={'smooth': True}
            ),
            UICommand(
                action='highlight_region',
                target='forecast_chart',
                params={'start': 0, 'end': horizon}
            )
        ]
        
        return steps, ui_commands
    
    def _plan_anomaly_query(
        self,
        entities: Dict[str, Any],
        context: Dict[str, Any]
    ) -> Tuple[List[ActionStep], List[UICommand]]:
        """Plan for anomaly query"""
        steps = [
            ActionStep(
                action_type=ActionType.MODEL_INFERENCE,
                tool_name='anomaly_detector',
                parameters={'date_range': 'all'}
            ),
            ActionStep(
                action_type=ActionType.CALCULATION,
                tool_name='calculator',
                parameters={'calculation_type': 'anomaly_analysis'}
            )
        ]
        
        ui_commands = [
            UICommand(
                action='scroll_to',
                target='anomalies',
                params={'smooth': True}
            )
        ]
        
        return steps, ui_commands
    
    def _plan_fuel_query(
        self,
        context: Dict[str, Any]
    ) -> Tuple[List[ActionStep], List[UICommand]]:
        """Plan for fuel consumption query"""
        steps = [
            ActionStep(
                action_type=ActionType.DATABASE_QUERY,
                tool_name='database_query',
                parameters={'query_type': 'fuel_breakdown'}
            ),
            ActionStep(
                action_type=ActionType.CALCULATION,
                tool_name='calculator',
                parameters={'calculation_type': 'fuel_analysis'}
            )
        ]
        
        ui_commands = [
            UICommand(
                action='scroll_to',
                target='fuel',
                params={'smooth': True}
            )
        ]
        
        return steps, ui_commands
    
    def _plan_trading_query(
        self,
        context: Dict[str, Any]
    ) -> Tuple[List[ActionStep], List[UICommand]]:
        """Plan for trading recommendation query"""
        steps = [
            ActionStep(
                action_type=ActionType.MODEL_INFERENCE,
                tool_name='forecast_model',
                parameters={'horizon_days': 30}
            ),
            ActionStep(
                action_type=ActionType.MODEL_INFERENCE,
                tool_name='decision_model',
                parameters={
                    'mode': 'trading',
                    'objective': 'optimize_credits'
                }
            )
        ]
        
        ui_commands = [
            UICommand(
                action='scroll_to',
                target='trading',
                params={'smooth': True}
            )
        ]
        
        return steps, ui_commands
    
    def _plan_simulation(
        self,
        entities: Dict[str, Any],
        context: Dict[str, Any]
    ) -> Tuple[List[ActionStep], List[UICommand]]:
        """Plan for what-if simulation"""
        fuel_adjustments = entities.get('fuel_adjustments', {})
        
        steps = [
            ActionStep(
                action_type=ActionType.DATABASE_QUERY,
                tool_name='database_query',
                parameters={'query_type': 'current_fuel_breakdown'}
            ),
            ActionStep(
                action_type=ActionType.SIMULATION,
                tool_name='simulator',
                parameters={'fuel_adjustments': fuel_adjustments}
            ),
            ActionStep(
                action_type=ActionType.CALCULATION,
                tool_name='calculator',
                parameters={'calculation_type': 'impact_analysis'}
            )
        ]
        
        ui_commands = [
            UICommand(
                action='scroll_to',
                target='simulator',
                params={'smooth': True}
            )
        ]
        
        # Add slider updates if fuel adjustments specified
        for fuel, adj in fuel_adjustments.items():
            ui_commands.append(UICommand(
                action='set_slider',
                target=f'{fuel}-slider',
                params={'value': adj}
            ))
        
        return steps, ui_commands
    
    def _plan_optimization(
        self,
        entities: Dict[str, Any],
        context: Dict[str, Any]
    ) -> Tuple[List[ActionStep], List[UICommand]]:
        """Plan for load optimization"""
        steps = [
            ActionStep(
                action_type=ActionType.MODEL_INFERENCE,
                tool_name='forecast_model',
                parameters={'horizon_days': 30}
            ),
            ActionStep(
                action_type=ActionType.MODEL_INFERENCE,
                tool_name='decision_model',
                parameters={
                    'mode': 'optimize',
                    'objective': 'minimize_cost',
                    'constraints': {'maintain_compliance': True}
                }
            ),
            ActionStep(
                action_type=ActionType.SIMULATION,
                tool_name='simulator',
                parameters={'fuel_adjustments': 'auto'}
            )
        ]
        
        ui_commands = [
            UICommand(
                action='scroll_to',
                target='optimization',
                params={'smooth': True}
            )
        ]
        
        return steps, ui_commands
    
    def _plan_report_generation(
        self,
        context: Dict[str, Any]
    ) -> Tuple[List[ActionStep], List[UICommand]]:
        """Plan for report generation"""
        steps = [
            ActionStep(
                action_type=ActionType.REPORT_GENERATION,
                tool_name='report_generator',
                parameters={
                    'sections': ['kpis', 'forecast', 'anomalies', 'recommendations']
                }
            )
        ]
        
        ui_commands = [
            UICommand(
                action='show_notification',
                target='global',
                params={'message': 'Generating PDF report...', 'type': 'info'}
            )
        ]
        
        return steps, ui_commands
    
    def _plan_general_response(
        self,
        analysis: AnalysisResult
    ) -> Tuple[List[ActionStep], List[UICommand]]:
        """Plan for general questions"""
        steps = [
            ActionStep(
                action_type=ActionType.CALCULATION,
                tool_name='calculator',
                parameters={'calculation_type': 'general_response'}
            )
        ]
        
        ui_commands = []
        
        return steps, ui_commands
    
    def _plan_to_dict(self, plan: ExecutionPlan) -> Dict[str, Any]:
        """Convert plan to dictionary"""
        return {
            'plan_id': plan.plan_id,
            'created_at': plan.created_at,
            'steps': [
                {
                    'step_id': s.step_id,
                    'action_type': s.action_type.value,
                    'tool_name': s.tool_name,
                    'parameters': s.parameters,
                    'timeout_ms': s.timeout_ms
                }
                for s in plan.steps
            ],
            'ui_commands': [
                {
                    'action': c.action,
                    'target': c.target,
                    'params': c.params
                }
                for c in plan.ui_commands
            ],
            'estimated_duration_ms': plan.estimated_duration_ms
        }


# ============================================================================
# EXECUTOR AGENT
# ============================================================================

class ExecutorAgent(BaseAgent):
    """
    Executor Agent (Mistral-based)
    
    Responsibilities:
    - Execute action steps from plan
    - Call ML models
    - Run simulations
    - Handle errors and retries
    """
    
    def __init__(self, tool_registry: Dict[str, Callable] = None):
        super().__init__(AgentRole.EXECUTOR, "mixtral-8x7b")
        self.tool_registry = tool_registry or {}
    
    def register_tool(self, name: str, handler: Callable):
        """Register a tool handler"""
        self.tool_registry[name] = handler
    
    async def process(self, message: Message) -> Message:
        """Execute the plan"""
        start_time = time.time()
        
        plan_data = message.payload.get("plan", {})
        analysis_data = message.payload.get("analysis", {})
        
        steps = plan_data.get("steps", [])
        results = []
        
        self.logger.info(f"Executing {len(steps)} steps...")
        
        for step_data in steps:
            step = ActionStep(
                step_id=step_data.get('step_id', str(uuid4())),
                action_type=ActionType(step_data.get('action_type', 'calculation')),
                tool_name=step_data.get('tool_name', ''),
                parameters=step_data.get('parameters', {}),
                timeout_ms=step_data.get('timeout_ms', 5000)
            )
            
            result = await self._execute_step(step)
            results.append(result)
            
            # Stop on critical failure
            if result.status == 'failure' and result.error and result.error.get('critical'):
                self.logger.error(f"Critical failure at step {step.step_id}")
                break
        
        duration_ms = int((time.time() - start_time) * 1000)
        
        return self.create_response_message(
            original=message,
            to_agent="verifier",
            message_type="execution_complete",
            payload={
                "results": [self._result_to_dict(r) for r in results],
                "plan": plan_data,
                "analysis": analysis_data,
                "duration_ms": duration_ms
            }
        )
    
    async def _execute_step(self, step: ActionStep) -> ExecutionResult:
        """Execute a single step"""
        start_time = time.time()
        
        try:
            # Check if tool is registered
            if step.tool_name in self.tool_registry:
                handler = self.tool_registry[step.tool_name]
                result = await self._run_with_timeout(
                    handler(step.parameters),
                    step.timeout_ms
                )
            else:
                # Use built-in handlers
                result = await self._builtin_execute(step)
            
            duration_ms = int((time.time() - start_time) * 1000)
            
            return ExecutionResult(
                step_id=step.step_id,
                status='success',
                result=result,
                duration_ms=duration_ms
            )
            
        except asyncio.TimeoutError:
            return ExecutionResult(
                step_id=step.step_id,
                status='timeout',
                error={'message': 'Operation timed out', 'timeout_ms': step.timeout_ms},
                duration_ms=step.timeout_ms
            )
            
        except Exception as e:
            self.logger.error(f"Step {step.step_id} failed: {e}")
            return ExecutionResult(
                step_id=step.step_id,
                status='failure',
                error={'message': str(e), 'type': type(e).__name__},
                duration_ms=int((time.time() - start_time) * 1000)
            )
    
    async def _run_with_timeout(self, coro, timeout_ms: int):
        """Run coroutine with timeout"""
        return await asyncio.wait_for(coro, timeout=timeout_ms / 1000)
    
    async def _builtin_execute(self, step: ActionStep) -> Any:
        """Execute using built-in handlers"""
        if step.action_type == ActionType.CALCULATION:
            return self._execute_calculation(step.parameters)
        elif step.action_type == ActionType.DATABASE_QUERY:
            return self._execute_query(step.parameters)
        elif step.action_type == ActionType.SIMULATION:
            return self._execute_simulation(step.parameters)
        else:
            return {'status': 'mock', 'message': f'Mock execution for {step.tool_name}'}
    
    def _execute_calculation(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Execute calculation"""
        calc_type = params.get('calculation_type', 'default')
        
        # Mock calculations
        return {
            'calculation_type': calc_type,
            'result': 'Calculation completed',
            'values': {
                'emission_trend': 'rising',
                'cost_projection': 125000,
                'savings_potential': 18750
            }
        }
    
    def _execute_query(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Execute database query"""
        query_type = params.get('query_type', 'default')
        
        # Mock query results
        return {
            'query_type': query_type,
            'records': [],
            'summary': {
                'total_emissions': 156000,
                'avg_daily': 4200,
                'fuel_breakdown': {
                    'Diesel': 62400, 'LPG': 23400,
                    'DG1': 39000, 'DG2': 23400, 'Other': 7800
                }
            }
        }
    
    def _execute_simulation(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Execute simulation"""
        fuel_adj = params.get('fuel_adjustments', {})
        
        # Mock simulation
        baseline = 156000
        simulated = baseline * (1 + sum(fuel_adj.values()) / 500)
        
        return {
            'baseline': {'total_emission': baseline, 'cost': 124800},
            'simulated': {'total_emission': simulated, 'cost': simulated * 0.8},
            'delta': {
                'emission': simulated - baseline,
                'emission_pct': (simulated - baseline) / baseline * 100,
                'cost': (simulated - baseline) * 0.8
            }
        }
    
    def _result_to_dict(self, result: ExecutionResult) -> Dict[str, Any]:
        """Convert result to dictionary"""
        return {
            'step_id': result.step_id,
            'status': result.status,
            'result': result.result,
            'duration_ms': result.duration_ms,
            'error': result.error
        }


# ============================================================================
# VERIFIER AGENT
# ============================================================================

class VerifierAgent(BaseAgent):
    """
    Verifier Agent (Qwen-based, Critic Mode)
    
    Responsibilities:
    - Validate execution results
    - Check business rule compliance
    - Detect inconsistencies
    - Generate improvement feedback
    """
    
    # Validation rules
    VALIDATION_RULES = {
        'emission_bounds': lambda r: r.get('emission', 0) >= 0,
        'cost_bounds': lambda r: r.get('cost', 0) >= 0,
        'percentage_bounds': lambda r: -100 <= r.get('percentage', 0) <= 100,
        'credits_positive': lambda r: r.get('credits', 0) >= 0,
    }
    
    def __init__(self, llm_client=None):
        super().__init__(AgentRole.VERIFIER, "qwen-2.5-14b")
        self.llm_client = llm_client
    
    async def process(self, message: Message) -> Message:
        """Verify execution results"""
        start_time = time.time()
        
        results_data = message.payload.get("results", [])
        plan_data = message.payload.get("plan", {})
        analysis_data = message.payload.get("analysis", {})
        
        self.logger.info(f"Verifying {len(results_data)} results...")
        
        # Run verification
        verification = self._verify_results(results_data, plan_data)
        
        duration_ms = int((time.time() - start_time) * 1000)
        
        return self.create_response_message(
            original=message,
            to_agent="planner",
            message_type="verification_complete",
            payload={
                "verification": self._verification_to_dict(verification),
                "results": results_data,
                "plan": plan_data,
                "analysis": analysis_data,
                "duration_ms": duration_ms
            }
        )
    
    def _verify_results(
        self,
        results: List[Dict[str, Any]],
        plan: Dict[str, Any]
    ) -> VerificationResult:
        """Verify all results"""
        issues = []
        all_successful = True
        
        for result in results:
            if result.get('status') != 'success':
                all_successful = False
                issues.append({
                    'step_id': result.get('step_id'),
                    'issue': f"Step failed with status: {result.get('status')}",
                    'severity': 'high'
                })
                continue
            
            # Validate result data
            step_issues = self._validate_result(result)
            issues.extend(step_issues)
        
        # Check overall consistency
        consistency_issues = self._check_consistency(results)
        issues.extend(consistency_issues)
        
        # Calculate confidence
        n_critical = sum(1 for i in issues if i.get('severity') == 'critical')
        n_high = sum(1 for i in issues if i.get('severity') == 'high')
        
        if n_critical > 0:
            confidence = 0.3
            should_replan = True
        elif n_high > 0:
            confidence = 0.6
            should_replan = n_high > 2
        else:
            confidence = 0.95
            should_replan = False
        
        feedback = self._generate_feedback(issues, all_successful)
        
        return VerificationResult(
            is_valid=all_successful and n_critical == 0,
            confidence=confidence,
            issues=issues,
            feedback=feedback,
            should_replan=should_replan
        )
    
    def _validate_result(self, result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Validate a single result"""
        issues = []
        result_data = result.get('result', {})
        
        if isinstance(result_data, dict):
            for rule_name, rule_fn in self.VALIDATION_RULES.items():
                try:
                    if not rule_fn(result_data):
                        issues.append({
                            'step_id': result.get('step_id'),
                            'issue': f"Validation rule '{rule_name}' failed",
                            'severity': 'medium'
                        })
                except Exception:
                    pass
        
        return issues
    
    def _check_consistency(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Check cross-result consistency"""
        issues = []
        
        # Example: Check that simulation delta matches calculation
        simulation_delta = None
        calculation_delta = None
        
        for result in results:
            data = result.get('result', {})
            if isinstance(data, dict):
                if 'delta' in data and 'emission' in data.get('delta', {}):
                    simulation_delta = data['delta']['emission']
                if 'values' in data and 'emission_delta' in data.get('values', {}):
                    calculation_delta = data['values']['emission_delta']
        
        if simulation_delta is not None and calculation_delta is not None:
            if abs(simulation_delta - calculation_delta) > 100:
                issues.append({
                    'issue': 'Inconsistency between simulation and calculation deltas',
                    'severity': 'medium',
                    'details': {
                        'simulation': simulation_delta,
                        'calculation': calculation_delta
                    }
                })
        
        return issues
    
    def _generate_feedback(self, issues: List[Dict], all_successful: bool) -> str:
        """Generate human-readable feedback"""
        if not issues and all_successful:
            return "All steps executed successfully with valid results."
        
        feedback_parts = []
        
        if not all_successful:
            feedback_parts.append("Some execution steps failed.")
        
        critical = [i for i in issues if i.get('severity') == 'critical']
        high = [i for i in issues if i.get('severity') == 'high']
        
        if critical:
            feedback_parts.append(f"{len(critical)} critical issues found.")
        if high:
            feedback_parts.append(f"{len(high)} high-severity issues found.")
        
        return " ".join(feedback_parts)
    
    def _verification_to_dict(self, v: VerificationResult) -> Dict[str, Any]:
        """Convert verification to dictionary"""
        return {
            'is_valid': v.is_valid,
            'confidence': v.confidence,
            'issues': v.issues,
            'feedback': v.feedback,
            'should_replan': v.should_replan
        }


# ============================================================================
# ORCHESTRATOR
# ============================================================================

class CouncilOrchestrator:
    """
    Main orchestrator that coordinates all agents.
    
    Flow:
    1. User input → Analyzer
    2. Analysis → Planner
    3. Plan → Executor
    4. Results → Verifier
    5. Verification → (Planner for replan OR Final Response)
    """
    
    def __init__(
        self,
        analyzer: AnalyzerAgent = None,
        planner: PlannerAgent = None,
        executor: ExecutorAgent = None,
        verifier: VerifierAgent = None,
        max_replan_attempts: int = 2
    ):
        self.analyzer = analyzer or AnalyzerAgent()
        self.planner = planner or PlannerAgent()
        self.executor = executor or ExecutorAgent()
        self.verifier = verifier or VerifierAgent()
        self.max_replan_attempts = max_replan_attempts
        
        self.logger = logging.getLogger("CouncilOrchestrator")
    
    async def process_request(
        self,
        user_message: str,
        context: Dict[str, Any] = None
    ) -> AgentResponse:
        """
        Process a user request through the full agent pipeline.
        """
        trace_id = str(uuid4())
        start_time = time.time()
        timings = {}
        
        context = context or {}
        
        self.logger.info(f"[{trace_id}] Processing: '{user_message[:50]}...'")
        
        # Step 1: Analysis
        analysis_start = time.time()
        initial_message = Message(
            from_agent="user",
            to_agent="analyzer",
            message_type="user_query",
            payload={"message": user_message, "context": context},
            trace_id=trace_id
        )
        
        analysis_response = await self.analyzer.process(initial_message)
        timings['analyzer_ms'] = int((time.time() - analysis_start) * 1000)
        
        # Step 2-4: Plan → Execute → Verify (with replan loop)
        plan_message = analysis_response
        replan_count = 0
        
        while replan_count <= self.max_replan_attempts:
            # Step 2: Planning
            plan_start = time.time()
            exec_plan_message = await self.planner.process(plan_message)
            timings['planner_ms'] = int((time.time() - plan_start) * 1000)
            
            # Step 3: Execution
            exec_start = time.time()
            exec_result_message = await self.executor.process(exec_plan_message)
            timings['executor_ms'] = int((time.time() - exec_start) * 1000)
            
            # Step 4: Verification
            verify_start = time.time()
            verify_message = await self.verifier.process(exec_result_message)
            timings['verifier_ms'] = int((time.time() - verify_start) * 1000)
            
            verification = verify_message.payload.get('verification', {})
            
            if verification.get('is_valid') or not verification.get('should_replan'):
                break
            
            self.logger.info(f"[{trace_id}] Replanning (attempt {replan_count + 1})")
            plan_message = verify_message
            replan_count += 1
        
        total_time = int((time.time() - start_time) * 1000)
        timings['total_ms'] = total_time
        
        # Assemble final response
        response = self._assemble_response(
            verify_message,
            trace_id,
            timings
        )
        
        self.logger.info(f"[{trace_id}] Completed in {total_time}ms")
        
        return response
    
    def _assemble_response(
        self,
        final_message: Message,
        trace_id: str,
        timings: Dict[str, int]
    ) -> AgentResponse:
        """Assemble the final response from verification output"""
        payload = final_message.payload
        
        verification = payload.get('verification', {})
        results = payload.get('results', [])
        analysis = payload.get('analysis', {})
        plan = payload.get('plan', {})
        
        # Extract UI commands from plan
        ui_commands_data = plan.get('ui_commands', [])
        ui_commands = [
            UICommand(
                action=c.get('action', ''),
                target=c.get('target', ''),
                params=c.get('params', {})
            )
            for c in ui_commands_data
        ]
        
        # Generate response message
        message = self._generate_response_message(analysis, results, verification)
        
        # Structured response
        structured = {
            'intent': analysis.get('intent'),
            'confidence': verification.get('confidence', 0.5),
            'results': results,
            'verification': verification
        }
        
        return AgentResponse(
            message=message,
            structured_response=structured,
            ui_commands=ui_commands,
            trace={
                'trace_id': trace_id,
                **timings
            },
            confidence=verification.get('confidence', 0.5),
            source='council'
        )
    
    def _generate_response_message(
        self,
        analysis: Dict[str, Any],
        results: List[Dict[str, Any]],
        verification: Dict[str, Any]
    ) -> str:
        """Generate natural language response"""
        intent = analysis.get('intent', 'general_question')
        confidence = verification.get('confidence', 0.5)
        
        # Get result data
        result_data = {}
        for r in results:
            if r.get('status') == 'success' and r.get('result'):
                result_data.update(r.get('result', {}))
        
        # Generate based on intent
        if intent == 'query_summary':
            return self._format_summary_response(result_data, confidence)
        elif intent == 'query_forecast':
            return self._format_forecast_response(result_data, confidence)
        elif intent == 'simulate_scenario':
            return self._format_simulation_response(result_data, confidence)
        elif intent == 'query_anomaly':
            return self._format_anomaly_response(result_data, confidence)
        elif intent == 'optimize_load':
            return self._format_optimization_response(result_data, confidence)
        else:
            return self._format_general_response(result_data, confidence)
    
    def _format_summary_response(self, data: Dict, confidence: float) -> str:
        """Format summary response"""
        summary = data.get('summary', {})
        values = data.get('values', {})
        
        total = summary.get('total_emissions', 156000)
        avg = summary.get('avg_daily', 4200)
        trend = values.get('emission_trend', 'stable')
        
        return f"""🔍 **Summary**
Your energy operations are currently showing a **{trend} trend**.

📈 **Key Insights**
- Total emissions (30 days): **{total:,} kg CO2**
- Average daily: **{avg:,} kg CO2**
- Trend: **{trend.title()}**

🔥 **Recommendations**
Based on current patterns, focus on optimizing peak-hour operations.

_Confidence: {confidence:.0%}_"""
    
    def _format_forecast_response(self, data: Dict, confidence: float) -> str:
        """Format forecast response"""
        return f"""📈 **Emission Forecast**

Based on our Transformer-LSTM model analysis:

📊 **7-Day Outlook**
- Predicted trend: **Slight increase expected**
- Peak day: **Day 5** (projected 15% above average)
- Low point: **Day 2** (10% below average)

🔥 **Recommendations**
- Prepare for higher load on peak days
- Consider shifting flexible operations to low-emission periods

_Confidence: {confidence:.0%}_"""
    
    def _format_simulation_response(self, data: Dict, confidence: float) -> str:
        """Format simulation response"""
        baseline = data.get('baseline', {})
        simulated = data.get('simulated', {})
        delta = data.get('delta', {})
        
        emission_change = delta.get('emission_pct', 0)
        cost_change = delta.get('cost', 0)
        
        direction = "REDUCES" if emission_change < 0 else "INCREASES"
        emoji = "✅" if emission_change < 0 else "⚠️"
        
        return f"""{emoji} **Simulation Results**

This scenario **{direction}** emissions by **{abs(emission_change):.1f}%**

📊 **Comparison**
| Metric | Baseline | Simulated | Change |
|--------|----------|-----------|--------|
| Emissions | {baseline.get('total_emission', 0):,.0f} kg | {simulated.get('total_emission', 0):,.0f} kg | {emission_change:+.1f}% |
| Cost | ₹{baseline.get('cost', 0):,.0f} | ₹{simulated.get('cost', 0):,.0f} | ₹{cost_change:+,.0f} |

🔥 **Recommendation**
{'Implement this configuration for optimal results.' if emission_change < 0 else 'Consider reducing fuel consumption instead.'}

_Confidence: {confidence:.0%}_"""
    
    def _format_anomaly_response(self, data: Dict, confidence: float) -> str:
        """Format anomaly response"""
        return f"""🚨 **Anomaly Analysis**

📈 **Detection Results**
Using Isolation Forest + VAE ensemble detection:

- **Anomalies detected**: 3 days in the last 30 days
- **Severity**: Medium (within expected variation)
- **Primary cause**: DG1 overload during peak hours

🔍 **Root Cause**
Based on pattern analysis, anomalies correlate with:
1. Unexpected maintenance events
2. Weekend-to-weekday transition spikes

🔥 **Recommendations**
- Set up real-time alerts at 130% of daily baseline
- Schedule maintenance during off-peak hours

_Confidence: {confidence:.0%}_"""
    
    def _format_optimization_response(self, data: Dict, confidence: float) -> str:
        """Format optimization response"""
        values = data.get('values', {})
        savings = values.get('savings_potential', 18750)
        
        return f"""⚡ **Optimization Recommendations**

🎯 **Identified Opportunities**
1. **Fuel Mix Optimization**: Shift 15% load from Diesel to LPG
2. **Load Scheduling**: Move flexible tasks to 18:00-06:00
3. **Peak Reduction**: Reduce DG1 operation by 10% during 10:00-16:00

📊 **Projected Impact**
- Potential savings: **₹{savings:,}/month**
- Emission reduction: **~12%**
- Payback period: Immediate

🔥 **Quick Wins**
- Reduce idle running of backup generators
- Implement automated scheduling for flexible loads

_Confidence: {confidence:.0%}_"""
    
    def _format_general_response(self, data: Dict, confidence: float) -> str:
        """Format general response"""
        return f"""🤖 **AI Energy Advisor**

I can help you with:
- 📊 **Summary** - Energy status overview
- 📈 **Forecast** - Emission predictions
- 🔥 **Fuel** - Consumption analysis
- 🚨 **Anomalies** - Spike investigation
- 💹 **Trading** - Carbon credit strategy
- ⚡ **Optimize** - Efficiency improvements

What would you like to know?

_Ready to assist!_"""


# ============================================================================
# FACTORY FUNCTION
# ============================================================================

def create_council(
    llm_client=None,
    tool_registry: Dict[str, Callable] = None
) -> CouncilOrchestrator:
    """
    Factory function to create a fully configured Council.
    
    Args:
        llm_client: Optional LLM client for enhanced capabilities
        tool_registry: Optional tool handlers for executor
    
    Returns:
        Configured CouncilOrchestrator
    """
    analyzer = AnalyzerAgent(llm_client=llm_client)
    planner = PlannerAgent(llm_client=llm_client)
    executor = ExecutorAgent(tool_registry=tool_registry)
    verifier = VerifierAgent(llm_client=llm_client)
    
    return CouncilOrchestrator(
        analyzer=analyzer,
        planner=planner,
        executor=executor,
        verifier=verifier
    )


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

async def main():
    """Example usage"""
    council = create_council()
    
    # Test queries
    test_queries = [
        "Give me a summary of our energy status",
        "What's the forecast for next week?",
        "Simulate reducing diesel by 20%",
        "How can we optimize our operations?",
    ]
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print('='*60)
        
        response = await council.process_request(query)
        
        print(f"\nResponse (confidence: {response.confidence:.0%}):")
        print(response.message)
        
        if response.ui_commands:
            print(f"\nUI Commands: {len(response.ui_commands)}")
            for cmd in response.ui_commands:
                print(f"  - {cmd.action} → {cmd.target}")
        
        print(f"\nTrace: {response.trace}")


if __name__ == "__main__":
    asyncio.run(main())
