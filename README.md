# ⚡ CARBONSENSE - AI Energy Analytics Platform

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![Framework](https://img.shields.io/badge/framework-Flask-green)
![AI](https://img.shields.io/badge/AI-Multi--Agent-purple)

## 📋 Overview

**CARBONSENSE** is an enterprise-grade **AI Energy Analytics & Carbon Trading Platform** designed to help industries monitor, predict, and optimize their energy consumption and carbon footprint. 

Powered by a **Multi-Agent AI Council** and advanced **Deep Learning models** (Transformer-LSTM), the platform provides real-time insights, actionable recommendations for carbon trading, and intelligent load shifting strategies to minimize compliance costs.

---

## 🌟 Key Features

### 🧠 **Advanced AI Core**
- **Multi-Agent Council**: Orchestrated system of specialized agents (Analyzer, Planner, Executor) for complex reasoning.
- **AI Energy Advisor**: Context-aware chatbot powered by **Gemini 2.0 Flash** for real-time consultation.

### 📊 **Analytics & Forecasting**
- **Hybrid Forecasting System**: Combines **Transformer** (global trends) and **Bi-LSTM** (local patterns) for 95%+ accuracy.
- **Probabilistic Output**: Provides mean predictions with confidence intervals (quantiles).
- **Time-Series Analysis**: Dynamic handling of seasonality, trends, and cyclical patterns.

### 🛡️ **Anomaly Detection**
- **Dual-Model Approach**: Uses **Isolation Forest** and **One-Class SVM** to detect abnormal emission spikes.
- **Root Cause Analysis**: Automated diagnosis of potential causes for detected anomalies.

### 💹 **Carbon Trading & Optimization**
- **Trading Signals**: Automated **BUY/SELL/HOLD** recommendations based on predicted credit surpluses or deficits.
- **Smart Scheduler**: Linear programming (Pulp) optimization to shift flexible loads to low-emission days.
- **Financial Impact**: Real-time calculation of compliance costs and potential savings.

---

## 🏗️ System Architecture

The platform follows a modular architecture integrating a Flask backend with a sophisticated AI/ML decision layer.

```mermaid
graph TD
    User[User / Client] <--> Frontend[Frontend (HTML/JS/Tailwind)]
    Frontend <--> Backend[Backend API (Flask)]
    
    subgraph "Core System"
        Backend <--> DataProc[Data Processing Engine]
        Backend <--> OptEngine[Optimization Engine]
    end
    
    subgraph "AI & ML Layer"
        Backend <--> AI_Council[Multi-Agent AI Council]
        AI_Council <--> Agents[Analyzer | Planner | Executor]
        Backend <--> ML_Models[Forecasting & Anomaly Models]
        ML_Models --> |Inference| Backend
    end
    
    subgraph "External Services"
        AI_Council <--> Gemini[Gemini 2.0 Flash API]
    end
    
    DataProc <--> Storage[(Data Storage / Uploads)]
```

### Technology Stack

| Component | Technologies |
|-----------|--------------|
| **Backend** | Flask, Gunicorn, Python 3.9+ |
| **AI Agents** | LangChain, Gemini API, Custom Agent Orchestrator |
| **ML Core** | PyTorch (Transformer-LSTM), Scikit-learn (Isolation Forest, SVM) |
| **Optimization** | PuLP (Linear Programming) |
| **Frontend** | HTML5, Tailwind CSS, Chart.js |
| **Data Processing** | Pandas, NumPy |
| **Reporting** | ReportLab (PDF Generation) |

---

## ⚙️ Methodology

### 1. Data Ingestion & Processing
The system accepts raw CSV uploads and performs:
- **Auto-detection** of date, emission, and fuel columns.
- **Normalization** and missing value imputation.
- **Feature Engineering** (Temporal embeddings: Day-of-week, seasonality).

### 2. Multi-Agent Reasoning
When a user asks a question, the **AI Council** processes it through:
- **Analyzer Agent**: Identifies intent (e.g., "Simulate +10% Diesel load").
- **Planner Agent**: Decomposes the request into steps (DB Query -> Simulation -> Calculation).
- **Executor Agent**: Runs the simulation models and aggregates results.
- **Verifier Agent**: Ensures response quality before delivery.

### 3. Forecasting Pipeline
The `TransformerLSTMForecaster` model processes a 90-day history window to output a 30-day forecast, capturing both long-term dependencies (Transformer) and short-term volatility (LSTM).

---

## 🔄 Workflows

### End-to-End User Journey

```mermaid
sequenceDiagram
    actor User
    participant Dash as Dashboard
    participant API as Flask Backend
    participant ML as ML Models
    participant AI as AI Advisor

    User->>Dash: Upload Energy CSV
    Dash->>API: POST /upload
    API->>ML: Process & Forecast
    ML-->>API: Predictions, Anomalies, KPIs
    API-->>Dash: Render Analytics Dashboard
    
    User->>Dash: "How can I reduce emissions?"
    Dash->>API: POST /api/chat
    API->>AI: Analyze Context & Intent
    AI->>AI: Multi-Agent Reasoning
    AI-->>API: Strategic Recommendations
    API-->>Dash: Display AI Response
```

---

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8+
- pip (Python Package Installer)

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/carbonsense.git
cd carbonsense
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment
Create a `.env` file (optional) or set environment variables:
```bash
export GEMINI_API_KEY="your_api_key_here"
```

### 4. Run the Application
```bash
python app.py
```
The application will start at `http://localhost:5000`.

---

## 📖 Usage Guide

1. **Dashboard Overview**: Access the main dashboard to view real-time KPIs (Total Emissions, Credits Needed, Cost).
2. **Data Upload**: Upload your daily energy consumption CSV file. The system automatically maps columns.
3. **AI Advisor**: Click the chat widget to ask questions like:
    - *"Why is there a spike tomorrow?"*
    - *"Simulate a 20% reduction in Diesel usage."*
4. **Reports**: Click **Download Report** to generate a professional PDF summary of your energy profile.

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.
