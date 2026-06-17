# Insurance Claims Anomaly Detector

A three-layer anomaly detection system for insurance claims 
combining rule-based checks, ML (Isolation Forest), and LLM 
explanations — built on patterns from real claims processing experience.

## What it does
- Layer 1 — Rules: flags duplicates, missing fields, late submissions,
  suspicious amounts
- Layer 2 — ML: Isolation Forest detects statistically unusual claims
  that rules miss
- Layer 3 — LLM: Groq (Llama 3.1) explains each anomaly in plain English
- Streamlit UI with severity-grouped results (HIGH/MEDIUM/LOW)
- Downloadable audit-ready CSV report

## Why three layers
Rules catch what you know about.
Isolation Forest catches what the data knows about.
LLM makes it actionable for a human reviewer.

## Tech stack
- ML: scikit-learn Isolation Forest
- LLM: Groq — Llama 3.1 8B
- Framework: LangChain
- UI: Streamlit
- Data: pandas, scikit-learn preprocessing

## Setup
```bash
git clone https://github.com/yourusername/project-anomaly-detector
cd project-anomaly-detector
pip install -r requirements.txt
```

Add to `.env`:
GROQ_API_KEY=your-key-here
Run:
```bash
python data_generator.py
streamlit run app.py
```

## Background
Modeled on real insurance claims validation problems — duplicate 
detection, mandatory field validation, and statistical anomaly 
detection in batch claim processing workflows.