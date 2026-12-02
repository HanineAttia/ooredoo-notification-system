# 📲 Personalized Telecom Customer Notifications

> Personalized telecom customer notifications: XGBoost predicts the notification category, business rules set the send time, and a RAG pipeline writes bilingual (FR/AR) messages with an offer-ID guardrail. FastAPI · Streamlit · Docker.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-3.2-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED)

## Overview

This project builds on an earlier **churn prediction** project. Finding the customers who are at risk is only half the job: the operator still has to decide **what to send, when to send it, and in which language**.

For each customer, the system returns a **notification package** with:

- a **category**, one of five: Upsell, Re-engagement, Retention, Informational or New Offer
- the **best day and hour** to send it
- a **personalized message** in the customer's preferred language (French or Arabic), built around a real offer from the catalog
- a **guardrail status** confirming that the message cites an existing offer

It was built during an engineering internship with the Data Science team of a telecom operator's Marketing department (June–August 2026).

## Architecture

```
                 ┌──────────────────────────┐
 Customer ID ──▶ │  DSO4 · FastAPI backend  │ ◀── Streamlit UI
                 └────────────┬─────────────┘
                              │ process_customer()
        ┌─────────────────────┼──────────────────────────┐
        ▼                     ▼                          ▼
┌───────────────┐   ┌──────────────────┐   ┌──────────────────────────────┐
│ DSO1 · XGBoost │   │ DSO2 · Rule-based │   │ DSO3 · RAG generation        │
│ category (1/5) │──▶│ send day & hour   │──▶│ MiniLM embeddings + ChromaDB │
└───────────────┘   └──────────────────┘   │ → top-3 offers → Mistral LLM │
                                           │ → guardrails (offer ID, lang) │
                                           └──────────────────────────────┘
```

| Module | Role | Approach |
|---|---|---|
| **DSO1** | Predict the notification category | XGBoost multiclass classifier (27 features) |
| **DSO2** | Choose the send time | Business rule by customer type (B2B: Thursday 10:00, B2C: Saturday 19:00) |
| **DSO3** | Write the message | RAG: `paraphrase-multilingual-MiniLM-L12-v2` + ChromaDB + `mistral-small-latest` |
| **DSO4** | Serve the system | FastAPI REST API + Streamlit demo UI |

### Why a business rule for timing?

A diagnostic compared an XGBoost model against a majority-class baseline. The model gained **under one point** (+0.96 pt for the day, +0.43 pt for the hour). A simple rule by customer type did slightly better, is easy for the business team to read, and needs no retraining, so the rule was kept.

### Guardrails (DSO3)

- **Offer-ID check:** the LLM must cite the `offer_id` of an offer it was actually given, which blocks invented offers, prices or durations.
- **Language check:** if the message is not in the expected language, it is generated again (up to 3 tries).
- **Retries:** temporary API errors (429 and 503) are retried with exponential backoff.

## Results

| Experiment | Result |
|---|---|
| DSO1: category classification | **94.8 % accuracy**, **0.9395 macro-F1** (majority baseline: 33.5 %) |
| DSO2: send-time diagnostic | ML gain under 1 pt, so the business rule was kept |
| DSO3: LLM comparison (Mistral Small/Large, Llama 3.3 70B via Groq, Gemini Flash) | Guardrail passed **40/40**; Mistral Small kept for latency under 2 s and short messages |
| Modular vs. end-to-end LLM (5 customers) | The single LLM showed **mode collapse** (same category for all 5); the modular pipeline found all 5 categories |

> ⚠️ **Limitation:** the target category follows readable business rules, so the DSO1 score measures how well the model reproduces the label. It does not measure how well the messages work in practice, which would need an A/B test.

## Project structure

```
.
├── config.py                  # Centralized paths
├── streamlit_app.py           # Demo UI (DSO4)
├── api/
│   ├── main.py                # FastAPI app (DSO4)
│   └── schemas.py             # Pydantic schemas
├── src/
│   ├── data_prep.py           # Data preparation
│   ├── dso1_classification.py # Classifier training (DSO1)
│   ├── inference.py           # Category prediction (DSO1)
│   ├── dso2_diagnostic.py     # Send-time diagnostic (DSO2)
│   ├── dso2_business_rule.py  # Send-time rule (DSO2)
│   ├── dso3_vectorstore.py    # Vector store, query and prompt (DSO3)
│   ├── dso3_llm.py            # Generation and guardrails (DSO3)
│   ├── orchestration.py       # Full pipeline
│   ├── llm_end_to_end.py      # Monolithic LLM baseline
│   └── compare_*.py           # Comparison scripts
├── data/{raw,processed,vectorstore}/
├── models/                    # DSO1 artifacts
├── notebooks/                 # EDA and figures
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Getting started

### Prerequisites

- A Mistral API key
- Docker and Docker Compose, **or** Python 3.11

Create a `.env` file at the root of the project:

```env
MISTRAL_API_KEY=your_api_key_here
```

### Option 1: Docker (recommended)

```bash
docker compose up --build
```

- API: http://localhost:8000 (interactive docs at http://localhost:8000/docs)
- Streamlit UI: http://localhost:8501

### Option 2: Local setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Train the classifier and build the vector store
python src/dso1_classification.py
python src/dso3_vectorstore.py

# 2. Start the API
uvicorn api.main:app --reload --port 8000

# 3. Start the UI (in another terminal)
streamlit run streamlit_app.py
```

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service status and number of customers loaded |
| `GET` | `/customers` | Sample of customer IDs (20 by default) |
| `POST` | `/predict/notification` | Runs the full pipeline for one customer |

**Example request**

```bash
curl -X POST http://localhost:8000/predict/notification \
  -H "Content-Type: application/json" \
  -d '{"customer_id": "CUST_000123"}'
```

**Example response**

```json
{
  "customer_id": "CUST_000123",
  "category": "Upsell",
  "send_day": "Saturday",
  "send_hour": 19,
  "language": "fr",
  "message": "…",
  "guardrail_passed": true,
  "generated_at": "2026-08-20T14:32:10"
}
```

The API returns `404` for an unknown customer ID and `500` if the pipeline fails.

## Tech stack

| Layer | Tools |
|---|---|
| Data & ML | pandas, NumPy, scikit-learn, XGBoost |
| RAG | Sentence-Transformers, ChromaDB, Mistral SDK |
| Serving | FastAPI, Uvicorn, Pydantic |
| UI | Streamlit |
| Deployment | Docker, Docker Compose |

## Future work

- Measure real impact with A/B tests (open and conversion rates)
- Personalize send times per customer once richer behavioral data is available
- Restrict CORS and add authentication before any production use
- Add CI, unit tests, and monitoring of LLM outputs

## Data notice

The original customer data and offer catalog are confidential and **are not included** in this repository.

## Author

**Hanine Attia**, engineering student at ESPRIT
