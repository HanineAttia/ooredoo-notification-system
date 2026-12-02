# 📲 Personalized Telecom Customer Notifications

> Personalized telecom customer notifications: XGBoost predicts the notification category, a business rule sets the send time, and a RAG pipeline writes bilingual (FR/AR) messages with an offer-ID guardrail. FastAPI · Streamlit · Docker.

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
- a **guardrail status** confirming that the message cites an offer it was actually given

It was built during an engineering internship with the Data Science team of a telecom operator's Marketing department (June–August 2026).

## Architecture

```
                 ┌──────────────────────────┐
 subscriber_id ─▶│  DSO4 · FastAPI backend  │◀── Streamlit UI (HTTP)
                 └────────────┬─────────────┘
                              │ process_customer()
        ┌─────────────────────┼───────────────────────────┐
        ▼                     ▼                           ▼
┌────────────────┐   ┌───────────────────┐   ┌───────────────────────────────┐
│ DSO1 · XGBoost │   │ DSO2 · Rule-based │   │ DSO3 · RAG generation         │
│ category (1/5) │──▶│ send day & hour   │──▶│ MiniLM embeddings + ChromaDB  │
└────────────────┘   └───────────────────┘   │ → top-3 offers → LLM (Groq)   │
                                             │ → guardrails (offer ID, lang) │
                                             └───────────────────────────────┘
```

| Module | Role | Approach |
|---|---|---|
| **DSO1** | Predict the notification category | XGBoost multiclass classifier (27 features: 11 numeric, 16 categorical) |
| **DSO2** | Choose the send time | Business rule: most frequent day and hour per customer type (B2B: Thursday 10:00, B2C: Saturday 19:00) |
| **DSO3** | Write the message | RAG: `paraphrase-multilingual-MiniLM-L12-v2` + ChromaDB (28 offers) + LLM via Groq (`openai/gpt-oss-120b`) |
| **DSO4** | Serve the system | FastAPI REST API + Streamlit demo UI that calls the API over HTTP |

### Why a business rule for timing?

A diagnostic (`src/dso2_diagnostic.py`) compared an XGBoost model against a majority-class baseline for the send day and the send hour. The model gained **under one point** (+0.96 pt for the day, +0.43 pt for the hour), so there was no real signal to learn. The rule takes the most frequent day and hour for each customer type, is easy for the business team to read, and needs no retraining.

Two extra safety rules apply: any hour between 00:00 and 06:59 is moved to 09:00, and an unknown customer type falls back to Wednesday 12:00.

### Guardrails (DSO3)

- **Offer-ID check:** the LLM must end its message with `[offer_id: XXXXX]`, and that ID must belong to one of the 3 offers it was given. This blocks invented offers, prices or durations. The tag is removed before the message is returned.
- **Language check:** if the message is not in the expected language, it is generated again (up to 3 tries).
- **Retries:** temporary API errors (429 and 503) are retried with exponential backoff.

If a check fails, the message is not returned (`message: null`) and the status is `REJECTED_SUSPECTED_HALLUCINATION`.

## Results

| Experiment | Result |
|---|---|
| DSO1: category classification | **94.8 % accuracy**, **0.9395 macro-F1** on a stratified 20 % test set (majority baseline: 33.5 %) |
| DSO2: send-time diagnostic | ML gain under 1 pt over the baseline, so the business rule was kept |
| DSO3: LLM comparison, 10 customers × 4 models (Mistral Small, Mistral Large, Llama 3.3 70B via Groq, Gemini Flash) | Guardrail passed **40/40**. Mean latency: Groq 0.8 s, Mistral Small 1.8 s, Mistral Large 2.7 s, Gemini 19.5 s |
| Modular pipeline vs. single end-to-end LLM (5 customers) | The single LLM showed **mode collapse**: Retention and the same offer for all 5 customers. The modular pipeline gave 4 different categories |

> ⚠️ **Limitation:** the target category follows readable business rules, so the DSO1 score measures how well the model reproduces the label. It does not measure how well the messages work in practice, which would need an A/B test.

## Project structure

```
.
├── config.py                  # Centralized paths
├── streamlit_app.py           # Demo UI (DSO4)
├── show_messages.py           # Prints messages from the Mistral vs. Groq comparison
├── api/
│   ├── main.py                # FastAPI app (DSO4)
│   └── schemas.py             # Pydantic schemas
├── src/
│   ├── data_prep.py           # Data cleaning
│   ├── dso1_classification.py # Classifier training (DSO1)
│   ├── inference.py           # Category prediction (DSO1)
│   ├── dso2_diagnostic.py     # Send-time diagnostic (DSO2)
│   ├── dso2_business_rule.py  # Send-time rule (DSO2)
│   ├── dso3_vectorstore.py    # Vector store, query and prompt (DSO3)
│   ├── dso3_llm.py            # Mistral generation and guardrails (DSO3)
│   ├── dso3_llm_groq.py       # Groq generation, used by the pipeline (DSO3)
│   ├── dso3_llm_gemini.py     # Gemini generation, for comparison only
│   ├── orchestration.py       # Full pipeline
│   ├── llm_end_to_end.py      # Single-LLM baseline
│   ├── compare_*.py           # Comparison scripts
│   └── plot_notification_category.py
├── data/
│   ├── raw/Offers/            # Offer catalog (JSON)
│   ├── processed/             # Comparison results and generated packages
│   └── vectorstore/           # ChromaDB index of the offers
├── models/                    # DSO1 artifacts (model, encoders, feature list)
├── Dockerfile.api
├── Dockerfile.streamlit
├── compose.yaml
├── requirements.txt           # API and pipeline
└── requirements-streamlit.txt # UI only
```

## Getting started

### Prerequisites

- A **Groq** API key (used by the pipeline)
- Optional: Mistral and Gemini API keys, only for the comparison scripts and the end-to-end baseline
- The cleaned customer dataset at `data/processed/clean_customer_augmented.csv` (not in the repository, see [Data notice](#data-notice))
- Docker and Docker Compose, **or** Python 3.11

Create a `.env` file at the root of the project:

```env
GROQ_API_KEY=your_groq_key
MISTRAL_API_KEY=your_mistral_key   # optional
GEMINI_API_KEY=your_gemini_key     # optional
```

### Option 1: Docker (recommended)

```bash
docker compose up --build
```

- API: http://localhost:8000 (interactive docs at http://localhost:8000/docs)
- Streamlit UI: http://localhost:8501

### Option 2: Local setup

The trained model (`models/`) and the vector store (`data/vectorstore/`) are already in the repository, so you only need to rebuild them if the data changes.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Optional: rebuild everything from the raw data
python -m src.data_prep
python -m src.dso1_classification
python -m src.dso3_vectorstore

# Start the API
uvicorn api.main:app --reload --port 8000
```

To run the UI outside Docker, first change `API_URL` in `streamlit_app.py` to `http://localhost:8000` (the default `http://api:8000` only works inside Docker Compose), then:

```bash
pip install -r requirements-streamlit.txt
streamlit run streamlit_app.py
```

To run the pipeline on 5 sample customers without the API:

```bash
python -m src.orchestration
```

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service status and number of customers loaded |
| `GET` | `/customers?limit=20` | Sample of customers (`subscriber_id`, `customer_type`, `age`, `client_value`) |
| `POST` | `/predict/notification` | Runs the full pipeline for one customer |

**Example request**

```bash
curl -X POST http://localhost:8000/predict/notification \
  -H "Content-Type: application/json" \
  -d '{"subscriber_id": 104242}'
```

**Example response**

```json
{
  "subscriber_id": 104242,
  "notification_category": "Informational",
  "scheduled_day": "Saturday",
  "scheduled_hour": 19,
  "preferred_language": "Arabic",
  "message": "…",
  "guardrail_status": "OK",
  "generated_at": "2026-08-07T08:48:00"
}
```

The API returns `404` for an unknown `subscriber_id` and `500` if the pipeline fails.

## Tech stack

| Layer | Tools |
|---|---|
| Data & ML | pandas, NumPy, scikit-learn, XGBoost |
| RAG | Sentence-Transformers, ChromaDB |
| LLMs | Groq (pipeline); Mistral and Gemini (comparisons) |
| Serving | FastAPI, Uvicorn, Pydantic |
| UI | Streamlit |
| Deployment | Docker, Docker Compose |

## Future work

- Measure real impact with A/B tests (open and conversion rates)
- Personalize send times per customer once richer behavioral data is available
- Restrict CORS and add authentication before any production use
- Add CI, unit tests, and monitoring of LLM outputs

## Data notice

The customer data (raw and cleaned, about 500,000 rows) is confidential and **is not included** in this repository. The API needs `data/processed/clean_customer_augmented.csv` to start.

## Author

**Hanine Attia**, engineering student at ESPRIT
