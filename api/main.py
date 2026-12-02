"""
main.py
API FastAPI qui expose le pipeline de notification personnalisee.
Charge les regles de timing (DSO2) et le dataset UNE SEULE FOIS au
demarrage (pas a chaque requete, sinon tres inefficace).

Lancement : uvicorn api.main:app --reload --port 8000
Documentation auto-generee : http://127.0.0.1:8000/docs
"""

import sys
import pandas as pd
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from src.orchestration import process_customer
from src.dso2_business_rule import compute_best_time_rules
from api.schemas import NotificationRequest, NotificationResponse, CustomerSummary

app = FastAPI(
    title="Ooredoo Notification System API",
    description="API exposant le pipeline DSO1 (classification) + DSO2 (timing) + DSO3 (RAG/LLM) "
                "pour generer des notifications client personnalisees.",
    version="1.0.0",
)

# Autorise Streamlit (ou tout autre frontend) a appeler cette API depuis
# un autre port/origine -- necessaire en developpement local.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Etat charge une seule fois au demarrage de l'API ---
_state = {}


@app.on_event("startup")
def load_resources():
    """Charge le dataset et calcule les regles de timing DSO2 une seule
    fois, au demarrage du serveur -- evite de recharger 500K lignes a
    chaque requete HTTP."""
    print("[startup] Chargement du dataset et des regles de timing...")
    df = pd.read_csv(config.OUTPUT_PATH)
    _state["customers_df"] = df
    _state["time_rules"] = compute_best_time_rules(df)
    print(f"[startup] {len(df)} clients charges. Regles de timing calculees.")


@app.get("/health")
def health_check():
    """Endpoint simple pour verifier que l'API tourne (utile pour le
    monitoring / les checks de sante en production)."""
    return {"status": "ok", "customers_loaded": len(_state.get("customers_df", []))}


@app.get("/customers", response_model=list[CustomerSummary])
def list_customers(limit: int = 20):
    """Retourne un echantillon de clients (pour peupler une liste
    deroulante cote frontend, par exemple)."""
    df = _state["customers_df"]
    sample = df.sample(n=min(limit, len(df)), random_state=42)
    return sample[["subscriber_id", "customer_type", "age", "client_value"]].to_dict(orient="records")


@app.post("/predict/notification", response_model=NotificationResponse)
def predict_notification(request: NotificationRequest):
    """Endpoint principal : etant donne un subscriber_id, fait tourner
    tout le pipeline (DSO1 -> DSO2 -> DSO3 -> Business Rules) et retourne
    le Final Notification Package."""
    df = _state["customers_df"]
    matching_rows = df[df["subscriber_id"] == request.subscriber_id]

    if matching_rows.empty:
        raise HTTPException(status_code=404, detail=f"subscriber_id {request.subscriber_id} introuvable.")

    customer_row = matching_rows.iloc[0].to_dict()

    try:
        package = process_customer(customer_row, _state["time_rules"])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur pendant le traitement : {e}")

    return package