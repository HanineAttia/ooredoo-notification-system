"""
llm_end_to_end.py
Approche alternative proposee par l'encadrante : au lieu du pipeline
modulaire (DSO1 XGBoost -> DSO2 regle metier -> DSO3 RAG), on donne TOUT
au LLM (profil client brut + catalogue complet d'offres) et on le laisse
decider lui-meme : la categorie de notification, le meilleur jour/heure,
ET le message final.

Objectif : comparer cette approche avec le pipeline modulaire
(src/orchestration.py) sur les memes clients, pour le rapport de stage.

Input  : data/processed/clean_customer_augmented.csv
         data/raw/Offers/ooredoo_offer_catalog.json
Output : data/processed/llm_end_to_end_packages.csv
"""

import os
import sys
import json
import re
import pandas as pd
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
from mistralai.client import Mistral

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from .dso3_vectorstore import load_offer_catalog

load_dotenv()
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY")
MODEL_NAME = "mistral-small-latest"

VALID_CATEGORIES = ["Retention", "Upsell", "Re-engagement", "Informational", "New Offer"]
VALID_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

OFFER_CATALOG_PATH = "data/raw/Offers/ooredoo_offer_catalog.json"


def format_full_catalog(offers: list[dict]) -> str:
    """Formate le catalogue COMPLET (les 28 offres) en texte pour le
    prompt -- contrairement au pipeline modulaire, ici pas de retrieval,
    le LLM voit tout le catalogue d'un coup et doit choisir lui-meme."""
    lines = []
    for offer in offers:
        lines.append(
            f"- offer_id: {offer['offer_id']} | {offer['offer_name']} | "
            f"Categorie: {offer['category']} | {offer['description']} | "
            f"Public cible: {offer['target_segment']} | Prix: {offer['price_tnd']} TND | "
            f"Validite: {offer['validity_days']} jours"
        )
    return "\n".join(lines)


def build_end_to_end_prompt(customer_row: dict, catalog_text: str) -> str:
    """Construit UN SEUL prompt qui demande au LLM de tout decider :
    categorie, jour, heure, offre choisie, et message final. Reponse
    demandee en JSON strict pour un parsing fiable."""

    language = "français" if str(customer_row.get("preferred_language")).lower() != "arabic" else "arabe"

    prompt = f"""Tu es un systeme complet de decision Ooredoo Tunisie. A partir du profil client
ci-dessous et du catalogue d'offres complet, tu dois decider TOI-MEME :
1. La categorie de notification la plus adaptee (choisis EXACTEMENT parmi : {", ".join(VALID_CATEGORIES)})
2. Le meilleur jour de la semaine pour le contacter (choisis EXACTEMENT parmi : {", ".join(VALID_DAYS)})
3. La meilleure heure (un entier entre 9 et 20, jamais la nuit)
4. L'offre la plus pertinente du catalogue (utilise UNIQUEMENT un offer_id du catalogue ci-dessous, n'invente jamais)
5. Un message court (2-3 phrases) en {language}, base UNIQUEMENT sur l'offre choisie, sans inventer de prix/details

PROFIL CLIENT :
- customer_type: {customer_row.get('customer_type')}
- age: {customer_row.get('age')}
- anciennete_jours: {customer_row.get('anciennete_jours')}
- revenue_202505: {customer_row.get('revenue_202505')}
- vol_data_202505: {customer_row.get('vol_data_202505')}
- proba_churn: {customer_row.get('proba_churn')}
- client_value: {customer_row.get('client_value')}
- flag_churn: {customer_row.get('flag_churn')}
- preferred_language: {customer_row.get('preferred_language')}

CATALOGUE COMPLET DES OFFRES :
{catalog_text}

Reponds STRICTEMENT en JSON valide, sans texte avant/apres, sans balises markdown, avec exactement ces cles :
{{"notification_category": "...", "scheduled_day": "...", "scheduled_hour": 0, "offer_id": "...", "message": "..."}}
"""
    return prompt


import time  # a ajouter en haut du fichier avec les autres imports
 
 
def call_llm_end_to_end(prompt: str, max_retries: int = 3) -> dict:
    """Appelle le LLM et parse sa reponse JSON. Reessaie automatiquement
    en cas d'erreur temporaire (429/503) avant d'abandonner. Gere aussi
    le cas ou le LLM entoure sa reponse de ```json ... ``` malgre la
    consigne."""
    client = Mistral(api_key=MISTRAL_API_KEY)
 
    raw_text = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.complete(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            raw_text = response.choices[0].message.content
            break
        except Exception as e:
            error_text = str(e)
            is_retryable = "429" in error_text or "503" in error_text
            if is_retryable and attempt < max_retries:
                wait_time = attempt * 3
                print(f"  [call_llm_end_to_end] Erreur temporaire (tentative {attempt}/{max_retries}), "
                      f"nouvelle tentative dans {wait_time}s...")
                time.sleep(wait_time)
                continue
            raise  # pas retryable, ou plus de tentatives -> on relance
 
    cleaned = re.sub(r"^```json\s*|\s*```$", "", raw_text.strip())
 
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        parsed = {"parse_error": True, "raw_response": raw_text}
 
    return parsed


def validate_end_to_end_output(parsed: dict, valid_offer_ids: set) -> dict:
    """Guardrail pour l'approche end-to-end : verifie que CHAQUE champ
    respecte les contraintes attendues (categorie valide, jour valide,
    heure dans la plage, offer_id reellement dans le catalogue). Plus de
    choses peuvent aller mal ici que dans le pipeline modulaire, car le
    LLM decide de tout, pas seulement du message."""
    errors = []

    if parsed.get("parse_error"):
        return {"is_valid": False, "errors": ["JSON invalide renvoye par le LLM"]}

    if parsed.get("notification_category") not in VALID_CATEGORIES:
        errors.append(f"categorie invalide: {parsed.get('notification_category')}")

    if parsed.get("scheduled_day") not in VALID_DAYS:
        errors.append(f"jour invalide: {parsed.get('scheduled_day')}")

    hour = parsed.get("scheduled_hour")
    if not isinstance(hour, int) or not (0 <= hour <= 23):
        errors.append(f"heure invalide: {hour}")

    if parsed.get("offer_id") not in valid_offer_ids:
        errors.append(f"offer_id invalide/invente: {parsed.get('offer_id')}")

    return {"is_valid": len(errors) == 0, "errors": errors}


def process_customer_end_to_end(customer_row: dict, catalog_text: str, valid_offer_ids: set) -> dict:
    """Pipeline end-to-end complet pour UN client."""
    prompt = build_end_to_end_prompt(customer_row, catalog_text)
    parsed = call_llm_end_to_end(prompt)
    validation = validate_end_to_end_output(parsed, valid_offer_ids)

    package = {
        "subscriber_id": customer_row.get("subscriber_id"),
        "notification_category": parsed.get("notification_category"),
        "scheduled_day": parsed.get("scheduled_day"),
        "scheduled_hour": parsed.get("scheduled_hour"),
        "offer_id": parsed.get("offer_id"),
        "message": parsed.get("message") if validation["is_valid"] else None,
        "guardrail_status": "OK" if validation["is_valid"] else f"REJECTED: {'; '.join(validation['errors'])}",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    return package


def run_end_to_end(n_customers: int = 5) -> pd.DataFrame:
    """Fait tourner l'approche end-to-end sur un echantillon de clients.
    Chaque client est traite dans un try/except : une erreur (meme apres
    les retries) sur UN client n'interrompt plus tout le batch."""
    print(f"[run_end_to_end] Chargement de {n_customers} clients...")
    full_df = pd.read_csv(config.OUTPUT_PATH)
    customers_df = full_df.sample(n=n_customers, random_state=42).reset_index(drop=True)
 
    offers = load_offer_catalog(OFFER_CATALOG_PATH)
    catalog_text = format_full_catalog(offers)
    valid_offer_ids = {str(o["offer_id"]) for o in offers}
 
    results = []
    for i, row in customers_df.iterrows():
        customer_row = row.to_dict()
        print(f"[run_end_to_end] Traitement client {i+1}/{n_customers} (subscriber_id={customer_row.get('subscriber_id')})...")
 
        try:
            package = process_customer_end_to_end(customer_row, catalog_text, valid_offer_ids)
            print(f"  -> Categorie: {package['notification_category']} | "
                  f"Timing: {package['scheduled_day']} {package['scheduled_hour']}h | "
                  f"Guardrail: {package['guardrail_status']}")
        except Exception as e:
            print(f"  -> ERREUR pour ce client : {e}")
            package = {
                "subscriber_id": customer_row.get("subscriber_id"),
                "notification_category": None,
                "scheduled_day": None,
                "scheduled_hour": None,
                "offer_id": None,
                "message": None,
                "guardrail_status": f"ERROR: {e}",
                "generated_at": datetime.now().isoformat(timespec="seconds"),
            }
 
        results.append(package)
 
    results_df = pd.DataFrame(results)
    output_path = Path(config.OUTPUT_PATH).parent / "llm_end_to_end_packages.csv"
    results_df.to_csv(output_path, index=False)
    print(f"\n[run_end_to_end] {len(results_df)} packages sauvegardes dans {output_path}")
 
    return results_df


if __name__ == "__main__":
    results = run_end_to_end(n_customers=5)
    print("\n" + "=" * 60)
    print("RESUME FINAL - APPROCHE END-TO-END")
    print("=" * 60)
    print(results[["subscriber_id", "notification_category", "scheduled_day", "scheduled_hour", "offer_id", "guardrail_status"]].to_string(index=False))