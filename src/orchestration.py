"""
orchestration.py
Orchestration Layer : fait tourner le pipeline complet
(DSO1 -> DSO2 -> DSO3 -> Business Rules) sur de vrais clients du dataset,
pas seulement sur un client de test invente a la main.

Pour chaque client :
  1. DSO1 predit la notification_category
  2. DSO2 (regle metier) donne le meilleur jour/heure de contact
  3. DSO3 (RAG) recupere les offres pertinentes et genere le message
  4. Business Rules Engine applique les dernieres verifications
     (horaires valides, guardrail anti-hallucination)
  5. Le resultat est assemble en un "Final Notification Package"

Input  : data/processed/clean_customer_augmented.csv (utilise un
         echantillon de N clients pour ne pas tout faire tourner d'un coup)
Output : data/processed/notification_packages.csv
"""

import sys
import pandas as pd
from pathlib import Path
from datetime import datetime

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

from .inference import predict_notification_category
from .dso2_business_rule import compute_best_time_rules, predict_best_time
from .dso3_vectorstore import build_query_text, query_offers
from .dso3_llm import generate_message, check_no_hallucination, strip_offer_id_tag, build_prompt, generate_validated_message
from .dso3_llm_groq import generate_message_groq

N_CUSTOMERS_DEFAULT = 5  # nombre de clients traites par defaut (garder petit pour les tests)

# Heures de nuit a eviter, meme si le modele/regle en proposait une
# (regle metier explicite, cf. "Business Time Validation" dans le diagramme)
NIGHT_HOURS_TO_AVOID = set(range(0, 7))  # 00h-06h


def load_customers(path=config.OUTPUT_PATH, n=N_CUSTOMERS_DEFAULT) -> pd.DataFrame:
    """Charge un echantillon de N clients depuis le dataset propre."""
    df = pd.read_csv(path)
    sample = df.sample(n=n, random_state=42).reset_index(drop=True)
    return sample


def map_language(preferred_language: str) -> str:
    """Convertit la valeur brute du dataset ('French'/'Arabic') vers le
    format attendu par build_prompt ('français'/'arabe')."""
    if str(preferred_language).strip().lower() == "arabic":
        return "arabe"
    return "français"


def apply_business_time_validation(hour: int) -> int:
    """Regle metier simple : si l'heure tombe dans une plage de nuit
    (00h-06h), on la decale a 9h (heure de bureau raisonnable) plutot que
    de deranger le client en pleine nuit."""
    if hour in NIGHT_HOURS_TO_AVOID:
        return 9
    return hour


def process_customer(customer_row: dict, time_rules: dict) -> dict:
    """Fait tourner le pipeline complet pour UN client, et retourne le
    Final Notification Package sous forme de dictionnaire."""

    # --- DSO1 : Why contact this customer ---
    category = predict_notification_category(customer_row)

    # --- DSO2 : Best Time (regle metier) ---
    best_time = predict_best_time(customer_row.get("customer_type"), time_rules)
    validated_hour = apply_business_time_validation(best_time["peak_hour"])

    # --- DSO3 : Best Message (RAG) ---
    language = map_language(customer_row.get("preferred_language"))
    query = build_query_text(customer_row, category)
    retrieved = query_offers(query)
    prompt = build_prompt(customer_row, category, retrieved, language=language)
    raw_message, is_language_clean = generate_validated_message (
    prompt, generate_message_groq, language, max_attempts=3
    )

    is_valid = check_no_hallucination(raw_message, retrieved) and is_language_clean
    clean_message = strip_offer_id_tag(raw_message)

    # --- Business Rules Engine : assemblage final ---
    package = {
        "subscriber_id": customer_row.get("subscriber_id"),
        "notification_category": category,
        "scheduled_day": best_time["peak_day"],
        "scheduled_hour": validated_hour,
        "preferred_language": customer_row.get("preferred_language"),
        "message": clean_message if is_valid else None,
        "guardrail_status": "OK" if is_valid else "REJECTED_SUSPECTED_HALLUCINATION",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    return package


def run_orchestration(n_customers: int = N_CUSTOMERS_DEFAULT) -> pd.DataFrame:
    """Pipeline complet : charge N clients, calcule les regles de timing
    UNE SEULE FOIS (pas a chaque client, sinon tres inefficace), puis
    traite chaque client un par un."""

    print(f"[run_orchestration] Chargement de {n_customers} clients...")
    customers_df = load_customers(n=n_customers)

    print("[run_orchestration] Calcul des regles de timing (DSO2)...")
    full_df = pd.read_csv(config.OUTPUT_PATH)
    time_rules = compute_best_time_rules(full_df)

    results = []
    for i, row in customers_df.iterrows():
        customer_row = row.to_dict()
        print(f"\n[run_orchestration] Traitement client {i+1}/{n_customers} (subscriber_id={customer_row.get('subscriber_id')})...")

        try:
            package = process_customer(customer_row, time_rules)
            print(f"  -> Categorie: {package['notification_category']} | "
                  f"Timing: {package['scheduled_day']} {package['scheduled_hour']}h | "
                  f"Guardrail: {package['guardrail_status']}")
            results.append(package)
        except Exception as e:
            print(f"  -> ERREUR pour ce client : {e}")
            results.append({
                "subscriber_id": customer_row.get("subscriber_id"),
                "notification_category": None,
                "scheduled_day": None,
                "scheduled_hour": None,
                "preferred_language": customer_row.get("preferred_language"),
                "message": None,
                "guardrail_status": f"ERROR: {e}",
                "generated_at": datetime.now().isoformat(timespec="seconds"),
            })

    results_df = pd.DataFrame(results)
    output_path = Path(config.OUTPUT_PATH).parent / "notification_packages.csv"
    results_df.to_csv(output_path, index=False)
    print(f"\n[run_orchestration] {len(results_df)} packages sauvegardes dans {output_path}")

    return results_df


if __name__ == "__main__":
    results = run_orchestration(n_customers=5)
    print("\n" + "=" * 60)
    print("RESUME FINAL")
    print("=" * 60)
    print(results[["subscriber_id", "notification_category", "scheduled_day", "scheduled_hour", "guardrail_status"]].to_string(index=False))