"""
compare_llm_providers.py
Fait tourner EXACTEMENT le meme pipeline (DSO1 -> DSO2 -> DSO3 retrieval
-> meme prompt) pour un echantillon de clients, mais genere le message
final une fois avec Mistral, une fois avec Groq (Llama 3.3 70B) -- pour
comparer objectivement les deux fournisseurs sur les memes conditions.

Mesure : latence, taux de reussite du guardrail, et affiche les messages
generes cote a cote pour une comparaison qualitative manuelle.

Output : data/processed/comparison_mistral_vs_groq.csv
"""

import sys
import time
import pandas as pd
from pathlib import Path
from datetime import datetime

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

from .inference import predict_notification_category
from .dso3_vectorstore import build_query_text, query_offers, build_prompt
from .dso3_llm import generate_message, check_no_hallucination, strip_offer_id_tag
from .dso3_llm_groq import generate_message_groq


def process_customer_with_provider(customer_row: dict, generate_fn, provider_name: str) -> dict:
    """Fait tourner le pipeline jusqu'au prompt (identique pour tous les
    fournisseurs), puis genere le message avec la fonction de generation
    passee en parametre (Mistral ou Groq). Mesure aussi la latence."""

    category = predict_notification_category(customer_row)

    language = "français" if str(customer_row.get("preferred_language")).lower() != "arabic" else "arabe"
    query = build_query_text(customer_row, category)
    retrieved = query_offers(query)
    prompt = build_prompt(customer_row, category, retrieved, language=language)

    start_time = time.time()
    raw_message = generate_fn(prompt)
    latency_seconds = round(time.time() - start_time, 2)

    is_valid = check_no_hallucination(raw_message, retrieved)
    clean_message = strip_offer_id_tag(raw_message)

    return {
        "subscriber_id": customer_row.get("subscriber_id"),
        "provider": provider_name,
        "notification_category": category,
        "message": clean_message if is_valid else None,
        "guardrail_status": "OK" if is_valid else "SUSPECT",
        "latency_seconds": latency_seconds,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }


def compare_providers(n_customers: int = 5) -> pd.DataFrame:
    print(f"[compare_providers] Chargement de {n_customers} clients...")
    full_df = pd.read_csv(config.OUTPUT_PATH)
    customers_df = full_df.sample(n=n_customers, random_state=42).reset_index(drop=True)

    results = []
    for i, row in customers_df.iterrows():
        customer_row = row.to_dict()
        subscriber_id = customer_row.get("subscriber_id")

        print(f"\n[compare_providers] Client {i+1}/{n_customers} (subscriber_id={subscriber_id})")

        # --- Mistral ---
        try:
            result_mistral = process_customer_with_provider(customer_row, generate_message, "mistral")
            print(f"  Mistral : {result_mistral['guardrail_status']} | {result_mistral['latency_seconds']}s")
        except Exception as e:
            print(f"  Mistral : ERREUR ({e})")
            result_mistral = {
                "subscriber_id": subscriber_id, "provider": "mistral",
                "notification_category": None, "message": None,
                "guardrail_status": f"ERROR: {e}", "latency_seconds": None,
                "generated_at": datetime.now().isoformat(timespec="seconds"),
            }

        # --- Groq ---
        try:
            result_groq = process_customer_with_provider(customer_row, generate_message_groq, "groq")
            print(f"  Groq    : {result_groq['guardrail_status']} | {result_groq['latency_seconds']}s")
        except Exception as e:
            print(f"  Groq    : ERREUR ({e})")
            result_groq = {
                "subscriber_id": subscriber_id, "provider": "groq",
                "notification_category": None, "message": None,
                "guardrail_status": f"ERROR: {e}", "latency_seconds": None,
                "generated_at": datetime.now().isoformat(timespec="seconds"),
            }

        results.append(result_mistral)
        results.append(result_groq)

    results_df = pd.DataFrame(results)
    output_path = Path(config.OUTPUT_PATH).parent / "comparison_mistral_vs_groq.csv"
    results_df.to_csv(output_path, index=False)

    print("\n" + "=" * 70)
    print("RESUME COMPARATIF")
    print("=" * 70)
    print(results_df[["subscriber_id", "provider", "guardrail_status", "latency_seconds"]].to_string(index=False))

    print("\n" + "=" * 70)
    print("STATISTIQUES PAR FOURNISSEUR")
    print("=" * 70)
    stats = results_df.groupby("provider").agg(
        guardrail_ok_rate=("guardrail_status", lambda x: (x == "OK").mean()),
        avg_latency_seconds=("latency_seconds", "mean"),
    )
    print(stats)

    print(f"\nSauvegarde complete dans {output_path}")
    return results_df


if __name__ == "__main__":
    compare_providers(n_customers=20)
