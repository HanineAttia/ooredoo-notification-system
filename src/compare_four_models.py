"""
compare_four_models.py
Comparaison finale a 4 modeles : mistral-small-latest, mistral-large-latest,
groq/llama-3.3-70b, et gemini-2.5-flash. Objectif : trouver le meilleur
compromis fiabilite/latence/concision/qualite multilingue pour justifier
le choix final du LLM dans le rapport de stage.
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
from .dso3_llm_gemini import generate_message_gemini

MISTRAL_SMALL = "mistral-small-latest"
MISTRAL_LARGE = "mistral-large-latest"


def process_customer_with_provider(customer_row: dict, generate_fn, provider_name: str) -> dict:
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


def compare_four(n_customers: int = 10) -> pd.DataFrame:
    print(f"[compare_four] Chargement de {n_customers} clients...")
    full_df = pd.read_csv(config.OUTPUT_PATH)
    customers_df = full_df.sample(n=n_customers, random_state=42).reset_index(drop=True)

    providers = [
        ("mistral-small", lambda p: generate_message(p, model_name=MISTRAL_SMALL)),
        ("mistral-large", lambda p: generate_message(p, model_name=MISTRAL_LARGE)),
        ("groq", generate_message_groq),
        ("gemini", generate_message_gemini),
    ]

    results = []
    for i, row in customers_df.iterrows():
        customer_row = row.to_dict()
        subscriber_id = customer_row.get("subscriber_id")
        print(f"\n[compare_four] Client {i+1}/{n_customers} (subscriber_id={subscriber_id})")

        for provider_name, generate_fn in providers:
            try:
                result = process_customer_with_provider(customer_row, generate_fn, provider_name)
                print(f"  {provider_name:15s}: {result['guardrail_status']} | {result['latency_seconds']}s")
            except Exception as e:
                print(f"  {provider_name:15s}: ERREUR ({e})")
                result = {
                    "subscriber_id": subscriber_id, "provider": provider_name,
                    "notification_category": None, "message": None,
                    "guardrail_status": f"ERROR: {e}", "latency_seconds": None,
                    "generated_at": datetime.now().isoformat(timespec="seconds"),
                }
            results.append(result)

    results_df = pd.DataFrame(results)
    results_df["message_length"] = results_df["message"].str.len()

    output_path = Path(config.OUTPUT_PATH).parent / "comparison_four_models.csv"
    results_df.to_csv(output_path, index=False)

    print("\n" + "=" * 70)
    print("STATISTIQUES PAR MODELE")
    print("=" * 70)
    stats = results_df.groupby("provider").agg(
        guardrail_ok_rate=("guardrail_status", lambda x: (x == "OK").mean()),
        avg_latency_seconds=("latency_seconds", "mean"),
        avg_message_length=("message_length", "mean"),
        std_message_length=("message_length", "std"),
    )
    print(stats)
    print(f"\nSauvegarde complete dans {output_path}")

    return results_df


if __name__ == "__main__":
    compare_four(n_customers=10)
