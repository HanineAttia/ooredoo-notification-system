"""
dso3_llm.py
Appelle le LLM (Mistral) avec le prompt construit par build_prompt,
et applique un guardrail minimal pour detecter une hallucination evidente
(mention d'un offer_id absent des offres fournies).
"""

import os
import re
import time
import sys
from pathlib import Path
from dotenv import load_dotenv
from mistralai.client import Mistral

sys.path.append(str(Path(__file__).resolve().parent.parent))
from .dso3_vectorstore import (
    load_offer_catalog, build_vector_store, query_offers,
    predict_notification_category, build_query_text, build_prompt,
)

load_dotenv()  # charge le fichier .env

MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY")
MODEL_NAME = "mistral-small-latest"  # modele gratuit/peu couteux, suffisant ici


import time


def generate_message(prompt: str, model_name: str = MODEL_NAME, max_retries: int = 3) -> str:
    """Envoie le prompt au LLM Mistral et retourne le texte genere.
    model_name permet de choisir le modele (mistral-small-latest par
    defaut, ou mistral-large-latest pour comparaison). Reessaie
    automatiquement en cas d'erreur temporaire (429/503)."""
    client = Mistral(api_key=MISTRAL_API_KEY)

    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.complete(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            return response.choices[0].message.content

        except Exception as e:
            error_text = str(e)
            is_retryable = "429" in error_text or "503" in error_text

            if is_retryable and attempt < max_retries:
                wait_time = attempt * 3
                print(f"  [generate_message] Erreur temporaire (tentative {attempt}/{max_retries}), "
                      f"nouvelle tentative dans {wait_time}s...")
                time.sleep(wait_time)
                continue

            raise

def check_no_hallucination(generated_message: str, retrieved_offers: dict) -> bool:
    """Guardrail base sur l'offer_id : le LLM doit citer explicitement
    '[offer_id: XXXXX]' a la fin de son message (voir consigne dans
    build_prompt). On verifie que cet ID fait bien partie des offres
    reellement recuperees par Chroma. Plus fiable qu'une recherche de nom
    en texte libre, qui echoue si le LLM paraphrase ou change de langue."""
    valid_ids = set(retrieved_offers["ids"][0])

    match = re.search(r"\[offer_id:\s*(\S+?)\]", generated_message)
    if not match:
        return False  # le LLM n'a cite aucun offer_id -> suspect

    cited_id = match.group(1).strip("]")
    return cited_id in valid_ids


def strip_offer_id_tag(generated_message: str) -> str:
    """Retire le tag [offer_id: XXXXX] du message avant de l'afficher/envoyer
    au client final -- ce tag est un artefact technique pour le guardrail,
    pas destine a etre lu par le client."""
    return re.sub(r"\s*\[offer_id:\s*\S+?\]\s*$", "", generated_message).strip()


def run_for_customer(test_customer: dict, language: str):
    """Fait tourner tout le pipeline (DSO1 -> retrieval -> prompt -> LLM ->
    guardrail) pour un client et une langue donnes."""
    category = predict_notification_category(test_customer)
    print("Categorie predite (DSO1):", category)

    query = build_query_text(test_customer, category)
    results = query_offers(query)
    print("Offres recuperees:", results["ids"][0])

    prompt = build_prompt(test_customer, category, results, language=language)

    message = generate_message(prompt)
    is_valid = check_no_hallucination(message, results)
    clean_message = strip_offer_id_tag(message)

    print("\n" + "=" * 60)
    print(f"MESSAGE GENERE PAR LE LLM ({language.upper()})")
    print("=" * 60)
    print(clean_message)
    print("\nGuardrail anti-hallucination:", "OK" if is_valid else "SUSPECT - offer_id absent ou non reconnu")
    print()

ARABIC_SCRIPT = re.compile(r"[\u0600-\u06FF\u0750-\u077F]")
CYRILLIC_SCRIPT = re.compile(r"[\u0400-\u04FF]")
LATIN_LETTERS = re.compile(r"[A-Za-z]")


def detect_language_mismatch(message: str, language: str) -> bool:
    """Detecte un melange de langue suspect dans le message genere.
    Retourne True si un probleme est detecte (langue incoherente).

    - Le cyrillique n'a jamais sa place ici (ni en francais, ni en arabe)
      -> toujours suspect s'il apparait.
    - En arabe : le message doit contenir de l'arabe, et pas trop de
      lettres latines (un peu de latin est tolere pour les noms de
      marque comme "Ooredoo", mais pas des phrases entieres en latin).
    - En francais : aucun caractere arabe ne doit apparaitre.
    """
    if CYRILLIC_SCRIPT.search(message):
        return True

    is_arabic = language.lower() in ("arabe", "arabic", "ar")

    if is_arabic:
        arabic_count = len(ARABIC_SCRIPT.findall(message))
        latin_count = len(LATIN_LETTERS.findall(message))
        if arabic_count == 0:
            return True  # cense etre en arabe, mais aucun caractere arabe trouve
        if latin_count > arabic_count * 0.3:  # trop de latin par rapport a l'arabe
            return True
        return False
    else:
        if ARABIC_SCRIPT.search(message):
            return True
        return False


def generate_validated_message(prompt: str, generate_fn, language: str, max_attempts: int = 3) -> tuple[str, bool]:
    """Genere un message et verifie sa purete linguistique. Si un melange
    de langue est detecte, redemande une nouvelle generation, jusqu'a
    max_attempts fois. generate_fn est la fonction de generation a
    utiliser (generate_message pour Mistral, generate_message_groq pour
    Groq, etc.) -- permet de reutiliser cette logique pour n'importe
    quel fournisseur.

    Retourne (message, is_clean) : is_clean=False si meme apres toutes
    les tentatives, un melange de langue est encore detecte -- dans ce
    cas le dernier message genere est quand meme retourne, mais signale
    comme suspect (a toi de decider si tu le rejettes completement ou
    si tu l'affiches quand meme avec un avertissement)."""

    message = None
    for attempt in range(1, max_attempts + 1):
        message = generate_fn(prompt)

        if not detect_language_mismatch(message, language):
            return message, True

        print(f"  [generate_validated_message] Melange de langue detecte "
              f"(tentative {attempt}/{max_attempts}), nouvelle generation...")

    return message, False  # toutes les tentatives ont echoue, on retourne quand meme le dernier essai


if __name__ == "__main__":
    test_customer_fr = {
        "revenue_202505": 45.5, "revenue_data_202505": 20.0, "revenue_vas_202505": 5.0,
        "vol_data_202505": 3500.0, "mou_202505": 120.0, "anciennete_jours": 400, "age": 29,
        "proba_rf": 0.65, "proba_mlp": 0.60, "proba_xgb": 0.70, "proba_churn": 0.68,
        "offer_type": "Prepaid", "nom_gouv": "Tunis", "customer_type": "B2C", "gender": "F",
        "nationality": "Tunisian", "marital_status": "Single", "smartphone_indicator": 1,
        "device_3g_indicator": 1, "ready_4g_indicator": 1, "ready_5g_indicator": 0,
        "flag_app_user": 1, "flag_aon": 2, "flag_churn": 1, "client_value": "hv",
        "client_type": "single_voice", "prediction": 1,
        "preferred_language": "French",
    }

    # Meme client, mais on simule une preference de langue arabe
    test_customer_ar = dict(test_customer_fr)
    test_customer_ar["preferred_language"] = "Arabic"

    print("### TEST 1 : client francophone ###")
    run_for_customer(test_customer_fr, language="français")

    print("### TEST 2 : client arabophone ###")
    run_for_customer(test_customer_ar, language="arabe")