"""
dso3_llm_groq.py
Meme role que generate_message() dans dso3_llm.py, mais via Groq
(modele Llama 3.3 70B, open-weight, fournisseur different de Mistral).
Sert a comparer les deux fournisseurs sur les memes prompts, pour
justifier le choix final du LLM dans le rapport de stage.

Reutilise check_no_hallucination et strip_offer_id_tag depuis dso3_llm.py
-- ces fonctions ne dependent pas du fournisseur, seulement du format
[offer_id: XXXXX] que build_prompt demande deja au LLM, quel qu'il soit.
"""

import os
import time
import sys
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

sys.path.append(str(Path(__file__).resolve().parent.parent))

load_dotenv()
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_MODEL_NAME = "openai/gpt-oss-120b"


def generate_message_groq(prompt: str, max_retries: int = 3) -> str:
    """Envoie le prompt au LLM via Groq et retourne le texte genere.
    Meme logique de retry que generate_message() (dso3_llm.py) pour
    rester comparable dans les memes conditions."""
    client = Groq(api_key=GROQ_API_KEY)

    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=GROQ_MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            return response.choices[0].message.content

        except Exception as e:
            error_text = str(e)
            is_retryable = "429" in error_text or "503" in error_text

            if is_retryable and attempt < max_retries:
                wait_time = attempt * 3
                print(f"  [generate_message_groq] Erreur temporaire (tentative {attempt}/{max_retries}), "
                      f"nouvelle tentative dans {wait_time}s...")
                time.sleep(wait_time)
                continue

            raise
