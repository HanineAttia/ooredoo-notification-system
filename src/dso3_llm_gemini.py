"""
dso3_llm_gemini.py
Meme role que generate_message() (Mistral) et generate_message_groq()
(Groq), mais via Google Gemini (modele gemini-2.5-flash, tier gratuit).
4eme fournisseur teste pour justifier le choix final du LLM.
"""

import os
import time
import sys
from pathlib import Path
from dotenv import load_dotenv
from google import genai

sys.path.append(str(Path(__file__).resolve().parent.parent))

load_dotenv()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GEMINI_MODEL_NAME = "gemini-3.5-flash"


def generate_message_gemini(prompt: str, max_retries: int = 3) -> str:
    """Envoie le prompt a Gemini et retourne le texte genere. Meme
    logique de retry que pour les autres fournisseurs."""
    client = genai.Client(api_key=GEMINI_API_KEY)

    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL_NAME,
                contents=prompt,
            )
            return response.text

        except Exception as e:
            error_text = str(e)
            is_retryable = "429" in error_text or "503" in error_text

            if is_retryable and attempt < max_retries:
                wait_time = attempt * 3
                print(f"  [generate_message_gemini] Erreur temporaire (tentative {attempt}/{max_retries}), "
                      f"nouvelle tentative dans {wait_time}s...")
                time.sleep(wait_time)
                continue

            raise
