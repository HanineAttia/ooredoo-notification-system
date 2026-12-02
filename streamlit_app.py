"""
streamlit_app.py
Interface de demonstration DSO4. Contrairement a un usage "basique" de
Streamlit, cette interface n'appelle JAMAIS les fonctions Python du
pipeline directement -- elle consomme l'API FastAPI via des requetes
HTTP, exactement comme le ferait un vrai frontend en production.

Lancement (l'API doit deja tourner sur le port 8000) :
  streamlit run streamlit_app.py
"""

import streamlit as st
import requests

API_URL = "http://api:8000"

st.set_page_config(page_title="Ooredoo - Notification System", page_icon="📱", layout="centered")

st.title("Ooredoo — Systeme de Notification Personnalisee")
st.caption("Demo DSO4 — interface consommant l'API FastAPI (DSO1 + DSO2 + DSO3)")


def check_api_health() -> bool:
    """Verifie que l'API est bien accessible avant d'afficher le reste
    de l'interface -- evite des erreurs confuses si l'API n'a pas ete
    lancee."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=3)
        return response.status_code == 200
    except requests.exceptions.ConnectionError:
        return False


if not check_api_health():
    st.error(
        "L'API n'est pas accessible sur http://127.0.0.1:8000\n\n"
        "Lance-la d'abord dans un autre terminal avec :\n"
        "`uvicorn api.main:app --reload --port 8000`"
    )
    st.stop()

st.success("API connectee")

# --- Selection du client ---
st.subheader("1. Choisir un client")

@st.cache_data(ttl=60)
def fetch_customers():
    response = requests.get(f"{API_URL}/customers", params={"limit": 20})
    response.raise_for_status()
    return response.json()

customers = fetch_customers()
customer_options = {
    f"#{c['subscriber_id']} — {c['customer_type']}, {c['age']} ans, valeur: {c['client_value']}": c["subscriber_id"]
    for c in customers
}

selected_label = st.selectbox("Client", options=list(customer_options.keys()))
selected_id = customer_options[selected_label]

# --- Generation de la notification ---
st.subheader("2. Generer la notification")

if st.button("Generer", type="primary"):
    with st.spinner("Traitement en cours (DSO1 → DSO2 → DSO3)..."):
        try:
            response = requests.post(
                f"{API_URL}/predict/notification",
                json={"subscriber_id": selected_id},
                timeout=60,
            )
            response.raise_for_status()
            result = response.json()

            st.subheader("3. Resultat")

            col1, col2, col3 = st.columns(3)
            col1.metric("Categorie", result["notification_category"])
            col2.metric("Jour", result["scheduled_day"])
            col3.metric("Heure", f"{result['scheduled_hour']}h")

            if result["guardrail_status"] == "OK":
                st.success(f"Guardrail : {result['guardrail_status']}")
                st.markdown("**Message genere :**")
                st.info(result["message"])
            else:
                st.error(f"Guardrail : {result['guardrail_status']}")
                st.warning("Le message a ete rejete par le guardrail anti-hallucination et n'est pas affiche.")

            with st.expander("Voir le package complet (JSON)"):
                st.json(result)

        except requests.exceptions.HTTPError as e:
            st.error(f"Erreur API : {e}")
        except requests.exceptions.Timeout:
            st.error("Le traitement a pris trop de temps (timeout). Reessaie.")