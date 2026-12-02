"""
schemas.py
Modeles Pydantic : definissent la structure attendue des requetes et
reponses de l'API. FastAPI les utilise pour valider automatiquement les
donnees entrantes/sortantes, et generer la documentation Swagger.
"""

from pydantic import BaseModel
from typing import Optional


class NotificationRequest(BaseModel):
    """Ce que le client de l'API doit envoyer pour demander une
    notification personnalisee. subscriber_id doit correspondre a un
    client existant dans le dataset."""
    subscriber_id: int


class NotificationResponse(BaseModel):
    """Ce que l'API renvoie : le Final Notification Package complet."""
    subscriber_id: int
    notification_category: Optional[str]
    scheduled_day: Optional[str]
    scheduled_hour: Optional[int]
    preferred_language: Optional[str]
    message: Optional[str]
    guardrail_status: str
    generated_at: str


class CustomerSummary(BaseModel):
    """Version allegee d'un client, utilisee pour la liste deroulante
    de selection dans l'interface Streamlit (pas besoin d'exposer les
    37 colonnes completes)."""
    subscriber_id: int
    customer_type: str
    age: Optional[float]
    client_value: Optional[str]