import json
import chromadb
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from chromadb.utils import embedding_functions
from .inference import predict_notification_category

CHROMA_DIR = config.CHROMA_DIR


def load_offer_catalog(path) -> list[dict]:
    """Charge le JSON des offres. Retourne une liste de dictionnaires."""
    with open(path, "r", encoding="utf-8") as fichier:
        data = json.load(fichier)
    return data


def offer_to_text(offer: dict) -> str:
    """Transforme UNE offre (dictionnaire) en UNE chaîne de texte lisible,
    qui sera ce qu'on transforme en embedding."""
    phrase = f"{offer['offer_name']}. Catégorie: {offer['category']}. {offer['description']}. Public cible: {offer['target_segment']}."
    return phrase


def build_vector_store(offers: list[dict], collection_name="ooredoo_offers"):
    """Cree une collection Chroma, encode chaque offre en embedding,
    et les ajoute (upsert) a la collection."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="paraphrase-multilingual-MiniLM-L12-v2"
    )
    collection = client.get_or_create_collection(name=collection_name, embedding_function=embedding_function)

    documents = []
    metadatas = []
    ids = []
    for offer in offers:
        documents.append(offer_to_text(offer))
        metadata = {
            "price_tnd": offer["price_tnd"],
            "validity_days": offer["validity_days"],
            "language_fr": offer["language_fr"],
            "language_ar": offer["language_ar"],
            "offer_id": str(offer["offer_id"]),
        }
        metadatas.append(metadata)
        ids.append(str(offer["offer_id"]))

    collection.upsert(documents=documents, metadatas=metadatas, ids=ids)


def query_offers(query_text: str, n_results=3):
    """Etant donne un texte de requete, retrouve les offres les plus
    proches dans Chroma (documents + metadatas + distances)."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="paraphrase-multilingual-MiniLM-L12-v2"
    )
    collection = client.get_collection(name="ooredoo_offers", embedding_function=embedding_function)
    results = collection.query(
        query_texts=[query_text],
        n_results=n_results,
        include=["metadatas", "documents", "distances"],
    )
    return results


def build_query_text(customer_data: dict, notification_category: str) -> str:
    """Construit un texte de requete pour query_offers, a partir du profil
    client et de la categorie predite par DSO1."""
    signals = []

    if customer_data.get("proba_churn", 0) > 0.5:
        signals.append("à risque de résiliation")

    if customer_data.get("client_value") in ("hv", "vhv"):
        signals.append("client à forte valeur")

    if customer_data.get("vol_data_202505", 0) > 5000:
        signals.append("forte consommation data")

    if signals:
        signals_text = ", ".join(signals)
        query_text = f"Client à contacter pour {notification_category}, {signals_text}"
    else:
        query_text = f"Client à contacter pour {notification_category}"

    return query_text


def build_prompt(customer_data: dict, notification_category: str, retrieved_offers: dict, language: str = "français") -> str:
    """Construit le prompt final a envoyer au LLM, a partir du profil
    client, de la categorie predite (DSO1) et des offres recuperees (RAG).
    Gere le francais ET l'arabe : utilise directement la version deja
    traduite de chaque offre (language_fr / language_ar) plutot que de
    laisser le LLM traduire lui-meme (moins de risque d'erreur/incoherence).
    Contient des instructions anti-hallucination strictes."""

    is_arabic = language.lower() in ("arabe", "arabic", "ar")
    lang_key = "language_ar" if is_arabic else "language_fr"

    # --- 1. Instructions systeme ---
    if is_arabic:
        system_instructions = (
            "أنت مساعد Ooredoo تونس تكتب إشعارات قصيرة وشخصية للعملاء. "
            "يجب أن تستخدم فقط العروض المذكورة أدناه. لا تخترع أبدًا اسم عرض أو "
            "سعرًا أو مدة صلاحية أو أي تفصيل غير مذكور صراحة. اختر عرضًا واحدًا فقط، "
            "الأنسب من بين العروض المقترحة."
        )
    else:
        system_instructions = (
            "Tu es un assistant Ooredoo Tunisie qui redige des notifications client "
            "courtes et personnalisees. Tu dois utiliser UNIQUEMENT les offres listees "
            "ci-dessous. N'invente JAMAIS de nom d'offre, de prix, de duree de validite "
            "ou de detail qui n'est pas explicitement fourni. Choisis UNE SEULE offre, "
            "la plus pertinente parmi celles proposees."
        )

    # --- 2. Contexte client ---
    client_context = (
        f"Contexte client :\n"
        f"- Raison du contact (categorie predite) : {notification_category}\n"
        f"- Langue preferee : {language}\n"
    )

    # --- 3. Offres recuperees : on utilise directement le texte deja
    # traduit (language_fr ou language_ar) depuis les metadatas, pas le
    # texte 'documents' (toujours en francais, vectorise pour la recherche
    # seulement -- pas destine a etre lu tel quel dans une autre langue) ---
    metadatas = retrieved_offers["metadatas"][0]

    offers_text = "Offres disponibles (choisis-en une seule) :\n"
    for i, meta in enumerate(metadatas, start=1):
        offer_line = meta.get(lang_key, meta.get("language_fr", ""))
        offers_text += (
            f"{i}. {offer_line} "
            f"Prix: {meta['price_tnd']} TND, Validite: {meta['validity_days']} jours. "
            f"(offer_id: {meta['offer_id']})\n"
        )

    # --- 4. Consigne finale ---
    if is_arabic:
        final_instruction = (
            "\nاكتب رسالة قصيرة (جملتين إلى ثلاث جمل كحد أقصى)، باللغة العربية، "
            "تقدم العرض الأنسب من بين العروض أعلاه، وفقًا لسياق العميل. "
            "لا تذكر أي عرض غير موجود في القائمة. "
            "في نهاية الرسالة، أضف سطرًا جديدًا يحتوي فقط على معرف العرض "
            "الذي اخترته بهذا الشكل بالضبط: [offer_id: XXXXX]"
        )
    else:
        final_instruction = (
            f"\nRedige un message court (2 a 3 phrases maximum), en {language}, "
            f"qui presente l'offre la plus pertinente parmi celles ci-dessus, "
            f"adapte au contexte du client. Ne mentionne aucune offre absente de la liste. "
            f"A la toute fin du message, ajoute une nouvelle ligne contenant UNIQUEMENT "
            f"l'identifiant de l'offre choisie sous cette forme exacte : [offer_id: XXXXX]"
        )

    prompt = f"{system_instructions}\n\n{client_context}\n{offers_text}{final_instruction}"
    return prompt


if __name__ == "__main__":
    test_customer = {
        "revenue_202505": 45.5, "revenue_data_202505": 20.0, "revenue_vas_202505": 5.0,
        "vol_data_202505": 3500.0, "mou_202505": 120.0, "anciennete_jours": 400, "age": 29,
        "proba_rf": 0.65, "proba_mlp": 0.60, "proba_xgb": 0.70, "proba_churn": 0.68,
        "offer_type": "Prepaid", "nom_gouv": "Tunis", "customer_type": "B2C", "gender": "F",
        "nationality": "Tunisian", "marital_status": "Single", "smartphone_indicator": 1,
        "device_3g_indicator": 1, "ready_4g_indicator": 1, "ready_5g_indicator": 0,
        "flag_app_user": 1, "flag_aon": 2, "flag_churn": 1, "client_value": "hv",
        "client_type": "single_voice", "prediction": 1,
    }

    offers = load_offer_catalog("data/raw/Offers/ooredoo_offer_catalog.json")
    print(f"{len(offers)} offres chargees.")

    build_vector_store(offers)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection("ooredoo_offers")
    print("Nombre d'offres dans la collection:", collection.count())

    category = predict_notification_category(test_customer)
    print("Categorie predite (DSO1):", category)

    query = build_query_text(test_customer, category)
    print("Texte de requete:", query)

    results = query_offers(query)
    print("Offres recuperees:", results["ids"][0])

    prompt = build_prompt(test_customer, category, results, language="français")
    print("\n" + "=" * 60)
    print("PROMPT FINAL (FR)")
    print("=" * 60)
    print(prompt)