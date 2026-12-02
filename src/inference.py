from .dso1_classification import apply_encoders, CATEGORICAL_FEATURES
import config
import joblib
import pandas as pd


def predict_notification_category(customer_data: dict) -> str:
    """Charge le modele DSO1 deja entraine et predit la categorie
    pour UN client (donne sous forme de dictionnaire de features brutes,
    pas encore encodees)."""

    model = joblib.load(config.MODELS_DIR / "dso1_xgb_model.pkl")
    target_encoder = joblib.load(config.MODELS_DIR / "dso1_target_encoder.pkl")
    feature_encoders = joblib.load(config.MODELS_DIR / "dso1_feature_encoders.pkl")
    feature_columns = joblib.load(config.MODELS_DIR / "dso1_feature_columns.pkl")

    df = pd.DataFrame([customer_data])
    df = df[feature_columns]

    df = apply_encoders(df, CATEGORICAL_FEATURES, feature_encoders)

    prediction_encoded = model.predict(df)
    prediction_label = target_encoder.inverse_transform(prediction_encoded)

    return prediction_label[0]


if __name__ == "__main__":
    test_customer = {
        # --- NUMERIC_FEATURES ---
        "revenue_202505": 45.5,
        "revenue_data_202505": 20.0,
        "revenue_vas_202505": 5.0,
        "vol_data_202505": 3500.0,
        "mou_202505": 120.0,
        "anciennete_jours": 400,
        "age": 29,
        "proba_rf": 0.65,
        "proba_mlp": 0.60,
        "proba_xgb": 0.70,
        "proba_churn": 0.68,
        # --- CATEGORICAL_FEATURES ---
        "offer_type": "Prepaid",
        "nom_gouv": "Sfax",
        "customer_type": "B2C",
        "gender": "F",
        "nationality": "Tunisian",
        "marital_status": "Single",
        "smartphone_indicator": 1,
        "device_3g_indicator": 1,
        "ready_4g_indicator": 1,
        "ready_5g_indicator": 0,
        "flag_app_user": 1,
        "flag_aon": 2,
        "flag_churn": 1,
        "client_value": "hv",
        "client_type": "single_voice",
        "prediction": 1,
    }

    result = predict_notification_category(test_customer)
    print("Predicted category:", result)