"""
dso1_classification.py
Etape 2 du pipeline : DSO1 - Why contact this customer?
Modele de classification multi-classe predisant notification_category
(Retention / Upsell / Re-engagement / Informational / New Offer).

Input  : data/processed/clean_customer_augmented.csv
Output : models/dso1_xgb_model.pkl + models/dso1_label_encoder.pkl
         + models/dso1_feature_columns.pkl (pour reutilisation en inference)
"""

import pandas as pd
import joblib
import sys
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import xgboost as xgb

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

DATA_PATH = config.OUTPUT_PATH
MODELS_DIR = config.MODELS_DIR

TARGET_COLUMN = "notification_category"

# Features validees avec Hanine (voir conversation) : profil client connu
# AVANT l'envoi de la notification, sans leak, sans redondance.
NUMERIC_FEATURES = [
    "revenue_202505",
    "revenue_data_202505",
    "revenue_vas_202505",
    "vol_data_202505",
    "mou_202505",
    "anciennete_jours",
    "age",
    "proba_rf",
    "proba_mlp",
    "proba_xgb",
    "proba_churn",
]

CATEGORICAL_FEATURES = [
    "offer_type",
    "nom_gouv",
    "customer_type",
    "gender",
    "nationality",
    "marital_status",
    "smartphone_indicator",
    "device_3g_indicator",
    "ready_4g_indicator",
    "ready_5g_indicator",
    "flag_app_user",
    "flag_aon",
    "flag_churn",
    "client_value",
    "client_type",
    "prediction",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_clean_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"[load_clean_data] {df.shape[0]} lignes chargees.")
    return df


def fit_encoders(X_train: pd.DataFrame, categorical_cols: list) -> dict:
    """Apprend un OrdinalEncoder par colonne categorielle, UNIQUEMENT sur X_train.
    handle_unknown='use_encoded_value' + unknown_value=-1 : si une categorie
    jamais vue apparait plus tard (test, ou nouveau client en prod), elle est
    mappee vers -1 au lieu de faire planter le pipeline avec une ValueError."""
    encoders = {}
    for col in categorical_cols:
        le = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        le.fit(X_train[[col]].astype(str))
        encoders[col] = le
    return encoders


def apply_encoders(X: pd.DataFrame, categorical_cols: list, encoders: dict) -> pd.DataFrame:
    """Applique des encoders DEJA entraines (jamais de fit ici). Reutilisable
    sur train, test, ou de nouvelles donnees en production."""
    X = X.copy()
    for col in categorical_cols:
        X[col] = encoders[col].transform(X[[col]].astype(str))
    return X


def train_xgb_model(X_train, y_train, num_classes: int) -> xgb.XGBClassifier:
    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=num_classes,
        eval_metric="mlogloss",
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test, target_encoder: LabelEncoder):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n[evaluate_model] Accuracy: {acc:.4f}")
    print("\n[evaluate_model] Classification report:")
    print(classification_report(y_test, y_pred, target_names=target_encoder.classes_))
    print("[evaluate_model] Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))
    return acc

from sklearn.model_selection import cross_val_score


def check_overfitting(model, X_train, y_train, X_test, y_test, cv_folds: int = 5):
    """Verifie l'absence de surapprentissage de deux facons :
    1. Compare l'accuracy sur train vs test -- un ecart important (train
       beaucoup plus haut que test) est un signe classique d'overfitting.
    2. Validation croisee (K-fold) sur le train -- verifie que le modele
       est stable et pas juste 'chanceux' sur un split particulier."""

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    gap = train_acc - test_acc

    print(f"\n{'='*60}")
    print("[check_overfitting] Verification anti-overfitting")
    print(f"{'='*60}")
    print(f"Accuracy TRAIN : {train_acc:.4f}")
    print(f"Accuracy TEST  : {test_acc:.4f}")
    print(f"Ecart (gap)    : {gap:.4f}")

    if gap < 0.02:
        print(">>> Ecart faible (<2 points) : pas de signe significatif d'overfitting.")
    elif gap < 0.05:
        print(">>> Ecart modere (2-5 points) : leger surapprentissage, a surveiller.")
    else:
        print(">>> Ecart important (>5 points) : signe clair d'overfitting.")

    print(f"\n[check_overfitting] Validation croisee ({cv_folds}-fold) sur le train...")
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv_folds, scoring="accuracy")
    print(f"Scores par fold : {cv_scores}")
    print(f"Moyenne : {cv_scores.mean():.4f} | Ecart-type : {cv_scores.std():.4f}")

    if cv_scores.std() < 0.01:
        print(">>> Ecart-type faible : le modele est stable a travers les folds.")
    else:
        print(">>> Ecart-type notable : le modele varie selon le split, a examiner.")

    return {
        "train_acc": train_acc,
        "test_acc": test_acc,
        "gap": gap,
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
    }


def show_feature_importance(model, feature_columns: list, top_n: int = 15):
    importances = model.feature_importances_
    fi = pd.Series(importances, index=feature_columns).sort_values(ascending=False)
    print(f"\n[show_feature_importance] Top {top_n} features:")
    print(fi.head(top_n))


def save_artifacts(model, target_encoder, feature_encoders, models_dir: Path = MODELS_DIR):
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, models_dir / "dso1_xgb_model.pkl")
    joblib.dump(target_encoder, models_dir / "dso1_target_encoder.pkl")
    joblib.dump(feature_encoders, models_dir / "dso1_feature_encoders.pkl")
    joblib.dump(FEATURE_COLUMNS, models_dir / "dso1_feature_columns.pkl")
    print(f"\n[save_artifacts] Modele et encoders sauvegardes dans {models_dir}")


def run_dso1_pipeline():
    df = load_clean_data()

    # 1. Separer X (features brutes, pas encore encodees) et y (target)
    X = df[FEATURE_COLUMNS]
    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(df[TARGET_COLUMN])
    print(f"[run_dso1_pipeline] X shape: {X.shape} | Classes cible: {list(target_encoder.classes_)}")

    # 2. Split AVANT tout encodage des features categorielles
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[run_dso1_pipeline] Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    # 3. Fit les encoders SEULEMENT sur X_train, puis transform train et test
    feature_encoders = fit_encoders(X_train, CATEGORICAL_FEATURES)
    X_train = apply_encoders(X_train, CATEGORICAL_FEATURES, feature_encoders)
    X_test = apply_encoders(X_test, CATEGORICAL_FEATURES, feature_encoders)

    model = train_xgb_model(X_train, y_train, num_classes=len(target_encoder.classes_))

    evaluate_model(model, X_test, y_test, target_encoder)
    check_overfitting(model, X_train, y_train, X_test, y_test)
    show_feature_importance(model, FEATURE_COLUMNS)
    save_artifacts(model, target_encoder, feature_encoders)

    return model, target_encoder, feature_encoders


if __name__ == "__main__":
    run_dso1_pipeline()
