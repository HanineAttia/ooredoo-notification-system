"""
dso2_diagnostic.py
Diagnostic honnete : le modele XGBoost pour peak_day (7 classes) apprend-il
un vrai signal, ou fait-il a peine mieux qu'une baseline naive ?

Methodologie : on compare toujours l'accuracy du modele a la "baseline
classe majoritaire" (= predire systematiquement la classe la plus frequente,
sans aucune intelligence). Si le modele ne bat pas cette baseline de facon
significative, ca veut dire qu'il n'a rien appris d'exploitable.

Ce script teste peak_day ET peak_hour separement, pour savoir laquelle des
deux cibles (si l'une des deux) contient un vrai signal predictif.
"""

import pandas as pd
import sys
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.metrics import accuracy_score, classification_report
import xgboost as xgb

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

FEATURES = [
    "customer_type", "nom_gouv", "client_type", "age_group",
    "offer_type", "gender", "flag_churn", "smartphone_indicator",
]


def diagnose_target(df: pd.DataFrame, target_col: str):
    print(f"\n{'='*70}")
    print(f"DIAGNOSTIC : {target_col}")
    print(f"{'='*70}")

    X = df[FEATURES].astype(str)
    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(df[target_col])
    n_classes = len(target_encoder.classes_)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- Baseline naive : toujours predire la classe majoritaire ---
    majority_class = pd.Series(y_train).mode()[0]
    baseline_preds = [majority_class] * len(y_test)
    baseline_acc = accuracy_score(y_test, baseline_preds)

    # --- Modele XGBoost reel ---
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X_train_enc = encoder.fit_transform(X_train)
    X_test_enc = encoder.transform(X_test)

    model = xgb.XGBClassifier(
        objective="multi:softprob", num_class=n_classes,
        tree_method="hist", n_estimators=200, max_depth=6,
        random_state=42, n_jobs=-1,
    )
    model.fit(X_train_enc, y_train)
    y_pred = model.predict(X_test_enc)
    model_acc = accuracy_score(y_test, y_pred)

    # --- Comparaison ---
    lift = model_acc - baseline_acc
    print(f"Nombre de classes           : {n_classes}")
    print(f"Baseline (classe majoritaire): {baseline_acc:.4f}")
    print(f"Modele XGBoost               : {model_acc:.4f}")
    print(f"Gain reel (lift)              : {lift:+.4f}")

    if lift < 0.03:
        print(">>> CONCLUSION : Le modele n'apporte quasiment RIEN par rapport")
        print(">>> a une baseline naive. Pas de signal exploitable dans les")
        print(">>> features disponibles pour cette cible.")
    else:
        print(">>> CONCLUSION : Le modele apporte un signal reel et exploitable.")

    print("\nDetail par classe :")
    print(classification_report(y_test, y_pred, target_names=[str(c) for c in target_encoder.classes_], zero_division=0))

    return baseline_acc, model_acc


def run_diagnostic():
    df = pd.read_csv(config.OUTPUT_PATH)
    print(f"Dataset charge : {df.shape[0]} lignes")

    results = {}
    for target_col in ["peak_day", "peak_hour"]:
        baseline_acc, model_acc = diagnose_target(df, target_col)
        results[target_col] = {"baseline": baseline_acc, "model": model_acc}

    print(f"\n{'='*70}")
    print("RESUME GLOBAL")
    print(f"{'='*70}")
    for target_col, r in results.items():
        print(f"{target_col:12s} | baseline={r['baseline']:.4f} | modele={r['model']:.4f} | lift={r['model']-r['baseline']:+.4f}")


if __name__ == "__main__":
    run_diagnostic()
