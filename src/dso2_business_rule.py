"""
dso2_business_rule.py
Remplace le modele ML pour DSO2 (Best Time), suite au diagnostic qui a
montre l'absence de signal exploitable (voir dso2_diagnostic.py).

Approche : regle metier simple basee sur le jour/heure les plus frequents
observes par segment (customer_type), calcules directement depuis les
vraies donnees.
"""

import pandas as pd
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config


def compute_best_time_rules(df: pd.DataFrame) -> dict:
    """Calcule le jour et l'heure les plus frequents par customer_type.
    Retourne un dictionnaire utilisable ensuite pour predire n'importe quel
    nouveau client selon son customer_type."""
    rules = {}
    for customer_type in df["customer_type"].unique():
        subset = df[df["customer_type"] == customer_type]
        best_day = subset["peak_day"].mode()[0]
        best_hour = int(subset["peak_hour"].mode()[0])
        rules[customer_type] = {"peak_day": best_day, "peak_hour": best_hour}
    return rules


def predict_best_time(customer_type: str, rules: dict) -> dict:
    """Predit le meilleur jour/heure pour un client donne, selon son customer_type.
    Si customer_type est inconnu (jamais vu), fallback sur une valeur par defaut prudente."""
    if customer_type in rules:
        return rules[customer_type]
    # Fallback si un nouveau customer_type apparait un jour (cf. discussion sur les
    # categories inconnues en production, DSO1)
    return {"peak_day": "Wednesday", "peak_hour": 12}


if __name__ == "__main__":
    df = pd.read_csv(config.OUTPUT_PATH)
    rules = compute_best_time_rules(df)

    print("Regles metier calculees :")
    for customer_type, r in rules.items():
        print(f"  {customer_type}: jour={r['peak_day']}, heure={r['peak_hour']}h")

    # Exemple d'utilisation pour un nouveau client
    print("\nExemple de prediction pour un nouveau client B2C :")
    print(predict_best_time("B2C", rules))
