"""
compare_approaches.py
Fait tourner le pipeline modulaire (orchestration.py) ET l'approche
end-to-end (llm_end_to_end.py) sur EXACTEMENT les memes clients (meme
random_state=42), et produit un tableau comparatif -- pour le rapport
de stage, a la demande de l'encadrante.
"""

import sys
import pandas as pd
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

from .orchestration import run_orchestration
from .llm_end_to_end import run_end_to_end


def compare(n_customers: int = 5) -> pd.DataFrame:
    print("\n" + "#" * 60)
    print("# APPROCHE 1 : PIPELINE MODULAIRE (DSO1 + DSO2 + DSO3)")
    print("#" * 60)
    modular_results = run_orchestration(n_customers=n_customers)

    print("\n" + "#" * 60)
    print("# APPROCHE 2 : END-TO-END (LE LLM DECIDE TOUT)")
    print("#" * 60)
    e2e_results = run_end_to_end(n_customers=n_customers)

    # Fusion sur subscriber_id pour comparer ligne par ligne
    comparison = modular_results.merge(
        e2e_results, on="subscriber_id", suffixes=("_modulaire", "_end_to_end")
    )

    comparison_cols = [
        "subscriber_id",
        "notification_category_modulaire", "notification_category_end_to_end",
        "scheduled_day_modulaire", "scheduled_day_end_to_end",
        "scheduled_hour_modulaire", "scheduled_hour_end_to_end",
        "guardrail_status_modulaire", "guardrail_status_end_to_end",
    ]
    comparison_table = comparison[comparison_cols]

    output_path = Path(config.OUTPUT_PATH).parent / "comparison_modulaire_vs_end_to_end.csv"
    comparison_table.to_csv(output_path, index=False)

    print("\n" + "=" * 60)
    print("TABLEAU COMPARATIF")
    print("=" * 60)
    print(comparison_table.to_string(index=False))
    print(f"\nSauvegarde dans {output_path}")

    # Petites statistiques utiles pour le rapport
    category_agreement = (comparison["notification_category_modulaire"] == comparison["notification_category_end_to_end"]).mean()
    day_agreement = (comparison["scheduled_day_modulaire"] == comparison["scheduled_day_end_to_end"]).mean()
    e2e_guardrail_ok_rate = (comparison["guardrail_status_end_to_end"] == "OK").mean()
    modular_guardrail_ok_rate = (comparison["guardrail_status_modulaire"] == "OK").mean()

    print("\n" + "=" * 60)
    print("STATISTIQUES DE COMPARAISON")
    print("=" * 60)
    print(f"Accord sur la categorie (les 2 approches sont d'accord)  : {category_agreement:.0%}")
    print(f"Accord sur le jour (les 2 approches sont d'accord)       : {day_agreement:.0%}")
    print(f"Taux de guardrail OK - pipeline modulaire                : {modular_guardrail_ok_rate:.0%}")
    print(f"Taux de guardrail OK - end-to-end                        : {e2e_guardrail_ok_rate:.0%}")

    return comparison_table


if __name__ == "__main__":
    compare(n_customers=5)