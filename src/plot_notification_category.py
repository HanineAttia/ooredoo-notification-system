"""
plot_notification_category.py
Genere un bar chart horizontal de la distribution de notification_category,
directement depuis les vraies donnees (pas des chiffres tapes a la main).
Sauvegarde en PNG haute resolution, pret a inserer dans un slide.
"""

import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed/clean_customer_augmented.csv")

counts = df["notification_category"].value_counts().sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(9, 5), dpi=200)

bars = ax.barh(counts.index, counts.values, color="#ED1C24", height=0.6)

for bar, value in zip(bars, counts.values):
    ax.text(
        bar.get_width() + 3000,
        bar.get_y() + bar.get_height() / 2,
        f"{value:,}".replace(",", " "),
        va="center",
        fontsize=11,
    )

ax.set_xlabel("Nombre de clients", fontsize=11)
ax.set_title("Distribution de notification_category (500 000 clients)", fontsize=13, pad=15)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_xlim(0, counts.max() * 1.15)

plt.tight_layout()
plt.savefig("notification_category_distribution.png", dpi=200, bbox_inches="tight")
print("Graphique sauvegarde : notification_category_distribution.png")
