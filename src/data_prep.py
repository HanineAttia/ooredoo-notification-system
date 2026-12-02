"""
data_prep.py
Etape 1 du pipeline : Data Preparation
Nettoyage du dataset client Ooredoo sans suppression de lignes.
 
Strategie (validee avec Hanine) :
- Colonnes categorielles a forte volumetrie de nulls -> categorie "Unknown"
- Colonnes d'usage (revenu/volume/minutes) -> NaN = 0 (pas d'usage ce mois-la)
- age -> imputee par la mediane de son age_group (pas mediane globale)
- anciennete_jours / anciennete_mois -> mediane globale (meme lignes nulles que
  subscriber_activation_date, coherent avec absence de date d'activation)
- flag_app_user -> imputee par le mode (0)
- dates (subscriber_activation_date, date_of_birth) -> laissees a NaT, la ligne
  est conservee (pas de fabrication de dates)
 
Output : data/processed/clean_customer_augmented.csv
"""
 
import pandas as pd
import sys
from pathlib import Path
 
# config.py est a la racine du projet, src/ est un sous-dossier -> on ajoute
# la racine au sys.path pour pouvoir faire "import config" depuis ici.
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
 
RAW_PATH = config.RAW_DATA
OUTPUT_PATH = config.OUTPUT_PATH
 
# Colonnes categorielles ou le null / valeur incoherente devient "Unknown"
UNKNOWN_FILL_COLUMNS = [
    "gender",          # valeur incoherente 'n' -> Unknown
    "marital_status",
    "nationality",
    "nom_gouv",
    "ready_5g_indicator",
]
 
# Colonnes d'usage ou NaN = pas d'usage -> 0
ZERO_FILL_COLUMNS = [
    "revenue_vas_202505",
    "vol_data_202505",
    "revenue_data_202505",
    "mou_202505",
]
 
# Colonnes numeriques imputees par la mediane globale
MEDIAN_FILL_COLUMNS = [
    "revenue_202505",
    "anciennete_jours",
    "anciennete_mois",
]
 
 
def load_raw_data(path: Path = RAW_PATH) -> pd.DataFrame:
    """Charge le dataset brut."""
    df = pd.read_csv(path)
    print(f"[load_raw_data] {df.shape[0]} lignes, {df.shape[1]} colonnes chargees.")
    return df
 
 
def fix_gender(df: pd.DataFrame) -> pd.DataFrame:
    """Remplace la valeur incoherente 'n' par 'Unknown'."""
    df["gender"] = df["gender"].replace({"n": "Unknown"})
    return df
 
 
def fill_unknown_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Remplit les colonnes categorielles a nulls par 'Unknown'."""
    for col in UNKNOWN_FILL_COLUMNS:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")
    return df
 
 
def fill_usage_columns_with_zero(df: pd.DataFrame) -> pd.DataFrame:
    """NaN sur colonnes d'usage = pas d'usage -> 0."""
    for col in ZERO_FILL_COLUMNS:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    return df
 
 
def fill_age_by_group_median(df: pd.DataFrame) -> pd.DataFrame:
    """Impute 'age' par la mediane de son age_group (plus precis qu'une mediane globale)."""
    df["age"] = df["age"].fillna(df.groupby("age_group")["age"].transform("median"))
    return df
 
 
def fill_median_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Impute les colonnes numeriques restantes par la mediane globale."""
    for col in MEDIAN_FILL_COLUMNS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    return df
 
 
def fill_flag_app_user(df: pd.DataFrame) -> pd.DataFrame:
    """Impute flag_app_user par le mode (0, majoritaire a ~87.5%)."""
    mode_value = df["flag_app_user"].mode()[0]
    df["flag_app_user"] = df["flag_app_user"].fillna(mode_value)
    return df
 
 
def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Convertit les colonnes dates en datetime. Les NaN restent NaT (pas de ligne perdue)."""
    df["subscriber_activation_date"] = pd.to_datetime(df["subscriber_activation_date"], errors="coerce")
    df["date_of_birth"] = pd.to_datetime(df["date_of_birth"], errors="coerce")
    return df
 
 
def run_data_prep(raw_path: Path = RAW_PATH, output_path: Path = OUTPUT_PATH) -> pd.DataFrame:
    """Pipeline complet de nettoyage. Retourne le dataframe propre et le sauvegarde en CSV."""
    df = load_raw_data(raw_path)
 
    df = fix_gender(df)
    df = fill_unknown_categories(df)
    df = fill_usage_columns_with_zero(df)
    df = fill_age_by_group_median(df)
    df = fill_median_columns(df)
    df = fill_flag_app_user(df)
    df = parse_dates(df)
 
    remaining_nulls = df.isnull().sum()
    remaining_nulls = remaining_nulls[remaining_nulls > 0]
    print("\n[run_data_prep] Nulls restants apres nettoyage (attendu: dates non imputables) :")
    print(remaining_nulls if not remaining_nulls.empty else "Aucun")
 
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\n[run_data_prep] Dataset propre sauvegarde : {output_path}")
    print(f"[run_data_prep] Lignes finales : {df.shape[0]} (0 ligne supprimee)")
 
    return df
 
 
if __name__ == "__main__":
    run_data_prep()
 