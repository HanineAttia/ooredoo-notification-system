from pathlib import Path
 
BASE_DIR = Path(__file__).parent
 
RAW_DATA = BASE_DIR / "data" / "raw" / "clients_churn_notifications.csv"
 
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "clean_customer_augmented.csv"
 
MODELS_DIR = BASE_DIR / "models"

CHROMA_DIR = BASE_DIR / "data" / "vectorstore"
