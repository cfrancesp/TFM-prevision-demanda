"""
Configuración central del proyecto: rutas, semilla y fechas de corte.
"""
from pathlib import Path

# --- Rutas ---------------------------------------------------------------
# __file__ es la ruta de este fichero (trabajo/src/config.py).
# .parents[0] es la carpeta src, .parents[1] es la carpeta trabajo.
ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"          
PROCESSED_DIR = DATA_DIR / "processed"

MODELS_DIR = ROOT_DIR / "models"

REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"


# --- Reproducibilidad -----------------------------------------------------
SEED = 42

# --- Fechas de corte ------------------------------------------------------
HISTORY_END = "2017-08-15"    # último día con ventas en train.csv
DETAIL_START = "2016-01-01"            # inicio del extracto de detalle
MODEL_START = "2017-01-01"             # inicio de la ventana de entrenamiento
EARTHQUAKE_DATE = "2016-04-16"   # terremoto de Ecuador (Manabí)


# --- Alcance del modelado -------------------------------------------------
CITY = "Quito"
FAMILIES = [
    "DAIRY", "DELI", "MEATS", "POULTRY",
    "EGGS", "PREPARED FOODS", "FROZEN FOODS",
]

# cierres para no repetir las fechas en cada módulo
CIERRES = ["2016-12-25", "2017-01-01"]

# Grupos de tienda según su régimen promocional (fig09)
GRUPOS_TIENDA = {"A": "A/D", "D": "A/D", "B": "B/C", "C": "B/C"}

# Horizonte de previsión (días): toda variable de historia se desplaza al menos esto
HORIZONTE = 16

