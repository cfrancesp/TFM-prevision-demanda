"""Sistema de previsión de la demanda y recomendación de stock (TFM).

Un solo comando, desde la carpeta trabajo con el entorno tfm activo:
    python main.py [fecha_corte] [forzar] [informes] [comprobar]
Detalle de etapas y opciones en src/pipeline.py.
"""
from src import pipeline

if __name__ == "__main__":
    pipeline.main()