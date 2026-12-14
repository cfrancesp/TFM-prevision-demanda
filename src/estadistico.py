"""Modelo estadístico de referencia: un modelo por serie según su tipo de demanda.

Siguiendo a Syntetos y Boylan (2005):
- series suaves y erráticas → ETS (suavizado exponencial) con estacionalidad
  semanal; la forma (error, tendencia, estacionalidad) la elige AutoETS por AIC;
- series intermitentes, irregulares o sin clasificar → TSB (Teunter, Syntetos y
  Babai, 2011): como Croston, separa el tamaño de la venta y su frecuencia, pero
  actualiza la probabilidad de venta cada día, así que la previsión baja cuando
  un artículo deja de venderse (obsolescencia). Croston-SBA se calcula también,
  como comparación: solo se actualiza cuando hay venta, y en artículos retirados
  mantiene indefinidamente la última previsión.
Cada serie se ajusta con sus ventas de las HISTORIA_DIAS anteriores al origen
del bloque y se prevén los 16 días del horizonte (la previsión no usa nada
posterior al origen). Los días de cierre se sustituyen por la venta del mismo
día de la semana anterior.

Las previsiones se guardan en data/processed/pred_estadistico_<bloque>.parquet
(columnas ets, croston, tsb y estadistico = la elegida según el tipo); si el
archivo existe, se reutiliza (añadir «recalcular» para volver a ajustar).

Uso:  python -m src.estadistico validacion [recalcular]   (test, solo en la evaluación final)
"""

import sys
import time

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import TSB, AutoETS, CrostonSBA, Naive

from src import config, features, metrics, split
from src.features import CLAVES_SERIE

HISTORIA_DIAS = 364                       # 52 semanas de historia por serie
ALFA_TSB = 0.1                            # suavizado del tamaño y de la probabilidad (TSB)
# Elección por tipo de demanda. La regla de Syntetos-Boylan (ETS en suaves y erráticas,
# TSB en el resto) dio WAPE 43,4 en validación; ETS en todas las series, 42,6 (ETS gana
# también en intermitentes e irregulares). Se elige ETS para todas (26/11).
MODELO_POR_TIPO = {"Suave": "ets", "Errática": "ets", "Intermitente": "ets",
                   "Irregular": "ets", "Sin clasificar": "ets"}
COLUMNAS = ["ets", "croston", "tsb", "estadistico"]


def historia(bloque: str) -> pd.DataFrame:
    """Ventas de cada serie en las HISTORIA_DIAS anteriores al origen, en formato statsforecast."""
    origen = split.origen(bloque)
    g = pd.read_parquet(config.PROCESSED_DIR / "grid.parquet",
                        columns=CLAVES_SERIE + ["date", "unit_sales"])
    g["date"] = g["date"].astype("datetime64[ns]")
    inicio = origen - pd.Timedelta(days=HISTORIA_DIAS - 1)
    g = (g[g["date"].between(inicio, origen)]
           .sort_values(CLAVES_SERIE + ["date"]).reset_index(drop=True))

    # Cierres: venta del mismo día de la semana anterior (7 filas antes, días seguidos)
    ventas = g["unit_sales"].where(~features.es_cierre(g))
    anterior = ventas.groupby([g[c] for c in CLAVES_SERIE]).shift(7)
    g["unit_sales"] = ventas.fillna(anterior).fillna(0)

    return pd.DataFrame({
        "unique_id": g["store_nbr"].astype(str) + "_" + g["item_nbr"].astype(str),
        "ds": g["date"],
        "y": g["unit_sales"].astype("float64"),
    })


def pronosticar(bloque: str, tipos: pd.DataFrame) -> pd.DataFrame:
    """Previsión ETS, Croston-SBA y TSB de todas las series y elección según el tipo de demanda.

    tipos: claves de serie y tipo_demanda (baselines.tipo_demanda(bloque)).
    """
    df = historia(bloque)
    print(f"Ajustando {df['unique_id'].nunique():,} series "
          f"({HISTORIA_DIAS} días hasta el {split.origen(bloque).date()})…")
    inicio = time.time()
    sf = StatsForecast(
        models=[AutoETS(season_length=7, alias="ets"), CrostonSBA(alias="croston"),
                TSB(alpha_d=ALFA_TSB, alpha_p=ALFA_TSB, alias="tsb")],
        freq="D", n_jobs=-1,
        fallback_model=Naive(),          # si una serie no se puede ajustar (p. ej., muy corta)
    )
    pred = sf.forecast(df=df, h=config.HORIZONTE)
    if "unique_id" not in pred.columns:  # versiones antiguas: unique_id en el índice
        pred = pred.reset_index()
    print(f"Ajustado en {(time.time() - inicio) / 60:.1f} min")

    # De unique_id a claves; previsiones negativas (ETS) a 0
    claves = pred["unique_id"].str.split("_", expand=True)
    pred["store_nbr"] = claves[0].astype("int16")
    pred["item_nbr"] = claves[1].astype("int64")
    pred = pred.rename(columns={"ds": "date"})
    for col in ("ets", "croston", "tsb"):
        pred[col] = pred[col].clip(lower=0).fillna(0)

    # Elección por tipo de demanda (sin clasificar → TSB)
    tipos = tipos.assign(store_nbr=tipos["store_nbr"].astype("int16"),
                         item_nbr=tipos["item_nbr"].astype("int64"))
    pred = pred.merge(tipos, on=CLAVES_SERIE, how="left")
    pred["tipo_demanda"] = pred["tipo_demanda"].fillna("Sin clasificar")
    usa_ets = pred["tipo_demanda"].map(MODELO_POR_TIPO) == "ets"
    pred["estadistico"] = np.where(usa_ets, pred["ets"], pred["tsb"])
    return pred[CLAVES_SERIE + ["date", "tipo_demanda"] + COLUMNAS]


def predicciones(bloque: str, tipos: pd.DataFrame, recalcular: bool = False) -> pd.DataFrame:
    """Previsiones del bloque: las lee del parquet si existe; si no (o si recalcular), las calcula."""
    ruta = config.PROCESSED_DIR / f"pred_estadistico_{bloque}.parquet"
    if ruta.exists() and not recalcular:
        return pd.read_parquet(ruta)
    pred = pronosticar(bloque, tipos)
    pred.to_parquet(ruta, index=False)
    print(f"Guardadas: {ruta.name} ({len(pred):,} filas)")
    return pred


def main(bloque: str = "validacion", recalcular: bool = False):
    """Calcula (o lee) las previsiones del bloque y las evalúa: ETS, Croston-SBA, TSB y la combinación."""
    from src import baselines                     # aquí para evitar un import circular
    pred = predicciones(bloque, baselines.tipo_demanda(bloque), recalcular)

    # Venta real de las filas evaluadas del bloque (sin series excluidas)
    datos = features.cargar_features()
    datos["particion"] = split.particionar(datos)
    real = datos.loc[datos["particion"] == bloque, CLAVES_SERIE + ["date", "unit_sales"]].copy()
    real["store_nbr"] = real["store_nbr"].astype("int16")
    real["date"] = real["date"].astype("datetime64[ns]")
    pred["date"] = pred["date"].astype("datetime64[ns]")
    evaluar = real.merge(pred, on=CLAVES_SERIE + ["date"], how="left")
    sin_prevision = evaluar["estadistico"].isna().sum()
    evaluar[COLUMNAS] = evaluar[COLUMNAS].fillna(0)
    evaluar["tipo_demanda"] = evaluar["tipo_demanda"].fillna("Sin clasificar")
    print(f"Filas evaluadas: {len(evaluar):,} (sin previsión → 0: {sin_prevision:,})\n")

    for por in (None, "tipo_demanda"):
        tabla = pd.concat({m: metrics.evaluar_por(evaluar, por, pred=m)[["wape", "sesgo"]]
                           for m in COLUMNAS}, axis=1)
        print(tabla.round(1).to_string(), "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "validacion", "recalcular" in sys.argv)