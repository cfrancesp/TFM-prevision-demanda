"""Modelos evaluados en un bloque (validación o test): referencias y LightGBM.

- Naive estacional: venta del mismo día de la semana en la última semana conocida.
- Media móvil: media de los últimos `ventana` días hasta el origen.
- Estadístico: ETS con estacionalidad semanal ajustado por serie (src/estadistico.py).
- LightGBM con y sin variables de promoción: <base>_ajustado en validación,
  <base>_final en test, cargados desde models/.
"""

import sys

import numpy as np
import pandas as pd

from src import config, eda, estadistico as est, metrics, split, train
from src.features import CLAVES_SERIE, cargar_features


def _filas_bloque(datos: pd.DataFrame, bloque: str) -> pd.DataFrame:
    """Claves y fecha de las filas del bloque (validacion o test)."""
    ini, fin = split.cortes()[bloque]
    return datos.loc[datos["date"].between(ini, fin), CLAVES_SERIE + ["date"]]


def naive_estacional(datos: pd.DataFrame, bloque: str) -> pd.Series:
    """Predicción = venta del mismo día de la semana en la última semana conocida.

    Para el día h del horizonte (h = 1…16) se retrocede k = 7·⌈h/7⌉ días
    (7, 14 o 21), lo justo para quedar en el origen o antes.
    """
    origen = split.origen(bloque)
    objetivo = _filas_bloque(datos, bloque).copy()

    h = (objetivo["date"] - origen).dt.days
    k = 7 * np.ceil(h / 7).astype(int)
    objetivo["fecha_ref"] = objetivo["date"] - pd.to_timedelta(k, unit="D")

    # Ventas conocidas (hasta el origen) con la fecha renombrada para unir
    historia = (datos.loc[datos["date"] <= origen, CLAVES_SERIE + ["date", "unit_sales"]]
                     .rename(columns={"date": "fecha_ref", "unit_sales": "pred"}))
    unido = objetivo.merge(historia, on=CLAVES_SERIE + ["fecha_ref"], how="left")

    # Sin venta en la fecha de referencia → la serie aún no existía → 0
    return pd.Series(unido["pred"].fillna(0).to_numpy(), index=objetivo.index)


def media_movil(datos: pd.DataFrame, bloque: str, ventana: int = 28) -> pd.Series:
    """Predicción = media de los `ventana` días que terminan en el origen (plana)."""
    origen = split.origen(bloque)
    inicio = origen - pd.Timedelta(days=ventana - 1)
    objetivo = _filas_bloque(datos, bloque)

    medias = (datos.loc[datos["date"].between(inicio, origen)]
                   .groupby(CLAVES_SERIE, observed=True)["unit_sales"].mean()
                   .rename("pred").reset_index())
    unido = objetivo.merge(medias, on=CLAVES_SERIE, how="left")
    return pd.Series(unido["pred"].fillna(0).to_numpy(), index=objetivo.index)


# Referencias evaluadas: nombre en la tabla → función
# Modelos evaluados: nombre en la tabla → función (datos, bloque) → predicción en unidades
def lightgbm(base: str):
    """Devuelve la función de predicción de un LightGBM con la firma (datos, bloque).

    En validación usa <base>_ajustado (entrenado sin validación) y en test
    <base>_final (entrenado con entrenamiento + validación).
    """
    def predecir(datos: pd.DataFrame, bloque: str) -> pd.Series:
        sufijo = "ajustado" if bloque == "validacion" else "final"
        return train.predecir_lightgbm(datos, bloque, f"{base}_{sufijo}")
    return predecir


def estadistico(datos: pd.DataFrame, bloque: str) -> pd.Series:
    """ETS con estacionalidad semanal ajustado por serie (elegido en validación frente a ETS/TSB)."""
    pred = est.predicciones(bloque, tipo_demanda(bloque))
    objetivo = _filas_bloque(datos, bloque).copy()
    claves = objetivo.assign(store_nbr=objetivo["store_nbr"].astype("int16"),
                             date=objetivo["date"].astype("datetime64[ns]"))
    pred = pred.assign(date=pred["date"].astype("datetime64[ns]"))
    unido = claves.merge(pred, on=CLAVES_SERIE + ["date"], how="left")
    return pd.Series(unido["estadistico"].fillna(0).to_numpy(), index=objetivo.index)


DIAS_RECIENTES = 7


def lightgbm_combinado(base: str, base_reciente: str, dias: int = DIAS_RECIENTES):
    """Predicción combinada: días 1–dias con <base_reciente> (features_d<dias>), resto con <base>.

    Los dos parquet de variables tienen las mismas filas en el mismo orden
    (misma rejilla y mismo filtro); se comprueba antes de sustituir.
    """
    principal = lightgbm(base)

    def predecir(datos: pd.DataFrame, bloque: str) -> pd.Series:
        pred = principal(datos, bloque)
        sufijo = "ajustado" if bloque == "validacion" else "final"
        datos_d = cargar_features(dias)
        filas = pred.index[(datos.loc[pred.index, "date"]
                            - split.origen(bloque)).dt.days <= dias]
        for col in ("item_nbr", "date"):
            assert (datos.loc[filas, col].to_numpy() == datos_d.loc[filas, col].to_numpy()).all(), \
                f"features y features_d{dias} no están alineados ({col})"
        booster, objetivo = train.cargar(f"{base_reciente}_{sufijo}")
        pred.loc[filas] = train.predecir(booster, datos_d.loc[filas], objetivo)
        return pred
    return predecir


# Modelos evaluados: nombre en la tabla → función (datos, bloque) → predicción en unidades
# LightGBM (Paso 3): días 1–7 con el modelo de desplazamiento 7, días 8–16 con el de 16.
MODELOS = {
    "naive_estacional": naive_estacional,
    "media_movil_28": media_movil,
    "estadistico": estadistico,
    "lightgbm": lightgbm_combinado("lgbm", "lgbm_d7"),
    "lightgbm_sin_promo": lightgbm_combinado("lgbm_sin_promo", "lgbm_sin_promo_d7"),
}
SEGMENTOS = [None, "family", "grupo_tienda", "tipo_tienda", "tipo_demanda", "horizonte"]

def tipo_demanda(bloque: str) -> pd.DataFrame:
    """Tipo de demanda (Syntetos-Boylan) con los datos conocidos en el origen del bloque."""
    columnas = CLAVES_SERIE + ["date", "unit_sales", "family", "tipo_tienda"]
    rejilla = pd.read_parquet(config.PROCESSED_DIR / "grid.parquet", columns=columnas)
    rejilla = eda.filtrar_dias_validos(rejilla[rejilla["date"] <= split.origen(bloque)])
    clases = eda.clasificar_demanda(rejilla)
    return clases[CLAVES_SERIE + ["tipo_demanda"]]


def predicciones(datos: pd.DataFrame, bloque: str) -> pd.DataFrame:
    """Filas del bloque con la venta real, la predicción de cada modelo y los segmentos."""
    evaluar = datos[datos["particion"] == bloque].copy()
    for nombre, funcion in MODELOS.items():
        evaluar[nombre] = funcion(datos, bloque)

    evaluar["grupo_tienda"] = evaluar["tipo_tienda"].astype(str).map(config.GRUPOS_TIENDA)
    # Día del horizonte: 1 = día siguiente al origen, …, 16 = último día del bloque
    evaluar["horizonte"] = (evaluar["date"] - split.origen(bloque)).dt.days

    # Tipo de demanda: las claves pasan a entero para unir con la clasificación
    evaluar["store_nbr"] = evaluar["store_nbr"].astype("int16")
    evaluar = evaluar.merge(tipo_demanda(bloque), on=CLAVES_SERIE, how="left")
    evaluar["tipo_demanda"] = evaluar["tipo_demanda"].fillna("Sin clasificar")
    return evaluar


def tabla_referencias(datos: pd.DataFrame, bloque: str) -> pd.DataFrame:
    """Métricas de todos los modelos en un bloque: total y por segmento."""
    evaluar = predicciones(datos, bloque)
    partes = []
    for nombre in MODELOS:
        for segmento in SEGMENTOS:
            t = metrics.evaluar_por(evaluar, segmento, pred=nombre)
            t.index.name = "grupo"
            t = t.reset_index()
            t.insert(0, "segmento", segmento or "total")
            t.insert(0, "modelo", nombre)
            partes.append(t)
    return pd.concat(partes, ignore_index=True)


def main(bloque: str = "validacion"):
    """Evalúa todos los modelos en un bloque y guarda la tabla en reports/tables."""
    datos = cargar_features()
    datos["particion"] = split.particionar(datos)

    tabla = tabla_referencias(datos, bloque)
    destino = config.TABLES_DIR / f"resultados_{bloque}.csv"
    tabla.round(4).to_csv(destino, index=False)
    print(f"Bloque: {bloque} | Guardada: {destino.name} ({len(tabla)} filas)\n")

    # Resumen en pantalla: WAPE por segmento y modelo, y sesgo total
    print(tabla.pivot_table(index=["segmento", "grupo"], columns="modelo",
                            values="wape", sort=False).reindex(columns=list(MODELOS))
               .round(1).to_string(), "\n")
    total = tabla[tabla["segmento"] == "total"].set_index("modelo")
    print("Total (WAPE, sesgo, MAE, RMSE):")
    print(total[["wape", "sesgo", "mae", "rmse"]].round(2).to_string())


if __name__ == "__main__":
    # sys.argv[1] = "test" → evaluación en test (una sola vez); por defecto, validación
    main(sys.argv[1] if len(sys.argv) > 1 else "validacion")