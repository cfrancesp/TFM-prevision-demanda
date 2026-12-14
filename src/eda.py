"""Análisis exploratorio: promociones e intermitencia de la demanda.

Uso, desde la raíz del proyecto con el entorno tfm activo:
    python -m src.eda
"""

import numpy as np
import pandas as pd

from src import config

# Cortes de Syntetos-Boylan (2005)
ADI_CORTE = 1.32
CV2_CORTE = 0.49


def filtrar_dias_validos(rejilla: pd.DataFrame) -> pd.DataFrame:
    """Elimina los días de cierre general (venta 0 en todas las tiendas)."""
    cierres = pd.to_datetime(config.CIERRES)
    # isin marca True las filas cuya fecha es un cierre; ~ invierte la máscara
    return rejilla[~rejilla["date"].isin(cierres)]


def proporcion_promo(rejilla: pd.DataFrame, por: list[str]) -> pd.Series:
    """Proporción de días con venta en promoción, por los grupos indicados.

    Solo usa días con venta: en los días sin venta la promoción no se observó
    (train.csv no los incluye) y se rellenó como False al construir la rejilla.
    """
    con_venta = rejilla[rejilla["unit_sales"] > 0]
    # La media de una columna booleana es la proporción de True
    return con_venta.groupby(por, observed=True)["onpromotion"].mean()


def incremento_bruto(rejilla: pd.DataFrame, min_dias: int = 5) -> pd.DataFrame:
    """Incremento bruto de ventas en promoción por serie (tienda × artículo).

    incremento = media de ventas con promoción / media sin promoción − 1.
    Solo usa días con venta y series con al menos `min_dias` días en cada situación.
    """
    con_venta = rejilla[rejilla["unit_sales"] > 0]
    claves = ["store_nbr", "item_nbr", "family", "tipo_tienda"]

    stats = (con_venta
             .groupby(claves + ["onpromotion"], observed=True)["unit_sales"]
             .agg(media="mean", dias="size")
             .unstack("onpromotion"))
    stats.columns = [f"{est}_{'promo' if promo else 'sin'}"
                     for est, promo in stats.columns]

    stats = stats.dropna()
    stats = stats[(stats["dias_promo"] >= min_dias) &
                  (stats["dias_sin"] >= min_dias)]

    stats["incremento"] = stats["media_promo"] / stats["media_sin"] - 1
    return stats.reset_index()


def clasificar_demanda(rejilla: pd.DataFrame) -> pd.DataFrame:
    """Clasificación de Syntetos-Boylan por serie (tienda × artículo).

    ADI = días / días con venta. CV² = (desviación / media)² de la venta
    en los días con venta. Requiere al menos 2 días con venta por serie.
    """
    claves = ["store_nbr", "item_nbr", "family", "tipo_tienda"]
    venta = rejilla["unit_sales"].where(rejilla["unit_sales"] > 0)

    stats = (rejilla.assign(venta=venta)
             .groupby(claves, observed=True)
             .agg(dias=("date", "size"),
                  dias_venta=("venta", "count"),
                  media=("venta", "mean"),
                  desv=("venta", "std")))
    stats = stats[stats["dias_venta"] >= 2]

    stats["adi"] = stats["dias"] / stats["dias_venta"]
    stats["cv2"] = (stats["desv"] / stats["media"]) ** 2

    intermitente = stats["adi"] >= ADI_CORTE
    variable = stats["cv2"] >= CV2_CORTE
    stats["tipo_demanda"] = np.select(
        [~intermitente & ~variable, ~intermitente & variable, intermitente & ~variable],
        ["Suave", "Errática", "Intermitente"],
        default="Irregular")
    return stats.reset_index()


def main():
    """Calcula las tablas del EDA de promociones e intermitencia y las guarda."""
    rejilla = pd.read_parquet(config.PROCESSED_DIR / "grid.parquet")
    rejilla = filtrar_dias_validos(rejilla)

    # 1. % de días con venta en promoción, familia × tienda
    promo = proporcion_promo(rejilla, por=["family", "store_nbr"]).unstack("store_nbr")

    # 2. Incremento mediano por familia y grupo de tienda
    inc = incremento_bruto(rejilla)
    inc["grupo_tienda"] = inc["tipo_tienda"].astype(str).map(config.GRUPOS_TIENDA)
    incremento = (inc.groupby(["family", "grupo_tienda"], observed=True)["incremento"]
                     .median().unstack("grupo_tienda"))

    # 3. Reparto de tipos de demanda por familia
    clases = clasificar_demanda(rejilla)
    tipos = ["Suave", "Errática", "Intermitente", "Irregular"]
    demanda = (pd.crosstab(clases["family"], clases["tipo_demanda"], normalize="index")
                 .reindex(columns=tipos))

    tablas = {"promo_familia_tienda": promo,
              "incremento_promo": incremento,
              "tipo_demanda_familia": demanda}
    for nombre, tabla in tablas.items():
        tabla.round(3).to_csv(config.TABLES_DIR / f"{nombre}.csv")
        print(f"Guardada: {nombre}.csv")

    print(f"\nSeries con incremento: {len(inc):,} | clasificadas: {len(clases):,}")


if __name__ == "__main__":
    main()