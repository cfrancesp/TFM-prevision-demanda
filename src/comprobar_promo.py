"""¿De dónde sale la mejora de la información promocional? (ventanas adicionales)

En los datos, la promoción solo se registra en días con venta: un día sin venta figura
siempre «sin promoción». En un artículo que está casi siempre en oferta, un día sin
marca puede delatar que ese día no se vendió, algo que no se sabría al hacer la previsión.
Este módulo separa la mejora del error (sin variables de promoción → con ellas) según
el tipo de día, para ver qué parte puede deberse a ese efecto. No entrena nada.

Grupos: días con promoción; días sin marca y con venta; días sin marca y sin venta.
Los dos últimos, separados en series con alguna promoción en la ventana y sin ninguna.

Salida: reports/tables/comprobacion_promo.csv
Uso:    python -m src.comprobar_promo
"""

import numpy as np
import pandas as pd

from src import config, ventanas, ventanas_promo
from src.features import CLAVES_SERIE


def descomponer(ev: pd.DataFrame) -> pd.DataFrame:
    """Mejora del WAPE (en puntos del total) que aporta cada grupo de días."""
    ev = ev.copy()
    con_promo = ev.groupby(CLAVES_SERIE, observed=True)["onpromotion"].transform("max") == 1
    serie = np.where(con_promo, "serie con promos", "serie sin promos")
    dia = np.where(ev["unit_sales"] > 0, "sin marca, con venta", "sin marca, sin venta")
    ev["grupo"] = np.where(ev["onpromotion"] == 1, "día con promoción",
                           pd.Series(dia, index=ev.index) + " (" + pd.Series(serie, index=ev.index) + ")")
    ev["error_con"] = (ev["lightgbm"] - ev["unit_sales"]).abs()
    ev["error_sin"] = (ev["sin_promo"] - ev["unit_sales"]).abs()
    t = ev.groupby("grupo").agg(filas=("unit_sales", "size"), venta=("unit_sales", "sum"),
                                error_sin=("error_sin", "sum"), error_con=("error_con", "sum"),
                                prev_sin=("sin_promo", "mean"), prev_con=("lightgbm", "mean"))
    t["mejora_puntos"] = 100 * (t["error_sin"] - t["error_con"]) / ev["unit_sales"].sum()
    return t


def main() -> None:
    partes = []
    for n in sorted(ventanas.ORIGENES, reverse=True):
        t = descomponer(ventanas_promo.leer(n))
        print(f"\nVentana {n}: mejora total {t['mejora_puntos'].sum():.2f} puntos de WAPE")
        print(t[["filas", "prev_sin", "prev_con", "mejora_puntos"]].round(2).to_string())
        partes.append(t.reset_index().assign(ventana=n))
    pd.concat(partes).round(4).to_csv(config.TABLES_DIR / "comprobacion_promo.csv", index=False)


if __name__ == "__main__":
    main()