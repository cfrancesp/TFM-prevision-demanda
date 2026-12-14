"""Partición temporal para la evaluación.

Test = últimos HORIZONTE días disponibles; validación = los HORIZONTE días
anteriores; entrenamiento = el resto. El origen de cada bloque (fecha de la
previsión, último día con ventas conocidas) es el día anterior a su inicio.
"""

import pandas as pd

from src import config
from src.features import CLAVES_SERIE


def cortes() -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """Fechas de inicio y fin de los bloques de validación y test."""
    h = pd.Timedelta(days=config.HORIZONTE)
    un_dia = pd.Timedelta(days=1)

    test_fin = pd.Timestamp(config.HISTORY_END)
    test_ini = test_fin - h + un_dia
    val_fin = test_ini - un_dia
    val_ini = val_fin - h + un_dia
    return {"validacion": (val_ini, val_fin), "test": (test_ini, test_fin)}


def origen(bloque: str) -> pd.Timestamp:
    """Fecha de la previsión de un bloque: el último día con ventas conocidas."""
    return cortes()[bloque][0] - pd.Timedelta(days=1)


def particionar(datos: pd.DataFrame) -> pd.Series:
    """Etiqueta cada fila: entrenamiento, validacion, test o excluida.

    excluida = filas de validación o test de series cuya primera venta es
    posterior al origen del bloque (en el origen no se sabía que existirían).
    """
    # Primera fecha de cada serie (la rejilla empieza en la primera venta)
    primera = datos.groupby(CLAVES_SERIE, observed=True)["date"].transform("min")

    bloque = pd.Series("entrenamiento", index=datos.index)
    for nombre, (ini, fin) in cortes().items():
        en_bloque = datos["date"].between(ini, fin)
        bloque[en_bloque] = nombre
        bloque[en_bloque & (primera > origen(nombre))] = "excluida"
    return bloque.astype("category")