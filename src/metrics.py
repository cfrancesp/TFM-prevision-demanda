"""Métricas de evaluación en unidades reales.

WAPE y sesgo en %, relativos a la venta real total:
    WAPE  = Σ|previsto − real| / Σ real
    sesgo = Σ(previsto − real) / Σ real
            (> 0: se prevé de más → exceso de stock;
             < 0: se prevé de menos → riesgo de rotura)
MAE y RMSE en unidades (carnes y aves en kg).
"""

import numpy as np
import pandas as pd


def a_unidades(pred_log) -> np.ndarray:
    """Deshace log1p: de la escala del modelo a unidades. Los negativos pasan a 0."""
    return np.clip(np.expm1(np.asarray(pred_log, dtype="float64")), 0, None)


def evaluar(real, pred) -> dict[str, float]:
    """WAPE (%), sesgo (%), MAE, RMSE y nº de filas."""
    real = np.asarray(real, dtype="float64")
    pred = np.asarray(pred, dtype="float64")
    error = pred - real
    total = real.sum()
    return {
        "wape": 100 * np.abs(error).sum() / total,
        "sesgo": 100 * error.sum() / total,
        "mae": np.abs(error).mean(),
        "rmse": np.sqrt((error ** 2).mean()),
        "filas": len(real),
    }


def evaluar_por(df: pd.DataFrame, por: str | None = None,
                real: str = "unit_sales", pred: str = "pred") -> pd.DataFrame:
    """Métricas globales (por=None) o una fila por cada grupo de la columna `por`."""
    if por is None:
        return pd.DataFrame([evaluar(df[real], df[pred])], index=["Total"])
    filas = {grupo: evaluar(sub[real], sub[pred])
             for grupo, sub in df.groupby(por, observed=True)}
    return pd.DataFrame.from_dict(filas, orient="index")