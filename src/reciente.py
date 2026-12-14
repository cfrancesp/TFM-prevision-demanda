"""Modelo con información reciente para los primeros días del horizonte (Paso 3).

El modelo principal usa información de 16 días atrás o más, para servir a los 16
días del horizonte. Para los días 1 a DIAS (7) se puede usar información de solo
DIAS días atrás: features_d7.parquet (python -m src.features 7).

- lgbm_d7: mismos hiperparámetros (Optuna) que el modelo principal, entrenado
  con features_d7. Solo es válido para los días 1–7 de cada bloque: en los días
  8–16 sus variables usarían ventas posteriores al origen. Por eso la parada
  temprana y la evaluación usan solo los días 1–7 de validación.
- lgbm_sin_promo_d7: lo mismo sin variables de promoción, para que la ablación
  compare dos combinaciones equivalentes.
- Combinación: días 1–7 con lgbm_d7 y días 8–16 con el modelo principal.

Uso:  python -m src.reciente
"""

import pandas as pd

from src import config, metrics, promo, split, train
from src.features import CLAVES_SERIE

DIAS = 7
PRINCIPAL = "lgbm_ajustado"            # modelo principal (16 días)


def preparar_d7() -> tuple[pd.DataFrame, list[str]]:
    """Datos con desplazamiento DIAS; los días > DIAS de validación y test quedan fuera."""
    datos, variables = train.preparar(DIAS)
    datos["particion"] = datos["particion"].astype(str)
    for bloque in ("validacion", "test"):
        tarde = (datos["particion"] == bloque) & (datos["date"] > split.origen(bloque)
                                                  + pd.Timedelta(days=DIAS))
        datos.loc[tarde, "particion"] = f"{bloque}_fuera"
    return datos, variables


def comparar(principal: str = PRINCIPAL) -> pd.DataFrame:
    """Predicciones de validación del modelo principal (16 días) y de lgbm_d7 (días 1–DIAS)."""
    claves = CLAVES_SERIE + ["date"]
    base = pd.read_parquet(config.PROCESSED_DIR / f"pred_validacion_{principal}.parquet")
    d7 = pd.read_parquet(config.PROCESSED_DIR / "pred_validacion_lgbm_d7_ajustado.parquet")
    ev = base.rename(columns={"pred": "principal"}).merge(
        d7[claves + ["pred"]].rename(columns={"pred": "d7"}), on=claves, how="left")
    ev["horizonte"] = (ev["date"] - split.origen("validacion")).dt.days
    # Combinación: d7 en los días 1–DIAS (donde existe), principal en el resto
    ev["combinado"] = ev["d7"].where(ev["horizonte"] <= DIAS, ev["principal"])
    assert ev.loc[ev["horizonte"] <= DIAS, "d7"].notna().all(), "Faltan predicciones de lgbm_d7"
    return ev


def main():
    """Entrena lgbm_d7 y lgbm_sin_promo_d7 y compara lgbm_d7 con el modelo principal."""
    parametros, optuna_res = train.parametros_optuna("tweedie")
    datos, variables = preparar_d7()
    print(f"Variables (desplazamiento {DIAS}): {len(variables)}")
    print(datos["particion"].value_counts().to_string(), "\n")
    extra = {"hiperparametros_optuna": optuna_res["hiperparametros"], "desplazamiento": DIAS}
    train.crear_modelos(datos, variables, "lgbm_d7", "tweedie", parametros, extra=extra)
    train.crear_modelos(datos, promo.sin_promo(variables), "lgbm_sin_promo_d7", "tweedie",
                        parametros, extra={**extra, "excluidas": promo.VARIABLES_PROMO})

    ev = comparar()
    primeros = ev[ev["horizonte"] <= DIAS]
    modelos = ["principal", "d7"]
    print(f"Validación, días 1–{DIAS}: WAPE y sesgo (%)")
    t = pd.concat({m: metrics.evaluar_por(primeros, None, pred=m)[["wape", "sesgo"]]
                   for m in modelos}, axis=1)
    print(t.round(1).to_string(), "\n")

    print(f"WAPE (%) por día del horizonte (1–{DIAS}):")
    t = pd.concat({m: metrics.evaluar_por(primeros, "horizonte", pred=m)["wape"]
                   for m in modelos}, axis=1)
    print(t.round(1).to_string(), "\n")

    print(f"WAPE (%) por familia, días 1–{DIAS}:")
    t = pd.concat({m: metrics.evaluar_por(primeros, "family", pred=m)["wape"]
                   for m in modelos}, axis=1)
    print(t.round(1).to_string(), "\n")

    print("Los 16 días: modelo principal frente a la combinación (WAPE y sesgo, %)")
    t = pd.concat({m: metrics.evaluar_por(ev, None, pred=m)[["wape", "sesgo"]]
                   for m in ("principal", "combinado")}, axis=1)
    print(t.round(1).to_string())


if __name__ == "__main__":
    main()