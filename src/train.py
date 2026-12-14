"""Modelo global LightGBM: un único modelo para todas las series tienda-artículo.

Dos objetivos posibles (Día 10):
- l2_log:  regresión L2 sobre y = log1p(unit_sales); se deshace con expm1.
- tweedie: pérdida Tweedie sobre unit_sales; predice directamente en unidades.
Categóricas nativas. Parada temprana con el bloque de validación; el test no
se toca aquí.
Salidas: models/<nombre>.txt (modelo), models/<nombre>.json (objetivo,
parámetros y nº óptimo de iteraciones) y
data/processed/pred_validacion_<nombre>.parquet.

Uso:  python -m src.train            → l2_log  (lgbm_v1)
      python -m src.train tweedie    → tweedie (lgbm_tweedie)
      python -m src.train final      → hiperparámetros de Optuna: lgbm_ajustado y lgbm_final
      python -m src.train semillas   → experimento: 3 semillas y su media (validación)
"""

import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config, metrics, split
from src.features import CATEGORICAS, CLAVES_SERIE, cargar_features, columnas_modelo

NOMBRE = "lgbm_v1"

# Parámetros comunes a los dos objetivos
PARAMETROS = {
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,        # 80 % de las variables en cada árbol
    "bagging_fraction": 0.8,        # 80 % de las filas en cada árbol...
    "bagging_freq": 1,              # ...remuestreadas en cada iteración (sin esto no hay bagging)
    "seed": config.SEED,
    "verbosity": -1,
}

# Cada objetivo: parámetros propios, columna que aprende, si predice en log y nombre del modelo
OBJETIVOS = {
    "l2_log": {
        "parametros": {"objective": "regression", "metric": "l2"},
        "columna": "y", "log": True, "nombre": "lgbm_v1",
    },
    "tweedie": {
        "parametros": {"objective": "tweedie", "tweedie_variance_power": 1.3,
                       "metric": "tweedie"},
        "columna": "unit_sales", "log": False, "nombre": "lgbm_tweedie",
    },
}

MAX_ITERACIONES = 5000
PACIENCIA = 100                     # parada si validación no mejora en 100 iteraciones


# --- Datos ---------------------------------------------------------------------
def preparar(desplazamiento: int = config.HORIZONTE) -> tuple[pd.DataFrame, list[str]]:
    """Lee el parquet de variables, fija la lista de variables y etiqueta la partición.

    La lista de variables se obtiene ANTES de añadir 'particion', para que
    esa columna auxiliar no entre en el modelo.
    desplazamiento: 16 (features.parquet) o 7 (features_d7.parquet, modelo de los días 1–7).
    """
    datos = cargar_features(desplazamiento)
    variables = columnas_modelo(datos)
    assert len(variables) == 38, f"Se esperaban 38 variables y hay {len(variables)}"
    datos["particion"] = split.particionar(datos)
    return datos, variables


def conjunto(datos: pd.DataFrame, variables: list[str], bloque: str, columna: str,
             referencia: lgb.Dataset | None = None, liberar: bool = True) -> lgb.Dataset:
    """Dataset de LightGBM con las filas de un bloque y la columna objetivo indicada.

    liberar=True borra la copia original de los datos tras construir el Dataset
    (ahorra memoria). Usar liberar=False si el Dataset se reutiliza en varios
    entrenamientos (Optuna).
    """
    filas = datos["particion"] == bloque
    return lgb.Dataset(
        datos.loc[filas, variables], label=datos.loc[filas, columna],
        categorical_feature=CATEGORICAS,
        reference=referencia,       # validación usa los mismos cortes que entrenamiento
        free_raw_data=liberar,
    )


# --- Entrenamiento -------------------------------------------------------------
def entrenar(datos: pd.DataFrame, variables: list[str], objetivo: str = "l2_log",
             parametros: dict = PARAMETROS) -> lgb.Booster:
    """Entrena con el objetivo indicado y parada temprana sobre validación."""
    obj = OBJETIVOS[objetivo]
    params = {**obj["parametros"], **parametros}      # los parámetros recibidos mandan
    d_ent = conjunto(datos, variables, "entrenamiento", obj["columna"])
    d_val = conjunto(datos, variables, "validacion", obj["columna"], referencia=d_ent)
    return lgb.train(
        params, d_ent, num_boost_round=MAX_ITERACIONES,
        valid_sets=[d_val], valid_names=["validacion"],
        callbacks=[lgb.early_stopping(PACIENCIA), lgb.log_evaluation(100)],
    )


def entrenar_final(datos: pd.DataFrame, variables: list[str], iteraciones: int,
                   objetivo: str = "tweedie", parametros: dict = PARAMETROS) -> lgb.Booster:
    """Entrena con entrenamiento + validación y un nº fijo de iteraciones (sin parada temprana).

    No queda ningún bloque para vigilar el entrenamiento: el nº de iteraciones
    viene del modelo ajustado. El test sigue sin tocarse.
    """
    obj = OBJETIVOS[objetivo]
    params = {**obj["parametros"], **parametros}
    filas = datos["particion"].isin(["entrenamiento", "validacion"])
    d_total = lgb.Dataset(datos.loc[filas, variables], label=datos.loc[filas, obj["columna"]],
                          categorical_feature=CATEGORICAS, free_raw_data=True)
    return lgb.train(params, d_total, num_boost_round=iteraciones)


# --- Guardar, cargar y predecir ------------------------------------------------
def guardar(booster: lgb.Booster, nombre: str, objetivo: str,
            extra: dict | None = None) -> None:
    """Guarda el modelo (solo hasta la mejor iteración) y sus metadatos."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    booster.save_model(config.MODELS_DIR / f"{nombre}.txt",
                       num_iteration=booster.best_iteration)
    metrica = OBJETIVOS[objetivo]["parametros"]["metric"]
    meta = {"objetivo": objetivo, "parametros": booster.params,
            "mejor_iteracion": booster.best_iteration,
            "metrica_validacion": booster.best_score["validacion"][metrica],
            **(extra or {})}
    with open(config.MODELS_DIR / f"{nombre}.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)


def cargar(nombre: str = NOMBRE) -> tuple[lgb.Booster, str]:
    """Lee un modelo guardado y su objetivo (l2_log si el .json no lo indica)."""
    booster = lgb.Booster(model_file=str(config.MODELS_DIR / f"{nombre}.txt"))
    with open(config.MODELS_DIR / f"{nombre}.json") as f:
        objetivo = json.load(f).get("objetivo", "l2_log")
    return booster, objetivo


def predecir(booster: lgb.Booster, X: pd.DataFrame, objetivo: str = "l2_log") -> np.ndarray:
    """Predicción en unidades reales.

    l2_log: el modelo predice log1p → se deshace con expm1.
    tweedie: el modelo ya predice unidades (siempre ≥ 0).
    """
    pred = booster.predict(X[booster.feature_name()])
    if OBJETIVOS[objetivo]["log"]:
        return metrics.a_unidades(pred)
    return np.clip(pred, 0, None)


def predecir_lightgbm(datos: pd.DataFrame, bloque: str, nombre: str = NOMBRE) -> pd.Series:
    """Misma firma que las referencias de baselines: predicción para las filas del bloque."""
    booster, objetivo = cargar(nombre)
    ini, fin = split.cortes()[bloque]
    filas = datos["date"].between(ini, fin)
    return pd.Series(predecir(booster, datos.loc[filas], objetivo), index=datos.index[filas])


def importancia(booster: lgb.Booster) -> pd.DataFrame:
    """Importancia por ganancia (en % del total) y por nº de divisiones."""
    imp = pd.DataFrame({
        "variable": booster.feature_name(),
        "ganancia": booster.feature_importance("gain"),
        "divisiones": booster.feature_importance("split"),
    })
    imp["ganancia_pct"] = 100 * imp["ganancia"] / imp["ganancia"].sum()
    return imp.sort_values("ganancia", ascending=False, ignore_index=True)


# --- Comparación de modelos en validación --------------------------------------
def comparar(nombres: list[str]) -> pd.DataFrame:
    """WAPE y sesgo (total y por familia) de varios modelos, a partir de sus predicciones guardadas."""
    partes = []
    for nombre in nombres:
        val = pd.read_parquet(config.PROCESSED_DIR / f"pred_validacion_{nombre}.parquet")
        tabla = pd.concat([metrics.evaluar_por(val), metrics.evaluar_por(val, "family")])
        partes.append(tabla[["wape", "sesgo"]].add_prefix(f"{nombre}_"))
    return pd.concat(partes, axis=1).round(1)


def validar(booster: lgb.Booster, datos: pd.DataFrame, nombre: str,
            objetivo: str) -> pd.DataFrame:
    """Predice el bloque de validación, guarda las predicciones y las devuelve."""
    val = datos.loc[datos["particion"] == "validacion",
                    CLAVES_SERIE + ["date", "family", "unit_sales"]].copy()
    val["pred"] = predecir(booster, datos.loc[val.index], objetivo)
    destino = config.PROCESSED_DIR / f"pred_validacion_{nombre}.parquet"
    val.to_parquet(destino, index=False)
    print(f"Guardadas: {destino.name} ({len(val):,} filas)\n")
    return val


def main(objetivo: str = "l2_log"):
    """Entrena LightGBM con el objetivo indicado, lo guarda y lo evalúa en validación."""
    nombre = OBJETIVOS[objetivo]["nombre"]
    datos, variables = preparar()
    print(f"Objetivo: {objetivo} → modelo {nombre}\n")

    inicio = time.time()
    booster = entrenar(datos, variables, objetivo)
    minutos = (time.time() - inicio) / 60
    print(f"\nEntrenado en {minutos:.1f} min | mejor iteración: {booster.best_iteration}")

    guardar(booster, nombre, objetivo,
            extra={"minutos": round(minutos, 1), "variables": variables})
    val = validar(booster, datos, nombre, objetivo)

    print("Validación (listón: WAPE < 48,9 %):")
    print(metrics.evaluar_por(val).round(2).to_string(), "\n")

    # Comparación con los modelos ya entrenados (los que tengan predicciones guardadas)
    hechos = [o["nombre"] for o in OBJETIVOS.values()
              if (config.PROCESSED_DIR / f"pred_validacion_{o['nombre']}.parquet").exists()]
    if len(hechos) > 1:
        print("Comparación en validación (WAPE y sesgo, %):")
        print(comparar(hechos).to_string(), "\n")

    print("Top 15 por ganancia:")
    print(importancia(booster).head(15).round(2).to_string())


def parametros_optuna(objetivo: str = "tweedie") -> tuple[dict, dict]:
    """Parámetros de partida con los hiperparámetros de Optuna encima, y el resumen de Optuna."""
    with open(config.MODELS_DIR / f"optuna_{objetivo}.json") as f:
        optuna_res = json.load(f)
    return {**PARAMETROS, **optuna_res["hiperparametros"]}, optuna_res


def crear_modelos(datos: pd.DataFrame, variables: list[str], base: str,
                  objetivo: str = "tweedie", parametros: dict = PARAMETROS,
                  extra: dict | None = None) -> None:
    """Crea y guarda los dos modelos de una configuración.

    1. <base>_ajustado: solo entrenamiento, parada temprana con validación;
       guarda también sus predicciones de validación.
    2. <base>_final: entrenamiento + validación, con las iteraciones del
       ajustado escaladas por la proporción de filas. Es el que va a test.
    """
    extra = {**(extra or {}), "variables": variables}

    # 1. Modelo ajustado (solo entrenamiento)
    print(f"1) {base}_ajustado: entrenamiento, parada temprana con validación")
    booster = entrenar(datos, variables, objetivo, parametros)
    guardar(booster, f"{base}_ajustado", objetivo, extra=extra)
    validar(booster, datos, f"{base}_ajustado", objetivo)

    # 2. Modelo final (entrenamiento + validación)
    n_ent = (datos["particion"] == "entrenamiento").sum()
    n_total = datos["particion"].isin(["entrenamiento", "validacion"]).sum()
    factor = n_total / n_ent
    iteraciones = round(booster.best_iteration * factor)
    print(f"2) {base}_final: {n_total:,} filas, {booster.best_iteration} × {factor:.3f} "
          f"= {iteraciones} iteraciones")

    inicio = time.time()
    final = entrenar_final(datos, variables, iteraciones, objetivo, parametros)
    minutos = (time.time() - inicio) / 60
    final.save_model(config.MODELS_DIR / f"{base}_final.txt")
    meta = {"objetivo": objetivo, "parametros": final.params, "iteraciones": iteraciones,
            "factor_filas": round(factor, 4), "filas": int(n_total),
            "minutos": round(minutos, 1), **extra}
    with open(config.MODELS_DIR / f"{base}_final.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"Entrenado en {minutos:.1f} min. Guardado: {base}_final.txt "
          f"(sin evaluar: el test se usa una sola vez)\n")


def main_final(objetivo: str = "tweedie"):
    """Modelos con los hiperparámetros de Optuna: lgbm_ajustado y lgbm_final."""
    parametros, optuna_res = parametros_optuna(objetivo)
    datos, variables = preparar()
    crear_modelos(datos, variables, "lgbm", objetivo, parametros,
                  extra={"hiperparametros_optuna": optuna_res["hiperparametros"],
                         "ensayo_optuna": optuna_res["ensayo"],
                         "wape_validacion_optuna": optuna_res["wape"]})
    print("Comparación en validación (WAPE y sesgo, %):")
    print(comparar(["lgbm_v1", "lgbm_tweedie", "lgbm_ajustado"]).to_string())


SEMILLAS = (42, 7, 2026)


def main_semillas(objetivo: str = "tweedie"):
    """Experimento: el modelo principal con varias semillas y la media de sus previsiones.

    Mide el ruido entre entrenamientos y si promediar varias semillas mejora
    claramente el WAPE de validación (si no, no compensa la complejidad).
    """
    parametros, _ = parametros_optuna(objetivo)
    datos, variables = preparar()
    val = datos[datos["particion"] == "validacion"]
    previsiones = []
    for semilla in SEMILLAS:
        booster = entrenar(datos, variables, objetivo, {**parametros, "seed": semilla})
        p = predecir(booster, val, objetivo)
        previsiones.append(p)
        r = metrics.evaluar(val["unit_sales"], p)
        print(f"Semilla {semilla}: WAPE {r['wape']:.2f} | sesgo {r['sesgo']:+.2f} | "
              f"iter {booster.best_iteration}\n")
    r = metrics.evaluar(val["unit_sales"], np.mean(previsiones, axis=0))
    print(f"Media de {len(SEMILLAS)} semillas: WAPE {r['wape']:.2f} | sesgo {r['sesgo']:+.2f}")


if __name__ == "__main__":
    # sys.argv: lista con lo escrito en la terminal; [0] es el módulo, [1] la opción
    opcion = sys.argv[1] if len(sys.argv) > 1 else "l2_log"
    if opcion == "final":
        main_final()
    elif opcion == "semillas":
        main_semillas()
    else:
        main(opcion)