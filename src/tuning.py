"""Ajuste de hiperparámetros del modelo LightGBM Tweedie con Optuna.

Cada ensayo entrena con unos hiperparámetros propuestos por Optuna, con parada
temprana sobre validación, y se puntúa con el WAPE en unidades (métrica
principal). Solo se usa validación; el test no se toca.
Ensayos fijados al principio: el modelo Tweedie de partida y, si existe un
ajuste anterior guardado (ANTERIOR), sus mejores hiperparámetros; así el
resultado nunca es peor que lo que ya se tenía.
Segunda búsqueda (27/11): tras corregir las ventanas de promoción (Día 12).

Salidas: reports/tables/optuna_tweedie.csv (todos los ensayos) y
models/optuna_tweedie.json (mejores hiperparámetros, iteraciones y métricas).

Uso:  caffeinate -i python -m src.tuning
"""

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna

from src import config, metrics, train

ENSAYOS = 30
LIMITE_MINUTOS = 90                 # presupuesto cerrado: para al llegar a 30 ensayos o 90 min
OBJETIVO = "tweedie"
# Ajuste anterior (búsqueda del Día 10, con las ventanas de promoción antiguas)
ANTERIOR = config.MODELS_DIR / "optuna_tweedie_dia10.json"

# Punto de partida = modelo lgbm_tweedie (se evalúa como ensayo 0)
PARTIDA = {
    "num_leaves": train.PARAMETROS["num_leaves"],
    "min_data_in_leaf": train.PARAMETROS["min_data_in_leaf"],
    "feature_fraction": train.PARAMETROS["feature_fraction"],
    "bagging_fraction": train.PARAMETROS["bagging_fraction"],
    "lambda_l2": 0.001,             # LightGBM usa 0 por defecto; 0,001 es el mínimo del rango
    "tweedie_variance_power": train.OBJETIVOS[OBJETIVO]["parametros"]["tweedie_variance_power"],
}


def proponer(trial: optuna.Trial) -> dict:
    """Espacio de búsqueda: Optuna elige un valor de cada rango en cada ensayo."""
    return {
        "num_leaves": trial.suggest_int("num_leaves", 31, 255, log=True),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 500, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
        "tweedie_variance_power": trial.suggest_float("tweedie_variance_power", 1.1, 1.7),
    }


def crear_objetivo(datos, variables):
    """Devuelve la función que Optuna llama en cada ensayo.

    Los Dataset de LightGBM se construyen una sola vez y se reutilizan en
    todos los ensayos (los hiperparámetros buscados no afectan a su construcción).
    """
    columna = train.OBJETIVOS[OBJETIVO]["columna"]
    # liberar=False: los Dataset se reutilizan en todos los ensayos
    d_ent = train.conjunto(datos, variables, "entrenamiento", columna, liberar=False)
    d_val = train.conjunto(datos, variables, "validacion", columna,
                           referencia=d_ent, liberar=False)
    val = datos.loc[datos["particion"] == "validacion"]
    X_val, real, familia = val[variables], val["unit_sales"].to_numpy(), val["family"]

    def objetivo(trial: optuna.Trial) -> float:
        params = {**train.PARAMETROS, **train.OBJETIVOS[OBJETIVO]["parametros"],
                  **proponer(trial),
                  "feature_pre_filter": False}   # permite cambiar min_data_in_leaf entre ensayos
        inicio = time.time()
        booster = lgb.train(
            params, d_ent, num_boost_round=train.MAX_ITERACIONES,
            valid_sets=[d_val], valid_names=["validacion"],
            callbacks=[lgb.early_stopping(train.PACIENCIA, verbose=False)],
        )
        pred = np.clip(booster.predict(X_val, num_iteration=booster.best_iteration), 0, None)
        resultado = metrics.evaluar(real, pred)

        # Información extra de cada ensayo (sale en la tabla final)
        trial.set_user_attr("mejor_iteracion", booster.best_iteration)
        trial.set_user_attr("sesgo", round(resultado["sesgo"], 2))
        trial.set_user_attr("minutos", round((time.time() - inicio) / 60, 1))
        wape_familia = metrics.evaluar_por(
            val.assign(pred=pred), "family")["wape"].round(1)
        for fam, w in wape_familia.items():
            trial.set_user_attr(f"wape_{fam.split()[0].lower()}", w)
        return resultado["wape"]

    return objetivo


def informar(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
    """Una línea por ensayo y guardado de la tabla (por si el proceso se interrumpe)."""
    a = trial.user_attrs
    print(f"Ensayo {trial.number:2d} | WAPE {trial.value:.2f} | sesgo {a['sesgo']:+.2f} | "
          f"iter {a['mejor_iteracion']:4d} | {a['minutos']:.1f} min | "
          f"mejor hasta ahora: {study.best_value:.2f}")
    study.trials_dataframe().to_csv(config.TABLES_DIR / "optuna_tweedie.csv", index=False)


def main():
    """Ejecuta la búsqueda y guarda los mejores hiperparámetros."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)   # silencia los mensajes propios de Optuna
    datos, variables = train.preparar()

    study = optuna.create_study(
        direction="minimize",                              # menor WAPE es mejor
        sampler=optuna.samplers.TPESampler(seed=config.SEED),
    )
    study.enqueue_trial(PARTIDA)                           # ensayo 0 = modelo de partida
    if Path(ANTERIOR).exists():                            # ensayo 1 = mejor ajuste anterior
        with open(ANTERIOR) as f:
            study.enqueue_trial(json.load(f)["hiperparametros"])
    study.optimize(crear_objetivo(datos, variables), n_trials=ENSAYOS,
                   timeout=LIMITE_MINUTOS * 60, callbacks=[informar])

    mejor = study.best_trial
    resumen = {"objetivo": OBJETIVO, "ensayo": mejor.number, "wape": mejor.value,
               "hiperparametros": mejor.params, **mejor.user_attrs,
               "ensayos_realizados": len(study.trials)}
    with open(config.MODELS_DIR / "optuna_tweedie.json", "w") as f:
        json.dump(resumen, f, indent=2)

    print(f"\nMejor ensayo: {mejor.number} | WAPE {mejor.value:.2f} "
          f"(partida: {study.trials[0].value:.2f})")
    print(json.dumps(resumen, indent=2))


if __name__ == "__main__":
    main()