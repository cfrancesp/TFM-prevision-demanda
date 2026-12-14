"""Módulo de demanda promocional (Día 12).

- Ablación: el mismo modelo (Tweedie + hiperparámetros de Optuna) sin las
  variables de promoción → mide el valor de la información promocional.
- Error en días con y sin promoción (validación), total y por familia.
- SHAP de onpromotion por familia: cuánto multiplica la promoción la previsión.
- Contrafactual: en las filas con promoción, previsión del sistema definitivo con
  onpromotion = 0 → incremento atribuible a la promoción, por familia y tipo de demanda.
- Comprobación de fuga: las marcas de promoción solo existen en días con venta,
  así que las ventanas de promoción dentro del horizonte revelan días con venta.
  Variante «r»: ventanas de promoción desplazadas config.HORIZONTE días, como
  las de ventas (solo el día objetivo conserva su onpromotion).

Salidas: models/lgbm_sin_promo_ajustado.*, models/lgbm_sin_promo_final.*,
data/processed/pred_validacion_lgbm_sin_promo_ajustado.parquet,
reports/tables/promo_error_validacion.csv, promo_shap.csv;
reports/figures/fig15_shap_onpromotion.pdf; models/lgbm_promo_r_*,
reports/tables/promo_fuga_validacion.csv.

Uso:  python -m src.promo entrenar
      python -m src.promo validacion   (o test)
      python -m src.promo shap          (unos 15 min)
      python -m src.promo fuga          (registro: no repetir tras regenerar features)
      python -m src.promo variables     (unos 6 min)
      python -m src.promo contrafactual test
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import analysis, baselines, config, metrics, plots, split, train
from src import features
from src.features import CLAVES_SERIE, cargar_features

# Variables de promoción del modelo (features.variables_promocion y variables_efecto_promo)
VARIABLES_PROMO = ["onpromotion", "promo_14d", "promo_28d", "dias_desde_promo",
                   "efecto_promo_serie", "efecto_promo_tf"]


def sin_promo(variables: list[str]) -> list[str]:
    """Lista de variables sin las de promoción."""
    resto = [v for v in variables if v not in VARIABLES_PROMO]
    assert len(resto) == 34, f"Se esperaban 34 variables sin promoción y hay {len(resto)}"
    return resto


# --- Parte 1: ablación ---------------------------------------------------------
def main_entrenar():
    """Entrena lgbm_sin_promo_ajustado y lgbm_sin_promo_final y compara en validación."""
    parametros, optuna_res = train.parametros_optuna("tweedie")
    datos, variables = train.preparar()
    variables_sin = sin_promo(variables)
    print(f"Variables: {len(variables_sin)} (sin {', '.join(VARIABLES_PROMO)})\n")

    train.crear_modelos(datos, variables_sin, "lgbm_sin_promo", "tweedie", parametros,
                        extra={"hiperparametros_optuna": optuna_res["hiperparametros"],
                               "excluidas": VARIABLES_PROMO})

    print("Comparación en validación (WAPE y sesgo, %):")
    print(train.comparar(["lgbm_ajustado", "lgbm_sin_promo_ajustado"]).to_string())


# --- Parte 2: error en días con y sin promoción --------------------------------
def predicciones(bloque: str) -> pd.DataFrame:
    """Filas del bloque con la predicción de cada modelo y la etiqueta de promoción."""
    datos = cargar_features()
    datos["particion"] = split.particionar(datos)
    evaluar = baselines.predicciones(datos, bloque)
    evaluar["promocion"] = evaluar["onpromotion"].map({1: "con promoción", 0: "sin promoción"})
    return evaluar


def error_por(evaluar: pd.DataFrame, por: list[str],
              modelos: list[str] | None = None) -> pd.DataFrame:
    """WAPE, sesgo y filas de cada modelo por los grupos de las columnas `por` (lista vacía = total).

    modelos: columnas de predicción a evaluar (por defecto, las de baselines.MODELOS).
    """
    modelos = modelos or list(baselines.MODELOS)
    grupos = evaluar.groupby(por, observed=True) if por else [("Total", evaluar)]
    filas = []
    for clave, sub in grupos:
        clave = clave if isinstance(clave, tuple) else (clave,)
        for modelo in modelos:
            r = metrics.evaluar(sub["unit_sales"], sub[modelo])
            filas.append({**dict(zip(por or ["grupo"], clave)), "modelo": modelo,
                          "wape": r["wape"], "sesgo": r["sesgo"], "filas": r["filas"]})
    return pd.DataFrame(filas)


def main_error(bloque: str = "validacion"):
    """Error de los cuatro modelos en días con y sin promoción (validación o test)."""
    evaluar = predicciones(bloque)
    total = error_por(evaluar, [])
    promo = error_por(evaluar, ["promocion"])
    familia = error_por(evaluar, ["family", "promocion"])
    pd.concat([total, promo, familia]).round(4).to_csv(   # 4 decimales: un solo redondeo, al presentar
        config.TABLES_DIR / f"promo_error_{bloque}.csv", index=False)

    modelos = list(baselines.MODELOS)
    print(f"{bloque.capitalize()}: WAPE y sesgo (%) en total y según haya promoción:")
    tabla = pd.concat([total.assign(promocion="Total"), promo])
    print(tabla.pivot(index="promocion", columns="modelo", values=["wape", "sesgo"])
               .reindex(columns=modelos, level=1).round(1).to_string(), "\n")

    # Por familia, solo días con promoción: los dos LightGBM
    con = familia[(familia["promocion"] == "con promoción")
                  & familia["modelo"].isin(["lightgbm", "lightgbm_sin_promo"])]
    filas_promo = con[con["modelo"] == "lightgbm"].set_index("family")["filas"]
    t = con.pivot(index="family", columns="modelo", values=["wape", "sesgo"]).round(1)
    t.columns = [f"{m}_{c}" for c, m in t.columns]
    t["perdida_wape"] = t["lightgbm_sin_promo_wape"] - t["lightgbm_wape"]
    t["filas_promo"] = filas_promo
    print("Días con promoción, por familia (LightGBM con y sin variables de promoción):")
    print(t.round(1).to_string())


# --- Parte 3: SHAP de onpromotion ---------------------------------------------
def efecto_shap(filas: pd.DataFrame, shap: pd.DataFrame) -> pd.DataFrame:
    """Contribución SHAP media de onpromotion por familia, con y sin promoción.

    factor = e^(SHAP medio con promoción − SHAP medio sin promoción): cuánto
    multiplica la promoción la previsión, con lo demás igual (escala log de Tweedie).
    """
    d = pd.DataFrame({"family": filas["family"].astype(str), "onpromotion": filas["onpromotion"],
                      "shap": shap["onpromotion"]})
    d = pd.concat([d, d.assign(family="Total")])          # fila Total con todas las familias
    t = d.groupby(["family", "onpromotion"])["shap"].agg(["mean", "size"]).unstack("onpromotion")
    t.columns = [f"{'shap' if est == 'mean' else 'filas'}_{'con' if p == 1 else 'sin'}"
                 for est, p in t.columns]
    t["factor"] = np.exp(t["shap_con"] - t["shap_sin"])
    t["incremento_pct"] = 100 * (t["factor"] - 1)
    return t[["filas_con", "shap_con", "shap_sin", "factor", "incremento_pct"]]


def figura_shap_promo(filas: pd.DataFrame, shap: pd.DataFrame) -> plt.Figure:
    """Distribución de la contribución SHAP de onpromotion en los días con promoción, por familia."""
    con = filas["onpromotion"] == 1
    familias = sorted(filas.loc[con, "family"].astype(str).unique())
    datos = [shap.loc[con & (filas["family"].astype(str) == f), "onpromotion"] for f in familias]

    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.boxplot(datos, orientation="horizontal", showfliers=False, widths=0.5,
               medianprops={"color": plots.COLORES[1]})
    ax.set_yticks(range(1, len(familias) + 1), labels=familias)
    ax.axvline(0, color=plots.TEXTO, linewidth=0.8)
    ax.set_xlabel("Contribución SHAP de onpromotion en días con promoción\n(escala logarítmica del modelo)")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def main_shap():
    """SHAP de onpromotion por familia sobre la muestra de validación."""
    plots.aplicar_estilo()
    filas, shap = analysis.valores_shap()
    t = efecto_shap(filas, shap)
    t.round(3).to_csv(config.TABLES_DIR / "promo_shap.csv")
    print(f"Muestra SHAP: {len(filas):,} filas de validación\n")
    print("Efecto de onpromotion según SHAP (factor = multiplicador de la previsión):")
    print(t.round(3).to_string(), "\n")

    fig = figura_shap_promo(filas, shap)
    plots.guardar(fig, "fig15_shap_onpromotion")
    plt.close(fig)


# --- Paso 0: comprobación de fuga en las ventanas de promoción -----------------
VENTANAS_PROMO = ["promo_14d", "promo_28d", "dias_desde_promo"]
VENTANAS_PROMO_R = [f"{v}_r" for v in VENTANAS_PROMO]


def promo_desplazada(desplazamiento: int = config.HORIZONTE) -> pd.DataFrame:
    """Ventanas de promoción que solo usan marcas de d − desplazamiento o anteriores.

    Se calculan sobre la rejilla completa (desde 2016), igual que
    features.variables_promocion pero desplazadas, como las variables de ventas:
    - promo_{v}d_r: días en promoción en los v días que terminan en d − desplazamiento.
    - dias_desde_promo_r: días desde la última promoción con fecha ≤ d − desplazamiento.
    """
    g = pd.read_parquet(config.PROCESSED_DIR / "grid.parquet",
                        columns=CLAVES_SERIE + ["date", "onpromotion"])
    g = g.sort_values(CLAVES_SERIE + ["date"]).reset_index(drop=True)
    features.comprobar_continuidad(g)
    claves = [g[c] for c in CLAVES_SERIE]
    p = g["onpromotion"].astype("int32")

    # Promociones acumuladas por serie hasta cada día (incluido)
    acum = p.groupby(claves).cumsum()
    hasta_d = acum.groupby(claves).shift(desplazamiento, fill_value=0)           # hasta d − despl.
    for v in (14, 28):
        hasta_antes = acum.groupby(claves).shift(desplazamiento + v, fill_value=0)
        g[f"promo_{v}d_r"] = (hasta_d - hasta_antes).astype("int8")

    # Última fecha con promoción hasta d (ffill) y, desplazada, hasta d − despl.
    ultima = g["date"].where(p == 1).groupby(claves).ffill()
    ultima = ultima.groupby(claves).shift(desplazamiento)
    g["dias_desde_promo_r"] = (g["date"] - ultima).dt.days.astype("float32")

    g["store_nbr"] = g["store_nbr"].astype("int16")
    g["date"] = g["date"].astype("datetime64[ns]")
    return g.drop(columns="onpromotion")


def preparar_r() -> tuple[pd.DataFrame, list[str]]:
    """Datos con las ventanas «r» añadidas y lista de variables de la variante «r».

    Variables: las 38 originales sin las 3 ventanas de promoción + sus 3 versiones «r»
    (onpromotion del día objetivo se mantiene).
    """
    datos, variables = train.preparar()
    datos["store_entero"] = datos["store_nbr"].astype("int16")   # clave entera para unir
    datos["date"] = datos["date"].astype("datetime64[ns]")
    r = promo_desplazada().rename(columns={"store_nbr": "store_entero"})
    datos = datos.merge(r, on=["store_entero", "item_nbr", "date"], how="left")
    datos = datos.drop(columns="store_entero")
    assert datos["promo_14d_r"].notna().all(), "Filas sin ventanas «r» tras la unión"

    variables_r = [v for v in variables if v not in VENTANAS_PROMO] + VENTANAS_PROMO_R
    return datos, variables_r


def main_fuga():
    """Entrena la variante «r» y la compara con el modelo actual y sin promoción (validación).

    Experimento ejecutado una vez (26/11) con las ventanas de promoción originales.
    Tras regenerar features.parquet con las ventanas desplazadas ya no tiene sentido
    repetirlo: queda como registro del experimento.
    """
    parametros, optuna_res = train.parametros_optuna("tweedie")
    datos, variables_r = preparar_r()
    print(f"Variables variante «r»: {len(variables_r)}\n")
    train.crear_modelos(datos, variables_r, "lgbm_promo_r", "tweedie", parametros,
                        extra={"hiperparametros_optuna": optuna_res["hiperparametros"]})

    # Predicciones de validación de los cuatro modelos + la variante «r» (mismo orden de filas)
    evaluar = baselines.predicciones(datos, "validacion")
    booster, objetivo = train.cargar("lgbm_promo_r_ajustado")
    val = datos[datos["particion"] == "validacion"]
    evaluar["lightgbm_promo_r"] = train.predecir(booster, val, objetivo)
    evaluar["promocion"] = evaluar["onpromotion"].map({1: "con promoción", 0: "sin promoción"})

    modelos = ["lightgbm", "lightgbm_promo_r", "lightgbm_sin_promo"]
    total = error_por(evaluar, [], modelos)
    por_promo = error_por(evaluar, ["promocion"], modelos)
    por_tipo = error_por(evaluar[evaluar["onpromotion"] == 1], ["tipo_demanda"], modelos)
    pd.concat([total, por_promo, por_tipo]).round(2).to_csv(
        config.TABLES_DIR / "promo_fuga_validacion.csv", index=False)

    print("Validación: WAPE y sesgo (%) — actual, variante «r» y sin promoción:")
    tabla = pd.concat([total.assign(promocion="Total"), por_promo])
    print(tabla.pivot(index="promocion", columns="modelo", values=["wape", "sesgo"])
               .reindex(columns=modelos, level=1).round(1).to_string(), "\n")
    print("Días con promoción, por tipo de demanda (WAPE y sesgo, %):")
    print(por_tipo.pivot(index="tipo_demanda", columns="modelo", values=["wape", "sesgo"])
                  .reindex(columns=modelos, level=1).round(1).to_string())


# --- Paso 2: variables de efecto histórico de la promoción ----------------------
def evaluar_modelos(datos: pd.DataFrame, modelos: dict[str, str],
                    bloque: str = "validacion") -> pd.DataFrame:
    """Filas del bloque con la predicción de cada modelo, tipo de demanda y promoción.

    modelos: nombre de la columna → nombre del modelo guardado en models/.
    """
    evaluar = datos[datos["particion"] == bloque].copy()
    for columna, nombre in modelos.items():
        booster, objetivo = train.cargar(nombre)
        evaluar[columna] = train.predecir(booster, evaluar, objetivo)
    evaluar["store_nbr"] = evaluar["store_nbr"].astype("int16")
    evaluar = evaluar.merge(baselines.tipo_demanda(bloque), on=CLAVES_SERIE, how="left")
    evaluar["tipo_demanda"] = evaluar["tipo_demanda"].fillna("Sin clasificar")
    evaluar["promocion"] = evaluar["onpromotion"].map({1: "con promoción", 0: "sin promoción"})
    return evaluar


def imprimir_comparacion(evaluar: pd.DataFrame, modelos: list[str], archivo: str) -> None:
    """WAPE y sesgo: total, según promoción, por tipo de demanda (días con promoción) y por familia."""
    total = error_por(evaluar, [], modelos)
    por_promo = error_por(evaluar, ["promocion"], modelos)
    por_tipo = error_por(evaluar[evaluar["onpromotion"] == 1], ["tipo_demanda"], modelos)
    por_familia = error_por(evaluar, ["family"], modelos)
    pd.concat([total, por_promo, por_tipo, por_familia]).round(2).to_csv(
        config.TABLES_DIR / archivo, index=False)

    def tabla(t, indice):
        return (t.pivot(index=indice, columns="modelo", values=["wape", "sesgo"])
                 .reindex(columns=modelos, level=1).round(1).to_string())

    print("WAPE y sesgo (%): total y según promoción")
    print(tabla(pd.concat([total.assign(promocion="Total"), por_promo]), "promocion"), "\n")
    print("Días con promoción, por tipo de demanda:")
    print(tabla(por_tipo, "tipo_demanda"), "\n")
    print("Por familia (todos los días):")
    print(tabla(por_familia, "family"), "\n")


def main_variables():
    """Modelos con las ventanas de promoción desplazadas, sin y con el efecto histórico.

    - lgbm_r: 38 variables (sin efecto_promo_*). Debe reproducir lgbm_promo_r (WAPE 39,8):
      comprueba que features.parquet se ha regenerado bien.
    - lgbm_promo2: 40 variables (con efecto_promo_serie y efecto_promo_tf).
    Mismos hiperparámetros de Optuna; se comparan en validación con lgbm_sin_promo.
    Resultado (26/11): el efecto histórico no mejora (39,7 frente a 39,6) → descartado;
    las dos variables siguen en features.parquet, pero fuera del modelo (NO_VARIABLES).
    """
    parametros, optuna_res = train.parametros_optuna("tweedie")
    datos, variables = train.preparar()                       # 38 variables del modelo
    variables_promo2 = variables + features.VARIABLES_EFECTO  # + efecto histórico (descartado)
    extra = {"hiperparametros_optuna": optuna_res["hiperparametros"]}

    train.crear_modelos(datos, variables, "lgbm_r", "tweedie", parametros, extra=extra)
    train.crear_modelos(datos, variables_promo2, "lgbm_promo2", "tweedie", parametros, extra=extra)

    modelos = {"lgbm_r": "lgbm_r_ajustado", "lgbm_promo2": "lgbm_promo2_ajustado",
               "sin_promo": "lgbm_sin_promo_ajustado"}
    evaluar = evaluar_modelos(datos, modelos, "validacion")
    print("Validación: ventanas desplazadas (lgbm_r), + efecto histórico (lgbm_promo2), sin promoción\n")
    imprimir_comparacion(evaluar, list(modelos), "promo_variables_validacion.csv")

    imp = train.importancia(train.cargar("lgbm_promo2_ajustado")[0])
    imp["puesto"] = imp.index + 1
    print("Puesto por ganancia de las variables de promoción en lgbm_promo2:")
    print(imp[imp["variable"].isin(VARIABLES_PROMO)].round(2).to_string(index=False))


# --- Paso 5: contrafactual promocional -----------------------------------------
def contrafactual(bloque: str = "test", dias: int = 7) -> pd.DataFrame:
    """Previsión con y sin promoción en las filas promocionadas del bloque.

    Usa el sistema definitivo: días 1–dias con lgbm_d7 (features_d<dias>), resto con lgbm.
    Solo se cambia onpromotion del día: las ventanas de promoción miran 16 (o dias)
    días atrás y no dependen de la promoción de ese día.
    """
    sufijo = "ajustado" if bloque == "validacion" else "final"
    datos, _ = train.preparar()
    datos_d = features.cargar_features(dias)
    horizonte = (datos["date"] - split.origen(bloque)).dt.days
    promocionadas = (datos["particion"] == bloque) & (datos["onpromotion"] == 1)

    partes = []
    for base, fuente, tramo in (("lgbm_d7", datos_d, horizonte <= dias),
                                ("lgbm", datos, horizonte > dias)):
        filas = datos.index[promocionadas & tramo]
        assert (datos.loc[filas, "item_nbr"].to_numpy()
                == fuente.loc[filas, "item_nbr"].to_numpy()).all(), "Parquets no alineados"
        booster, objetivo = train.cargar(f"{base}_{sufijo}")
        x_con = fuente.loc[filas]
        x_sin = x_con.assign(onpromotion=np.int8(0))
        partes.append(pd.DataFrame({
            "pred_con": train.predecir(booster, x_con, objetivo),
            "pred_sin": train.predecir(booster, x_sin, objetivo)}, index=filas))
    pred = pd.concat(partes)

    resultado = datos.loc[pred.index, CLAVES_SERIE + ["date", "family", "unit_sales"]].join(pred)
    resultado["store_nbr"] = resultado["store_nbr"].astype("int16")
    resultado = resultado.merge(baselines.tipo_demanda(bloque), on=CLAVES_SERIE, how="left")
    resultado["tipo_demanda"] = resultado["tipo_demanda"].fillna("Sin clasificar")
    return resultado


def resumen_contrafactual(resultado: pd.DataFrame, por: list[str]) -> pd.DataFrame:
    """Suma de venta real, previsión con y sin promoción e incremento (%) por grupo."""
    t = resultado.groupby(por, observed=True).agg(
        filas=("pred_con", "size"), venta_real=("unit_sales", "sum"),
        prevision_con=("pred_con", "sum"), prevision_sin=("pred_sin", "sum"))
    t["incremento_pct"] = 100 * (t["prevision_con"] / t["prevision_sin"] - 1)
    t["unidades_incrementales"] = t["prevision_con"] - t["prevision_sin"]
    t["pct_venta_por_promo"] = 100 * t["unidades_incrementales"] / t["prevision_con"]
    return t


def main_contrafactual(bloque: str = "test"):
    """Incremento estimado por la promoción: total, por familia y por tipo de demanda."""
    resultado = contrafactual(bloque)
    resultado["total"] = "Total"
    familia = pd.concat([resumen_contrafactual(resultado, ["total"]),
                         resumen_contrafactual(resultado, ["family"])])
    tipo = resumen_contrafactual(resultado, ["tipo_demanda"])
    suaves = resultado[resultado["tipo_demanda"] == "Suave"]
    familia_suave = pd.concat([resumen_contrafactual(suaves, ["total"]),
                               resumen_contrafactual(suaves, ["family"])])
    pd.concat({"familia": familia, "tipo_demanda": tipo, "familia_suaves": familia_suave}
              ).round(2).to_csv(config.TABLES_DIR / f"promo_contrafactual_{bloque}.csv")

    print(f"{bloque.capitalize()}: {len(resultado):,} filas con promoción\n")
    print("Incremento estimado por la promoción, por familia (todas las series):")
    print(familia.round(1).to_string(), "\n")
    print("Por tipo de demanda:")
    print(tipo.round(1).to_string(), "\n")
    print("Por familia, solo series suaves (estimación más limpia: el artefacto apenas actúa):")
    print(familia_suave.round(1).to_string())


# --- Incremento promocional (antes en el notebook 07) ---------------------------
def incremento_no_anticipado(bloque: str) -> pd.DataFrame:
    """Días con promoción: venta real / previsión del sistema sin promoción − 1 (%).

    Versión sin corregir por nivel (histórica): se conserva para la trazabilidad.
    """
    t = pd.read_csv(config.TABLES_DIR / f"promo_error_{bloque}.csv")
    t = t[t["promocion"].eq("con promoción") & t["modelo"].isin(["lightgbm", "lightgbm_sin_promo"])]
    t["family"] = t["family"].fillna("Total")
    s = t.pivot(index="family", columns="modelo", values="sesgo")
    s["incremento_no_anticipado"] = 100 * (100 / (100 + s["lightgbm_sin_promo"]) - 1)
    return s.round(1)


def incremento_ajustado(bloque: str) -> pd.DataFrame:
    """Incremento no anticipado (%) corregido por el nivel del periodo (cifra de la memoria).

    (1 + sesgo sin promoción) / (1 + sesgo con promoción) − 1, ambos del sistema
    que no conoce las promociones: el cambio de nivel afecta a los dos y se cancela.
    """
    t = pd.read_csv(config.TABLES_DIR / f"promo_error_{bloque}.csv")
    t = t[t["modelo"].eq("lightgbm_sin_promo") & t["promocion"].notna()]
    t["family"] = t["family"].fillna("Total")
    s = t.pivot(index="family", columns="promocion", values="sesgo")
    s["incremento_ajustado"] = 100 * ((100 + s["sin promoción"]) / (100 + s["con promoción"]) - 1)
    return s.round(1)


def main_incremento():
    """Tablas de incremento promocional (validación y test) a partir de promo_error_<bloque>.csv."""
    for nombre, funcion in (("incremento_promocional", incremento_no_anticipado),
                            ("incremento_promocional_ajustado", incremento_ajustado)):
        tabla = pd.concat({"validacion": funcion("validacion"), "test": funcion("test")}, axis=1)
        tabla.to_csv(config.TABLES_DIR / f"{nombre}.csv")
        print(f"Guardada: {nombre}.csv")
    print(tabla.to_string())


if __name__ == "__main__":
    opcion = sys.argv[1] if len(sys.argv) > 1 else ""
    if opcion == "entrenar":
        main_entrenar()
    elif opcion in ("validacion", "test"):
        main_error(opcion)
    elif opcion == "shap":
        main_shap()
    elif opcion == "fuga":
        main_fuga()
    elif opcion == "variables":
        main_variables()
    elif opcion == "incremento":
        main_incremento()
    elif opcion == "contrafactual":
        main_contrafactual(sys.argv[2] if len(sys.argv) > 2 else "test")
    else:
        print("Uso: python -m src.promo entrenar | validacion | test | shap | fuga | variables"
              " | contrafactual [validacion|test] | incremento")