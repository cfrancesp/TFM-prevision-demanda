"""Análisis de errores del modelo candidato (lgbm_ajustado) frente a las referencias.

Se hace en validación; el test no se toca hasta el Día 12.
- Error a nivel de decisión: WAPE de la demanda acumulada por serie en
  ventanas de 1, 2 (plazo de reposición), 7 y 16 días.
- Diagnóstico por familia y tipo de demanda (FROZEN y PREPARED).
- Figuras: WAPE por día del horizonte y WAPE según los días acumulados.
- Interpretabilidad: valores SHAP de LightGBM (pred_contrib=True) sobre una
  muestra de validación; importancia media y dependencia de y_dsem_8s.

Salidas: reports/tables/error_acumulado.csv, diagnostico_familia.csv,
shap_importancia.csv; reports/figures/fig11_error_horizonte.pdf,
fig12_error_acumulado.pdf, fig13_shap_importancia.pdf, fig14_shap_y_dsem_8s.pdf.

Uso:  python -m src.analysis         → errores en validación (tablas y figuras 11–12)
      python -m src.analysis test    → errores en test (tablas y figuras 16–17)
      python -m src.analysis shap    → SHAP (tabla y figuras 13–14)
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import baselines, config, metrics, plots, split, train
from src.features import CLAVES_SERIE, cargar_features

MODELOS = list(baselines.MODELOS)          # columnas de predicción: naive, media móvil, lightgbm
NOMBRES = {"naive_estacional": "Naive estacional", "media_movil_28": "Media móvil 28 días",
           "estadistico": "ETS",
           "lightgbm": "LightGBM", "lightgbm_sin_promo": "LightGBM sin promoción"}
AGREGACIONES = (1, 2, 7, 16)               # días acumulados por serie
DIAS_SEMANA = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]
MUESTRA_SHAP = 100_000                     # filas de validación para SHAP


def cargar_predicciones(bloque: str = "validacion") -> pd.DataFrame:
    """Filas del bloque con la venta real, la predicción de cada modelo y los segmentos."""
    datos = cargar_features()
    datos["particion"] = split.particionar(datos)
    return baselines.predicciones(datos, bloque)


# --- Error a nivel de decisión -------------------------------------------------
def acumular(evaluar: pd.DataFrame, dias: int) -> pd.DataFrame:
    """Suma la venta real y las predicciones de cada serie en ventanas de `dias` días.

    Las ventanas son consecutivas desde el primer día del horizonte (1–2, 3–4…;
    1–7, 8–14…). Solo se usan ventanas completas: con 7 días, los días 15–16 quedan fuera.
    """
    ventana = (evaluar["horizonte"] - 1) // dias
    completas = ventana < config.HORIZONTE // dias
    columnas = ["unit_sales"] + MODELOS
    return (evaluar.loc[completas].assign(ventana=ventana[completas])
                   .groupby(CLAVES_SERIE + ["family", "ventana"], observed=True)[columnas]
                   .sum().reset_index())


def error_acumulado(evaluar: pd.DataFrame, por: str | None = None) -> pd.DataFrame:
    """WAPE y sesgo de cada modelo para cada nº de días acumulados (total o por segmento)."""
    partes = []
    for dias in AGREGACIONES:
        acumulado = acumular(evaluar, dias)
        for modelo in MODELOS:
            t = metrics.evaluar_por(acumulado, por, pred=modelo)[["wape", "sesgo"]]
            t.index.name = "grupo"
            t = t.reset_index()
            t.insert(0, "modelo", modelo)
            t.insert(0, "dias", dias)
            partes.append(t)
    return pd.concat(partes, ignore_index=True)


# --- Diagnóstico por familia y tipo de demanda ----------------------------------
def diagnostico_familia(evaluar: pd.DataFrame, modelo: str = "lightgbm") -> pd.DataFrame:
    """Por familia y tipo de demanda: filas, % del volumen de la familia, % de días sin venta y WAPE."""
    d = evaluar.assign(error_abs=(evaluar[modelo] - evaluar["unit_sales"]).abs(),
                       sin_venta=evaluar["unit_sales"] == 0)
    tabla = d.groupby(["family", "tipo_demanda"], observed=True).agg(
        filas=("unit_sales", "size"), volumen=("unit_sales", "sum"),
        error_abs=("error_abs", "sum"), sin_venta=("sin_venta", "mean"))
    total_familia = tabla.groupby(level="family", observed=True)["volumen"].transform("sum")
    tabla["pct_volumen"] = 100 * tabla["volumen"] / total_familia
    tabla["pct_sin_venta"] = 100 * tabla["sin_venta"]
    tabla["wape"] = 100 * tabla["error_abs"] / tabla["volumen"]
    return tabla[["filas", "pct_volumen", "pct_sin_venta", "wape"]].round(1)


# --- Figuras -------------------------------------------------------------------
def figura_horizonte(evaluar: pd.DataFrame, bloque: str = "validacion") -> plt.Figure:
    """WAPE por día del horizonte (1–16) de cada modelo; el eje x indica también el día de la semana."""
    t = pd.concat({m: metrics.evaluar_por(evaluar, "horizonte", pred=m)["wape"]
                   for m in MODELOS}, axis=1)
    fechas = split.origen(bloque) + pd.to_timedelta(t.index, unit="D")
    etiquetas = [f"{h}\n{DIAS_SEMANA[d]}" for h, d in zip(t.index, fechas.day_of_week)]

    fig, ax = plt.subplots()
    for m in MODELOS:
        ax.plot(t.index, t[m], marker="o", markersize=3, label=NOMBRES[m], **plots.estilo_modelo(m))
    ax.set_xticks(t.index, labels=etiquetas, fontsize=8)
    ax.set_xlabel("Día del horizonte")
    ax.set_ylabel("WAPE (%)")
    ax.legend(frameon=False, ncols=len(MODELOS), loc="upper center", bbox_to_anchor=(0.5, 1.15),
              fontsize=8)
    fig.tight_layout()
    return fig


def figura_acumulado(total: pd.DataFrame) -> plt.Figure:
    """Barras de WAPE de cada modelo según el nº de días acumulados por serie."""
    t = total.pivot(index="dias", columns="modelo", values="wape")[MODELOS]
    x = np.arange(len(t))
    ancho = 0.8 / len(MODELOS)                     # las barras de un grupo ocupan el 80 %

    fig, ax = plt.subplots()
    for k, m in enumerate(MODELOS):
        desplazamiento = (k - (len(MODELOS) - 1) / 2) * ancho   # centra el grupo en x
        barras = ax.bar(x + desplazamiento, t[m], ancho, label=NOMBRES[m])
        ax.bar_label(barras, fmt="%.0f", fontsize=7, color=plots.TEXTO)
    ax.set_xticks(x, labels=[f"{d} día" if d == 1 else f"{d} días" for d in t.index])
    ax.set_xlabel("Demanda acumulada por serie")
    ax.set_ylabel("WAPE (%)")
    ax.legend(frameon=False, ncols=len(MODELOS), loc="upper center", bbox_to_anchor=(0.5, 1.15),
              fontsize=8)
    fig.tight_layout()
    return fig


# --- Interpretabilidad (SHAP) ----------------------------------------------------
def valores_shap(nombre: str = "lgbm_ajustado", bloque: str = "validacion",
                 n: int = MUESTRA_SHAP, recalcular: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Valores SHAP de una muestra del bloque, calculados por el propio LightGBM.

    Devuelve (filas de la muestra, tabla SHAP con una columna por variable).
    Los valores están en la escala interna del modelo: con Tweedie, logaritmo
    de la venta prevista. Un SHAP de +0,2 multiplica la previsión por e^0,2 ≈ 1,22.
    Se guardan en data/processed/shap_<nombre>_<bloque>.parquet y se reutilizan
    (el cálculo con 100 000 filas tarda ~15 min) salvo que el modelo sea más
    reciente que el archivo o se pida recalcular.
    """
    datos, _ = train.preparar()
    ruta = config.PROCESSED_DIR / f"shap_{nombre}_{bloque}.parquet"
    modelo = config.MODELS_DIR / f"{nombre}.txt"
    if ruta.exists() and not recalcular and ruta.stat().st_mtime > modelo.stat().st_mtime:
        shap = pd.read_parquet(ruta)
        return datos.loc[shap.index], shap

    booster, _ = train.cargar(nombre)
    variables = booster.feature_name()
    filas = datos[datos["particion"] == bloque].sample(n=n, random_state=config.SEED)

    contrib = booster.predict(filas[variables], pred_contrib=True)
    # Última columna = valor base (previsión media); el resto, una por variable
    shap = pd.DataFrame(contrib[:, :-1], columns=variables, index=filas.index)

    # Comprobación: base + suma de contribuciones = previsión del modelo (escala interna)
    bruta = booster.predict(filas[variables], raw_score=True)
    assert np.allclose(contrib.sum(axis=1), bruta, atol=1e-4), "SHAP no suma la previsión"
    shap.to_parquet(ruta)                          # el índice identifica las filas
    return filas, shap


def importancia_shap(shap: pd.DataFrame, nombre: str = "lgbm_ajustado") -> pd.DataFrame:
    """Importancia media |SHAP| (en % del total) junto a la importancia por ganancia."""
    media = shap.abs().mean()
    tabla = pd.DataFrame({"variable": media.index, "shap_medio": media.to_numpy()})
    tabla["shap_pct"] = 100 * tabla["shap_medio"] / tabla["shap_medio"].sum()
    ganancia = train.importancia(train.cargar(nombre)[0])[["variable", "ganancia_pct"]]
    tabla = tabla.merge(ganancia, on="variable")
    tabla["puesto_shap"] = tabla["shap_pct"].rank(ascending=False).astype(int)
    tabla["puesto_ganancia"] = tabla["ganancia_pct"].rank(ascending=False).astype(int)
    return tabla.sort_values("shap_pct", ascending=False, ignore_index=True)


def figura_shap_importancia(tabla: pd.DataFrame, n: int = 15) -> plt.Figure:
    """Barras horizontales con las n variables de mayor |SHAP| medio."""
    t = tabla.head(n).iloc[::-1]                   # al revés: la más importante arriba
    fig, ax = plt.subplots(figsize=(8, 4.5))
    barras = ax.barh(t["variable"], t["shap_pct"], color=plots.COLORES[2], height=0.6)
    ax.bar_label(barras, fmt=plots.fmt(1), fontsize=7, color=plots.TEXTO, padding=2)
    ax.set_xlabel("Importancia media |SHAP| (% del total)")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def figura_shap_dependencia(filas: pd.DataFrame, shap: pd.DataFrame,
                            variable: str = "y_dsem_8s") -> plt.Figure:
    """Dependencia SHAP: valor de la variable (en unidades) frente a su contribución."""
    x = np.expm1(filas[variable])                  # de log1p a unidades, para leerlo mejor
    fig, ax = plt.subplots()
    ax.scatter(x, shap[variable], s=2, alpha=0.15, color=plots.COLORES[0], rasterized=True)
    ax.axhline(0, color=plots.TEXTO, linewidth=0.8)
    ax.set_xscale("symlog", linthresh=1)           # lineal hasta 1 y logarítmico después
    ax.set_xlim(left=0)                            # sin tramo negativo (no hay ventas < 0)
    ax.set_xlabel(f"{variable} (unidades, escala logarítmica)")
    ax.set_ylabel("Contribución SHAP")
    fig.tight_layout()
    return fig


def main_shap():
    """Valores SHAP del modelo candidato en una muestra de validación."""
    plots.aplicar_estilo()
    filas, shap = valores_shap()
    print(f"Muestra SHAP: {len(filas):,} filas de validación (suma comprobada)\n")

    tabla = importancia_shap(shap)
    tabla.round(3).to_csv(config.TABLES_DIR / "shap_importancia.csv", index=False)
    print("Importancia: |SHAP| medio frente a ganancia (%):")
    print(tabla.head(20).round(2).to_string(), "\n")

    fig = figura_shap_importancia(tabla)
    plots.guardar(fig, "fig13_shap_importancia")
    plt.close(fig)
    fig = figura_shap_dependencia(filas, shap)
    plots.guardar(fig, "fig14_shap_y_dsem_8s")
    plt.close(fig)


def main(bloque: str = "validacion"):
    """Análisis de errores en un bloque: tablas y figuras.

    Validación conserva los nombres originales (fig11, fig12); test añade el
    sufijo _test (fig16, fig17).
    """
    plots.aplicar_estilo()
    sufijo = "" if bloque == "validacion" else f"_{bloque}"
    figuras = (("fig11", "fig12") if bloque == "validacion" else ("fig16", "fig17"))
    evaluar = cargar_predicciones(bloque)
    print(f"Bloque: {bloque} | filas: {len(evaluar):,}\n")

    # 1. Error a nivel de decisión
    total = error_acumulado(evaluar)
    familia = error_acumulado(evaluar, "family")
    pd.concat([total, familia]).round(4).to_csv(   # 4 decimales: un solo redondeo, al presentar
        config.TABLES_DIR / f"error_acumulado{sufijo}.csv", index=False)

    print("WAPE (%) según los días acumulados por serie:")
    print(total.pivot(index="dias", columns="modelo", values="wape")[MODELOS]
               .round(1).to_string(), "\n")
    print("Sesgo (%) según los días acumulados por serie:")
    print(total.pivot(index="dias", columns="modelo", values="sesgo")[MODELOS]
               .round(1).to_string(), "\n")
    print("WAPE (%) por familia con 2 y 7 días acumulados:")
    print(familia[familia["dias"].isin([2, 7])]
          .pivot_table(index="grupo", columns=["dias", "modelo"], values="wape")
          .round(1).to_string(), "\n")

    # 2. Diagnóstico por familia y tipo de demanda
    diag = diagnostico_familia(evaluar)
    diag.to_csv(config.TABLES_DIR / f"diagnostico_familia{sufijo}.csv")
    print("Diagnóstico LightGBM (FROZEN y PREPARED):")
    print(diag.loc[["FROZEN FOODS", "PREPARED FOODS"]].to_string(), "\n")

    # 3. Figuras
    fig = figura_horizonte(evaluar, bloque)
    plots.guardar(fig, f"{figuras[0]}_error_horizonte{sufijo}")
    plt.close(fig)
    fig = figura_acumulado(total)
    plots.guardar(fig, f"{figuras[1]}_error_acumulado{sufijo}")
    plt.close(fig)


if __name__ == "__main__":
    # sys.argv[1]: "shap" → interpretabilidad; "test" → errores en test; nada → errores en validación
    opcion = sys.argv[1] if len(sys.argv) > 1 else "validacion"
    if opcion == "shap":
        main_shap()
    else:
        main(opcion)