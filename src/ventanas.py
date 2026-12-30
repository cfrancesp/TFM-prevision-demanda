"""Evaluación en ventanas temporales adicionales (origen móvil).

Comprueba si la ventaja de LightGBM se mantiene en periodos distintos del conjunto
de prueba. Se evalúan los tres bloques de 16 días anteriores a la validación:

    1: 29/06–14/07/2017    2: 13/06–28/06/2017    3: 28/05–12/06/2017

En cada ventana, todos los modelos usan solo ventas hasta el origen (el día
anterior al inicio):
- naive estacional, media móvil de 28 días y ETS, como en baselines y estadistico;
- LightGBM combinado (días 1–7 con desplazamiento 7, días 8–16 con 16), entrenado
  de nuevo con los datos hasta el origen. Los hiperparámetros no se vuelven a
  ajustar, y las iteraciones son las del modelo ajustado, escaladas por el número
  de filas de entrenamiento (la misma regla que el modelo final). Nada se decide
  mirando la ventana evaluada.

Límite: los hiperparámetros se eligieron con la validación (15/07–30/07), que es
posterior a estas ventanas. Es una prueba de estabilidad, no una nueva prueba final.
Los modelos de models/ y los resultados del conjunto de prueba no se modifican.

Salidas: data/processed/pred_ventana_<n>.parquet (si existe, no se recalcula),
reports/tables/ventanas_resultados.csv, ventanas_resumen.csv y latex/ventanas.tex.

Uso:  python -m src.ventanas comprobar   (naive y media móvil frente al conjunto de prueba)
      python -m src.ventanas 1           (solo la ventana 1; también 2 o 3)
      python -m src.ventanas             (las que falten y el resumen)
"""

import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, Naive

from src import config, features, metrics, tablas_latex, train
from src.estadistico import HISTORIA_DIAS
from src.features import CATEGORICAS, CLAVES_SERIE, cargar_features, columnas_modelo

DIA = pd.Timedelta(days=1)
# Nº de ventana → origen (último día con ventas conocidas)
ORIGENES = {1: pd.Timestamp("2017-06-28"), 2: pd.Timestamp("2017-06-12"),
            3: pd.Timestamp("2017-05-27")}
ORIGEN_PRUEBA = pd.Timestamp("2017-07-30")
DIAS_RECIENTES = 7
MODELOS = ["naive_estacional", "media_movil_28", "estadistico", "lightgbm"]


# --- Filas que se evalúan --------------------------------------------------------
def filas_ventana(datos: pd.DataFrame, origen: pd.Timestamp) -> pd.DataFrame:
    """Filas de los 16 días siguientes al origen, sin series que aún no existían en él."""
    primera = datos.groupby(CLAVES_SERIE, observed=True)["date"].transform("min")
    dentro = datos["date"].between(origen + DIA, origen + config.HORIZONTE * DIA)
    columnas = CLAVES_SERIE + ["date", "family", "onpromotion", "unit_sales"]
    ev = datos.loc[dentro & (primera <= origen), columnas].copy()
    ev["horizonte"] = (ev["date"] - origen).dt.days
    return ev


# --- Referencias -----------------------------------------------------------------
def naive_estacional(datos: pd.DataFrame, ev: pd.DataFrame, origen: pd.Timestamp) -> np.ndarray:
    """Venta del mismo día de la semana en la última semana conocida."""
    k = 7 * np.ceil(ev["horizonte"] / 7).astype(int)
    objetivo = ev[CLAVES_SERIE].assign(fecha_ref=ev["date"] - pd.to_timedelta(k, unit="D"))
    historia = (datos.loc[datos["date"] <= origen, CLAVES_SERIE + ["date", "unit_sales"]]
                     .rename(columns={"date": "fecha_ref"}))
    unido = objetivo.merge(historia, on=CLAVES_SERIE + ["fecha_ref"], how="left")
    return unido["unit_sales"].fillna(0).to_numpy()


def media_movil(datos: pd.DataFrame, ev: pd.DataFrame, origen: pd.Timestamp) -> np.ndarray:
    """Venta media de los 28 días que terminan en el origen."""
    recientes = datos[datos["date"].between(origen - 27 * DIA, origen)]
    medias = (recientes.groupby(CLAVES_SERIE, observed=True)["unit_sales"].mean()
                       .rename("media").reset_index())
    return ev[CLAVES_SERIE].merge(medias, on=CLAVES_SERIE, how="left")["media"].fillna(0).to_numpy()


def historia_ets(origen: pd.Timestamp) -> pd.DataFrame:
    """52 semanas de ventas hasta el origen, con los cierres sustituidos (como estadistico.historia)."""
    g = pd.read_parquet(config.PROCESSED_DIR / "grid.parquet",
                        columns=CLAVES_SERIE + ["date", "unit_sales"])
    g["date"] = g["date"].astype("datetime64[ns]")
    g = (g[g["date"].between(origen - (HISTORIA_DIAS - 1) * DIA, origen)]
          .sort_values(CLAVES_SERIE + ["date"]).reset_index(drop=True))
    ventas = g["unit_sales"].where(~features.es_cierre(g))
    anterior = ventas.groupby([g[c] for c in CLAVES_SERIE]).shift(7)
    return pd.DataFrame({
        "unique_id": g["store_nbr"].astype(str) + "_" + g["item_nbr"].astype(str),
        "ds": g["date"],
        "y": ventas.fillna(anterior).fillna(0).astype("float64"),
    })


def ets(ev: pd.DataFrame, origen: pd.Timestamp) -> np.ndarray:
    """ETS con estacionalidad semanal, un modelo por serie."""
    sf = StatsForecast(models=[AutoETS(season_length=7, alias="ets")], freq="D", n_jobs=-1,
                       fallback_model=Naive())
    pred = sf.forecast(df=historia_ets(origen), h=config.HORIZONTE)
    if "unique_id" not in pred.columns:
        pred = pred.reset_index()
    pred["ds"] = pred["ds"].astype("datetime64[ns]")
    objetivo = pd.DataFrame({
        "unique_id": (ev["store_nbr"].astype(str) + "_" + ev["item_nbr"].astype(str)).to_numpy(),
        "ds": ev["date"].astype("datetime64[ns]").to_numpy()})
    unido = objetivo.merge(pred, on=["unique_id", "ds"], how="left")
    return unido["ets"].clip(lower=0).fillna(0).to_numpy()


# --- LightGBM --------------------------------------------------------------------
def entrenar_hasta(datos: pd.DataFrame, origen: pd.Timestamp, base: str) -> lgb.Booster:
    """Entrena con las filas hasta el origen y los hiperparámetros ya fijados.

    base: modelo ajustado del que se toma el nº de iteraciones (lgbm o lgbm_d7).
    """
    with open(config.MODELS_DIR / f"{base}_ajustado.json") as f:
        mejor = json.load(f)["mejor_iteracion"]
    parametros, _ = train.parametros_optuna("tweedie")
    objetivo = train.OBJETIVOS["tweedie"]

    filas = datos["date"] <= origen
    n_ajustado = (datos["date"] <= pd.Timestamp("2017-07-14")).sum()   # filas del modelo ajustado
    iteraciones = round(mejor * filas.sum() / n_ajustado)
    variables = columnas_modelo(datos)
    assert len(variables) == 38, f"Se esperaban 38 variables y hay {len(variables)}"

    inicio = time.time()
    d_ent = lgb.Dataset(datos.loc[filas, variables], label=datos.loc[filas, objetivo["columna"]],
                        categorical_feature=CATEGORICAS, free_raw_data=True)
    booster = lgb.train({**objetivo["parametros"], **parametros}, d_ent,
                        num_boost_round=iteraciones)
    print(f"  {base}: {filas.sum():,} filas, {iteraciones} iteraciones, "
          f"{(time.time() - inicio) / 60:.1f} min")
    return booster


def lightgbm(datos: pd.DataFrame, ev: pd.DataFrame, origen: pd.Timestamp) -> np.ndarray:
    """Sistema combinado: días 8–16 con desplazamiento 16; días 1–7 con desplazamiento 7."""
    pred = pd.Series(train.predecir(entrenar_hasta(datos, origen, "lgbm"),
                                    datos.loc[ev.index], "tweedie"), index=ev.index)
    datos_d7 = cargar_features(DIAS_RECIENTES)
    primeros = ev.index[ev["horizonte"] <= DIAS_RECIENTES]
    for col in ("item_nbr", "date"):              # las dos tablas deben tener las mismas filas
        assert (datos.loc[primeros, col].to_numpy() == datos_d7.loc[primeros, col].to_numpy()).all(), \
            f"features y features_d7 no están alineados ({col})"
    pred.loc[primeros] = train.predecir(entrenar_hasta(datos_d7, origen, "lgbm_d7"),
                                        datos_d7.loc[primeros], "tweedie")
    return pred.to_numpy()


# --- Una ventana completa --------------------------------------------------------
def ruta(n: int):
    return config.PROCESSED_DIR / f"pred_ventana_{n}.parquet"


def calcular(n: int, datos: pd.DataFrame) -> None:
    """Calcula y guarda las previsiones de los cuatro modelos en la ventana n."""
    origen = ORIGENES[n]
    print(f"\nVentana {n}: {(origen + DIA):%d/%m}–{(origen + config.HORIZONTE * DIA):%d/%m/%Y}")
    ev = filas_ventana(datos, origen)
    ev["naive_estacional"] = naive_estacional(datos, ev, origen)
    ev["media_movil_28"] = media_movil(datos, ev, origen)
    inicio = time.time()
    ev["estadistico"] = ets(ev, origen)
    print(f"  ets: {(time.time() - inicio) / 60:.1f} min")
    ev["lightgbm"] = lightgbm(datos, ev, origen)
    ev.to_parquet(ruta(n), index=False)

    t = pd.DataFrame({m: metrics.evaluar(ev["unit_sales"], ev[m]) for m in MODELOS}).T
    print(t[["wape", "sesgo", "mae", "rmse"]].round(2).to_string())


def comprobar(datos: pd.DataFrame) -> None:
    """Las funciones de este módulo, con el origen de la prueba, dan las cifras ya publicadas."""
    ev = filas_ventana(datos, ORIGEN_PRUEBA)
    t = pd.read_csv(config.TABLES_DIR / "resultados_test.csv")
    t = t[t["segmento"] == "total"].set_index("modelo")
    for nombre, funcion in (("naive_estacional", naive_estacional), ("media_movil_28", media_movil)):
        r = metrics.evaluar(ev["unit_sales"], funcion(datos, ev, ORIGEN_PRUEBA))
        assert r["filas"] == t.loc[nombre, "filas"], "No coincide el número de filas"
        assert abs(r["wape"] - t.loc[nombre, "wape"]) < 0.001, f"No coincide el WAPE de {nombre}"
        print(f"{nombre}: WAPE {r['wape']:.2f} (igual que en la memoria)")
    print("Comprobación superada")


# --- Resumen y tabla -------------------------------------------------------------
def metricas_ventana(n: int) -> pd.DataFrame:
    """Métricas de una ventana: total, por familia, con y sin promoción, y acumulado de 16 días."""
    ev = pd.read_parquet(ruta(n))
    ev["promocion"] = ev["onpromotion"].map({1: "con promoción", 0: "sin promoción"})
    suma = ev.groupby(CLAVES_SERIE, observed=True)[["unit_sales"] + MODELOS].sum()
    partes = []
    for m in MODELOS:
        for segmento, tabla in (("total", metrics.evaluar_por(ev, None, pred=m)),
                                ("family", metrics.evaluar_por(ev, "family", pred=m)),
                                ("promocion", metrics.evaluar_por(ev, "promocion", pred=m)),
                                ("acumulado_16d", metrics.evaluar_por(suma, None, pred=m))):
            tabla.index.name = "grupo"
            partes.append(tabla.reset_index().assign(ventana=n, modelo=m, segmento=segmento))
    columnas = ["ventana", "modelo", "segmento", "grupo", "wape", "sesgo", "mae", "rmse", "filas"]
    return pd.concat(partes, ignore_index=True)[columnas]


def resumir() -> None:
    """Une las ventanas nuevas con el conjunto de prueba; media y desviación típica entre periodos."""
    hechas = sorted((n for n in ORIGENES if ruta(n).exists()), reverse=True)   # orden cronológico
    detalle = pd.concat([metricas_ventana(n) for n in hechas], ignore_index=True)
    detalle.round(4).to_csv(config.TABLES_DIR / "ventanas_resultados.csv", index=False)

    total = detalle[detalle["segmento"] == "total"]
    prueba = pd.read_csv(config.TABLES_DIR / "resultados_test.csv")
    prueba = prueba[(prueba["segmento"] == "total") & prueba["modelo"].isin(MODELOS)]
    total = pd.concat([total, prueba.assign(ventana="prueba")])
    partes = {}
    for medida in ("wape", "sesgo"):
        t = total.pivot(index="ventana", columns="modelo", values=medida)
        t = t.loc[hechas + ["prueba"], MODELOS]
        partes[medida] = pd.concat([t, t.mean().to_frame("media").T, t.std(ddof=1).to_frame("desv").T])
    resumen = pd.concat(partes, axis=1)
    resumen.columns = [f"{medida}_{m}" for medida, m in resumen.columns]
    resumen.index.name = "periodo"
    resumen.round(4).to_csv(config.TABLES_DIR / "ventanas_resumen.csv")

    print("\nWAPE (%) por periodo:")
    print(partes["wape"].round(2).to_string())
    print("\nSesgo (%) por periodo:")
    print(partes["sesgo"].round(2).to_string())
    print("\nWAPE (%) de las ventanas nuevas, con y sin promoción y acumulado de 16 días:")
    d = detalle[detalle["segmento"].isin(["promocion", "acumulado_16d"])]
    d = d.assign(grupo=d["grupo"].replace("Total", "acumulado 16 días"))
    print(d.pivot(index=["ventana", "grupo"], columns="modelo", values="wape")[MODELOS]
           .round(2).to_string())
    if len(hechas) == len(ORIGENES):
        tablas_latex.guardar("ventanas", tabla_tex(resumen, hechas))


def tabla_tex(resumen: pd.DataFrame, hechas: list[int]) -> str:
    """Tabla de la memoria: WAPE de cada modelo por periodo y sesgo de LightGBM."""
    num = tablas_latex.num
    filas = []
    for periodo in hechas + ["prueba", "media", "desv"]:
        r = resumen.loc[periodo]
        if periodo in ORIGENES:
            o = ORIGENES[periodo]
            nombre = f"{(o + DIA):%d/%m}--{(o + config.HORIZONTE * DIA):%d/%m}"
        else:
            nombre = {"prueba": "31/07--15/08 (prueba)", "media": "Media",
                      "desv": "Desviación típica"}[periodo]
        wapes = pd.Series([r[f"wape_{m}"] for m in MODELOS])
        textos = [num(v) for v in wapes]
        if periodo != "desv":
            textos = tablas_latex.negrita_mejor(wapes, textos)
        if periodo == "media":
            filas.append("\\midrule")
        filas.append([nombre, *textos, num(r["sesgo_lightgbm"], 1, periodo != "desv")])
    return tablas_latex.entorno(
        "ventanas", "Error de previsión en cuatro periodos de 16 días (2017)", "lrrrrr",
        ["& \\multicolumn{4}{c}{WAPE (\\%)} & Sesgo (\\%) \\\\",
         "Periodo & Naive & Media móvil & ETS & LightGBM & LightGBM \\\\"],
        filas,
        "En cada periodo, los modelos usan solo ventas anteriores a su inicio; LightGBM se entrena "
        "de nuevo con los hiperparámetros ya fijados. En negrita, el menor error de cada fila.")


def main(opcion: str = "") -> None:
    if opcion == "resumen":
        resumir()
        return
    datos = cargar_features()
    comprobar(datos)
    if opcion == "comprobar":
        return
    for n in ([int(opcion)] if opcion else list(ORIGENES)):
        if ruta(n).exists():
            print(f"\nVentana {n}: ya calculada")
        else:
            calcular(n, datos)
    resumir()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")