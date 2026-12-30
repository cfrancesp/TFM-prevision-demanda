"""Valor de la información promocional en las ventanas adicionales (contraste de H2).

Entrena en cada ventana de src/ventanas.py el mismo sistema LightGBM sin las cuatro
variables de promoción y lo compara con el completo, ya calculado:
- error (WAPE) y sesgo en los días con y sin promoción;
- incremento de la demanda asociado a la promoción y no anticipado por la historia
  (misma fórmula que en promo: (1 + sesgo sin promo) / (1 + sesgo con promo) − 1).
Mismas reglas que en ventanas: solo datos hasta el origen, hiperparámetros ya fijados
e iteraciones del modelo ajustado escaladas por el número de filas.

Salidas: data/processed/pred_ventana_<n>_sin_promo.parquet (si existe, no se recalcula),
reports/tables/ventanas_promo.csv, ventanas_incremento.csv y latex/ventanas_promo.tex.

Uso:  python -m src.ventanas_promo
"""

import json
import time

import lightgbm as lgb
import pandas as pd

from src import config, metrics, promo, tablas_latex, train, ventanas
from src.features import CATEGORICAS, CLAVES_SERIE, cargar_features, columnas_modelo

FIN_AJUSTADO = pd.Timestamp("2017-07-14")       # último día de entrenamiento del modelo ajustado
MODELOS = {"lightgbm": "con", "sin_promo": "sin"}


def ruta(n: int):
    return config.PROCESSED_DIR / f"pred_ventana_{n}_sin_promo.parquet"


def entrenar(datos: pd.DataFrame, origen: pd.Timestamp, base: str) -> lgb.Booster:
    """LightGBM sin variables de promoción, con las filas hasta el origen."""
    with open(config.MODELS_DIR / f"{base}_ajustado.json") as f:
        mejor = json.load(f)["mejor_iteracion"]
    parametros, _ = train.parametros_optuna("tweedie")
    objetivo = train.OBJETIVOS["tweedie"]
    variables = promo.sin_promo(columnas_modelo(datos))        # comprueba que quedan 34
    filas = datos["date"] <= origen
    iteraciones = round(mejor * filas.sum() / (datos["date"] <= FIN_AJUSTADO).sum())
    inicio = time.time()
    d_ent = lgb.Dataset(datos.loc[filas, variables], label=datos.loc[filas, objetivo["columna"]],
                        categorical_feature=CATEGORICAS, free_raw_data=True)
    booster = lgb.train({**objetivo["parametros"], **parametros}, d_ent, num_boost_round=iteraciones)
    print(f"  {base}: {iteraciones} iteraciones, {(time.time() - inicio) / 60:.1f} min")
    return booster


def calcular(n: int, datos: pd.DataFrame) -> None:
    """Previsión sin promoción de la ventana n: días 8–16 con desplazamiento 16; 1–7 con 7."""
    origen = ventanas.ORIGENES[n]
    print(f"\nVentana {n}")
    ev = ventanas.filas_ventana(datos, origen)
    pred = pd.Series(train.predecir(entrenar(datos, origen, "lgbm_sin_promo"),
                                    datos.loc[ev.index], "tweedie"), index=ev.index)
    datos_d7 = cargar_features(ventanas.DIAS_RECIENTES)
    primeros = ev.index[ev["horizonte"] <= ventanas.DIAS_RECIENTES]
    for col in ("item_nbr", "date"):
        assert (datos.loc[primeros, col].to_numpy() == datos_d7.loc[primeros, col].to_numpy()).all(), \
            f"features y features_d7 no están alineados ({col})"
    pred.loc[primeros] = train.predecir(entrenar(datos_d7, origen, "lgbm_sin_promo_d7"),
                                        datos_d7.loc[primeros], "tweedie")
    salida = ev[CLAVES_SERIE + ["date"]].assign(sin_promo=pred)
    salida.to_parquet(ruta(n), index=False)


def leer(n: int) -> pd.DataFrame:
    """Previsiones de la ventana con y sin variables de promoción, en las mismas filas."""
    completo = pd.read_parquet(ventanas.ruta(n))
    sin = pd.read_parquet(ruta(n))
    assert len(completo) == len(sin), "Las dos previsiones no tienen las mismas filas"
    for col in CLAVES_SERIE + ["date"]:
        assert (completo[col].astype(str).to_numpy() == sin[col].astype(str).to_numpy()).all(), \
            f"Las filas no están en el mismo orden ({col})"
    completo["sin_promo"] = sin["sin_promo"].to_numpy()
    completo["dias"] = completo["onpromotion"].map({1: "con promoción", 0: "sin promoción"})
    return completo


def incremento(ev: pd.DataFrame) -> dict[str, float]:
    """Incremento (%) asociado a la promoción y no anticipado por la historia."""
    con, sin = ev[ev["onpromotion"] == 1], ev[ev["onpromotion"] == 0]
    s_con = metrics.evaluar(con["unit_sales"], con["sin_promo"])["sesgo"]
    s_sin = metrics.evaluar(sin["unit_sales"], sin["sin_promo"])["sesgo"]
    return {"sesgo_con": s_con, "sesgo_sin": s_sin, "filas_con": len(con),
            "incremento": 100 * ((1 + s_sin / 100) / (1 + s_con / 100) - 1)}


def resumir() -> None:
    errores, incrementos = [], []
    for n in sorted(ventanas.ORIGENES, reverse=True):               # orden cronológico
        ev = leer(n)
        for dias, sub in [("todos", ev), *ev.groupby("dias")]:
            for m in MODELOS:
                errores.append({"ventana": n, "dias": dias, "modelo": m,
                                **metrics.evaluar(sub["unit_sales"], sub[m])})
        incrementos.append({"ventana": n, "familia": "Total", **incremento(ev)})
        incrementos += [{"ventana": n, "familia": str(f), **incremento(sub)}
                        for f, sub in ev.groupby("family", observed=True)]
    errores, incrementos = pd.DataFrame(errores), pd.DataFrame(incrementos)
    errores.round(4).to_csv(config.TABLES_DIR / "ventanas_promo.csv", index=False)
    incrementos.round(4).to_csv(config.TABLES_DIR / "ventanas_incremento.csv", index=False)

    print("\nWAPE y sesgo (%) con y sin las variables de promoción:")
    t = errores.pivot(index=["ventana", "dias"], columns="modelo", values=["wape", "sesgo"])
    t[("mejora", "wape")] = t[("wape", "sin_promo")] - t[("wape", "lightgbm")]
    print(t.round(2).to_string())
    print("\nIncremento asociado a la promoción (%):")
    print(incrementos.pivot(index="familia", columns="ventana", values="incremento")
          .round(1).to_string())
    print("\nFilas con promoción:")
    print(incrementos.pivot(index="familia", columns="ventana", values="filas_con").to_string())
    tablas_latex.guardar("ventanas_promo", tabla_tex(errores, incrementos))


def tabla_tex(errores: pd.DataFrame, incrementos: pd.DataFrame) -> str:
    """WAPE en días con y sin promoción, sesgo en días con promoción e incremento, por ventana."""
    num = tablas_latex.num
    e = errores.set_index(["ventana", "dias", "modelo"])
    filas = []
    for n in sorted(ventanas.ORIGENES, reverse=True):
        o = ventanas.ORIGENES[n]
        filas.append([f"{(o + ventanas.DIA):%d/%m}--{(o + config.HORIZONTE * ventanas.DIA):%d/%m}",
                      *[num(e.loc[(n, d, m), "wape"]) for d in ("con promoción", "sin promoción")
                        for m in MODELOS],
                      *[num(e.loc[(n, "con promoción", m), "sesgo"], 1, True) for m in MODELOS],
                      num(incrementos[(incrementos["ventana"] == n)
                                      & (incrementos["familia"] == "Total")]["incremento"].iloc[0], 1, True)])
    return tablas_latex.entorno(
        "ventanas_promo", "Aportación de la información promocional en las ventanas adicionales",
        "lrrrrrrr",
        ["& \\multicolumn{2}{c}{WAPE con prom.} & \\multicolumn{2}{c}{WAPE sin prom.} & "
         "\\multicolumn{2}{c}{Sesgo con prom.} & \\\\",
         "Periodo & Completo & Sin var. & Completo & Sin var. & Completo & Sin var. & Incremento \\\\"],
        filas,
        "Valores en \\%. Con prom. y sin prom.: días con y sin promoción. Sin var.: LightGBM sin las "
        "variables de promoción. Incremento: aumento de la venta asociado a la promoción y no "
        "anticipado por la historia.", separacion="4pt")


def main() -> None:
    pendientes = [n for n in ventanas.ORIGENES if not ruta(n).exists()]
    if pendientes:
        datos = cargar_features()
        for n in pendientes:
            calcular(n, datos)
    resumir()


if __name__ == "__main__":
    main()