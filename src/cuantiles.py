"""Prueba piloto: nivel objetivo de stock con regresión cuantílica (LightGBM).

La política actual calcula el nivel objetivo como previsión de 2 días + z·σ·√2, con
una σ fija por serie. Aquí LightGBM prevé directamente el cuantil 90, 95 o 99 % de la
demanda acumulada de los 2 días del plazo de reposición: la protección se adapta a
cada artículo, día y promoción. Se prevé la suma de los dos días, y no cada día por
separado, porque sumar cuantiles diarios exagera el stock.

Se compara en las ventanas adicionales 2 y 1 (src/ventanas.py), no en el conjunto de prueba:
- la σ de la política actual sale de los errores de la ventana anterior (3 → 2, 2 → 1),
  como en la memoria se toma del bloque anterior al evaluado;
- los modelos cuantílicos se entrenan solo con ventas hasta el origen, con los
  hiperparámetros ya fijados y sin ajustarlos para esta tarea;
- se entrenan sobre log(1 + demanda): el cuantil no cambia al deshacer el logaritmo.

Medidas: porcentaje de bloques de 2 días cuya demanda no supera el nivel objetivo
(debería acercarse al 90, 95 o 99 %) e inventario frente a la política actual con el
mismo servicio, simulando con las reglas de inventory.

Salidas: data/processed/cuantiles_ventana_<n>.parquet (si existe, no se recalcula),
reports/tables/cuantiles_calibracion.csv, cuantiles_stock.csv y latex/cuantiles.tex.

Uso:  python -m src.cuantiles
"""

import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config, inventory, tablas_latex, train, ventanas
from src.features import CATEGORICAS, CLAVES_SERIE, cargar_features, columnas_modelo

ANTERIOR = {2: 3, 1: 2}                    # ventana evaluada → ventana de la que sale σ
CUANTILES = {90: 1.28, 95: 1.65, 99: 2.33}      # % → z equivalente en la política actual
ZS = (-1.0, -0.5, 0.0, 0.5, 1.0, 1.28, 1.65, 2.0, 2.33, 2.7, 3.0, 4.0, 5.0, 6.0)
PLAZO = inventory.PLAZO
BLOQUES = config.HORIZONTE - 1             # bloques de 2 días que caben en el horizonte
FIN_AJUSTADO = pd.Timestamp("2017-07-14")


def con_dia_siguiente(datos: pd.DataFrame) -> pd.DataFrame:
    """Añade la demanda de 2 días (el día y el siguiente) y la promoción del día siguiente."""
    siguiente = datos[CLAVES_SERIE + ["date", "unit_sales", "onpromotion"]].copy()
    siguiente["date"] = siguiente["date"] - ventanas.DIA
    unido = datos[CLAVES_SERIE + ["date"]].merge(siguiente, on=CLAVES_SERIE + ["date"], how="left")
    datos["demanda_2d"] = datos["unit_sales"].to_numpy() + unido["unit_sales"].to_numpy()
    datos["onpromotion_sig"] = unido["onpromotion"].to_numpy(dtype="float32")
    return datos


def entrenar(datos: pd.DataFrame, origen: pd.Timestamp, base: str, cuantil: int) -> lgb.Booster:
    """Modelo del cuantil indicado. Los dos días del bloque quedan dentro del origen."""
    with open(config.MODELS_DIR / f"{base}_ajustado.json") as f:
        mejor = json.load(f)["mejor_iteracion"]
    parametros, _ = train.parametros_optuna("tweedie")
    parametros = {k: v for k, v in parametros.items() if k != "tweedie_variance_power"}
    variables = [v for v in columnas_modelo(datos) if v != "demanda_2d"]
    filas = (datos["date"] < origen) & datos["demanda_2d"].notna()
    iteraciones = round(mejor * filas.sum() / (datos["date"] <= FIN_AJUSTADO).sum())
    d_ent = lgb.Dataset(datos.loc[filas, variables], label=np.log1p(datos.loc[filas, "demanda_2d"]),
                        categorical_feature=CATEGORICAS, free_raw_data=True)
    return lgb.train({**parametros, "objective": "quantile", "alpha": cuantil / 100}, d_ent,
                     num_boost_round=iteraciones)


def ruta(n: int):
    return config.PROCESSED_DIR / f"cuantiles_ventana_{n}.parquet"


def calcular(n: int, d16: pd.DataFrame, d7: pd.DataFrame) -> None:
    """Cuantiles de cada bloque de 2 días de la ventana n (bloques que empiezan en los días 1 a 15)."""
    origen = ventanas.ORIGENES[n]
    ev = ventanas.filas_ventana(d16, origen)
    ev = ev[ev["horizonte"] <= BLOQUES]
    primeros = ev.index[ev["horizonte"] <= ventanas.DIAS_RECIENTES]
    for col in ("item_nbr", "date"):
        assert (d16.loc[primeros, col].to_numpy() == d7.loc[primeros, col].to_numpy()).all(), \
            f"features y features_d7 no están alineados ({col})"
    salida = ev[CLAVES_SERIE + ["date", "horizonte"]].copy()
    for q in CUANTILES:
        inicio = time.time()
        modelo = entrenar(d16, origen, "lgbm", q)
        pred = pd.Series(modelo.predict(d16.loc[ev.index, modelo.feature_name()]), index=ev.index)
        modelo = entrenar(d7, origen, "lgbm_d7", q)
        pred.loc[primeros] = modelo.predict(d7.loc[primeros, modelo.feature_name()])
        salida[f"q{q}"] = np.clip(np.expm1(pred), 0, None)
        print(f"  ventana {n}, cuantil {q}: {(time.time() - inicio) / 60:.1f} min")
    # Un cuantil mayor no puede dar un nivel menor (los modelos son independientes)
    columnas = [f"q{q}" for q in CUANTILES]
    salida[columnas] = np.maximum.accumulate(salida[columnas].to_numpy(), axis=1)
    salida.to_parquet(ruta(n), index=False)


def matriz(tabla: pd.DataFrame, columna: str, dias: int) -> np.ndarray:
    """Tabla larga → matriz series × días."""
    t = tabla.sort_values(CLAVES_SERIE + ["horizonte"])
    assert len(t) % dias == 0 and (t["horizonte"].to_numpy().reshape(-1, dias)
                                   == np.arange(1, dias + 1)).all(), "Faltan días en alguna serie"
    return t[columna].to_numpy(dtype="float64").reshape(-1, dias)


def simular(demanda: np.ndarray, nivel: np.ndarray) -> dict[str, np.ndarray]:
    """Como inventory.simular (plazo 2), con el nivel objetivo dado.

    nivel[:, k] cubre los días k y k + 1: el pedido del cierre del día t usa nivel[:, t + 1].
    Los dos últimos pedidos llegarían después del horizonte y no influyen.
    """
    n, dias = demanda.shape
    llegadas = np.zeros((n, dias + PLAZO + 1))
    ventas, perdida, cierre = (np.zeros((n, dias)) for _ in range(3))
    stock = nivel[:, 0].copy()
    for t in range(dias):
        stock = stock + llegadas[:, t]
        ventas[:, t] = np.minimum(stock, demanda[:, t])
        perdida[:, t] = demanda[:, t] - ventas[:, t]
        stock = stock - ventas[:, t]
        cierre[:, t] = stock
        if t + 1 < nivel.shape[1]:
            en_camino = llegadas[:, t + 1:t + 1 + PLAZO].sum(axis=1)
            llegadas[:, t + PLAZO] += np.maximum(0.0, nivel[:, t + 1] - stock - en_camino)
    return {"ventas": ventas, "perdida": perdida, "stock": cierre}


def evaluar(n: int) -> tuple[list[dict], list[dict]]:
    """Calibración y simulación de las dos políticas en la ventana n."""
    ev = pd.read_parquet(ventanas.ruta(n))
    cuant = pd.read_parquet(ruta(n))
    demanda, prevision = matriz(ev, "unit_sales", 16), matriz(ev, "lightgbm", 16)
    promo = matriz(ev, "onpromotion", 16) == 1

    # σ por serie con los errores de la ventana anterior; series nuevas → mediana
    prev = pd.read_parquet(ventanas.ruta(ANTERIOR[n]))
    claves = lambda t: pd.MultiIndex.from_arrays([t["store_nbr"].astype(int), t["item_nbr"].astype(int)])
    sigma = (prev["lightgbm"] - prev["unit_sales"]).groupby(claves(prev)).std(ddof=1)
    series = ev.sort_values(CLAVES_SERIE + ["horizonte"]).iloc[::16]
    sigma = sigma.reindex(claves(series))
    sigma = sigma.fillna(sigma.median()).to_numpy()[:, None]

    # Bloques de 2 días que empiezan en los días 1 a 15
    real_2d = demanda[:, :-1] + demanda[:, 1:]
    prev_2d = prevision[:, :-1] + prevision[:, 1:]
    promo_2d = promo[:, :-1] | promo[:, 1:]
    actual = lambda z: np.maximum(0.0, prev_2d + z * sigma * np.sqrt(PLAZO))

    # Comprobación: con z = 1,65, esta simulación es la misma que la de inventory
    ss = 1.65 * sigma[:, 0] * np.sqrt(PLAZO)
    a, b = simular(demanda, actual(1.65)), inventory.simular(demanda, prevision, ss)
    assert np.allclose(a["ventas"], b["ventas"]), "La simulación no coincide con la de inventory"

    curva = pd.DataFrame([inventory.indicadores(demanda, simular(demanda, actual(z))) for z in ZS])
    curva = curva.sort_values("servicio_pct")
    calibracion, stock = [], []
    for q, z in CUANTILES.items():
        niveles = {"actual": actual(z), "cuantilica": matriz(cuant, f"q{q}", BLOQUES)}
        for politica, nivel in niveles.items():
            cubierto = real_2d <= nivel + 1e-9
            calibracion.append({"ventana": n, "objetivo": q, "politica": politica,
                                "cubierto_total": 100 * cubierto.mean(),
                                "cubierto_con_promo": 100 * cubierto[promo_2d].mean(),
                                "cubierto_sin_promo": 100 * cubierto[~promo_2d].mean()})
            res = simular(demanda, nivel)
            total = inventory.indicadores(demanda, res)
            oferta = inventory.indicadores(demanda, res, promo)
            igual = np.interp(total["servicio_pct"], curva["servicio_pct"], curva["cobertura_dias"],
                              left=np.nan, right=np.nan)
            stock.append({"ventana": n, "objetivo": q, "politica": politica,
                          "servicio": total["servicio_pct"], "roturas": total["dias_rotura_pct"],
                          "cobertura": total["cobertura_dias"],
                          "servicio_promo": oferta["servicio_pct"], "roturas_promo": oferta["dias_rotura_pct"],
                          # inventario frente a la política actual para ese mismo servicio
                          "dif_mismo_servicio_pct": 100 * (total["cobertura_dias"] / igual - 1)})
    return calibracion, stock


def tabla_tex(calibracion: pd.DataFrame, stock: pd.DataFrame) -> str:
    """Bloques cubiertos por cada política e inventario de la cuantílica con el mismo servicio."""
    num = tablas_latex.num
    c = calibracion.set_index(["ventana", "objetivo", "politica"])
    s = stock.set_index(["ventana", "objetivo", "politica"])
    filas = []
    for n in ANTERIOR:
        if filas:
            filas.append("\\addlinespace")
        o = ventanas.ORIGENES[n]
        for i, q in enumerate(CUANTILES):
            periodo = f"{(o + ventanas.DIA):%d/%m}--{(o + config.HORIZONTE * ventanas.DIA):%d/%m}"
            filas.append([periodo if i == 0 else "", str(q),
                          *[num(c.loc[(n, q, p), col]) for col in ("cubierto_total", "cubierto_con_promo")
                            for p in ("actual", "cuantilica")],
                          num(s.loc[(n, q, "cuantilica"), "dif_mismo_servicio_pct"], 1, True)])
    return tablas_latex.entorno(
        "cuantiles", "Prueba piloto: política actual frente a política con regresión cuantílica", "lrrrrrr",
        ["& Objetivo & \\multicolumn{2}{c}{Cubierto, total (\\%)} & "
         "\\multicolumn{2}{c}{Cubierto, con promoción (\\%)} & Inventario \\\\",
         "Periodo & (\\%) & Actual & Cuantílica & Actual & Cuantílica & (\\%) \\\\"], filas,
        "Cubierto: bloques de 2 días cuya demanda no supera el nivel objetivo; lo ideal es que coincida "
        "con el objetivo. Inventario: diferencia de la política cuantílica frente a la actual para el "
        "mismo nivel de servicio (negativo: necesita menos).", separacion="4pt")


def main() -> None:
    pendientes = [n for n in ANTERIOR if not ruta(n).exists()]
    if pendientes:
        d16, d7 = (con_dia_siguiente(cargar_features(d)) for d in (16, ventanas.DIAS_RECIENTES))
        for n in pendientes:
            calcular(n, d16, d7)
    calibracion, stock = [], []
    for n in ANTERIOR:
        c, s = evaluar(n)
        calibracion += c
        stock += s
    calibracion, stock = pd.DataFrame(calibracion), pd.DataFrame(stock)
    calibracion.round(4).to_csv(config.TABLES_DIR / "cuantiles_calibracion.csv", index=False)
    stock.round(4).to_csv(config.TABLES_DIR / "cuantiles_stock.csv", index=False)
    print("\nBloques de 2 días cubiertos por el nivel objetivo (%; lo ideal es el objetivo):")
    print(calibracion.round(1).to_string(index=False))
    print("\nSimulación (dif_mismo_servicio_pct < 0: la cuantílica necesita menos inventario):")
    print(stock.round(2).to_string(index=False))
    tablas_latex.guardar("cuantiles", tabla_tex(calibracion, stock))


if __name__ == "__main__":
    main()