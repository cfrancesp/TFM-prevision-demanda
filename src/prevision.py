"""Previsión operativa (Día 14): de una fecha de corte a la recomendación de stock.

forecast(fecha_corte) devuelve, para cada serie tienda-artículo que ya existía en
la fecha de corte:
- la previsión diaria de los 16 días siguientes (d01 … d16), combinando
  lgbm_d7_final en los días 1–7 y lgbm_final en los días 8–16 (igual que en test);
- σ del error diario de LightGBM en validación (sigma_validacion.parquet);
- el stock de seguridad SS = z · σ · √plazo;
- el nivel objetivo = previsión de los días 1…plazo + SS (lo que debería haber
  disponible tras el pedido de esta noche, misma política que inventory.simular);
- opcionalmente, el pedido sugerido si se pasa el stock actual.

No se entrena nada: se cargan los modelos _final guardados.

Validez de la fecha de corte: los 16 días siguientes deben estar en
features.parquet (2017; corte ≤ 30/07/2017). Los modelos _final se entrenaron con
datos hasta el 30/07/2017, así que solo el corte 30/07/2017 es una previsión fuera
de muestra; con un corte anterior se avisa.

Uso:  python -m src.prevision                       → corte 2017-07-30, guarda la tabla
      python -m src.prevision 2017-07-30 comprobar  → además, comprueba que reproduce el test
"""

import sys
import warnings

import numpy as np
import pandas as pd

from src import config, inventory, metrics, split, train
from src.features import CLAVES_SERIE, cargar_features

DIAS_RECIENTES = 7                           # días 1–7 con el modelo de desplazamiento 7
MODELO = "lgbm_final"                        # días 8–16
MODELO_RECIENTE = "lgbm_d7_final"            # días 1–7
COLUMNAS_DIA = [f"d{h:02d}" for h in range(1, config.HORIZONTE + 1)]


# --- Previsión en formato largo (una fila por serie y día) --------------------
def prever_largo(datos: pd.DataFrame, datos_d7: pd.DataFrame,
                 fecha_corte) -> pd.DataFrame:
    """Previsión combinada 7 + 16 para los 16 días siguientes a la fecha de corte.

    datos y datos_d7: features.parquet y features_d7.parquet (mismas filas, mismo orden).
    Devuelve claves, familia, fecha, día del horizonte, promoción, venta real
    (si se conoce) y previsión, conservando el índice de `datos`.
    """
    corte = pd.Timestamp(fecha_corte)
    fin = corte + pd.Timedelta(days=config.HORIZONTE)
    if fin > datos["date"].max():
        raise ValueError(f"Con corte {corte.date()} el horizonte acaba el {fin.date()}, "
                         f"después del último día con variables ({datos['date'].max().date()})")
    if corte < split.origen("test"):
        warnings.warn(f"Corte {corte.date()} anterior al 30/07/2017: los modelos _final ya "
                      "vieron esos días; la previsión no sirve para evaluar.", stacklevel=2)

    # Filas del horizonte de las series que ya existían en el corte (como split.particionar)
    primera = datos.groupby(CLAVES_SERIE, observed=True)["date"].transform("min")
    filas = datos.index[datos["date"].between(corte + pd.Timedelta(days=1), fin)
                        & (primera <= corte)]
    largo = datos.loc[filas, CLAVES_SERIE + ["family", "date", "onpromotion",
                                             "unit_sales"]].copy()
    largo["horizonte"] = (largo["date"] - corte).dt.days

    # Días 8–16: modelo de 16 días
    booster, objetivo = train.cargar(MODELO)
    largo["prevision"] = train.predecir(booster, datos.loc[filas], objetivo)

    # Días 1–7: modelo de 7 días, con las filas equivalentes de features_d7
    recientes = largo.index[largo["horizonte"] <= DIAS_RECIENTES]
    for col in ("item_nbr", "date"):
        assert (datos.loc[recientes, col].to_numpy()
                == datos_d7.loc[recientes, col].to_numpy()).all(), \
            f"features y features_d7 no están alineados ({col})"
    booster, objetivo = train.cargar(MODELO_RECIENTE)
    largo.loc[recientes, "prevision"] = train.predecir(booster, datos_d7.loc[recientes], objetivo)
    return largo


# --- De la previsión a la recomendación de stock -----------------------------
def sigma_series(series: pd.DataFrame) -> pd.Series:
    """σ de LightGBM por serie (validación); series sin σ → mediana (como inventory)."""
    sigma = (pd.read_parquet(inventory.RUTA_SIGMA)["lightgbm"].rename("sigma")
               .reset_index())
    sigma["store_nbr"] = sigma["store_nbr"].astype("int16")
    sigma["item_nbr"] = sigma["item_nbr"].astype("int64")
    claves = series[CLAVES_SERIE].astype({"store_nbr": "int16", "item_nbr": "int64"})
    unido = claves.merge(sigma, on=CLAVES_SERIE, how="left")     # conserva el orden de series
    return pd.Series(unido["sigma"].fillna(unido["sigma"].median()).to_numpy(),
                     index=series.index)


def recomendacion(largo: pd.DataFrame, z: float = inventory.Z_OBJETIVO,
                  plazo: int = inventory.PLAZO,
                  stock_actual: pd.DataFrame | None = None) -> pd.DataFrame:
    """Una fila por serie: previsión de 16 días, σ, SS, nivel objetivo y pedido opcional.

    stock_actual (opcional): columnas store_nbr, item_nbr, stock y, si se conoce,
    en_camino (unidades ya pedidas que aún no han llegado).
    """
    largo = largo.sort_values(CLAVES_SERIE + ["date"])
    dias = config.HORIZONTE
    n_dias = largo.groupby(CLAVES_SERIE, observed=True).size()
    assert (n_dias == dias).all(), "Hay series sin los 16 días del horizonte"

    # De largo a ancho: cada bloque de 16 filas consecutivas es una serie
    series = largo.iloc[::dias][CLAVES_SERIE + ["family"]].reset_index(drop=True)
    series["store_nbr"] = series["store_nbr"].astype("int16")
    series["family"] = series["family"].astype(str)
    prev = largo["prevision"].to_numpy(dtype="float64").reshape(-1, dias)
    tabla = pd.concat([series, pd.DataFrame(prev, columns=COLUMNAS_DIA)], axis=1)

    tabla["prevision_16d"] = prev.sum(axis=1)
    tabla["prevision_plazo"] = prev[:, :plazo].sum(axis=1)
    tabla["sigma"] = sigma_series(tabla)
    tabla["stock_seguridad"] = z * tabla["sigma"] * np.sqrt(plazo)
    tabla["nivel_objetivo"] = tabla["prevision_plazo"] + tabla["stock_seguridad"]

    if stock_actual is not None:
        st = stock_actual.astype({"store_nbr": "int16", "item_nbr": "int64"})
        if "en_camino" not in st:
            st = st.assign(en_camino=0.0)
        tabla = tabla.astype({"item_nbr": "int64"}).merge(
            st[CLAVES_SERIE + ["stock", "en_camino"]], on=CLAVES_SERIE, how="left")
        tabla[["stock", "en_camino"]] = tabla[["stock", "en_camino"]].fillna(0.0)
        tabla["pedido"] = np.maximum(
            0.0, tabla["nivel_objetivo"] - tabla["stock"] - tabla["en_camino"])
    return tabla


def forecast(fecha_corte="2017-07-30", z: float = inventory.Z_OBJETIVO,
             plazo: int = inventory.PLAZO, stock_actual: pd.DataFrame | None = None,
             datos: pd.DataFrame | None = None,
             datos_d7: pd.DataFrame | None = None) -> pd.DataFrame:
    """Previsión de 16 días y recomendación de stock por tienda-artículo.

    datos / datos_d7: se pueden pasar ya cargados para no leer los parquet dos veces.
    """
    datos = cargar_features() if datos is None else datos
    datos_d7 = cargar_features(DIAS_RECIENTES) if datos_d7 is None else datos_d7
    largo = prever_largo(datos, datos_d7, fecha_corte)
    return recomendacion(largo, z, plazo, stock_actual)


def ruta_prevision(fecha_corte):
    """Ruta del parquet con la previsión de una fecha de corte."""
    return config.PROCESSED_DIR / f"prevision_{pd.Timestamp(fecha_corte):%Y%m%d}.parquet"


# --- Comprobaciones ----------------------------------------------------------
def comprobar(datos: pd.DataFrame, datos_d7: pd.DataFrame) -> None:
    """Con corte 30/07/2017 el sistema debe reproducir el test congelado.

    1. Previsión idéntica a baselines (lightgbm combinado en test).
    2. WAPE y sesgo iguales a resultados_test.csv.
    3. SS con el mismo σ que inventory (reindex) y simulación igual a stock_politicas_test.csv.
    4. Pedido sugerido coherente con datos sintéticos.
    """
    corte = split.origen("test")
    largo = prever_largo(datos, datos_d7, corte)

    # 1. Misma previsión que la evaluación de test (comparación fila a fila)
    n_test = (split.particionar(datos) == "test").sum()
    assert len(largo) == n_test, f"{len(largo):,} filas frente a {n_test:,} del test"
    ref = baselines_lightgbm(datos)
    np.testing.assert_allclose(largo["prevision"], ref.loc[largo.index], rtol=0, atol=1e-9)
    print(f"1. Previsión idéntica a baselines en {len(largo):,} filas de test")

    # 2. Métricas iguales a las de la tabla congelada
    r = metrics.evaluar(largo["unit_sales"], largo["prevision"])
    tabla = pd.read_csv(config.TABLES_DIR / "resultados_test.csv")
    fila = tabla[(tabla["modelo"] == "lightgbm") & (tabla["segmento"] == "total")].iloc[0]
    assert abs(r["wape"] - fila["wape"]) < 1e-3 and abs(r["sesgo"] - fila["sesgo"]) < 1e-3
    print(f"2. WAPE {r['wape']:.2f} % y sesgo {r['sesgo']:+.2f} % = resultados_test.csv")

    # 3. σ como en inventory y simulación de stock como en stock_politicas_test.csv
    rec = recomendacion(largo)
    sigma_inv = pd.read_parquet(inventory.RUTA_SIGMA)["lightgbm"].reindex(
        pd.MultiIndex.from_frame(rec[CLAVES_SERIE]))
    sigma_inv = sigma_inv.fillna(sigma_inv.median()).to_numpy()
    np.testing.assert_allclose(rec["sigma"], sigma_inv, rtol=0, atol=1e-12)

    ordenado = largo.sort_values(CLAVES_SERIE + ["date"])
    demanda = ordenado["unit_sales"].to_numpy(dtype="float64").reshape(-1, config.HORIZONTE)
    res = inventory.simular(demanda, rec[COLUMNAS_DIA].to_numpy(),
                            rec["stock_seguridad"].to_numpy())
    ind = inventory.indicadores(demanda, res)
    stock = pd.read_csv(config.TABLES_DIR / "stock_politicas_test.csv")
    fila = stock[(stock["politica"] == "lightgbm") & (stock["grupo"] == "Total")].iloc[0]
    for k in ("servicio_pct", "dias_rotura_pct", "cobertura_dias"):
        assert abs(ind[k] - fila[k]) < 1e-3, f"{k}: {ind[k]:.3f} frente a {fila[k]:.3f}"
    print(f"3. Stock: servicio {ind['servicio_pct']:.1f} %, roturas {ind['dias_rotura_pct']:.1f} %,"
          f" cobertura {ind['cobertura_dias']:.2f} días = stock_politicas_test.csv")

    # 4. Pedido: con stock = nivel objetivo no se pide; con stock 0 se pide el nivel entero
    muestra = rec[CLAVES_SERIE].head(3).copy()
    lleno = recomendacion(largo, stock_actual=muestra.assign(stock=rec["nivel_objetivo"].head(3)))
    vacio = recomendacion(largo, stock_actual=muestra.assign(stock=0.0))
    assert np.allclose(lleno["pedido"].head(3), 0)
    assert np.allclose(vacio["pedido"].head(3), vacio["nivel_objetivo"].head(3))
    print("4. Pedido sugerido coherente (stock lleno → 0; stock vacío → nivel objetivo)")
    print("\nComprobación superada: el sistema reproduce el test congelado")


def baselines_lightgbm(datos: pd.DataFrame) -> pd.Series:
    """Previsión de test de LightGBM tal como la calcula baselines (referencia de la comprobación)."""
    from src import baselines                 # import local: baselines carga statsforecast
    return baselines.MODELOS["lightgbm"](datos, "test")


# --- Ejecución ---------------------------------------------------------------
def main(fecha_corte: str = "2017-07-30", hacer_comprobacion: bool = False):
    """Calcula la previsión y la recomendación de stock y la guarda en data/processed."""
    datos, datos_d7 = cargar_features(), cargar_features(DIAS_RECIENTES)
    tabla = forecast(fecha_corte, datos=datos, datos_d7=datos_d7)
    destino = ruta_prevision(fecha_corte)
    tabla.to_parquet(destino, index=False)

    print(f"Corte {pd.Timestamp(fecha_corte).date()} | {len(tabla):,} series | "
          f"guardado: {destino.name}\n")
    resumen = tabla.groupby("family")[["prevision_16d", "prevision_plazo",
                                       "stock_seguridad", "nivel_objetivo"]].sum()
    resumen["ss_dias"] = resumen["stock_seguridad"] / (resumen["prevision_16d"] / config.HORIZONTE)
    print("Totales por familia (unidades; carnes y aves en kg) y SS en días de demanda:")
    print(resumen.round(1).to_string(), "\n")
    print("Ejemplo (3 series):")
    print(tabla[CLAVES_SERIE + ["family", "d01", "d02", "prevision_16d", "sigma",
                                "stock_seguridad", "nivel_objetivo"]].head(3).round(2).to_string())

    if hacer_comprobacion:
        print()
        comprobar(datos, datos_d7)


if __name__ == "__main__":
    # python -m src.prevision [fecha_corte] [comprobar]
    fechas = [a for a in sys.argv[1:] if a[:2] == "20"]
    main(fechas[0] if fechas else "2017-07-30", "comprobar" in sys.argv)