"""Módulo de gestión de stock (Día 13): de la previsión a la decisión de pedido.

Simulación de inventario en el periodo de test con la demanda real, para cada
política de previsión (los modelos de baselines.MODELOS y una previsión perfecta).

Supuestos (fijados antes de mirar resultados; nada se ajusta con el test):
- Revisión diaria: cada noche se decide si pedir.
- Plazo de reposición PLAZO = 2 días: lo pedido al cierre del día t llega al
  empezar el día t + 2.
- Venta perdida: la demanda que no se puede servir se pierde (no se aplaza).
- Pedir hasta un nivel: nivel objetivo = demanda prevista de los PLAZO días
  siguientes + stock de seguridad; se pide la diferencia con el stock disponible
  más lo que ya está en camino (si es negativa, no se pide).
- Stock de seguridad = z · σ · √PLAZO, con σ = desviación típica del error diario
  de cada serie y modelo en validación (cada política usa su propio σ).
- Stock inicial: el nivel objetivo del primer día (previsión de los días 1–2 + SS).
- Cantidades continuas, sin caducidad ni costes; previsiones fijas desde el origen.

Indicadores: nivel de servicio (% de la demanda servida), % de días tienda-artículo
con rotura y cobertura media (stock al cierre / demanda, en días; comparable entre
unidades y kg).

Uso:  python -m src.inventory sigma     (Parte 1: σ de validación por serie y modelo)
      python -m src.inventory simular   (Parte 2: simulación en test con z = 1,65)
      python -m src.inventory curva     (Parte 3: curva servicio–inventario, varios z)
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import baselines, config, plots, split
from src.features import CLAVES_SERIE, cargar_features

PLAZO = 2                                   # días de reposición
Z_OBJETIVO = 1.65                           # nivel de servicio objetivo del 95 %
ZS_CURVA = (0.0, 0.5, 1.0, 1.65, 2.33, 3.0)
MODELOS = list(baselines.MODELOS)
POLITICAS = MODELOS + ["perfecta"]
NOMBRES = {"naive_estacional": "Naive estacional", "media_movil_28": "Media móvil 28 días",
           "estadistico": "ETS", "lightgbm": "LightGBM",
           "lightgbm_sin_promo": "LightGBM sin promoción", "perfecta": "Previsión perfecta"}
RUTA_SIGMA = config.PROCESSED_DIR / "sigma_validacion.parquet"


def predicciones(bloque: str) -> pd.DataFrame:
    """Filas del bloque con la venta real y la previsión de cada modelo (baselines)."""
    datos = cargar_features()
    datos["particion"] = split.particionar(datos)
    return baselines.predicciones(datos, bloque)


# --- Parte 1: σ del error diario en validación ----------------------------------
def sigma_validacion() -> pd.DataFrame:
    """Desviación típica del error diario (previsto − real) por serie y modelo, en validación.

    Devuelve una tabla con una fila por serie (índice: claves) y una columna por modelo,
    más la demanda media diaria de la serie en validación.
    """
    ev = predicciones("validacion")
    claves = [ev[c] for c in CLAVES_SERIE]
    tabla = pd.DataFrame({m: (ev[m] - ev["unit_sales"]).groupby(claves).std(ddof=1)
                          for m in MODELOS})
    tabla["demanda_media"] = ev["unit_sales"].groupby(claves).mean()
    tabla.to_parquet(RUTA_SIGMA)
    return tabla


def main_sigma():
    """Calcula σ por serie y modelo y resume cuánto stock de seguridad implicaría."""
    tabla = sigma_validacion()
    print(f"Guardado: {RUTA_SIGMA.name} ({len(tabla):,} series)\n")
    resumen = pd.DataFrame({
        "sigma_mediana": tabla[MODELOS].median(),
        # σ total relativo a la demanda media total: comparable entre modelos
        "sigma_relativo_pct": 100 * tabla[MODELOS].sum() / tabla["demanda_media"].sum(),
    })
    # Stock de seguridad con z = 1,65, expresado en días de demanda media
    resumen["ss_dias_z165"] = Z_OBJETIVO * np.sqrt(PLAZO) * resumen["sigma_relativo_pct"] / 100
    print("σ del error diario en validación y stock de seguridad que implica:")
    print(resumen.round(2).to_string())


# --- Parte 2: simulación --------------------------------------------------------
def matrices(ev: pd.DataFrame, columnas: list[str]) -> tuple[pd.DataFrame, dict]:
    """Pasa de formato largo (una fila por serie y día) a matrices series × días."""
    ev = ev.sort_values(CLAVES_SERIE + ["horizonte"]).reset_index(drop=True)
    dias = config.HORIZONTE
    assert (ev.groupby(CLAVES_SERIE, observed=True).size() == dias).all(), \
        "Hay series sin los 16 días del bloque"
    series = ev.loc[::dias, CLAVES_SERIE + ["family"]].reset_index(drop=True)
    return series, {c: ev[c].to_numpy(dtype="float64").reshape(-1, dias) for c in columnas}


def simular(demanda: np.ndarray, prevision: np.ndarray, ss: np.ndarray,
            plazo: int = PLAZO) -> dict[str, np.ndarray]:
    """Simulación día a día de todas las series a la vez (matrices series × días).

    Devuelve ventas, venta perdida y stock al cierre de cada día.
    """
    n, dias = demanda.shape
    llegadas = np.zeros((n, dias + plazo + 1))     # pedidos que llegan al empezar cada día
    stock = prevision[:, :plazo].sum(axis=1) + ss  # stock inicial = nivel objetivo del día 1
    ventas, perdida, stock_cierre = (np.zeros((n, dias)) for _ in range(3))

    for t in range(dias):
        stock = stock + llegadas[:, t]                       # 1. recepción
        servido = np.minimum(stock, demanda[:, t])           # 2. venta (lo que falta se pierde)
        stock = stock - servido
        ventas[:, t], perdida[:, t], stock_cierre[:, t] = servido, demanda[:, t] - servido, stock
        # 3. pedido al cierre: cubrir los días t+1 … t+plazo; llega al empezar el día t+plazo
        objetivo = prevision[:, t + 1:t + 1 + plazo].sum(axis=1) + ss
        en_camino = llegadas[:, t + 1:t + 1 + plazo].sum(axis=1)
        llegadas[:, t + plazo] += np.maximum(0.0, objetivo - stock - en_camino)

    return {"ventas": ventas, "perdida": perdida, "stock": stock_cierre}


def indicadores(demanda: np.ndarray, res: dict, mascara: np.ndarray | None = None) -> dict:
    """Nivel de servicio (%), días con rotura (%) y cobertura media (días) en las celdas de la máscara."""
    m = np.ones_like(demanda, dtype=bool) if mascara is None else mascara
    return {
        "servicio_pct": 100 * res["ventas"][m].sum() / demanda[m].sum(),
        "dias_rotura_pct": 100 * (res["perdida"][m] > 1e-9).mean(),
        "cobertura_dias": res["stock"][m].sum() / demanda[m].sum(),
        "venta_perdida": res["perdida"][m].sum(),
    }


def preparar_test() -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Matrices de test (demanda, previsiones, promoción) y σ alineado con las series de test."""
    ev = predicciones("test")
    series, mat = matrices(ev, ["unit_sales", "onpromotion"] + MODELOS)
    mat["perfecta"] = mat["unit_sales"]

    sigma = pd.read_parquet(RUTA_SIGMA)
    claves = pd.MultiIndex.from_frame(series[CLAVES_SERIE])
    sigma = sigma.reindex(claves)
    sin_sigma = sigma[MODELOS[0]].isna().sum()
    sigma[MODELOS] = sigma[MODELOS].fillna(sigma[MODELOS].median())   # series sin validación
    sigma["perfecta"] = 0.0
    print(f"Series en test: {len(series):,} (sin σ de validación → mediana: {sin_sigma:,})\n")
    return series, mat, sigma


def simular_politicas(series: pd.DataFrame, mat: dict, sigma: pd.DataFrame,
                      z: float) -> dict[str, dict]:
    """Simula todas las políticas con un mismo z."""
    resultados = {}
    for p in POLITICAS:
        ss = z * sigma[p].to_numpy() * np.sqrt(PLAZO)
        resultados[p] = simular(mat["unit_sales"], mat[p], ss)
    return resultados


def main_simular():
    """Parte 2: simulación en test con z = 1,65; total, por familia y en días con promoción."""
    series, mat, sigma = preparar_test()
    resultados = simular_politicas(series, mat, sigma, Z_OBJETIVO)
    demanda, promo = mat["unit_sales"], mat["onpromotion"] == 1

    filas = []
    for p, res in resultados.items():
        filas.append({"politica": p, "grupo": "Total", **indicadores(demanda, res)})
        filas.append({"politica": p, "grupo": "Días con promoción",
                      **indicadores(demanda, res, promo)})
        for fam in sorted(series["family"].astype(str).unique()):
            fila_fam = (series["family"].astype(str) == fam).to_numpy()[:, None]
            mascara = np.broadcast_to(fila_fam, demanda.shape)
            filas.append({"politica": p, "grupo": fam, **indicadores(demanda, res, mascara)})
    tabla = pd.DataFrame(filas)
    tabla.round(3).to_csv(config.TABLES_DIR / "stock_politicas_test.csv", index=False)

    print(f"Test, z = {Z_OBJETIVO} (objetivo 95 %), plazo {PLAZO} días:\n")
    for grupo in ("Total", "Días con promoción"):
        t = tabla[tabla["grupo"] == grupo].set_index("politica")
        print(f"{grupo}:")
        print(t[["servicio_pct", "dias_rotura_pct", "cobertura_dias"]].round(2).to_string(), "\n")
    for ind in ("servicio_pct", "cobertura_dias"):
        print(f"{ind} por familia:")
        t = tabla[~tabla["grupo"].isin(["Total", "Días con promoción"])]
        print(t.pivot(index="grupo", columns="politica", values=ind)
               .reindex(columns=POLITICAS).round(2).to_string(), "\n")


# --- Parte 3: curva servicio–inventario -----------------------------------------
def figura_curva(curva: pd.DataFrame) -> plt.Figure:
    """Nivel de servicio frente a cobertura media, una línea por política (puntos = valores de z)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for p in MODELOS:
        t = curva[curva["politica"] == p].sort_values("z")
        ax.plot(t["cobertura_dias"], t["servicio_pct"], marker="o", markersize=3, label=NOMBRES[p],
                **plots.estilo_modelo(p))
        fila = t[t["z"] == Z_OBJETIVO]                       # z = 1,65 destacado
        ax.scatter(fila["cobertura_dias"], fila["servicio_pct"], s=40, zorder=4,
                   color=ax.lines[-1].get_color())
    perfecta = curva[(curva["politica"] == "perfecta")].iloc[0]
    ax.scatter(perfecta["cobertura_dias"], perfecta["servicio_pct"], marker="*", s=120,
               color=plots.TEXTO, label=NOMBRES["perfecta"], zorder=3)
    ax.set_xlabel("Inventario medio (días de cobertura)")
    ax.set_ylabel("Nivel de servicio (% de la demanda servida)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig


def main_curva():
    """Parte 3: indicadores totales para varios z y figura de la curva."""
    plots.aplicar_estilo()
    series, mat, sigma = preparar_test()
    demanda = mat["unit_sales"]
    filas = []
    for z in ZS_CURVA:
        for p, res in simular_politicas(series, mat, sigma, z).items():
            filas.append({"politica": p, "z": z, **indicadores(demanda, res)})
    curva = pd.DataFrame(filas)
    curva.round(3).to_csv(config.TABLES_DIR / "stock_curva_test.csv", index=False)

    for ind in ("servicio_pct", "cobertura_dias"):
        print(f"{ind} según z:")
        print(curva.pivot(index="z", columns="politica", values=ind)
                   .reindex(columns=POLITICAS).round(2).to_string(), "\n")

    fig = figura_curva(curva)
    plots.guardar(fig, "fig18_curva_servicio_inventario")
    plt.close(fig)


if __name__ == "__main__":
    opcion = sys.argv[1] if len(sys.argv) > 1 else ""
    acciones = {"sigma": main_sigma, "simular": main_simular, "curva": main_curva}
    if opcion in acciones:
        acciones[opcion]()
    else:
        print("Uso: python -m src.inventory sigma | simular | curva")