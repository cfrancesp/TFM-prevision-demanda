"""Análisis de sensibilidad de la política de inventario (conjunto de prueba).

Repite la simulación de inventory cambiando las condiciones operativas, con las
mismas previsiones ya evaluadas: no se entrena ni se ajusta ningún modelo.

A. Plazo de reposición (1, 2, 4 y 7 días) y nivel de servicio (90, 95 y 99 %):
   inventario que necesita cada modelo, en días de cobertura, y ahorro de LightGBM.
B. Stock inicial: en el caso base, cada modelo empieza con su propio nivel objetivo.
   Aquí todos empiezan con el mismo stock (1, 2 o 4 días de la venta media de los
   28 días anteriores al origen), con plazo de 2 días y z = 1,65.

El nivel de servicio es el conseguido en la simulación, no el teórico: se simulan
varios valores de z y se interpola la cobertura, como en la curva de la memoria.
Con un plazo de 7 días, lo pedido el primer día llega el octavo: la primera semana
depende solo del stock inicial.

Salidas (reports/tables): sensibilidad_curvas.csv, sensibilidad_plazo.csv,
sensibilidad_stock_inicial.csv, latex/sensibilidad_plazo.tex y
latex/sensibilidad_stock_inicial.tex.

Uso:  python -m src.sensibilidad
"""

import numpy as np
import pandas as pd

from src import config, inventory, tablas_latex

PLAZOS = (1, 2, 4, 7)
SERVICIOS = (90, 95, 99)
DIAS_INICIALES = (1, 2, 4)
MODELOS = ["media_movil_28", "estadistico", "lightgbm"]
# Los de la curva de la memoria y más valores en los extremos, para poder interpolar el 90 y el 99 %
ZS = (-1.5, -1.0, -0.5) + inventory.ZS_CURVA + (4.0, 5.0, 6.0, 8.0)


def simular(demanda: np.ndarray, prevision: np.ndarray, ss: np.ndarray, plazo: int,
            stock_inicial: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Como inventory.simular, con stock inicial a elegir (por defecto, el nivel objetivo).

    El nivel objetivo no baja de cero (solo afecta a los valores negativos de z).
    """
    n, dias = demanda.shape
    llegadas = np.zeros((n, dias + plazo + 1))
    ventas, perdida, cierre = (np.zeros((n, dias)) for _ in range(3))
    stock = (np.maximum(0.0, prevision[:, :plazo].sum(axis=1) + ss) if stock_inicial is None
             else stock_inicial.astype("float64").copy())
    for t in range(dias):
        stock = stock + llegadas[:, t]                       # 1. recepción
        ventas[:, t] = np.minimum(stock, demanda[:, t])      # 2. venta
        perdida[:, t] = demanda[:, t] - ventas[:, t]
        stock = stock - ventas[:, t]
        cierre[:, t] = stock
        objetivo = np.maximum(0.0, prevision[:, t + 1:t + 1 + plazo].sum(axis=1) + ss)
        en_camino = llegadas[:, t + 1:t + 1 + plazo].sum(axis=1)
        llegadas[:, t + plazo] += np.maximum(0.0, objetivo - stock - en_camino)   # 3. pedido
    return {"ventas": ventas, "perdida": perdida, "stock": cierre}


def resultado(mat: dict, sigma: pd.DataFrame, modelo: str, z: float, plazo: int,
              stock_inicial: np.ndarray | None = None) -> dict:
    """Indicadores de un modelo en unas condiciones concretas."""
    ss = z * sigma[modelo].to_numpy() * np.sqrt(plazo)
    res = simular(mat["unit_sales"], mat[modelo], ss, plazo, stock_inicial)
    return inventory.indicadores(mat["unit_sales"], res)


def cobertura_para(curva: pd.DataFrame, servicio: float) -> float:
    """Cobertura necesaria para un servicio dado (interpolación lineal; NaN si no se alcanza)."""
    c = curva.sort_values("servicio_pct")
    return float(np.interp(servicio, c["servicio_pct"], c["cobertura_dias"], left=np.nan, right=np.nan))


def comprobar(mat: dict, sigma: pd.DataFrame, curvas: pd.DataFrame) -> None:
    """El caso base (plazo 2) reproduce la simulación y las coberturas ya publicadas."""
    ss = inventory.Z_OBJETIVO * sigma["lightgbm"].to_numpy() * np.sqrt(inventory.PLAZO)
    nueva = simular(mat["unit_sales"], mat["lightgbm"], ss, inventory.PLAZO)
    original = inventory.simular(mat["unit_sales"], mat["lightgbm"], ss)
    for clave in original:
        assert np.allclose(nueva[clave], original[clave]), f"La simulación difiere en {clave}"
    publicada = pd.read_csv(config.TABLES_DIR / "stock_curva_test.csv")
    for m in MODELOS:
        antes = cobertura_para(publicada[publicada["politica"] == m], 95)
        ahora = cobertura_para(curvas[(curvas["modelo"] == m) & (curvas["plazo"] == 2)], 95)
        assert abs(antes - ahora) < 0.005, f"No coincide la cobertura de {m}"
        print(f"{m}: {ahora:.2f} días para el 95 % (igual que en la memoria)")
    print("Comprobación superada\n")


def con_ahorro(tabla: pd.DataFrame) -> pd.DataFrame:
    """Añade la diferencia de inventario de LightGBM (%) frente a la media móvil y a ETS."""
    for ref, nombre in (("media_movil_28", "dif_mm_pct"), ("estadistico", "dif_ets_pct")):
        tabla[nombre] = 100 * (tabla["lightgbm"] / tabla[ref] - 1)
    return tabla


def main() -> None:
    _, mat, sigma = inventory.preparar_test()

    # A. Plazo × nivel de servicio
    curvas = pd.DataFrame([{"modelo": m, "plazo": p, "z": z, **resultado(mat, sigma, m, z, p)}
                           for p in PLAZOS for m in MODELOS for z in ZS])
    comprobar(mat, sigma, curvas)
    curvas.round(4).to_csv(config.TABLES_DIR / "sensibilidad_curvas.csv", index=False)
    plazo = con_ahorro(pd.DataFrame([
        {"plazo": p, "servicio": s,
         **{m: cobertura_para(curvas[(curvas["modelo"] == m) & (curvas["plazo"] == p)], s)
            for m in MODELOS}} for p in PLAZOS for s in SERVICIOS]))
    plazo.round(4).to_csv(config.TABLES_DIR / "sensibilidad_plazo.csv", index=False)
    print("A. Cobertura necesaria (días) y diferencia de LightGBM (%):")
    print(plazo.round(2).to_string(index=False), "\n")

    print("Servicio conseguido (%) con z = 1,65 según el plazo:")
    print(curvas[curvas["z"] == inventory.Z_OBJETIVO]
          .pivot(index="plazo", columns="modelo", values="servicio_pct")[MODELOS]
          .round(2).to_string(), "\n")

    # B. Stock inicial igual para todos los modelos
    venta_media = mat["media_movil_28"][:, 0]        # media de los 28 días anteriores al origen
    filas = []
    for dias in ("propio", *DIAS_INICIALES):
        inicial = None if dias == "propio" else dias * venta_media
        for m in MODELOS:
            filas.append({"stock_inicial": dias, "modelo": m,
                          **resultado(mat, sigma, m, inventory.Z_OBJETIVO, inventory.PLAZO, inicial)})
    inicial = pd.DataFrame(filas)
    inicial.round(4).to_csv(config.TABLES_DIR / "sensibilidad_stock_inicial.csv", index=False)
    print("B. Stock inicial (días de venta), plazo de 2 días y z = 1,65:")
    print(inicial.drop(columns="venta_perdida").round(2).to_string(index=False), "\n")

    escribir_tablas(plazo, inicial)


def escribir_tablas(plazo: pd.DataFrame, inicial: pd.DataFrame) -> None:
    """Tablas LaTeX de los dos análisis."""
    num = tablas_latex.num
    filas = []
    for i, r in plazo.iterrows():
        if i and r["servicio"] == SERVICIOS[0]:
            filas.append("\\addlinespace")
        etiqueta = f"{r['plazo']:.0f}" if r["servicio"] == SERVICIOS[0] else ""
        filas.append([etiqueta, f"{r['servicio']:.0f}", *[num(r[m], 2) for m in MODELOS],
                      num(r["dif_mm_pct"], 0), num(r["dif_ets_pct"], 0)])
    tablas_latex.guardar("sensibilidad_plazo", tablas_latex.entorno(
        "sensibilidad_plazo", "Inventario necesario según el plazo de reposición y el nivel de servicio",
        "rrrrrrr",
        ["Plazo & Servicio & \\multicolumn{3}{c}{Cobertura (días)} & "
         "\\multicolumn{2}{c}{LightGBM (\\%) frente a} \\\\",
         "(días) & (\\%) & Media móvil & ETS & LightGBM & media móvil & ETS \\\\"], filas,
        "Conjunto de prueba. Servicio conseguido en la simulación; cobertura obtenida por interpolación "
        "lineal entre valores de $z$. Valores negativos: LightGBM necesita menos inventario. "
        "---: servicio no alcanzado."))

    filas = []
    for dias in ("propio", *DIAS_INICIALES):
        t = inicial[inicial["stock_inicial"] == dias].set_index("modelo")
        nombre = ("Nivel objetivo de cada modelo" if dias == "propio"
                  else f"{dias} día{'s' if dias > 1 else ''} de venta media")
        filas.append([nombre, *[num(t.loc[m, "servicio_pct"]) for m in MODELOS],
                      *[num(t.loc[m, "dias_rotura_pct"]) for m in MODELOS]])
    tablas_latex.guardar("sensibilidad_stock_inicial", tablas_latex.entorno(
        "sensibilidad_stock_inicial", "Efecto del stock inicial en el servicio y las roturas", "lrrrrrr",
        ["& \\multicolumn{3}{c}{Servicio (\\%)} & \\multicolumn{3}{c}{Días con rotura (\\%)} \\\\",
         "Stock inicial & MM & ETS & LightGBM & MM & ETS & LightGBM \\\\"], filas,
        "Conjunto de prueba, plazo de 2 días y $z = 1{,}65$. MM: media móvil de 28 días. "
        "Venta media: la de los 28 días anteriores al inicio del periodo."))


if __name__ == "__main__":
    main()