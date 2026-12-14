"""Valoración económica del sistema (Semana 4): cuánto se ahorra y cuánto cuesta implantarlo.

Solo lee tablas ya generadas (resultados de stock congelados del conjunto de prueba); no
entrena ni simula nada. Compara el coste de gestionar el stock con cada modelo de
previsión y calcula la rentabilidad de implantar el sistema frente a la práctica
habitual de una pyme (media móvil de 28 días) y frente a ETS.

Costes de gestionar el stock con cada modelo (en el periodo de prueba de 16 días):
- Margen perdido por rotura = venta perdida × precio × margen bruto.
- Mantenimiento del inventario = stock medio × coste del producto × tasa anual × 16/365.
  stock medio (unidades) = cobertura (días) × demanda diaria.
- Desperdicio (solo familias perecederas) = tasa de merma de referencia × (cobertura /
  cobertura de la media móvil con z = 1,65) × demanda perecedera × coste del producto.
  Es decir: la media móvil, práctica habitual, desperdicia el porcentaje de referencia y
  el desperdicio es proporcional al inventario que se mantiene.
Coste del producto = precio × (1 − margen bruto).

Dos formas de aprovechar la mejora, que NO se suman:
- A, «más servicio»: todos los modelos con el mismo z = 1,65 (tabla stock_politicas_test).
- B, «menos inventario»: todos con el mismo servicio del 95 % (cobertura interpolada en
  la curva servicio–inventario; la venta perdida es la misma para todos y se cancela).

Paso a un año: × 365/16. Rentabilidad: inversión inicial (desarrollo + formación),
coste anual (mantenimiento del sistema + infraestructura), periodo de recuperación,
ROI y VAN a 3 años. Tres escenarios de supuestos (pesimista, central, optimista).

Uso:  python -m src.economia
"""

import numpy as np
import pandas as pd

from src import config
from src import tablas_latex as tl

DIAS = config.HORIZONTE                  # días del periodo de prueba
ANUAL = 365 / DIAS                       # factor para pasar a un año
TIENDAS = 18                             # tiendas del alcance (Quito)
Z_A = 1.65                               # punto de uso A: mismo nivel de protección
SERVICIO_B = 95.0                        # punto de uso B: mismo nivel de servicio (%)
NO_PERECEDERAS = ["FROZEN FOODS"]
REFERENCIA = "media_movil_28"            # práctica habitual de una pyme
MODELOS = ["media_movil_28", "estadistico", "lightgbm_sin_promo", "lightgbm"]
COMPARADOS = ["media_movil_28", "estadistico"]
ANIOS = 3                                # horizonte del VAN y del ROI

# Supuestos. Fuentes y justificación en la Sección de valoración económica de la memoria.
# pesimista = menos ahorro y más coste; optimista = al revés.
ESCENARIOS = {
    "pesimista": dict(precio=2.0, margen=0.20, tasa_mantenimiento=0.15, merma=0.02,
                      horas_desarrollo=360, coste_hora=30.0, horas_formacion=144,
                      coste_hora_personal=15.0, horas_mantenimiento_mes=16,
                      infraestructura=600.0, descuento=0.05),
    "central": dict(precio=3.0, margen=0.25, tasa_mantenimiento=0.25, merma=0.03,
                    horas_desarrollo=300, coste_hora=25.0, horas_formacion=72,
                    coste_hora_personal=15.0, horas_mantenimiento_mes=8,
                    infraestructura=300.0, descuento=0.05),
    "optimista": dict(precio=4.0, margen=0.265, tasa_mantenimiento=0.30, merma=0.04,
                      horas_desarrollo=300, coste_hora=20.0, horas_formacion=36,
                      coste_hora_personal=15.0, horas_mantenimiento_mes=4,
                      infraestructura=0.0, descuento=0.05),
}
NOMBRES_PUNTO = {"A": "A: más servicio ($z = 1{,}65$)",
                 "B": "B: menos inventario (servicio del 95\\,\\%)"}


# --- Datos de partida (tablas congeladas) -----------------------------------------
def demanda() -> tuple[float, float]:
    """Demanda total del periodo y cuota de las familias perecederas.

    Se reconstruye de la simulación: demanda = venta perdida / (1 − servicio). Se promedia
    entre modelos para reducir el efecto del redondeo de los CSV (error < 0,05 %).
    """
    t = tl.leer("stock_politicas_test")
    t = t[t["politica"].isin(MODELOS)].copy()
    t["demanda"] = t["venta_perdida"] / (1 - t["servicio_pct"] / 100)
    total = t[t["grupo"] == "Total"]["demanda"].mean()
    por_familia = t[~t["grupo"].isin(["Total", "Días con promoción"])] \
        .groupby("grupo")["demanda"].mean()
    cuota = 1 - por_familia[NO_PERECEDERAS].sum() / por_familia.sum()
    return total, cuota


def puntos_de_uso(total: float) -> pd.DataFrame:
    """Venta perdida y cobertura de cada modelo en los puntos de uso A y B."""
    t = tl.leer("stock_politicas_test")
    a = t[(t["grupo"] == "Total") & t["politica"].isin(MODELOS)].set_index("politica")
    filas = [{"punto": "A", "politica": p, "venta_perdida": a.loc[p, "venta_perdida"],
              "cobertura": a.loc[p, "cobertura_dias"]} for p in MODELOS]
    cob_b = tl.cobertura_objetivo(SERVICIO_B)
    filas += [{"punto": "B", "politica": p, "venta_perdida": (1 - SERVICIO_B / 100) * total,
               "cobertura": cob_b[p]} for p in MODELOS]
    return pd.DataFrame(filas)


# --- Costes y ahorro ----------------------------------------------------------------
def costes(puntos: pd.DataFrame, total: float, cuota: float, s: dict) -> pd.DataFrame:
    """Coste anual (€) de cada componente para cada modelo y punto de uso."""
    coste_producto = s["precio"] * (1 - s["margen"])
    diaria = total / DIAS
    cob_ref = puntos.query("punto == 'A' and politica == @REFERENCIA")["cobertura"].iloc[0]
    c = puntos.copy()
    c["margen_perdido"] = c["venta_perdida"] * s["precio"] * s["margen"]
    c["mantenimiento"] = c["cobertura"] * diaria * coste_producto * s["tasa_mantenimiento"] * DIAS / 365
    c["desperdicio"] = s["merma"] * (c["cobertura"] / cob_ref) * total * cuota * coste_producto
    componentes = ["margen_perdido", "mantenimiento", "desperdicio"]
    c[componentes] = c[componentes] * ANUAL
    c["total"] = c[componentes].sum(axis=1)
    return c


def ahorro(c: pd.DataFrame) -> pd.DataFrame:
    """Ahorro anual de LightGBM respecto a cada modelo comparado, por componente."""
    filas = []
    columnas = ["margen_perdido", "mantenimiento", "desperdicio", "total"]
    for punto in ("A", "B"):
        t = c[c["punto"] == punto].set_index("politica")
        for ref in COMPARADOS:
            fila = {"punto": punto, "referencia": ref}
            fila.update((t.loc[ref, columnas] - t.loc["lightgbm", columnas]).to_dict())
            fila["total_por_tienda"] = fila["total"] / TIENDAS
            fila["ahorro_pct"] = 100 * fila["total"] / t.loc[ref, "total"]
            filas.append(fila)
    return pd.DataFrame(filas)


def rentabilidad(ahorro_anual: float, s: dict) -> dict:
    """Inversión, coste anual y rentabilidad a ANIOS años de un ahorro anual dado."""
    inversion = s["horas_desarrollo"] * s["coste_hora"] + s["horas_formacion"] * s["coste_hora_personal"]
    coste_anual = 12 * s["horas_mantenimiento_mes"] * s["coste_hora"] + s["infraestructura"]
    neto = ahorro_anual - coste_anual
    van = -inversion + sum(neto / (1 + s["descuento"]) ** t for t in range(1, ANIOS + 1))
    anualidad = sum(1 / (1 + s["descuento"]) ** t for t in range(1, ANIOS + 1))
    ahorro_minimo = coste_anual + inversion / anualidad        # ahorro anual con VAN = 0
    return {"inversion": inversion, "coste_anual": coste_anual, "beneficio_neto_anual": neto,
            "ahorro_minimo": ahorro_minimo,
            "recuperacion_meses": 12 * inversion / neto if neto > 0 else np.nan,
            "roi_pct": 100 * (ANIOS * neto - inversion) / inversion, "van": van}


def calcular() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Costes por modelo, ahorro de LightGBM y rentabilidad, para los tres escenarios.

    La rentabilidad se calcula frente a la media móvil (práctica habitual) con el menor
    ahorro de los dos puntos de uso (criterio prudente), para la cadena de 18 tiendas y
    para una sola tienda (escala de pyme; mismos costes de implantación).
    """
    total, cuota = demanda()
    puntos = puntos_de_uso(total)
    todos_costes, todos_ahorros, todas_rentab = [], [], []
    for nombre, s in ESCENARIOS.items():
        c = costes(puntos, total, cuota, s).assign(escenario=nombre)
        a = ahorro(c).assign(escenario=nombre)
        prudente = a[a["referencia"] == REFERENCIA]["total"].min()
        for escala, valor in (("cadena", prudente), ("tienda", prudente / TIENDAS)):
            fila = {"escenario": nombre, "escala": escala, "ahorro_anual": valor,
                    **rentabilidad(valor, s)}
            # Tamaño mínimo para que el sistema sea rentable a ANIOS años (VAN = 0),
            # en % del volumen de una tienda media del alcance (el ahorro es proporcional).
            fila["tamano_minimo_pct"] = 100 * fila["ahorro_minimo"] / (prudente / TIENDAS)
            todas_rentab.append(fila)
        todos_costes.append(c)
        todos_ahorros.append(a)
    print(f"Demanda del periodo: {total:,.0f} unidades/kg en {DIAS} días "
          f"({total / DIAS:,.0f} al día); cuota perecedera: {100 * cuota:.1f} %")
    return pd.concat(todos_costes), pd.concat(todos_ahorros), pd.DataFrame(todas_rentab)


# --- Tablas LaTeX -------------------------------------------------------------------
def euros(valor: float, decimales: int = 0) -> str:
    return tl.num(valor, decimales)


def tabla_supuestos() -> str:
    """Supuestos de los tres escenarios (Capítulo 3)."""
    filas_def = [
        ("Precio medio de venta (euros por unidad o kg)", "precio", 2, 1),
        ("Margen bruto (\\% del precio)", "margen", 1, 100),
        ("Coste anual de mantener inventario (\\% del coste)", "tasa_mantenimiento", 0, 100),
        ("Merma de perecederos con la práctica habitual (\\% de la venta)", "merma", 0, 100),
        ("Horas de desarrollo", "horas_desarrollo", 0, 1),
        ("Coste por hora de la analista de datos (euros)", "coste_hora", 0, 1),
        ("Horas de formación del personal", "horas_formacion", 0, 1),
        ("Coste por hora del personal (euros)", "coste_hora_personal", 0, 1),
        ("Horas de mantenimiento al mes", "horas_mantenimiento_mes", 0, 1),
        ("Infraestructura (euros al año)", "infraestructura", 0, 1),
        ("Tasa de descuento (\\%)", "descuento", 0, 100),
    ]
    filas = [[texto] + [tl.num(ESCENARIOS[e][clave] * factor, dec) for e in ESCENARIOS]
             for texto, clave, dec, factor in filas_def]
    return tl.entorno(
        "economia_supuestos", "Supuestos de la valoración económica por escenario", "lrrr",
        ["Parámetro & Pesimista & Central & Optimista \\\\"], filas,
        "Pesimista: supuestos que reducen el ahorro o aumentan el coste; optimista, al contrario. "
        "El escenario central se toma como referencia.")


def tabla_ahorro(resultados: pd.DataFrame) -> str:
    """Ahorro anual de LightGBM por componente, escenario central (Capítulo 4)."""
    r = resultados[resultados["escenario"] == "central"].set_index(["punto", "referencia"])
    orden = [(p, ref) for p in ("A", "B") for ref in COMPARADOS]
    conceptos = [("Margen recuperado (menos venta perdida)", "margen_perdido", 0),
                 ("Menor coste de mantener inventario", "mantenimiento", 0),
                 ("Menor desperdicio", "desperdicio", 0),
                 ("\\textbf{Ahorro anual total}", "total", 0),
                 ("Ahorro anual por tienda", "total_por_tienda", 0),
                 ("Ahorro sobre el coste de la referencia (\\%)", "ahorro_pct", 1)]
    filas = []
    for texto, col, dec in conceptos:
        celdas = [tl.num(r.loc[k, col], dec) for k in orden]
        if col == "total":
            celdas = [f"\\textbf{{{x}}}" for x in celdas]
        filas.append([texto] + celdas)
    return tl.entorno(
        "economia_ahorro", "Ahorro anual de LightGBM por componente (euros, escenario central)",
        "lrrrr",
        ["& \\multicolumn{2}{c}{A: más servicio} & \\multicolumn{2}{c}{B: menos inventario} \\\\",
         "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}",
         "Concepto & frente a MM & frente a ETS & frente a MM & frente a ETS \\\\"],
        filas,
        "18 tiendas y 7 familias; periodo de prueba de 16 días llevado a un año. MM: media móvil "
        "de 28 días. A: todos los modelos con $z = 1{,}65$; B: todos con un servicio del 95\\,\\%. "
        "A y B son alternativas y no se suman. Valores negativos: LightGBM cuesta más en ese concepto.",
        separacion="4pt")


def tabla_rentabilidad(rentab: pd.DataFrame) -> str:
    """Rentabilidad frente a la media móvil por escenario, para la cadena y una tienda (Cap. 4)."""
    r = rentab.set_index(["escala", "escenario"])
    conceptos = [("Ahorro anual (el menor de A y B)", "ahorro_anual", 0),
                 ("Inversión inicial", "inversion", 0),
                 ("Coste anual del sistema", "coste_anual", 0),
                 ("Beneficio neto anual", "beneficio_neto_anual", 0),
                 ("Periodo de recuperación (meses)", "recuperacion_meses", 1),
                 (f"ROI a {ANIOS} años (\\%)", "roi_pct", 0),
                 (f"VAN a {ANIOS} años", "van", 0)]
    minimo = ("Tamaño mínimo rentable (\\% de una tienda media)", "tamano_minimo_pct", 0)
    titulos = {"cadena": f"Cadena de {TIENDAS} tiendas", "tienda": "Una tienda (escala de pyme)"}
    filas = []
    for escala in ("cadena", "tienda"):
        filas.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{{titulos[escala]}}}}} \\\\")
        for texto, col, dec in conceptos:
            filas.append([texto] + [tl.num(r.loc[(escala, e), col], dec) for e in ESCENARIOS])
        if escala == "tienda":
            texto, col, dec = minimo
            filas.append([texto] + [tl.num(r.loc[(escala, e), col], dec) for e in ESCENARIOS])
        if escala == "cadena":
            filas.append("\\midrule")
    return tl.entorno(
        "economia_rentabilidad", "Rentabilidad de implantar el sistema frente a la media móvil (euros)",
        "lrrr", ["Indicador & Pesimista & Central & Optimista \\\\"], filas,
        f"Ahorro: el menor de los dos puntos de uso de la Tabla~\\ref{{tab:economia_ahorro}} "
        f"(criterio prudente). Inversión inicial: desarrollo y formación; coste anual: "
        f"mantenimiento del sistema e infraestructura, iguales para una tienda que para la cadena. "
        f"ROI: (beneficio neto de {ANIOS} años $-$ inversión) / inversión. VAN con una tasa de "
        f"descuento del 5\\,\\%. Tamaño mínimo: volumen de venta, en porcentaje del de una "
        f"tienda media del alcance, con el que el VAN a {ANIOS} años es nulo.")


def main():
    """Calcula la valoración, guarda los CSV y genera las tres tablas LaTeX."""
    c, a, r = calcular()
    c.round(2).to_csv(config.TABLES_DIR / "economia_costes.csv", index=False)
    a.round(2).to_csv(config.TABLES_DIR / "economia_ahorro.csv", index=False)
    r.round(2).to_csv(config.TABLES_DIR / "economia_rentabilidad.csv", index=False)
    for nombre, texto in (("economia_supuestos", tabla_supuestos()),
                          ("economia_ahorro", tabla_ahorro(a)),
                          ("economia_rentabilidad", tabla_rentabilidad(r))):
        tl.guardar(nombre, texto.replace("src/tablas_latex.py", "src/economia.py", 1))

    pd.set_option("display.width", 200)
    print("\nCoste anual por modelo (€), escenario central:")
    cc = c[c["escenario"] == "central"].set_index(["punto", "politica"])
    print(cc[["cobertura", "margen_perdido", "mantenimiento", "desperdicio", "total"]].round(2).to_string())
    print("\nAhorro anual de LightGBM (€):")
    print(a[["escenario", "punto", "referencia", "margen_perdido", "mantenimiento", "desperdicio",
             "total", "total_por_tienda", "ahorro_pct"]].round(1).to_string(index=False))
    print("\nRentabilidad frente a la media móvil:")
    print(r.round(1).to_string(index=False))


if __name__ == "__main__":
    main()