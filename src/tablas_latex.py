"""Tablas de la memoria en LaTeX, generadas desde reports/tables (Día 15).

Cada tabla se escribe en reports/tables/latex/<nombre>.tex con su entorno table
completo (caption, label, booktabs), lista para incluir en Overleaf con
\\input{tablas/<nombre>}. Ninguna cifra se copia a mano: todas salen de los CSV
(o de los .json de models/); la única excepción es la evolución del modelo,
documentada abajo.

Formato: coma decimal, espacio fino en los miles (3\\,864\\,732), signo con $-$ y
$+$, mejor valor de cada columna en negrita. Requiere en el preámbulo:
\\usepackage{booktabs}.

Uso:  python -m src.tablas_latex
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

DESTINO = config.TABLES_DIR / "latex"
MODELOS = ["naive_estacional", "media_movil_28", "estadistico", "lightgbm_sin_promo", "lightgbm"]
NOMBRES = {"naive_estacional": "Naive estacional", "media_movil_28": "Media móvil 28 días",
           "estadistico": "ETS", "lightgbm_sin_promo": "LightGBM sin promoción",
           "lightgbm": "LightGBM", "perfecta": "Previsión perfecta"}
FAMILIAS = ["DAIRY", "DELI", "EGGS", "FROZEN FOODS", "MEATS", "POULTRY", "PREPARED FOODS"]


# --- Formato de números ------------------------------------------------------
def num(valor: float, decimales: int = 1, signo: bool = False) -> str:
    """Número en formato español para LaTeX: coma decimal, espacio fino en miles, signo opcional."""
    if pd.isna(valor):
        return "---"
    texto = f"{abs(valor):,.{decimales}f}"                 # 3,864,732.5 (formato inglés)
    texto = texto.replace(",", "\\,").replace(".", ",")    # 3\,864\,732,5
    if valor < 0 and round(abs(valor), decimales) != 0:
        return f"$-${texto}"
    return f"$+${texto}" if signo and round(valor, decimales) != 0 else texto


def negrita_mejor(valores: pd.Series, textos: list[str], criterio: str = "min") -> list[str]:
    """Pone en negrita el mejor valor de una columna (min, max o abs = más cerca de 0)."""
    v = valores.abs() if criterio == "abs" else valores
    mejor = v.max() if criterio == "max" else v.min()
    return [f"\\textbf{{{t}}}" if np.isclose(x, mejor) else t for x, t in zip(v, textos)]


def codigo(nombre: str) -> str:
    """Nombre de variable en monoespaciada con los guiones bajos escapados."""
    return "\\texttt{" + nombre.replace("_", "\\_") + "}"


# --- Escritura ---------------------------------------------------------------
def entorno(nombre: str, titulo: str, columnas: str, cabecera: list[str],
            filas: list[list[str] | str], nota: str = "", separacion: str = "") -> str:
    """Tabla completa: filas = listas de celdas, o una cadena LaTeX tal cual (p. ej. \\midrule).

    separacion: espacio entre columnas (p. ej. "4pt") para tablas anchas; por defecto, el de LaTeX.
    """
    lineas = [
        f"% Generada por src/tablas_latex.py: no editar a mano",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\small",
        *([f"\\setlength{{\\tabcolsep}}{{{separacion}}}"] if separacion else []),
        f"\\caption{{{titulo}}}",
        f"\\label{{tab:{nombre}}}",
        f"\\begin{{tabular}}{{{columnas}}}",
        "\\toprule",
        *cabecera,
        "\\midrule",
    ]
    for fila in filas:
        lineas.append(fila if isinstance(fila, str) else " & ".join(fila) + " \\\\")
    lineas += ["\\bottomrule", "\\end{tabular}"]
    if nota:
        lineas += ["", "\\vspace{2pt}", f"\\parbox{{0.92\\linewidth}}{{\\footnotesize {nota}}}"]
    lineas.append("\\end{table}")
    return "\n".join(lineas) + "\n"


def guardar(nombre: str, texto: str) -> None:
    DESTINO.mkdir(parents=True, exist_ok=True)
    (DESTINO / f"{nombre}.tex").write_text(texto, encoding="utf-8")
    print(f"Guardada: latex/{nombre}.tex")


def leer(nombre: str) -> pd.DataFrame:
    return pd.read_csv(config.TABLES_DIR / f"{nombre}.csv")


# --- Tablas ------------------------------------------------------------------
def tabla_resultados(bloque: str) -> str:
    """WAPE, sesgo, MAE y RMSE totales de los cinco modelos en un bloque."""
    t = leer(f"resultados_{bloque}")
    t = t[t["segmento"] == "total"].set_index("modelo").loc[MODELOS]
    columnas = {
        "wape": negrita_mejor(t["wape"], [num(v) for v in t["wape"]]),
        "sesgo": negrita_mejor(t["sesgo"], [num(v, 1, True) for v in t["sesgo"]], "abs"),
        "mae": negrita_mejor(t["mae"], [num(v, 2) for v in t["mae"]]),
        "rmse": negrita_mejor(t["rmse"], [num(v, 2) for v in t["rmse"]]),
    }
    filas = [[NOMBRES[m]] + [columnas[c][i] for c in columnas] for i, m in enumerate(MODELOS)]
    nombre_bloque = {"validacion": "el conjunto de validación (15/07–30/07/2017)",
                     "test": "el conjunto de prueba (31/07–15/08/2017)"}[bloque]
    return entorno(
        f"resultados_{bloque}",
        f"Error de previsión de los modelos en {nombre_bloque}",
        "lrrrr",
        ["Modelo & WAPE (\\%) & Sesgo (\\%) & MAE & RMSE \\\\"],
        filas,
        f"{int(t['filas'].iloc[0]):,}".replace(",", "\\,") + " filas tienda-artículo-día. "
        "Sesgo positivo: exceso de previsión; negativo: defecto. MAE y RMSE en unidades "
        "(kilogramos en carnes y aves). En negrita, el mejor valor de cada columna.")


def tabla_familia() -> str:
    """WAPE por familia de ETS y LightGBM en validación y test."""
    datos = {}
    for bloque in ("validacion", "test"):
        t = leer(f"resultados_{bloque}")
        t = t[t["segmento"] == "family"]
        datos[bloque] = t.pivot(index="grupo", columns="modelo", values="wape").loc[FAMILIAS]
    filas = []
    for f in FAMILIAS:
        celdas = [f]
        for bloque in ("validacion", "test"):
            ets, lgbm = datos[bloque].loc[f, "estadistico"], datos[bloque].loc[f, "lightgbm"]
            textos = [num(ets), num(lgbm)]
            mejor = 0 if round(ets, 1) < round(lgbm, 1) else 1 if round(lgbm, 1) < round(ets, 1) else None
            if mejor is not None:
                textos[mejor] = f"\\textbf{{{textos[mejor]}}}"
            celdas += textos
        filas.append(celdas)
    return entorno(
        "wape_familia", "WAPE (\\%) por familia: ETS frente a LightGBM", "lrrrr",
        ["& \\multicolumn{2}{c}{Validación} & \\multicolumn{2}{c}{Prueba} \\\\",
         "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}",
         "Familia & ETS & LightGBM & ETS & LightGBM \\\\"],
        filas, "En negrita, el menor error de cada bloque.")


def tabla_acumulado() -> str:
    """WAPE de la demanda acumulada por serie (1, 2, 7 y 16 días): ETS frente a LightGBM."""
    bloques = {}
    for bloque, archivo in (("validacion", "error_acumulado"), ("test", "error_acumulado_test")):
        t = leer(archivo)
        t = t[t["grupo"] == "Total"]
        bloques[bloque] = t.pivot(index="dias", columns="modelo", values="wape")
    filas = []
    for d in bloques["test"].index:
        celdas = ["1 día" if d == 1 else f"{d} días"]
        for bloque in ("validacion", "test"):
            ets, lgbm = bloques[bloque].loc[d, "estadistico"], bloques[bloque].loc[d, "lightgbm"]
            celdas += [num(ets), f"\\textbf{{{num(lgbm)}}}", num(100 * (lgbm / ets - 1), 0, True)]
        filas.append(celdas)
    return entorno(
        "error_acumulado", "WAPE (\\%) de la demanda acumulada por serie según el periodo",
        "lrrrrrr",
        ["& \\multicolumn{3}{c}{Validación} & \\multicolumn{3}{c}{Prueba} \\\\",
         "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
         "Periodo & ETS & LightGBM & Dif. (\\%) & ETS & LightGBM & Dif. (\\%) \\\\"],
        filas,
        "Error de la suma de la demanda de cada serie tienda-artículo en bloques consecutivos "
        "de 1, 2, 7 y 16 días del horizonte (solo bloques completos). Dif.: variación relativa del WAPE de LightGBM respecto a ETS.")


def tabla_evolucion() -> str:
    """Evolución del modelo en validación.

    Excepción a la regla «todo desde CSV»: cada fila es una ejecución distinta del
    proceso de desarrollo (Días 9–12) cuyas predicciones no se conservan juntas.
    Cifras tomadas del documento de estado del TFM (sección 7), registradas al
    cerrar cada experimento.
    """
    etapas = [
        ("Regresión L2 sobre $\\log(1+y)$, parámetros iniciales", 40.2, -14.0),
        ("Objetivo Tweedie sobre unidades", 40.1, -0.1),
        ("Hiperparámetros optimizados (Optuna)", 39.6, -0.9),
        ("Ventanas de promoción sin fuga de información", 39.6, -1.5),
        ("Sistema combinado (días 1--7 y 8--16)", 39.3, -1.0),
    ]
    filas = [[str(i), texto, num(w), num(s, 1, True)] for i, (texto, w, s) in enumerate(etapas, 1)]
    filas[-1] = [f"\\textbf{{{c}}}" for c in filas[-1]]
    return entorno(
        "evolucion_modelo", "Evolución del modelo LightGBM durante el desarrollo (validación)",
        "clrr", ["& Configuración & WAPE (\\%) & Sesgo (\\%) \\\\"], filas,
        "Cada fila incorpora el cambio indicado sobre la anterior. Todas las decisiones se "
        "tomaron con el bloque de validación; el conjunto de prueba se evaluó una sola vez al final.")


def tabla_hiperparametros() -> str:
    """Hiperparámetros del modelo (Optuna) con el espacio de búsqueda y las iteraciones."""
    with open(config.MODELS_DIR / "optuna_tweedie.json") as f:
        optuna_res = json.load(f)
    with open(config.MODELS_DIR / "lgbm_final.json") as f:
        final = json.load(f)
    h = optuna_res["hiperparametros"]
    # Espacio de búsqueda: el definido en src/tuning.py (escala log donde se indica)
    filas = [
        [codigo("num_leaves"), "Hojas por árbol", "31--255 (log)", str(h["num_leaves"])],
        [codigo("min_data_in_leaf"), "Filas mínimas por hoja", "20--500 (log)",
         str(h["min_data_in_leaf"])],
        [codigo("feature_fraction"), "Fracción de variables por árbol", "0,5--1",
         num(h["feature_fraction"], 3)],
        [codigo("bagging_fraction"), "Fracción de filas por árbol", "0,5--1",
         num(h["bagging_fraction"], 3)],
        [codigo("lambda_l2"), "Regularización L2", "0,001--10 (log)", num(h["lambda_l2"], 2)],
        [codigo("tweedie_variance_power"), "Potencia de la varianza Tweedie", "1,1--1,7",
         num(h["tweedie_variance_power"], 3)],
        "\\midrule",
        [codigo("learning_rate"), "Tasa de aprendizaje", "fija", num(0.05, 2)],
        [codigo("bagging_freq"), "Remuestreo de filas cada iteración", "fija", "1"],
        ["Iteraciones", "Modelo ajustado (parada temprana)", "---",
         str(optuna_res["mejor_iteracion"])],
        ["", "Modelo final (× " + num(final["factor_filas"], 3) + ")", "---",
         str(final["iteraciones"])],
    ]
    return entorno(
        "hiperparametros", "Hiperparámetros del modelo LightGBM", "llcr",
        ["Parámetro & Descripción & Búsqueda & Valor \\\\"], filas,
        f"Búsqueda bayesiana con Optuna: {optuna_res['ensayos_realizados']} ensayos, "
        f"elegido el ensayo {optuna_res['ensayo']} (WAPE de validación "
        f"{num(optuna_res['wape'], 1)}\\,\\%). Semilla {config.SEED}. El modelo final se "
        "entrena con entrenamiento y validación y escala las iteraciones por la proporción de filas.")


def tabla_shap(n: int = 10) -> str:
    """Importancia de las variables según |SHAP| medio, junto a la ganancia de LightGBM."""
    t = leer("shap_importancia").head(n)
    filas = [[str(r.puesto_shap), codigo(r.variable), num(r.shap_pct), num(r.ganancia_pct),
              str(r.puesto_ganancia)] for r in t.itertuples()]
    return entorno(
        "shap_importancia", f"Las {n} variables más importantes según SHAP (validación)",
        "clrrc",
        ["Puesto & Variable & $|\\text{SHAP}|$ medio (\\%) & Ganancia (\\%) & Puesto ganancia \\\\"],
        filas,
        "Porcentaje sobre el total de cada medida. SHAP calculado sobre una muestra de "
        "100\\,000 filas de validación; la ganancia es la importancia interna de LightGBM.")


def tabla_promocion() -> str:
    """WAPE y sesgo en días con y sin promoción, por modelo, en validación y test."""
    filas = []
    for bloque, titulo in (("validacion", "Validación"), ("test", "Prueba")):
        t = leer(f"promo_error_{bloque}")
        t = t[t["promocion"].notna() & t["family"].isna()]
        t = t.pivot(index="modelo", columns="promocion", values=["wape", "sesgo"]).loc[MODELOS]
        filas.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{titulo}}}}} \\\\")
        cols = {}
        for p in ("con promoción", "sin promoción"):
            cols[("wape", p)] = negrita_mejor(t[("wape", p)], [num(v) for v in t[("wape", p)]])
            cols[("sesgo", p)] = negrita_mejor(t[("sesgo", p)],
                                               [num(v, 1, True) for v in t[("sesgo", p)]], "abs")
        orden = [("wape", "con promoción"), ("sesgo", "con promoción"),
                 ("wape", "sin promoción"), ("sesgo", "sin promoción")]
        for i, m in enumerate(MODELOS):
            filas.append(["\\quad " + NOMBRES[m]] + [cols[c][i] for c in orden])
        if bloque == "validacion":
            filas.append("\\midrule")
    return entorno(
        "error_promocion", "Error en los días con y sin promoción", "lrrrr",
        ["& \\multicolumn{2}{c}{Días con promoción} & \\multicolumn{2}{c}{Días sin promoción} \\\\",
         "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}",
         "Modelo & WAPE (\\%) & Sesgo (\\%) & WAPE (\\%) & Sesgo (\\%) \\\\"],
        filas, "En negrita, el mejor valor de cada columna en cada bloque (sesgo: el más próximo a 0).")


def tabla_incremento() -> str:
    """Incremento promocional no anticipado por la historia, corregido por nivel."""
    t = pd.read_csv(config.TABLES_DIR / "incremento_promocional_ajustado.csv",
                    header=[0, 1], index_col=0)
    t = t.loc[FAMILIAS + ["Total"]]
    filas = []
    for f in FAMILIAS + ["Total"]:
        etiqueta = f + ("$^{a}$" if f == "PREPARED FOODS" else "")
        celdas = [etiqueta]
        for bloque in ("validacion", "test"):
            celdas += [num(t.loc[f, (bloque, "con promoción")], 1, True),
                       num(t.loc[f, (bloque, "sin promoción")], 1, True),
                       f"\\textbf{{{num(t.loc[f, (bloque, 'incremento_ajustado')], 1, True)}}}"]
        if f == "Total":
            filas.append("\\midrule")
        filas.append(celdas)
    return entorno(
        "incremento_promocional", "Incremento de la demanda en promoción no anticipado por la historia",
        "lrrrrrr",
        ["& \\multicolumn{3}{c}{Validación} & \\multicolumn{3}{c}{Prueba} \\\\",
         "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
         "Familia & Sesgo con & Sesgo sin & Incremento & Sesgo con & Sesgo sin & Incremento \\\\"],
        filas,
        "Sesgo (\\%) del sistema LightGBM sin variables de promoción en los días con y sin "
        "promoción; incremento (\\%) $= (1 + \\text{sesgo sin})/(1 + \\text{sesgo con}) - 1$, "
        "que cancela el cambio de nivel común a ambos tipos de día. "
        "$^{a}$~No interpretable: muy pocas filas con promoción.")


def tabla_stock() -> str:
    """Indicadores de la simulación de inventario en test con z = 1,65."""
    t = leer("stock_politicas_test")
    politicas = MODELOS + ["perfecta"]
    total = t[t["grupo"] == "Total"].set_index("politica").loc[politicas]
    promo = t[t["grupo"] == "Días con promoción"].set_index("politica").loc[politicas]
    modelos = total.index != "perfecta"                     # la cota no compite por la negrita

    def columna(serie, dec, criterio):
        textos = [num(v, dec) for v in serie]
        return negrita_mejor(serie[modelos], textos[:-1], criterio) + [textos[-1]]

    # Cobertura sin negrita: menos inventario no es mejor si el servicio también baja
    # (la comparación justa a igual servicio está en la tabla de cobertura)
    cols = [columna(total["servicio_pct"], 1, "max"), columna(total["dias_rotura_pct"], 1, "min"),
            [num(v, 2) for v in total["cobertura_dias"]], columna(promo["servicio_pct"], 1, "max"),
            columna(promo["dias_rotura_pct"], 1, "min")]
    filas = [[NOMBRES[p]] + [c[i] for c in cols] for i, p in enumerate(politicas)]
    filas.insert(len(MODELOS), "\\midrule")
    return entorno(
        "stock_politicas", "Simulación de inventario en el conjunto de prueba por política de previsión ($z = 1{,}65$)",
        "lrrrrr",
        ["& \\multicolumn{3}{c}{Total} & \\multicolumn{2}{c}{Días con promoción} \\\\",
         "\\cmidrule(lr){2-4} \\cmidrule(lr){5-6}",
         "Política & Servicio (\\%) & Roturas (\\%) & Cobertura (días) "
         "& Servicio (\\%) & Roturas (\\%) \\\\"],
        filas,
        "Revisión diaria, plazo de reposición de 2 días, venta perdida. Servicio: porcentaje de "
        "la demanda servida; roturas: porcentaje de días tienda-artículo con demanda no servida; "
        "cobertura: stock medio al cierre en días de demanda. En negrita, el mejor valor entre "
        "los modelos; la previsión perfecta es la cota de referencia.", separacion="4pt")


def cobertura_objetivo(servicio: float = 95.0) -> pd.Series:
    """Cobertura necesaria para un nivel de servicio, por interpolación lineal en la curva."""
    curva = leer("stock_curva_test")
    resultado = {}
    for p in MODELOS:
        t = curva[curva["politica"] == p].sort_values("servicio_pct")
        resultado[p] = np.interp(servicio, t["servicio_pct"], t["cobertura_dias"])
    return pd.Series(resultado)


def tabla_cobertura(servicio: float = 95.0) -> str:
    """Inventario necesario para el mismo nivel de servicio y ahorro de LightGBM frente a cada modelo."""
    c = cobertura_objetivo(servicio)
    lgbm = c["lightgbm"]
    filas = []
    for m in MODELOS:
        ahorro = "---" if m == "lightgbm" else num(100 * (lgbm / c[m] - 1), 0, True)
        texto = num(c[m], 2)
        filas.append([NOMBRES[m], f"\\textbf{{{texto}}}" if m == "lightgbm" else texto, ahorro])
    return entorno(
        "cobertura_servicio", f"Inventario necesario para un nivel de servicio del "
        f"{num(servicio, 0)}\\,\\% (prueba)", "lrr",
        ["Modelo & Cobertura (días) & Diferencia de LightGBM (\\%) \\\\"], filas,
        "Cobertura obtenida por interpolación lineal en la curva servicio--inventario "
        "(seis valores de $z$ entre 0 y 3).")


def main():
    """Genera todas las tablas LaTeX en reports/tables/latex."""
    tablas = {
        "resultados_validacion": tabla_resultados("validacion"),
        "resultados_test": tabla_resultados("test"),
        "wape_familia": tabla_familia(),
        "error_acumulado": tabla_acumulado(),
        "evolucion_modelo": tabla_evolucion(),
        "hiperparametros": tabla_hiperparametros(),
        "shap_importancia": tabla_shap(),
        "error_promocion": tabla_promocion(),
        "incremento_promocional": tabla_incremento(),
        "stock_politicas": tabla_stock(),
        "cobertura_servicio": tabla_cobertura(),
    }
    for nombre, texto in tablas.items():
        guardar(nombre, texto)
    print("\nCobertura para un 95 % de servicio (días):")
    print(cobertura_objetivo().round(2).to_string())


if __name__ == "__main__":
    main()