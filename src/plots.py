"""Estilo común de todas las figuras de la memoria.

Las figuras tienen que tener todas el mismo aspecto: mismos colores, tamaño de
letra, formato de los números (coma decimal) y el modelo principal destacado.
El estilo se define una sola vez aquí; cada módulo solo dibuja.
Las figuras se guardan en reports/figures (PDF vectorial).
"""
import locale
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from src import config

# Paleta categórica en orden fijo: la serie 1 siempre azul, la 2 naranja, etc.
COLORES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
           "#e87ba4", "#008300", "#6250d6", "#e34948"]
TEXTO = "#52514e"
DESTACADO = "lightgbm"                  # modelo principal: línea más gruesa y por encima
PORCENTAJE = " %"                       # en español, el % va separado del número


def _coma_decimal() -> bool:
    """Configuración regional española para los números (coma decimal en los ejes).

    Solo cambia LC_NUMERIC; los nombres disponibles dependen del sistema operativo.
    """
    for nombre in ("es_ES.UTF-8", "es_ES.utf8", "es_ES"):
        try:
            locale.setlocale(locale.LC_NUMERIC, nombre)
            return True
        except locale.Error:
            continue
    warnings.warn("No se encontró la configuración regional es_ES: los ejes usarán punto decimal")
    return False


def aplicar_estilo():
    """Estilo sobrio para publicación: ejes discretos, rejilla suave en y y coma decimal."""
    plt.rcParams.update({                       # configuración global de matplotlib
        "figure.figsize": (8, 3.5),
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b5b4ae",
        "axes.labelcolor": TEXTO,
        "xtick.color": TEXTO,
        "ytick.color": TEXTO,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e6e5e0",
        "lines.linewidth": 1.2,
        "axes.prop_cycle": plt.cycler(color=COLORES),
        "savefig.bbox": "tight",
        "axes.axisbelow": True,
        "axes.formatter.use_locale": _coma_decimal(),   # números de los ejes con coma
    })


def num(valor: float, decimales: int = 1) -> str:
    """Número como texto con coma decimal: num(36.81) → '36,8'."""
    return f"{valor:.{decimales}f}".replace(".", ",")


def fmt(decimales: int = 1):
    """Formato para ax.bar_label con coma decimal (bar_label admite una función)."""
    return lambda valor: num(valor, decimales)


def porcentaje(escala: float = 1.0) -> PercentFormatter:
    """Eje en %, sin decimales y con el espacio delante del símbolo."""
    return PercentFormatter(escala, decimals=0, symbol=PORCENTAJE)


def estilo_modelo(modelo: str) -> dict:
    """Grosor y orden de dibujo de la línea de un modelo: el principal, destacado."""
    if modelo == DESTACADO:
        return {"linewidth": 2.2, "zorder": 3}
    return {"linewidth": 1.1, "zorder": 2}


def guardar(fig, nombre):
    """Guarda la figura en PDF (vectorial, se ve nítida en Overleaf a cualquier tamaño)."""
    ruta = config.FIGURES_DIR / f"{nombre}.pdf"
    fig.savefig(ruta)
    print("Guardada:", ruta.name)


def mapa_calor(tabla: pd.DataFrame, etiqueta_barra: str,
               etiqueta_x: str = "Tienda") -> plt.Figure:
    """Mapa de calor de una tabla de proporciones (filas × columnas).

    Escribe el valor en % dentro de cada celda; las celdas vacías (NaN)
    quedan en blanco.
    """
    fig, ax = plt.subplots(figsize=(10, 3.8))
    im = ax.imshow(tabla.to_numpy(dtype=float), cmap="Blues",
                   aspect="auto", vmin=0)

    # Ejes: una marca por columna y por fila, con sus nombres
    ax.set_xticks(range(tabla.shape[1]), labels=tabla.columns)
    ax.set_yticks(range(tabla.shape[0]), labels=tabla.index)
    ax.set_xlabel(etiqueta_x)
    ax.grid(False)  # la rejilla del estilo general se ve mal sobre celdas

    # Valor dentro de cada celda; blanco sobre colores oscuros
    umbral = 0.6 * tabla.max().max()
    for i in range(tabla.shape[0]):
        for j in range(tabla.shape[1]):
            valor = tabla.iat[i, j]
            if pd.notna(valor):
                ax.text(j, i, f"{valor * 100:.0f}", ha="center", va="center",
                        fontsize=7,
                        color="white" if valor > umbral else "#333333")

    barra = fig.colorbar(im, ax=ax, format=porcentaje())
    barra.set_label(etiqueta_barra)
    fig.tight_layout()
    return fig


def barras_apiladas(tabla: pd.DataFrame, etiqueta_x: str) -> plt.Figure:
    """Barras horizontales apiladas al 100 % (cada fila de la tabla suma 1).

    Una barra por fila y un color por columna; escribe el % en los
    segmentos de al menos el 6 %.
    """
    fig, ax = plt.subplots(figsize=(8, 3.8))
    izquierda = np.zeros(len(tabla))   # dónde empieza cada segmento

    for k, columna in enumerate(tabla.columns):
        valores = tabla[columna].to_numpy()
        ax.barh(tabla.index.astype(str), valores, left=izquierda,
                height=0.6, color=COLORES[k], label=columna)
        for y, (x0, v) in enumerate(zip(izquierda, valores)):
            if v >= 0.06:
                ax.text(x0 + v / 2, y, f"{v * 100:.0f}", ha="center", va="center",
                        fontsize=8, color="white" if k < 3 else TEXTO)
        izquierda += valores           # el siguiente segmento empieza donde acaba este

    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(porcentaje())
    ax.set_xlabel(etiqueta_x)
    ax.grid(False)
    ax.legend(ncols=len(tabla.columns), frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    return fig