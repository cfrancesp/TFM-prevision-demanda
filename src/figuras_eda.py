"""Figuras del análisis exploratorio (fig01–fig10), fuera de los notebooks.

Mismo cálculo que los notebooks 03_rejilla_eda (fig01–fig08) y
04_promos_intermitencia (fig09–fig10), con el estilo común de plots
(coma decimal). Así todas las figuras de la memoria se regeneran con un comando.

- fig01–fig04: agregado diario tienda-familia de todo el país (agg_daily_store_family).
- fig05–fig08: rejilla de Quito completa (como en el notebook 03).
- fig09–fig10: rejilla sin los días de cierre general (como en el notebook 04).

Uso:  python -m src.figuras_eda
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, plots
from src.eda import clasificar_demanda, filtrar_dias_validos, incremento_bruto, proporcion_promo

DIAS = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]
MESES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun",
         "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
TIPOS = ["Suave", "Errática", "Intermitente", "Irregular"]


# --- Serie nacional (fig01–fig04) ---------------------------------------------
def venta_diaria() -> pd.Series:
    """Unidades vendidas por día en todo el país (millones)."""
    agg = pd.read_parquet(config.PROCESSED_DIR / "agg_daily_store_family.parquet")
    agg["date"] = pd.to_datetime(agg["date"])
    return agg.groupby("date")["unit_sales"].sum() / 1e6


def indice_semanal(diario: pd.Series) -> pd.Series:
    """Venta del día / media centrada de 7 días, sin los 1 de enero (tiendas cerradas)."""
    serie = diario[~((diario.index.month == 1) & (diario.index.day == 1))]
    return (serie / serie.rolling(7, center=True).mean()).dropna()


def barras_indice(etiquetas, valores, etiqueta_y: str, figsize) -> plt.Figure:
    """Barras de un índice (1 = media) con el valor dentro de cada barra."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(etiquetas, valores, color=plots.COLORES[0], width=0.6)
    ax.axhline(1, color=plots.TEXTO, linewidth=1, linestyle="--")
    for x, v in zip(etiquetas, valores):
        ax.text(x, v - 0.03, plots.num(v, 2), ha="center", va="top", fontsize=9, color="white")
    ax.set_ylabel(etiqueta_y)
    ax.set_ylim(0, max(valores) * 1.15)
    return fig


def fig01(diario: pd.Series) -> plt.Figure:
    """Venta diaria total con el terremoto de abril de 2016 marcado."""
    fig, ax = plt.subplots()
    ax.plot(diario.index, diario.values, color=plots.COLORES[0], linewidth=0.8)
    terremoto = pd.Timestamp(config.EARTHQUAKE_DATE)
    ax.axvline(terremoto, color=plots.TEXTO, linestyle="--", linewidth=1)
    ax.annotate("Terremoto\n16/04/2016", xy=(terremoto, diario.max()),
                xytext=(6, 0), textcoords="offset points",
                va="top", fontsize=9, color=plots.TEXTO)
    ax.set_ylabel("Unidades vendidas (millones)")
    ax.set_xlim(diario.index.min(), diario.index.max())
    return fig


def fig02(indice: pd.Series) -> tuple[plt.Figure, pd.Series]:
    """Índice medio por día de la semana."""
    por_dia = indice.groupby(indice.index.dayofweek).mean()
    fig = barras_indice(DIAS, por_dia.values, "Índice de ventas (1 = media semanal)", (6, 3.5))
    return fig, por_dia


def fig03(diario: pd.Series) -> plt.Figure:
    """Índice mensual (años completos, hasta 2016) respecto a la media de su año."""
    serie = diario[~((diario.index.month == 1) & (diario.index.day == 1))]
    mensual = serie.resample("MS").mean()
    mensual = mensual[mensual.index.year <= 2016]
    indice_mes = mensual / mensual.groupby(mensual.index.year).transform("mean")
    por_mes = indice_mes.groupby(indice_mes.index.month).mean()
    return barras_indice(MESES, por_mes.values, "Índice de ventas (1 = media anual)", (8, 3.5))


def fig04(indice: pd.Series, por_dia: pd.Series) -> plt.Figure:
    """Índice por día del mes, sin el efecto del día de la semana ni diciembre."""
    ajustado = indice / indice.index.dayofweek.map(por_dia).values
    ajustado = ajustado[ajustado.index.month != 12]     # la Navidad distorsiona el fin de mes
    por_dia_mes = ajustado.groupby(ajustado.index.day).mean()

    dias_pago = [15, 30, 31]
    colores = [plots.COLORES[1] if d in dias_pago else plots.COLORES[0]
               for d in por_dia_mes.index]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(por_dia_mes.index, por_dia_mes.values, color=colores, width=0.7)
    ax.axhline(1, color=plots.TEXTO, linewidth=1, linestyle="--")
    ax.set_xlabel("Día del mes")
    ax.set_ylabel("Índice de ventas ajustado")
    ax.set_xticks(range(1, 32, 2))
    ax.set_ylim(0, por_dia_mes.max() * 1.15)
    ax.text(15, por_dia_mes.max() * 1.08, "Días de pago en naranja",
            ha="center", fontsize=9, color=plots.TEXTO)
    return fig


# --- Rejilla de Quito (fig05–fig08) ------------------------------------------
def fig05(rejilla: pd.DataFrame) -> plt.Figure:
    """Porcentaje de unidades vendidas por familia."""
    por_familia = rejilla.groupby("family", observed=True)["unit_sales"].sum().sort_values()
    pct = 100 * por_familia / por_familia.sum()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(pct.index.astype(str), pct.values, color=plots.COLORES[0], height=0.6)
    for y, v in enumerate(pct.values):
        ax.text(v + 0.5, y, plots.num(v, 1) + plots.PORCENTAJE, va="center",
                fontsize=9, color=plots.TEXTO)
    ax.set_xlabel("% de unidades vendidas (Quito, 2016–2017)")
    ax.set_xlim(0, pct.max() * 1.15)
    ax.grid(False, axis="y")
    ax.grid(True, axis="x")
    return fig


def fig06(rejilla: pd.DataFrame) -> plt.Figure:
    """Venta media diaria por artículo según el tipo de tienda."""
    por_tipo = rejilla.groupby("tipo_tienda", observed=True).agg(
        venta_media=("unit_sales", "mean"), tiendas=("store_nbr", "nunique"))
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(por_tipo.index.astype(str), por_tipo["venta_media"], color=plots.COLORES[0], width=0.6)
    for x, v, n in zip(por_tipo.index.astype(str), por_tipo["venta_media"], por_tipo["tiendas"]):
        ax.text(x, v, f"{plots.num(v, 1)}\n({n} tiendas)", ha="center", va="bottom",
                fontsize=9, color=plots.TEXTO)
    ax.set_xlabel("Tipo de tienda")
    ax.set_ylabel("Venta media diaria por artículo")
    ax.set_ylim(0, por_tipo["venta_media"].max() * 1.3)
    return fig


def fig07(rejilla: pd.DataFrame) -> plt.Figure:
    """Incremento mediano con promoción por familia y grupo de tienda (días con venta)."""
    inc = incremento_bruto(rejilla)
    inc["grupo_tienda"] = inc["tipo_tienda"].astype(str).map(config.GRUPOS_TIENDA)
    tabla = (inc.groupby(["family", "grupo_tienda"], observed=True)["incremento"]
                .median().unstack("grupo_tienda") * 100)
    orden = inc.groupby("family", observed=True)["incremento"].median().sort_values().index
    tabla = tabla.loc[orden]

    fig, ax = plt.subplots(figsize=(7, 3.8))
    y = np.arange(len(tabla))
    alto = 0.38
    ax.barh(y + alto / 2, tabla["A/D"], height=alto, color=plots.COLORES[0], label="Tiendas A/D")
    ax.barh(y - alto / 2, tabla["B/C"], height=alto, color=plots.COLORES[1], label="Tiendas B/C")
    ax.set_yticks(y, labels=tabla.index.astype(str))
    ax.axvline(0, color=plots.TEXTO, linewidth=0.8)
    ax.set_xlabel("Incremento mediano con promoción (%, días con venta)")
    ax.grid(False, axis="y")
    ax.grid(True, axis="x")
    ax.legend(frameon=False, loc="lower right")
    return fig


def fig08(rejilla: pd.DataFrame) -> plt.Figure:
    """Índice de ventas ajustado por día de la semana según el tipo de día (festivos)."""
    diario = rejilla.groupby("date")["unit_sales"].sum()
    cal = rejilla.groupby("date")[["festivo_nacional", "festivo_local", "evento"]].max()

    serie = diario[diario > 0]                                   # sin días de cierre
    indice = (serie / serie.rolling(7, center=True).mean()).dropna()
    efecto_dow = indice.groupby(indice.index.dayofweek).mean()
    ajustado = indice / indice.index.dayofweek.map(efecto_dow).values

    festivo = (cal["festivo_nacional"] | cal["festivo_local"]).astype(bool)
    vispera = festivo.shift(-1, fill_value=False)                # mañana es festivo
    tipo_dia = pd.Series("Normal", index=cal.index)
    tipo_dia[cal["evento"] == 1] = "Evento"
    tipo_dia[vispera & ~festivo] = "Víspera de festivo"
    tipo_dia[festivo] = "Festivo"

    orden = ["Normal", "Víspera de festivo", "Festivo", "Evento"]
    resumen = (ajustado.groupby(tipo_dia.reindex(ajustado.index))
                       .agg(["mean", "size"]).reindex(orden))

    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.bar(resumen.index, resumen["mean"], color=plots.COLORES[0], width=0.6)
    ax.axhline(1, color=plots.TEXTO, linewidth=1, linestyle="--")
    for x, v, n in zip(resumen.index, resumen["mean"], resumen["size"]):
        ax.text(x, v - 0.03, plots.num(v, 2), ha="center", va="top", fontsize=9, color="white")
        ax.text(x, 0.03, f"{n} días", ha="center", va="bottom", fontsize=8, color="white")
    ax.set_ylabel("Índice de ventas ajustado")
    ax.set_ylim(0, resumen["mean"].max() * 1.15)
    return fig


# --- Rejilla sin cierres (fig09–fig10) ----------------------------------------
def fig09(validos: pd.DataFrame) -> plt.Figure:
    """Mapa de calor: % de días con venta en promoción por familia y tienda."""
    prop_familia = proporcion_promo(validos, por=["family"])
    tabla = proporcion_promo(validos, por=["family", "store_nbr"]).unstack("store_nbr")
    orden = prop_familia.sort_values(ascending=False).index
    return plots.mapa_calor(tabla.loc[orden], etiqueta_barra="Días con venta en promoción")


def fig10(validos: pd.DataFrame) -> plt.Figure:
    """Reparto de tipos de demanda (Syntetos-Boylan) dentro de cada familia."""
    clases = clasificar_demanda(validos)
    tabla = (pd.crosstab(clases["family"], clases["tipo_demanda"], normalize="index")
               .reindex(columns=TIPOS).sort_values("Suave"))
    return plots.barras_apiladas(tabla, etiqueta_x="% de series de la familia")


def main():
    """Regenera fig01–fig10 en reports/figures."""
    plots.aplicar_estilo()
    diario = venta_diaria()
    indice = indice_semanal(diario)
    fig2, por_dia = fig02(indice)

    rejilla = pd.read_parquet(config.PROCESSED_DIR / "grid.parquet")
    validos = filtrar_dias_validos(rejilla)

    figuras = {
        "fig01_ventas_diarias_totales": fig01(diario),
        "fig02_estacionalidad_semanal": fig2,
        "fig03_estacionalidad_mensual": fig03(diario),
        "fig04_dias_de_pago": fig04(indice, por_dia),
        "fig05_ventas_por_familia": fig05(rejilla),
        "fig06_ventas_por_tipo_tienda": fig06(rejilla),
        "fig07_efecto_promocion": fig07(rejilla),
        "fig08_festivos": fig08(rejilla),
        "fig09_promo_familia_tienda": fig09(validos),
        "fig10_tipo_demanda": fig10(validos),
    }
    for nombre, fig in figuras.items():
        plots.guardar(fig, nombre)
        plt.close(fig)


if __name__ == "__main__":
    main()