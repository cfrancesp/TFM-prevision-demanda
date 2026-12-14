"""
FESTIVOS: se reutilizan las columnas que ya tienen la rejilla
        festivo_regional se elimina, porque vale o siempre en Pichincha
DÍA DE PAGO: en ecuador el sector público cobra el 15 y último día del mes
            crear día_pago y dias_desde_dobre (en EDA el efecto aparecía al día siguiente)

ATTRIBUTOS FUERA: ciudad porque siempre es quito, perishable todas perecederas excepto frozen,
                item_nbr tiene demasiados valores != y el modelo se sobreajustaría
                el nivel de cada artiuclo lo recogerán variables de historia del día 6
categóricas: store_nbr, tipo_tienda, cluster, family y class
PROMOCIONES Y DÍAS SIN VENTA: onpromotion se deja tal como está false los días que rellenemos
                            descartada ponerla vacío en esos días porque eso coincidiría con venta 0 
VENTANAS DE PROMOCIÓN: las marcas de promoción solo existen en días con venta (en los días sin venta se
                    rellenan con 0), así que revelan qué días se vendió. Por eso las ventanas de promoción
                    se desplazan HORIZONTE días, como las de ventas (comprobación de fuga del Día 12).
                    Solo onpromotion del día objetivo usa el calendario del horizonte.
EFECTO DE LA PROMOCIÓN POR SERIE: reacción histórica de cada serie a sus promociones (Día 12).
CÁLCULO EFICIENTE: la rejilla tiene todos los días seguidos de cada serie desde su primera venta
                las ventanas se calculan con sumas acumuladas por serie en lugar de bucles, más rápido           
"""


# VARIABLES DE CALENDARIO
# seis variables derivadas de la fecha
"""
dia_semana, dia_mes, mes, semana_anio, dia_pago, dias_desde_cobro
se guardarán como días enteros no como categóricas
elimina festivo_regional

Parte 1 (día 5) variables conocidas de antemano para cualquier día futuro (calendario, atributos estaticos y promociones)
Parte 2 (dia6) historia de ventas desplazada al menos el horizonte
"""

import math
import sys

import numpy as np
import pandas as pd

from src import config

# Claves que identifican una serie
CLAVES_SERIE = ["store_nbr", "item_nbr"]

# Atributos estáticos que LightGBM tratará como categóricas nativas
CATEGORICAS = ["store_nbr", "tipo_tienda", "cluster", "family", "class"]

def variables_calendario(df: pd.DataFrame) -> pd.DataFrame:
    """Añade variables de calendario derivadas de la columna `date`.

    Día de pago: 15 y último día del mes (sector público de Ecuador).
    Elimina `festivo_regional`, constante a 0 en Pichincha.
    """
    df = df.copy()          # no modificar la tabla original
    fecha = df["date"]
    dia = fecha.dt.day # dt da acceso a las partes de una fecha
    fin_mes = fecha.dt.is_month_end

    df["dia_semana"] = fecha.dt.day_of_week.astype("int8")          # 0 = lunes           # 0 = lunes
    df["dia_mes"] = dia.astype("int8")
    df["mes"] = fecha.dt.month.astype("int8")
    df["semana_anio"] = fecha.dt.isocalendar().week.astype("int8")  # semana ISO
    df["dia_pago"] = ((dia == 15) | fin_mes).astype("int8")

    # Días desde el último cobro: 0 el día de pago; del 1 al 14 cuenta desde
    # el fin de mes anterior; del 16 en adelante, desde el día 15
    df["dias_desde_cobro"] = np.where(
        fin_mes, 0, np.where(dia >= 15, dia - 15, dia)).astype("int8")

    return df.drop(columns="festivo_regional", errors="ignore")

# ATRIBUTOS ESTÁTICOS
# convertir en categóricas de LightGBM los atributos que no cambian en el tiempo
# LightGBM los trata como grupos, sin suponer un orden entre ellos

# esta conversión se aplicará al final de la construcción de variables en el main()
# ahora la aplciaremos sobre una copia


def variables_estaticas(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte los atributos estáticos en categóricas de LightGBM.

    Elimina `perishable`: en el alcance es redundante con `family`.
    Se aplica al final de la construcción de variables, porque los cálculos
    por serie agrupan por `store_nbr` como entero.
    """
    df = df.copy()
    for col in CATEGORICAS:
        df[col] = df[col].astype("category")
    return df.drop(columns="perishable", errors="ignore")



# VARIABLES DE PROMOCIÓN
# onpromotion 1 si el día objetivo está en promoción (calendario conocido)
# promo_14d, promo_28d: días en promoción en los 14 / 28 días que terminan en d − 16
# dias_desde_promo: días desde la última promoción con fecha ≤ d − 16
# (desplazadas como las ventas: las marcas de promoción solo existen en días con venta)

def comprobar_continuidad(df: pd.DataFrame) -> None:
    """Comprueba que cada serie tiene todos sus días, seguidos y en orden.

    Las ventanas calculadas por filas (cumsum, shift) solo equivalen a
    ventanas en días si se cumple esta condición.
    """
    salto = df.groupby(CLAVES_SERIE)["date"].diff().dropna()
    assert (salto == pd.Timedelta(days=1)).all(), \
        "Hay series con días ausentes o desordenados"


def variables_promocion(df: pd.DataFrame, ventanas=(14, 28),
                        desplazamiento: int = config.HORIZONTE) -> pd.DataFrame:
    """Variables de promoción.

    - onpromotion: promoción del día objetivo (0/1), del calendario conocido.
    - promo_{v}d: días en promoción en los v días que terminan en d − desplazamiento.
    - dias_desde_promo: días desde la última promoción con fecha ≤ d − desplazamiento
      (NaN si nunca).
    Las marcas de promoción solo existen en días con venta, así que revelan qué
    días se vendió: las ventanas se desplazan como las de ventas para no usar
    marcas de días del horizonte (comprobación de fuga del Día 12).
    Aplicar sobre la rejilla completa (con cierres).
    """
    df = df.sort_values(CLAVES_SERIE + ["date"]).reset_index(drop=True)
    comprobar_continuidad(df)

    df["onpromotion"] = df["onpromotion"].astype("int8")
    claves = [df[c] for c in CLAVES_SERIE]      # para agrupar columnas auxiliares

    # Días en promoción acumulados en la serie hasta cada día (incluido)
    acumulado = df["onpromotion"].astype("int32").groupby(claves).cumsum()
    hasta_d = acumulado.groupby(claves).shift(desplazamiento, fill_value=0)   # hasta d − despl.
    for v in ventanas:
        hasta_antes = acumulado.groupby(claves).shift(desplazamiento + v, fill_value=0)
        df[f"promo_{v}d"] = (hasta_d - hasta_antes).astype("int8")

    # Última promoción hasta d (ffill) y, desplazada, hasta d − desplazamiento
    fecha_promo = df["date"].where(df["onpromotion"] == 1)       # NaT si no hay promo
    ultima = fecha_promo.groupby(claves).ffill().groupby(claves).shift(desplazamiento)
    df["dias_desde_promo"] = (df["date"] - ultima).dt.days.astype("float32")

    return df


# UNIR LAS VARIABLES CONOCIDAS Y REVISAR EL RESULTADO
# una función que encadena las dos partes en el orden correcto, y una revisión final de filas, nulos, tipos y memoria
def variables_conocidas(rejilla: pd.DataFrame,
                        desplazamiento: int = config.HORIZONTE) -> pd.DataFrame:
    """Variables conocidas de antemano: calendario y promociones.

    Los atributos estáticos (variables_estaticas) se convierten al final de
    la construcción completa, después de las variables de historia.
    """
    rejilla = variables_calendario(rejilla)
    rejilla = variables_promocion(rejilla, desplazamiento=desplazamiento)
    return rejilla

def ventana_movil(df: pd.DataFrame, valores: pd.Series, ventana: int,
                  desplazamiento: int = config.HORIZONTE) -> tuple[pd.Series, pd.Series]:
    """Media y desviación de `valores` en los `ventana` días que terminan en d − desplazamiento.

    `df` debe estar ordenado por serie y fecha, con días seguidos (comprobar_continuidad).
    NaN en `valores` = día sin dato (no cuenta). Resultado NaN si la serie aún no tiene
    la ventana completa, o si no hay días con dato suficientes (1 para la media, 2 para
    la desviación).
    """
    claves = [df[c] for c in CLAVES_SERIE]
    x = valores.astype("float64").fillna(0)
    con_dato = valores.notna().astype("float64")

    # Sumas acumuladas por serie: valores, cuadrados y nº de días con dato
    acum = pd.DataFrame({"s": x, "q": x ** 2, "n": con_dato}).groupby(claves).cumsum()

    # Total en la ventana = acumulado hasta d − desplazamiento
    #                       − acumulado hasta d − desplazamiento − ventana
    g = acum.groupby(claves)
    total = g.shift(desplazamiento) - g.shift(desplazamiento + ventana, fill_value=0)

    media = total["s"] / total["n"]
    var = (total["q"] - total["n"] * media ** 2) / (total["n"] - 1)   # cuasivarianza
    desv = np.sqrt(var.clip(lower=0))       # clip evita negativos por redondeo

    # Ventana completa: la serie tiene días suficientes antes de d
    posicion = df.groupby(CLAVES_SERIE).cumcount()
    completa = posicion >= desplazamiento + ventana - 1

    media = media.where(completa & (total["n"] >= 1))
    desv = desv.where(completa & (total["n"] >= 2))
    return media.astype("float32"), desv.astype("float32")


def es_cierre(df: pd.DataFrame) -> pd.Series:
    """True en los días de cierre general (config.CIERRES)."""
    return df["date"].isin(pd.to_datetime(config.CIERRES))


# Historia de ventas (todas desplazadas al menos `desplazamiento` días; por defecto HORIZONTE)
def retardos_modelo(desplazamiento: int = config.HORIZONTE) -> tuple[int, ...]:
    """El desplazamiento y los cuatro múltiplos de 7 siguientes.

    16 → (16, 21, 28, 35, 42), los del modelo principal; 7 → (7, 14, 21, 28, 35).
    """
    semanas = [k for k in range(7, 100, 7) if k > desplazamiento]
    return (desplazamiento, *semanas[:4])


RETARDOS = retardos_modelo()
VENTANAS = (7, 14, 28, 56)

def variables_historia(df: pd.DataFrame, desplazamiento: int = config.HORIZONTE) -> pd.DataFrame:
    """Variables de historia de la serie, desplazadas al menos `desplazamiento` días.

    Se calculan sobre y = log1p(ventas). Los cierres no cuentan (NaN) y las
    ventanas incompletas quedan NaN. Aplicar sobre la rejilla completa.
    Con desplazamiento d, la previsión es válida para los días 1 a d del horizonte.
    """
    df = df.sort_values(CLAVES_SERIE + ["date"]).reset_index(drop=True)
    comprobar_continuidad(df)
    claves = [df[c] for c in CLAVES_SERIE]
    posicion = df.groupby(CLAVES_SERIE).cumcount()
    cierre = es_cierre(df)

    y = df["y"].where(~cierre)                                    # cierres = sin dato
    vendio = (df["unit_sales"] > 0).astype("float32").where(~cierre)

    # Retardos: los del modelo y los necesarios para el mismo día de la semana
    lags = retardos_modelo(desplazamiento)
    primero = 7 * math.ceil(desplazamiento / 7)          # primer múltiplo de 7 ≥ desplazamiento
    necesarios = sorted(set(lags) | set(range(primero, primero + 7 * 8, 7)))
    retardos = {k: y.groupby(claves).shift(k) for k in necesarios}
    for k in lags:
        df[f"y_lag_{k}"] = retardos[k].astype("float32")

    # Media del mismo día de la semana en 4 y 8 semanas: retardos 21, 28, 35… (con 16)
    for semanas in (4, 8):
        ks = range(primero, primero + 7 * semanas, 7)
        media = pd.concat([retardos[k] for k in ks], axis=1).mean(axis=1)
        df[f"y_dsem_{semanas}s"] = media.where(posicion >= max(ks)).astype("float32")

    # Medias y desviaciones móviles
    for w in VENTANAS:
        df[f"y_media_{w}"], df[f"y_desv_{w}"] = ventana_movil(df, y, w, desplazamiento)

    # Proporción de días con venta (la media de un 0/1 es una proporción)
    for w in (28, 56):
        df[f"prop_venta_{w}"], _ = ventana_movil(df, vendio, w, desplazamiento)

    return df


def comprobar_continuidad(df: pd.DataFrame, claves_serie: list[str] = CLAVES_SERIE) -> None:
    """Comprueba que cada serie tiene todos sus días, seguidos y en orden.

    Las ventanas calculadas por filas (cumsum, shift) solo equivalen a
    ventanas en días si se cumple esta condición.
    """
    salto = df.groupby(claves_serie, observed=True)["date"].diff().dropna()
    assert (salto == pd.Timedelta(days=1)).all(), \
        "Hay series con días ausentes o desordenados"


def ventana_movil(df: pd.DataFrame, valores: pd.Series, ventana: int,
                  desplazamiento: int = config.HORIZONTE,
                  claves_serie: list[str] = CLAVES_SERIE) -> tuple[pd.Series, pd.Series]:
    """Media y desviación de `valores` en los `ventana` días que terminan en d − desplazamiento.

    `df` debe estar ordenado por serie y fecha, con días seguidos (comprobar_continuidad).
    NaN en `valores` = día sin dato (no cuenta). Resultado NaN si la serie aún no tiene
    la ventana completa, o si no hay días con dato suficientes (1 para la media, 2 para
    la desviación).
    """
    claves = [df[c] for c in claves_serie]
    x = valores.astype("float64").fillna(0)
    con_dato = valores.notna().astype("float64")

    # Sumas acumuladas por serie: valores, cuadrados y nº de días con dato
    acum = (pd.DataFrame({"s": x, "q": x ** 2, "n": con_dato})
              .groupby(claves, observed=True).cumsum())

    # Total en la ventana = acumulado hasta d − desplazamiento
    #                       − acumulado hasta d − desplazamiento − ventana
    g = acum.groupby(claves, observed=True)
    total = g.shift(desplazamiento) - g.shift(desplazamiento + ventana, fill_value=0)

    media = total["s"] / total["n"]
    var = (total["q"] - total["n"] * media ** 2) / (total["n"] - 1)   # cuasivarianza
    desv = np.sqrt(var.clip(lower=0))       # clip evita negativos por redondeo

    # Ventana completa: la serie tiene días suficientes antes de d
    posicion = df.groupby(claves_serie, observed=True).cumcount()
    completa = posicion >= desplazamiento + ventana - 1

    media = media.where(completa & (total["n"] >= 1))
    desv = desv.where(completa & (total["n"] >= 2))
    return media.astype("float32"), desv.astype("float32")

# EFECTO HISTÓRICO DE LA PROMOCIÓN (Día 12)
VENTANA_EFECTO = 112          # 16 semanas de historia
MIN_DIAS_EFECTO = 3           # días mínimos con venta en cada situación
VARIABLES_EFECTO = ["efecto_promo_serie", "efecto_promo_tf"]


def contar_ventana(df: pd.DataFrame, mascara: pd.Series, ventana: int,
                   desplazamiento: int = config.HORIZONTE) -> pd.Series:
    """Nº de días que cumplen `mascara` en los `ventana` días que terminan en d − desplazamiento."""
    claves = [df[c] for c in CLAVES_SERIE]
    acum = mascara.astype("int32").groupby(claves).cumsum()
    g = acum.groupby(claves)
    return g.shift(desplazamiento, fill_value=0) - g.shift(desplazamiento + ventana, fill_value=0)


def variables_efecto_promo(df: pd.DataFrame, ventana: int = VENTANA_EFECTO) -> pd.DataFrame:
    """Reacción histórica de cada serie a la promoción (solo ventas de d − HORIZONTE o antes).

    - efecto_promo_serie: media de y (log1p) en días con venta y promoción menos media
      en días con venta sin promoción, en los `ventana` días que terminan en d − 16.
      NaN si hay menos de MIN_DIAS_EFECTO días en alguna de las dos situaciones.
      Está en logaritmos: 0,3 ≈ +35 %.
    - efecto_promo_tf: media de efecto_promo_serie de los artículos de la misma
      tienda × familia ese día (referencia para series con pocas promociones).
    Solo días con venta: la promoción no se observa en días sin venta (criterio del EDA).
    """
    df = df.sort_values(CLAVES_SERIE + ["date"]).reset_index(drop=True)
    comprobar_continuidad(df)
    vendio = (df["unit_sales"] > 0) & ~es_cierre(df)
    promo = df["onpromotion"] == 1
    con, sin = vendio & promo, vendio & ~promo

    media_con, _ = ventana_movil(df, df["y"].where(con), ventana)
    media_sin, _ = ventana_movil(df, df["y"].where(sin), ventana)
    suficientes = ((contar_ventana(df, con, ventana) >= MIN_DIAS_EFECTO)
                   & (contar_ventana(df, sin, ventana) >= MIN_DIAS_EFECTO))
    df["efecto_promo_serie"] = (media_con - media_sin).where(suficientes).astype("float32")

    df["efecto_promo_tf"] = (df.groupby(["store_nbr", "family", "date"], observed=True)
                               ["efecto_promo_serie"].transform("mean").astype("float32"))
    return df

def variables_agregadas(df: pd.DataFrame, desplazamiento: int = config.HORIZONTE) -> pd.DataFrame:
    """Nivel reciente de la tienda × familia (todos sus artículos).

    Media de log1p(venta diaria total) en 7 y 28 días, desplazada
    `desplazamiento` días; los cierres no cuentan.
    """
    claves_tf = ["store_nbr", "family"]
    agg = (df.groupby(claves_tf + ["date"], observed=True)["unit_sales"].sum()
             .reset_index()
             .sort_values(claves_tf + ["date"])
             .reset_index(drop=True))
    comprobar_continuidad(agg, claves_tf)

    valores = np.log1p(agg["unit_sales"]).where(~es_cierre(agg))
    for w in (7, 28):
        agg[f"tf_media_{w}"], _ = ventana_movil(agg, valores, w, desplazamiento,
                                                claves_serie=claves_tf)

    # Unir a cada fila de la rejilla su tienda × familia × día
    return df.merge(agg.drop(columns="unit_sales"), on=claves_tf + ["date"], how="left")

def construir(rejilla: pd.DataFrame, desplazamiento: int = config.HORIZONTE) -> pd.DataFrame:
    """Todas las variables sobre la rejilla completa (con cierres).

    Orden: conocidas de antemano → historia de la serie → agregados tienda × familia.
    Las categóricas (variables_estaticas) se convierten después.
    desplazamiento: días hacia atrás de toda la información de ventas y de las
    ventanas de promoción (16 = modelo principal; 7 = modelo de los días 1–7).
    """
    rejilla = variables_conocidas(rejilla, desplazamiento)
    rejilla = variables_historia(rejilla, desplazamiento)
    rejilla = variables_efecto_promo(rejilla)      # descartadas del modelo (NO_VARIABLES)
    rejilla = variables_agregadas(rejilla, desplazamiento)
    return rejilla

# Columnas que no son variables del modelo: identificadores y objetivo
NO_VARIABLES = ["item_nbr", "date", "unit_sales", "y"]
# Calculadas pero descartadas como variables del modelo (Día 12: no mejoran en validación)
NO_VARIABLES += VARIABLES_EFECTO

def columnas_modelo(df: pd.DataFrame) -> list[str]:
    """Variables explicativas: todas las columnas menos identificadores y objetivo."""
    return [c for c in df.columns if c not in NO_VARIABLES]

def ruta_features(desplazamiento: int = config.HORIZONTE):
    """features.parquet (desplazamiento 16) o features_d<d>.parquet (otro desplazamiento)."""
    nombre = ("features.parquet" if desplazamiento == config.HORIZONTE
              else f"features_d{desplazamiento}.parquet")
    return config.PROCESSED_DIR / nombre


def cargar_features(desplazamiento: int = config.HORIZONTE) -> pd.DataFrame:
    """Lee el parquet de variables y restaura las categóricas.

    Parquet no conserva el tipo category en las columnas de enteros
    (store_nbr, cluster, class). Se convierten sobre la tabla completa,
    antes de particionar, para que todas las particiones compartan categorías.
    """
    datos = pd.read_parquet(ruta_features(desplazamiento))
    for col in CATEGORICAS:
        datos[col] = datos[col].astype("category")
    return datos


def main(desplazamiento: int = config.HORIZONTE, comprobar: bool = False):
    """Construye las variables y guarda el parquet (2017, sin cierres).

    comprobar=True: no sobrescribe; compara lo construido con el parquet existente
    (sirve para verificar que un cambio de código no altera las variables).
    """
    rejilla = pd.read_parquet(config.PROCESSED_DIR / "grid.parquet")
    rejilla = construir(rejilla, desplazamiento)  # sobre la rejilla completa (2016 = historia)
    rejilla = variables_estaticas(rejilla)       # categóricas al final; fuera perishable

    # Ventana de modelado sin cierres; fuera el petróleo (no se conoce de antemano)
    filas = (rejilla["date"] >= config.MODEL_START) & ~es_cierre(rejilla)
    rejilla = rejilla.loc[filas].drop(columns="dcoilwtico").reset_index(drop=True)

    destino = ruta_features(desplazamiento)
    if comprobar:
        temporal = config.PROCESSED_DIR / "features_comprobacion.parquet"
        rejilla.to_parquet(temporal, index=False)
        nuevo, actual = pd.read_parquet(temporal), pd.read_parquet(destino)
        temporal.unlink()                        # borra el archivo temporal
        pd.testing.assert_frame_equal(nuevo, actual)
        print(f"Comprobación superada: el código actual reproduce {destino.name} exactamente")
        return

    rejilla.to_parquet(destino, index=False)
    print(f"Guardado: {destino.name}")
    print(f"Filas: {len(rejilla):,} | Columnas: {rejilla.shape[1]} | "
          f"Variables del modelo: {len(columnas_modelo(rejilla))}")
    print(f"Fechas: {rejilla['date'].min().date()} → {rejilla['date'].max().date()}")


if __name__ == "__main__":
    # python -m src.features [desplazamiento] [comprobar]
    numeros = [int(a) for a in sys.argv[1:] if a.isdigit()]
    main(numeros[0] if numeros else config.HORIZONTE, "comprobar" in sys.argv)