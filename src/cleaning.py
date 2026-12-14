"""
Limpieza del subconjunto de modelado: tiendas de confif.CITY y familias de config.FAMILIES
"""
import pandas as pd
from src import config
import duckdb

DETALLE = config.PROCESSED_DIR / "train_2016_2017.parquet"
STORES = config.PROCESSED_DIR / "stores.parquet"
ITEMS = config.PROCESSED_DIR / "items.parquet"

def cargar_alcance(con):
    """Filtra el detalle a la ciudad y familias del alcance y lo devuelve como DataFRame"""
    # Convierte la lista de Python en el formato que entiende SQL: 'DAIRY', 'DELI'
    familias_sql = ", ".join(f"'{f}'" for f in config.FAMILIES)

    df = con.sql(f"""
        SELECT d.date, d.store_nbr, d.item_nbr, i.family,
                d.unit_sales, d.onpromotion
        FROM read_parquet('{DETALLE}') AS d
        JOIN read_parquet('{STORES}') AS s ON d.store_nbr = s.store_nbr
        JOIN read_parquet('{ITEMS}') AS i ON d.item_nbr = i.item_nbr
        WHERE s.city = '{config.CITY}' AND i.family IN ({familias_sql})
        """).df()

    # family solo toma 7 valores distintos: como categoría ocupa mucho menos memoria que como texto
    df["family"] = df["family"].astype("category")
    return df


# DIAGNOSTICAR ANTES DE LIMPIAR
# para saber cuánto afecta cada corrección 
def diagnosticar(df):
    """Cuenta los problemas de calidad del subconjunto antes de limpiarlo."""
    claves = ["date", "store_nbr", "item_nbr"]
    negativas = df["unit_sales"] < 0 

    return pd.Series({
        "filas": len(df),
        "ventas_negativas": int(negativas.sum()),
        "unidades_negativas": float(df.loc[negativas, "unit_sales"].sum()),
        "ventas_cero": int((df["unit_sales"] == 0).sum()),
        "nulos_onpromotion": int(df["onpromotion"].isna().sum()),
        "duplicados": int(df.duplicated(subset=claves).sum()),
    })

# APLICAR LAS CORRECCIONES
# las devoluciones las pondremos a 0, porque una devolución no es demanda negativa
# la variable objetivo será log1p(unit_sales)
# el logaritmo no está definido para valores menor que 1, venta de -5 rompería el cálculo

def limpiar_ventas(df):
    """Aplica las correcciones de calidad al detalle del alcance"""
    # para aplicar las correcciones en una copia
    df = df.copy()

    # cualquier valor por debajo de 0 pasa a valer 0
    df["unit_sales"] = df["unit_sales"].clip(lower=0)

    # promoción desconocida se interpreta como "sin promoción"
    df["onpromotion"] = df["onpromotion"].fillna(False).astype(bool)

    # una sola fila por fecha-tienda-articulo
    df = df.drop_duplicates(subset=["date", "store_nbr", "item_nbr"])

    return df

# PETRÓLEO
# hay 43 nulos por días laborables sin cotización
# faltan fines de semana enteros

# vamos a rellenar esos valores con interpolación lineal,
# si el viernes cotiza a 50 y el lunes a 53, el sabado sera 51 y dom 52
# asumiendo que el precio cambia de forma gradual entre dos cotizaciones

def preparar_petroleo():
    """Serie diaria completa del precio del petróleo, sin huecos."""
    oil = pd.read_parquet(config.PROCESSED_DIR / "oil.parquet")
    oil["date"] = pd.to_datetime(oil["date"])
    oil = oil.set_index("date") # convierte la fecha en el indice de la tabla

    # Calendario con todos los días, también fines de semana
    calendario = pd.date_range(oil.index.min(), oil.index.max(), freq="D")
    # genera todos los días entre la primera y la ultima fecha
    oil = oil.reindex(calendario) # hace que la tabla tenga exactamente esos días

    # Interpolación lineal; bfill cubre el primer día, que no tiene valor anterior
    oil["dcoilwtico"] = oil["dcoilwtico"].interpolate(method="linear").bfill()

    oil.index.name = "date"
    # devuelve la fecha a una columna normal, para cruzarla con las ventas
    return oil.reset_index()

###
# FESTIVOS
# vamos a eliminar los festivos trasladados porque ese día fue normal
# separar por ámbito: nacional, regional (Pichincha) y local (Quito)
# marca como descanso Holiday, Transfer, Bridge y Additional
# marca aparte los eventos y los días laborables extra

def preparar_festivos(fecha_inicio=config.DETAIL_START, fecha_fin=config.HISTORY_END):
    """Calendario diario de festivos y eventos que afectan a las tiendas de config.CITY."""
    hol = pd.read_parquet(config.PROCESSED_DIR / "holidays.parquet")
    stores = pd.read_parquet(config.PROCESSED_DIR / "stores.parquet")
    provincia = stores.loc[stores["city"] == config.CITY, "state"].iloc[0]
    hol["date"] = pd.to_datetime(hol["date"])

    # 1. Los festivos trasladados no se celebraron en su fecha original
    hol = hol[~hol["transferred"]]

    # 2. Ámbito del festivo
    nacional = hol["locale"] == "National"
    regional = (hol["locale"] == "Regional") & (hol["locale_name"] == provincia)
    local = (hol["locale"] == "Local") & (hol["locale_name"] == config.CITY)

    # 3. Días de descanso
    descanso = hol["type"].isin(["Holiday", "Transfer", "Bridge", "Additional"])

    # Calendario con todos los días del periodo
    cal = pd.DataFrame({"date": pd.date_range(fecha_inicio, fecha_fin, freq="D")})

    # una funcion dentro de otra
    # las cinco columnas se calculan igual, cambia la condición
    def marcar(mascara):
        """1 si la fecha del calendario aparece entre las fechas que cumplen la máscara."""
        fechas = hol.loc[mascara, "date"]
        return cal["date"].isin(fechas).astype("int8")

    cal["festivo_nacional"] = marcar(nacional & descanso)
    cal["festivo_regional"] = marcar(regional & descanso)
    cal["festivo_local"] = marcar(local & descanso)
    cal["evento"] = marcar(hol["type"] == "Event")
    cal["dia_laborable_extra"] = marcar(hol["type"] == "Work Day")

    return cal


# PASO FINAL
# MAIN Y GUARDAR LOS RESULTADOS
# el diagnostico se imprime antes y después de limpiar asi cada vez que ejecute queda a la vista qué se ha corregido
def main():
    con = duckdb.connect()

    df = cargar_alcance(con)
    print("Antes de limpiar: \n", diagnosticar(df).to_string())

    df = limpiar_ventas(df)
    print("\nDespués de limpiar: \n", diagnosticar(df).to_string())

    ciudad = config.CITY.lower()
    df.to_parquet(config.PROCESSED_DIR / f"ventas_{ciudad}.parquet", index=False)
    preparar_petroleo().to_parquet(config.PROCESSED_DIR / "oil_diario.parquet", index=False)
    preparar_festivos().to_parquet(config.PROCESSED_DIR / f"festivos_{ciudad}.parquet", index=False)

    con.close()
    print(f"\nGuardados: ventas_{ciudad}.parquet, oil_diario.parquet, festivos_{ciudad}.parquet")

if __name__=="__main__": 
    main()

# duckdb es la herramienta que lee ficheros grandes en disco con consultas SQL sin cargarlos en memoria
