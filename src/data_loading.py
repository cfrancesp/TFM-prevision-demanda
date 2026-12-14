"""
Carga de los datos de Corporación Favorita con DuckDB.

Lee los CSV de data/raw sin cargarlos en memoria y genera en data/processed:
    - tabla auxiliares en parquet (items, stores, oil, holidays, transactions)
    - train_2016_2017.parquet: detalle fecha x tienda x articulo desde DETAIL_START
    - agg_daily_store_family.parquet: agregado fecha x tienda x familia (histórico completo, para el EDA)

Uso, desde la raíz del proyecto con el entorno tfm activo:
    python -m src.data_loading

"""

# importar
import duckdb
import pandas as pd

from src import config

TRAIN = config.RAW_DIR / "train.csv"
DETALLE = config.PROCESSED_DIR / "train_2016_2017.parquet"
AGREGADO = config.PROCESSED_DIR / "agg_daily_store_family.parquet"

# nombre con el que se guardará: fichero original
AUXILIARES = {
    "items" : "items.csv",
    "stores" : "stores.csv",
    "oil" : "oil.csv", 
    "holidays" : "holidays_events.csv",
    "transactions" : "transactions.csv"
}

def conectar():
    """Abre DuckDB con un límite de memoria adecuado para 8 GB de RAM"""
    con = duckdb.connect()
    con.execute("SET memory_limit = '3GB'")
    con.execute(f"SET temp_directory = '{config.DATA_DIR / 'tmp'}'")
    return con

def convertir_auxiliares(con):
    """Convierte las tabla auxiliares de CSV a parquet"""
    for nombre, fichero in AUXILIARES.items():
        origen = config.RAW_DIR / fichero
        destino = config.PROCESSED_DIR / f"{nombre}.parquet"
        con.execute(f"COPY (SELECT * FROM read_csv('{origen}')) TO '{destino}' (FORMAT parquet)")
        print(f"{nombre:<13} -> {destino.name}")

def crear_detalle(con):
    """Extrae el detalle desde DETAIL_START con tipos reducidos y sin la columna id."""
    con.execute(f"""
        COPY (
            SELECT date,
                   CAST(store_nbr   AS SMALLINT) AS store_nbr,
                   CAST(item_nbr    AS INTEGER)  AS item_nbr,
                   CAST(unit_sales  AS FLOAT)    AS unit_sales,
                   CAST(onpromotion AS BOOLEAN)  AS onpromotion
            FROM read_csv('{TRAIN}')
            WHERE date >= DATE '{config.DETAIL_START}'
        ) TO '{DETALLE}' (FORMAT parquet, COMPRESSION zstd)
    """)
    print(f"Detalle -> {DETALLE.name}")

def crear_agregado(con):
    """Agrega todo el histórico a nivel fecha x tienda x familia. Necesita items.parquet."""
    items = config.PROCESSED_DIR / "items.parquet"
    con.execute(f"""
        COPY (
            SELECT t.date,
                   CAST(t.store_nbr AS SMALLINT)                       AS store_nbr,
                   i.family,
                   SUM(t.unit_sales)                                   AS unit_sales,
                   COUNT(*)                                            AS n_registros,
                   SUM(CASE WHEN t.unit_sales < 0 THEN 1 ELSE 0 END)   AS n_devoluciones,
                   SUM(CASE WHEN CAST(t.onpromotion AS BOOLEAN)
                            THEN 1 ELSE 0 END)                         AS n_promo
            FROM read_csv('{TRAIN}') AS t
            LEFT JOIN read_parquet('{items}') AS i
                   ON t.item_nbr = i.item_nbr
            GROUP BY t.date, t.store_nbr, i.family
            ORDER BY t.date, t.store_nbr, i.family
        ) TO '{AGREGADO}' (FORMAT parquet, COMPRESSION zstd)
    """)
    print(f"Agregado -> {AGREGADO.name}")


def comprobar(con):
    """Resume las salidas y guarda la tabla de auxiliares en reports/tables."""
    # Tablas auxiliares: dimensiones, fechas, nulos y memoria
    resumen = []
    for nombre in AUXILIARES:
        df = pd.read_parquet(config.PROCESSED_DIR / f"{nombre}.parquet")
        resumen.append({
            "tabla": nombre,
            "filas": df.shape[0],
            "columnas": df.shape[1],
            "desde": df["date"].min() if "date" in df else None,
            "hasta": df["date"].max() if "date" in df else None,
            "nulos": int(df.isna().sum().sum()),
            "memoria_MB": round(df.memory_usage(deep=True).sum() / 1024**2, 2),
        })
    resumen = pd.DataFrame(resumen)
    resumen.to_csv(config.TABLES_DIR / "resumen_auxiliares.csv", index=False)
    print("\nTablas auxiliares:\n", resumen.to_string(index=False))

    # Detalle: filas, fechas, tiendas y artículos
    detalle = con.sql(f"""
        SELECT COUNT(*) AS filas, MIN(date) AS desde, MAX(date) AS hasta,
               COUNT(DISTINCT store_nbr) AS tiendas,
               COUNT(DISTINCT item_nbr)  AS articulos
        FROM read_parquet('{DETALLE}')
    """).df()
    print("\nDetalle:\n", detalle.to_string(index=False))

    # Coherencia: detalle y agregado deben sumar lo mismo desde DETAIL_START
    coherencia = con.sql(f"""
        SELECT
          (SELECT SUM(unit_sales) FROM read_parquet('{AGREGADO}')
             WHERE date >= DATE '{config.DETAIL_START}')               AS ventas_agregado,
          (SELECT SUM(unit_sales) FROM read_parquet('{DETALLE}'))      AS ventas_detalle
    """).df()
    coherencia["diferencia"] = coherencia["ventas_agregado"] - coherencia["ventas_detalle"]
    print("\nCoherencia:\n", coherencia.to_string(index=False))


def main():
    con = conectar()
    convertir_auxiliares(con)   # primero: el agregado necesita items.parquet
    crear_detalle(con)
    crear_agregado(con)
    comprobar(con)
    con.close()

# para que ejecute main solo si se lanza este fichero directamente
if __name__ == "__main__":
    main()