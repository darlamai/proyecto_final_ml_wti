# =============================================================================
# src/download_data.py
# Descarga de los datos del proyecto desde Yahoo Finance.
#
# Contenido:
#   - Configuración: periodo de descarga (01-ene-2010 a 30-oct-2026; la fecha
#     final de yfinance es exclusiva), ticker del futuro WTI (CL=F) y columnas
#     que se guardan: cierre (WTI), máximo (WTI_High) y mínimo (WTI_Low).
#   - download_prices(): descarga los precios diarios y extrae cierre, máximo y
#     mínimo en un solo DataFrame indexado por fecha.
#   - main(): si ya existe una descarga con todas las columnas, la lee y evita
#     descargar de nuevo; si no, descarga, guarda el CSV en data/raw/ y un JSON
#     de metadatos (fuente, fechas, filas y faltantes). Los datos se guardan sin
#     imputar ni transformar.
#   Requiere conexión a internet solo la primera vez.
#
# Uso de asistentes de IA (requisito de la rúbrica):
#   Partes de este código se generaron o adaptaron con ayuda de un asistente de IA: Claude
# =============================================================================


from datetime import datetime
from pathlib import Path
import json

import pandas as pd
import yfinance as yf



# Prompt  (Claude, 13-nov-2026): "Ayúdame a organizar este script en
# funciones para descargar y guardar los datos diarios del futuro WTI (CL=F)
# desde Yahoo Finance. Necesito obtener el precio de cierre, el máximo y el
# mínimo diarios en un solo archivo CSV, con las columnas WTI, WTI_High y WTI_Low; 
# La fecha fin debe ser el 31 de octubre de 2026.
# La función de descarga debe extraer esos campos
# No imputes datos ni calcules retornos: devuelve el
# DataFrame de precios y muestra un resumen de la descarga o del archivo leído."


start_date = "2001-01-01"

# Se fija como última fecha de descarga el último día del mes de Noviembre 2026.
end_date = datetime(2026, 11, 30).strftime("%Y-%m-%d")


# Nombre de la variable en el proyecto → ticker de Yahoo Finance.
tickers = {
    "WTI":   "CL=F",      # futuro del petróleo crudo West Texas Intermediate
    "VIX":   "^VIX",      # índice de volatilidad del S&P 500
    "DXY":   "DX-Y.NYB",  # índice del dólar estadounidense
    "GOLD":  "GC=F",      # futuro del oro
    "SP500": "^GSPC",     # índice S&P 500
    "NG":    "NG=F",      # futuro del gas natural
    "TNX":   "^TNX",      # rendimiento del Treasury a 10 años (tasa en %)
}



# Campos de Yahoo que se guardan y nombre de la columna en el CSV.
# El cierre conserva el nombre "WTI" para no cambiar el resto del proyecto.
fields = {
    "WTI":   {"Close": "WTI", "High": "WTI_High", "Low": "WTI_Low"},
    "VIX":   {"Close": "VIX"},
    "DXY":   {"Close": "DXY"},
    "GOLD":  {"Close": "GOLD"},
    "SP500": {"Close": "SP500"},
    "NG":    {"Close": "NG"},
    "TNX":   {"Close": "TNX"},
}



# Orden final de las columnas del CSV.
columnas_finales = [col for por_variable in fields.values() for col in por_variable.values()]


project_root = Path(__file__).resolve().parents[1]
raw_dir = project_root / "data" / "raw"
raw_dir.mkdir(parents=True, exist_ok=True)




# ============================================================
# 2. DESCARGA
# ============================================================

def download_prices() -> pd.DataFrame:

    """Descarga el cierre, el máximo y el mínimo diarios del precio del petróleo WTI."""

    downloaded = yf.download(
        tickers=list(tickers.values()),
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=False,
        actions=False,
        group_by="column",
        progress=True,
        threads=True,
    )

    if downloaded.empty:
        raise RuntimeError(
            "La descarga no devolvió datos. "
            "Verifica tu conexión y los símbolos."
        )

    columnas = {}

    # Extraer los campos de cada variable (sin Open, Adj Close ni Volume).
    for variable, campos_variable in fields.items():
        ticker = tickers[variable]

        for campo, nombre in campos_variable.items():
            if isinstance(downloaded.columns, pd.MultiIndex):
                if (campo, ticker) not in downloaded.columns:
                    raise ValueError(f"No se encontró {campo} de {variable} ({ticker}).")
                serie = downloaded[(campo, ticker)]
            else:
                # Protección por si Yahoo devuelve columnas simples (un solo ticker).
                if campo not in downloaded.columns:
                    raise ValueError(f"No se encontró la columna {campo}.")
                serie = downloaded[campo]

            columnas[nombre] = serie.astype(float)

    prices = pd.DataFrame(columnas)

    # Comprobar que estén presentes todas las columnas
    missing_columns = set(columnas_finales) - set(prices.columns)
    if missing_columns:
        raise ValueError(f"Faltan columnas en la descarga: {sorted(missing_columns)}")

    prices = prices[columnas_finales].sort_index()
    prices.index = pd.to_datetime(prices.index)
    prices.index.name = "Date"

    # Se conservan solo los días en que cotizó el WTI (la variable objetivo).
    # Las exógenas pueden quedar con faltantes por feriados distintos; no se imputan aquí.
    prices = prices.dropna(subset=["WTI", "WTI_High", "WTI_Low"], how="all")

    return prices



def resumen_por_columna(prices: pd.DataFrame) -> pd.DataFrame:
    """Primera fecha con dato, última fecha y faltantes por columna."""
    return pd.DataFrame({
        "primera_fecha": prices.apply(lambda s: s.first_valid_index()),
        "ultima_fecha": prices.apply(lambda s: s.last_valid_index()),
        "faltantes": prices.isna().sum(),
    })



# ============================================================
# 3. GUARDAR DATOS Y METADATOS
# ============================================================

def main() -> pd.DataFrame:

    # --------------------------------------------------------
    # 1. Buscar archivos CSV existentes
    # --------------------------------------------------------

    existing_files = sorted(
        raw_dir.glob("wti_market_data_*.csv"),
        key=lambda x: x.stat().st_mtime,
        reverse=True,
    )

    # --------------------------------------------------------
    # 2. Si existe un archivo con todas las columnas, cargarlo y evitar descarga
    # --------------------------------------------------------

    if existing_files:

        csv_path = existing_files[0]

        prices = pd.read_csv(
            csv_path,
            index_col="Date",
            parse_dates=True,
        )

        columnas_esperadas = {
            columna
            for campos in fields.values()
            for columna in campos.values()
        }

        faltan = columnas_esperadas - set(prices.columns)

        if not faltan:

            prices.index.name = "Date"

            print("\nYa existe una descarga previa.")
            print(f"Leyendo archivo: {csv_path.name}")
            print("\nDatos cargados correctamente.")
            print(f"Observaciones: {len(prices)}")
            print(f"Primera fecha: {prices.index.min().date()}")
            print(f"Última fecha: {prices.index.max().date()}")
            print(f"\nArchivo utilizado: {csv_path}")
            print("\nValores faltantes por serie:")
            print(prices.isna().sum())

            return prices

        # El archivo existente es de una versión anterior (solo cierre): se descarga de nuevo.
        print(f"\nEl archivo {csv_path.name} no tiene las columnas {sorted(faltan)}.")
        print("Se descargará una nueva versión con cierre, máximo y mínimo.")

    # --------------------------------------------------------
    # 3. Si no existe archivo válido, descargar datos
    # --------------------------------------------------------

    else:
        print("\nNo existen archivos previos. Iniciando descarga...")

    prices = download_prices()

    download_date = datetime.now().strftime("%Y%m%d")

    csv_path = raw_dir / (
        f"wti_market_data_{download_date}.csv"
    )

    metadata_path = raw_dir / (
        f"wti_market_metadata_{download_date}.json"
    )

    # Si ya existe un archivo con la fecha de hoy (versión anterior), se conserva con otro nombre.
    if csv_path.exists():
        respaldo = csv_path.with_name("respaldo_solo_cierre_" + csv_path.name)
        csv_path.rename(respaldo)
        print(f"Archivo anterior renombrado a: {respaldo.name}")

    # --------------------------------------------------------
    # 4. Guardar CSV
    # --------------------------------------------------------

    prices.to_csv(
        csv_path,
        index=True,
        float_format="%.10g",
    )

    # --------------------------------------------------------
    # 5. Generar metadatos
    # --------------------------------------------------------

    resumen = resumen_por_columna(prices)

    metadata = {
        "source": "Yahoo Finance",
        "download_timestamp": datetime.now().isoformat(),
        "start_date_requested": start_date,
        "end_date_exclusive": end_date,
        "interval": "1d",
        "auto_adjust": False,
        "tickers": tickers,
        "fields_by_variable": fields,
        "columns": list(prices.columns),
        "rows": int(len(prices)),
        "first_observation": str(prices.index.min().date()),
        "last_observation": str(prices.index.max().date()),
        "first_valid_date_by_column": {
            col: str(fecha.date()) if pd.notna(fecha) else None
            for col, fecha in resumen["primera_fecha"].items()
        },
        "missing_values_by_column": {
            col: int(n) for col, n in resumen["faltantes"].items()
        },
        "note": (
            "Datos originales descargados. Se conservan solo los días en que cotizó el WTI. "
            "No se han imputado faltantes ni calculado retornos. "
            "TNX es una tasa (rendimiento en %), no un precio."
        ),
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # 6. Mostrar resultados
    # --------------------------------------------------------

    print("\nDescarga completada.")
    print(f"Observaciones: {len(prices)}")
    print(f"Primera fecha: {prices.index.min().date()}")
    print(f"Última fecha: {prices.index.max().date()}")
    print(f"\nDatos guardados en: {csv_path}")
    print(f"Metadatos guardados en: {metadata_path}")
    print("\nResumen por columna:")
    print(resumen)

    return prices

