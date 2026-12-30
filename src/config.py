# =============================================================================
# src/config.py
# Configuración central del proyecto: rutas, columnas de la base, cortes
# temporales (desarrollo, test y tramo de diagnóstico), transformación de las
# variables y parámetros de limpieza. Todos los notebooks importan este módulo
# para usar exactamente las mismas fechas y parámetros.
#

# Uso de asistentes de IA (requisito de la rúbrica):
#   Partes de este código se generaron o adaptaron con ayuda de un asistente de IA: Claude
# =============================================================================



from pathlib import Path

root = Path(__file__).resolve().parents[1]
raw_csv = root / "data" / "raw"            # carpeta con el CSV descargado (load_raw toma el más reciente)
processed = root / "data" / "processed"
results = root / "results"
figures = root / "figures"

columns= ["WTI","WTI_High", "WTI_Low"]



# =============================================================================
# 2. Variables
# =============================================================================

# Prompt (Claude, 09-dic-2026): "ayudame con el config" (incorporar las variables
#   exógenas VIX, DXY, oro, S&P 500, gas natural y TNX, y la descarga desde 2000).

# Variable objetivo: precios del WTI (el máximo y el mínimo se usan para Parkinson).
target_cols = ["WTI", "WTI_High", "WTI_Low"]

# Variables exógenas (solo el precio de cierre de cada día).
exogenas = ["VIX", "DXY", "GOLD", "SP500", "NG", "TNX"]

# Columnas que conserva load_clean.load_raw() al leer el CSV crudo.
columns = target_cols + exogenas

# Transformación de cada serie de cierre:
#   "logret" → retorno logarítmico en %: 100·ln(P_t / P_{t-1})
#   "diff"   → diferencia diaria (para TNX, que es una tasa en %, no un precio)
transf = {
    "WTI":   "logret",
    "VIX":   "logret",
    "DXY":   "logret",
    "GOLD":  "logret",
    "SP500": "logret",
    "NG":    "logret",
    "TNX":   "diff",
}

# Estimador de Parkinson (variable objetivo, en %²): nombre → (máximo, mínimo).
parkinson = {"WTI_park": ("WTI_High", "WTI_Low")}




# Prompt (Claude, 29-dic-2026): "necesito la parte de test, validation y train, la parte
#   de validation usa el metodo de ventanas, pero rigete en las propiedades de las series"
# Ventanas de 12 meses de julio a junio: los episodios extremos del EDA quedan completos
#   dentro de una ventana.
DEV_INI = "2001-01-02"      # primera fecha de la base
VAL_INI = "2008-07-01"      # inicio de la validación del RF y la LSTM
VAL_FIN = "2014-06-30"      # fin de la validación = fin del train del EGARCH y la TimeGAN
TEST_INI = "2014-07-01"     # inicio del test (caída del petróleo 2014-2016)
TEST_FIN = "2026-10-31"     # fin del test
EDA_FIN = VAL_FIN           # el EDA y la elección de transformaciones usan solo datos previos al test

meses_bloque = 12              # largo de cada ventana (= frecuencia de reestimación)
ventana_rolling_anios = None   # None = ventana expansiva; 10 = análisis de robustez



# =============================================================================
# 4. Limpieza y alineación
# =============================================================================

threshold_null = 0.05        # se eliminan filas con nulos si el % medio de nulos es <= 5 %
threshold_outlier_z = 5      # |z| > 5, con la desviación calculada solo en train
umbral_outlier_z = threshold_outlier_z   # alias: eda_utils.outliers_z usa este nombre

# Días hábiles máximos que se arrastra hacia adelante el último valor de una exógena
# cuando su mercado no cotizó y el WTI sí (feriados distintos). Nunca hacia atrás.
ffill_limite_exogenas = 2


# =============================================================================
# 5. Parámetros comunes de los modelos
# =============================================================================

SEED = 42
H_MIN = 1e-8                 # piso de la varianza pronosticada (QLIKE requiere h > 0)
ALFA = 0.05                  # nivel de significancia de las pruebas

# Propuestos para la LSTM y TimeGAN: confirmar y dejar escritos ANTES de ver resultados.
lstm_ventana = 21            # días de historia que recibe la LSTM en cada secuencia
timegan_seq_len = 24         # largo de las secuencias que genera TimeGAN






















