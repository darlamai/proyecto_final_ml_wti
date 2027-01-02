# =============================================================================
# src/eda_utils.py
# Funciones del análisis exploratorio (EDA): calidad de datos, saltos y
# movimientos extremos, estadística descriptiva, gráficos de la serie,
# división temporal (Time Series Cross-Validation), y pruebas de diagnóstico de
# los retornos: estacionariedad (ADF, KPSS, Phillips-Perron), estacionalidad
# (Kruskal-Wallis), dependencia en la media (ACF, PACF, Ljung-Box) y en la
# varianza (volatilidad móvil, ARCH-LM). Todas reciben los datos como argumento.
#
# Uso de asistentes de IA (requisito de la rúbrica):
#   Partes de este código se generaron o adaptaron con ayuda de un asistente de IA: Claude
# =============================================================================


"""Funciones del EDA (tablas y gráficos). Todas reciben los datos como argumento: nada global."""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.dates as mdates
from scipy import stats
from arch.unitroot import PhillipsPerron
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.stattools import adfuller, acf, grangercausalitytests, kpss
from . import config as cfg

warnings.filterwarnings("ignore")

# Base (Claude, 11-nov-2026): "ayudame con el codigo para graficar la serie cruda WTI,  luego
#   revisar estacionariedad, estacionalidad, acf, pacf, valores faltantes, negativos,  huecos en el
#   calendario, saltos raros, los 10 movimientos diarios mas grandes, summary descriptivo"
# Prompt: "Crea una función que resuma por serie el mínimo,
#   los valores <= 0, infinitos, nulos y días sin cambio de precio."



def chequeo_calidad(base):
    """Mínimo, valores <= 0, infinitos, nulos y precios repetidos (posible relleno) por serie."""
    return pd.DataFrame({
        "min": base.min(),
        "n_<=0": (base <= 0).sum(),
        "n_inf": np.isinf(base).sum(),
        "n_nulos": base.isna().sum(),
        "n_dias_sin_cambio": (base.diff() == 0).sum(),
    })


# Prompt:  "Crea una función que liste las mayores variaciones diarias de cada serie
#   con fechas y precios, sin calcular el logaritmo cuando hay precios <= 0."



def saltos_extremos(base, top=5):
    """
    Devuelve las mayores variaciones diarias por serie con fechas y precios.

    Si ambos precios son positivos, calcula también el cambio logarítmico.
    Si alguno es cero o negativo, no calcula el log y devuelve NaN en
    ``log_var_abs``. El cambio absoluto y porcentual sí se calculan.
    """
    filas = []

    for c in base.columns:
        precio_actual = base[c]
        precio_previo = precio_actual.shift(1)
        cambio = precio_actual - precio_previo

        cambio_log = pd.Series(np.nan, index=base.index, dtype=float)
        pares_positivos = (precio_actual > 0) & (precio_previo > 0)
        cambio_log.loc[pares_positivos] = (
            np.log(precio_actual.loc[pares_positivos])
            - np.log(precio_previo.loc[pares_positivos])
        )

        # Ordena por cambio logarítmico cuando está definido;
        # los casos con cero o negativos se ordenan por cambio absoluto.
        puntaje = cambio_log.abs().fillna(cambio.abs())
        fechas = puntaje.nlargest(top).index

        for fecha in fechas:
            anterior = precio_previo.loc[fecha]
            actual = precio_actual.loc[fecha]

            if pd.isna(anterior) or pd.isna(actual):
                continue

            filas.append({
                "serie": c,
                "fecha_previa": base.index[base.index.get_loc(fecha) - 1].date(),
                "fecha": fecha.date(),
                "precio_previo": anterior,
                "precio_actual": actual,
                "cambio": actual - anterior,
                "cambio_pct": (
                    (actual / anterior - 1) * 100
                    if anterior != 0 else np.nan
                ),
                "log_var_abs": abs(cambio_log.loc[fecha]),
            })

    return pd.DataFrame(filas).sort_values(
        "log_var_abs",
        ascending=False,
        na_position="last",
        ignore_index=True,
    )


def top_movimientos_diarios(base, columna="WTI", top=10):
    """
    Devuelve los mayores movimientos diarios de una serie de precios.

    El ranking usa el valor absoluto del retorno logarítmico, calculado
    solo cuando el precio actual y el anterior son positivos. Los cambios
    que involucran precios cero o negativos se devuelven en una tabla aparte.

    Parameters
    ----------
    base : pd.DataFrame
        DataFrame con índice de fechas y la serie de precios.
    columna : str, default="WTI"
        Nombre de la columna que se analizará.
    top : int, default=10
        Número de mayores movimientos logarítmicos que se mostrarán.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Tabla de mayores movimientos y tabla de cambios excluidos del log.
    """
    s = base[columna]
    prev_close = s.shift(1)

    # El retorno logarítmico requiere precios actual y previo positivos.
    pares_positivos = s.gt(0) & prev_close.gt(0)
    r = pd.Series(float("nan"), index=s.index, dtype=float)
    r.loc[pares_positivos] = (
        np.log(s.loc[pares_positivos] / prev_close.loc[pares_positivos]) * 100
    )

    # Retorno simple porcentual.
    r_simple = (s / prev_close - 1) * 100

    fechas_top = r.abs().nlargest(top).index
    tabla_top = pd.DataFrame({
        "día": fechas_top.day_name(),
        "cierre_anterior": prev_close.loc[fechas_top],
        "cierre": s.loc[fechas_top],
        "retorno_log_%": r.loc[fechas_top],
        "retorno_simple_%": r_simple.loc[fechas_top],
    }).sort_index()

    tabla_top.index = tabla_top.index.date

    # Cambios que no admiten retorno logarítmico.
    excluir_log = s.le(0) | prev_close.le(0)
    fechas_excluidas = s.index[excluir_log]

    tabla_excluidos = pd.DataFrame({
        "cierre_anterior": prev_close.loc[fechas_excluidas],
        "cierre": s.loc[fechas_excluidas],
        "cambio_USD": (s - prev_close).loc[fechas_excluidas],
        "retorno_simple_%": r_simple.loc[fechas_excluidas],
    })
    tabla_excluidos.index.name = "fecha"

    return tabla_top.round(2), tabla_excluidos.round(2)

# Base (Claude, 11-nov-2026): "Ayúdame con el código para obtener los estadísticos por año: 
# promedio, desviación estándar, mínimo, mediana, máximo"
# (resumen anual de la serie)

def estadisticos_por_anio(px, c):
    """Conteo, media, desviación, mínimo, mediana y máximo del nivel por año."""
    return px[c].groupby(px.index.year).agg(["count", "mean", "std", "min", "median", "max"]).round(2)





def descriptivos_precios(px):
    """Descriptivos de los niveles (precios) de cada serie."""
    filas = []
    for c in px.columns:
        s = px[c]
        jb_stat, jb_p = stats.jarque_bera(s)
        filas.append({
            "serie": c, "n": len(s), "media": s.mean(), "std": s.std(), "CV": s.std() / s.mean(),
            "min": s.min(), "fecha_min": s.idxmin().date(),
            "p25": s.quantile(0.25), "mediana": s.median(), "p75": s.quantile(0.75),
            "max": s.max(), "fecha_max": s.idxmax().date(),
            "asimetria": stats.skew(s), "curtosis_exceso": stats.kurtosis(s),
            "Jarque_Bera_stat": jb_stat,
            "Jarque_Bera_p": jb_p
        })
    return pd.DataFrame(filas).set_index("serie")


# Prompt: "Crea una función que grafique una serie temporal con su nombre y unidad."



def graficar_serie_temporal(serie, nombre=None, unidad="Precio"):
    """
    Grafica una serie temporal con una marca en el eje X por cada año.

    Parameters
    ----------
    serie : pd.Series
        Serie numérica con las fechas en el índice (DatetimeIndex).
    nombre : str, optional
        Nombre para el título y la leyenda. Si no se indica, usa serie.name.
    unidad : str, default="Precio"
        Etiqueta del eje vertical.
    """
    nombre = nombre or serie.name or "Serie"

    if not isinstance(serie.index, pd.DatetimeIndex):
        raise TypeError("El índice de la serie debe ser un DatetimeIndex.")

    fig, ax = plt.subplots(figsize=(16, 4))
    ax.plot(serie.index, serie.values, linewidth=0.8, label=nombre)

    ax.set_title(f"Serie temporal de {nombre}")
    ax.set_xlabel("Fecha")
    ax.set_ylabel(unidad)

    # Muestra todos los años del periodo
    ax.xaxis.set_major_locator(mdates.YearLocator(base=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(axis="x", labelrotation=90)

    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    plt.show()




# Base (Claude, 13-nov-2026): "¿ELIMINO ESTOS DOS PUNTOS ENCONTRADOS CON VALORES NEGATIVOS?"
#  Convierte la eliminación de filas con precios
#   <= 0 en una función que devuelva la base limpia y las filas eliminadas."


def drop_nonpositive_rows(base, columns=None):
    """
    Elimina filas con valores menores o iguales a cero en columnas numéricas.

    Parameters
    ----------
    base : pd.DataFrame
        DataFrame que se desea limpiar.
    columns : list[str], optional
        Columnas que se revisarán. Si es None, revisa todas las numéricas.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        DataFrame limpio y filas eliminadas.
    """
    if columns is None:
        columnas_revision = base.select_dtypes(include="number").columns
    else:
        columnas_revision = columns

    mask_no_positivos = base[columnas_revision].le(0).any(axis=1)

    base_limpia = base.loc[~mask_no_positivos].copy()
    filas_eliminadas = base.loc[mask_no_positivos].copy()

    return base_limpia, filas_eliminadas



# Prompt: "Define las transformaciones candidatas (nivel, diferencia, retorno
#   logarítmico) para cada serie."
# Función que devuelva la unidad de la serie según su transformación."

CANDIDATAS = {
    "nivel":  lambda s: s,
    "diff":   lambda s: s.diff(),
    "logret": lambda s: np.log(s).diff(),
}

def unidad(c):
    return "puntos" if cfg.transf[c] == "diff" else "log-retorno"


def observaciones_por_anio(base):
    return base.groupby(base.index.year).size().rename("n_obs").to_frame()


#  Prompt (Claude, 12-nov-2026): Ayúdame con una función para definir los folds y sus índices respectivos"

def definir_folds(n_folds=5, repeticiones=((2020, 1), (2019, 7)), inicio=cfg.DEV_INI):
    # Cada repetición: (año, mes) en que empieza la primera validación
    filas = []
    for rep, (anio0, mes0) in enumerate(repeticiones, start=1):
        for k in range(n_folds):
            val_ini = pd.Timestamp(anio0 + k, mes0, 1)
            val_fin = val_ini + pd.DateOffset(years=1) - pd.Timedelta(days=1)
            filas.append({"rep": rep, "fold": k + 1,
                          "train_ini": pd.Timestamp(inicio),
                          "train_fin": val_ini - pd.Timedelta(days=1),
                          "val_ini": val_ini, "val_fin": val_fin})
    return pd.DataFrame(filas)

def indices_fold(idx, fila):
    # Posiciones de train y validación para cualquier índice de fechas (base_ret, X, etc.)
    tr = np.where((idx >= fila.train_ini) & (idx <= fila.train_fin))[0]
    va = np.where((idx >= fila.val_ini) & (idx <= fila.val_fin))[0]
    return tr, va


#  Prompt (Claude, 12-nov-2026): Cambia esta funcion para determinar el train+validation y el test"


def graficar_niveles_con_cortes(
    base,
    columnas=None,
    mostrar_eda=True,
):
    """Grafica los niveles e indica los cortes de validación y test."""

    columnas = columnas or list(base.columns)

    val_ini = pd.Timestamp(cfg.VAL_INI)
    test_ini = pd.Timestamp(cfg.TEST_INI)
    test_fin = min(pd.Timestamp(cfg.TEST_FIN), base.index.max())
    eda_fin = pd.Timestamp(cfg.EDA_FIN) if mostrar_eda else None

    fig, axes = plt.subplots(
        len(columnas),
        1,
        figsize=(13, 2.3 * len(columnas)),
        sharex=True,
    )
    axes = np.atleast_1d(axes)

    for i, (ax, columna) in enumerate(zip(axes, columnas)):
        ax.plot(base.index, base[columna], lw=0.7)

        ax.axvline(
            val_ini,
            color="orange",
            linestyle="--",
            lw=1,
            label="Inicio de validación" if i == 0 else None,
        )
        ax.axvspan(
            test_ini,
            test_fin,
            color="red",
            alpha=0.08,
            label="Período de test" if i == 0 else None,
        )
        ax.axvline(
            test_ini,
            color="red",
            linestyle="--",
            lw=1,
            label="Inicio de test" if i == 0 else None,
        )

        if eda_fin is not None:
            ax.axvline(
                eda_fin,
                color="grey",
                linestyle=":",
                lw=1,
                label="Fin del tramo de diagnóstico" if i == 0 else None,
            )

        ax.set_ylabel(columna)
        ax.grid(alpha=0.3)

    titulo = "Niveles: entrenamiento, validación y test"
    if mostrar_eda:
        titulo += f"\nFin del tramo de diagnóstico: {eda_fin.date()}"

    axes[0].set_title(titulo)
    axes[0].legend(loc="best", fontsize=8)

    # Mantener todos los datos, pero etiquetar el eje por año para evitar
    # que miles de fechas diarias se superpongan.
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(1))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].tick_params(axis="x", labelbottom=True, rotation=45, labelsize=8)

    plt.tight_layout()
    plt.show()

# Prompt (Claude, 12-nov-2026):  "Agrega a esta función que diagnostica la estacionariedad
#  la prueba de Phillips-Perron a las
#  pruebas ADF y KPSS y devuelve una tabla por serie."
def diagnostico_estacionariedad(ret):
    try:
        from arch.unitroot import PhillipsPerron
    except ImportError as exc:
        raise ImportError(
            "La prueba Phillips-Perron requiere el paquete 'arch'. "
            "Instálalo en el entorno del notebook con: %pip install arch"
        ) from exc

    filas = []

    for c in ret.columns:
        s = ret[c].dropna()

        adf_stat, adf_p = adfuller(
            s, autolag="AIC"
        )[:2]

        kpss_stat, kpss_p = kpss(
            s, regression="c", nlags="auto"
        )[:2]

        pp = PhillipsPerron(s, trend="c")

        filas.append({
            "serie": c,
            "n": len(s),
            "ADF_stat": adf_stat,
            "ADF_p": adf_p,
            "KPSS_stat": kpss_stat,
            "KPSS_p": kpss_p,
            "PP_stat": pp.stat,
            "PP_p": pp.pvalue,
            "PP_lags": pp.lags,
        })

    return pd.DataFrame(filas).round(6)



# Prompt (Claude, 12-nov-2026):  resume por serie la estacionalidad mensual de los retornos mediante la prueba
#   de Kruskal-Wallis y reporta la ACF en los rezagos indicados.



def diagnostico_estacionalidad(ret, rezagos=(5, 21, 252)):
    filas = []

    for c in ret.columns:
        s = ret[c].dropna()

        grupos = [
            s[s.index.month == mes].values
            for mes in range(1, 13)
        ]

        if all(len(g) >= 5 for g in grupos):
            kw_stat, kw_p = stats.kruskal(*grupos)
        else:
            kw_stat, kw_p = np.nan, np.nan

        max_lag = min(max(rezagos), len(s) - 1)

        acf_vals = acf(
            s,
            nlags=max_lag,
            fft=True
        )

        fila = {
            "serie": c,
            "n": len(s),
            "Kruskal_mes_p": kw_p
        }

        for lag in rezagos:
            fila[f"ACF_{lag}"] = (
                acf_vals[lag]
                if lag <= max_lag
                else np.nan
            )

        filas.append(fila)

    return pd.DataFrame(filas).round(6)




# Prompt (Claude, 20-dic-2026): "hazlo en una sola funcion que se llame
#   evaluar_tipo_transformacion, que reciba el nombre de la serie, perdon el
#   dataframe base1["variable"], excluye la estacionariedad"
# Uso: complementa a diagnostico_estacionariedad. Evalúa, solo en el tramo de
#   diagnóstico, si conviene la diferencia simple o el retorno logarítmico:
#   · λ de Box-Cox por el método de Guerrero (λ ≈ 0 → logaritmo; λ ≈ 1 → sin transformar);
#   · Spearman entre |Δx_t| y x_{t-1} (positiva → cambios proporcionales al nivel);
#   · Brown-Forsythe entre años (menor estadístico → varianza más estable);
#   · ACF en el rezago 1 (≈ −0,5 → la serie se diferenció de más);
#   · asimetría y curtosis en exceso (solo descriptivas).
# Referencias: Box y Cox (1964), Guerrero (1993), Brown y Forsythe (1974).

def evaluar_tipo_transformacion(
    serie,
    inicio=None,
    fin=None,
    alfa=0.05,
    rezagos_estacionalidad=(5, 21, 252),
):
    """
    Compara la primera diferencia y el retorno logarítmico de una serie
    en niveles. Incluye diagnósticos de estacionariedad, variabilidad,
    dependencia temporal y estacionalidad.

    Parameters
    ----------
    serie : pd.Series
        Serie en niveles con índice de fechas.
    inicio, fin : str, optional
        Tramo de análisis. Por defecto, cfg.DEV_INI a cfg.EDA_FIN.
    alfa : float
        Nivel de significancia de las pruebas.
    rezagos_estacionalidad : tuple
        Rezagos usados para calcular la ACF estacional.

    Returns
    -------
    pd.DataFrame
        Tabla con índice (variable, transformación) y los indicadores
        de cada transformación candidata.
    """
    inicio = inicio or cfg.DEV_INI
    fin = fin or cfg.EDA_FIN
    nombre = serie.name or "serie"

    s = serie.loc[inicio:fin].astype(float).dropna()
    positiva = bool((s > 0).all())

    if not positiva:
        print(
            f"Aviso: {nombre} tiene {(s <= 0).sum()} valores ≤ 0 "
            "en el tramo; no se evalúa el retorno logarítmico."
        )

    # 1. Crear transformaciones candidatas
    candidatas = {"diferencia": s.diff()}

    if positiva:
        candidatas["retorno_log"] = 100 * np.log(s).diff()

    candidatas = (
        pd.DataFrame(candidatas)
        .replace([np.inf, -np.inf], np.nan)
    )

    # 2. Estacionariedad: ADF, PP y KPSS
    estac = diagnostico_estacionariedad(candidatas).set_index("serie")
    estac["estacionaria"] = (
        (estac["ADF_p"] < alfa)
        & (estac["PP_p"] < alfa)
        & (estac["KPSS_p"] > alfa)
    )

    # 3. Estacionalidad en cada transformación candidata
    estac_estacional = (
        diagnostico_estacionalidad(
            candidatas,
            rezagos=rezagos_estacionalidad,
        )
        .set_index("serie")
        .drop(columns="n")
    )

    # 4. Lambda de Guerrero sobre la serie original en niveles
    lam = np.nan

    if positiva:
        g = s.groupby(s.index.year)
        validos = g.size() > 20
        m = g.mean()[validos]
        d = g.std()[validos]

        if len(m) > 0:
            grid = np.linspace(-1, 2, 61)
            cv = [
                np.std(d / m ** (1 - l)) / np.mean(d / m ** (1 - l))
                for l in grid
            ]
            lam = float(grid[int(np.argmin(cv))])

    # 5. Indicadores por transformación
    nivel_ayer = s.shift(1)
    filas = []

    for transf in candidatas.columns:
        x = candidatas[transf].dropna()

        grupos = [
            v.values
            for _, v in x.groupby(x.index.year)
            if len(v) > 20
        ]

        if len(grupos) >= 2:
            bf = stats.levene(*grupos, center="median")
            bf_stat, bf_p = bf.statistic, bf.pvalue
        else:
            bf_stat, bf_p = np.nan, np.nan

        rho, p_rho = stats.spearmanr(
            x.abs(),
            nivel_ayer.loc[x.index],
        )

        lb_p = acorr_ljungbox(
            x,
            lags=[10],
            return_df=True,
        )["lb_pvalue"].iloc[0]

        filas.append({
            "transformación": transf,
            "lambda_Guerrero": lam,
            "Spearman_rho": rho,
            "Spearman_p": p_rho,
            "BF_stat": bf_stat,
            "BF_p": bf_p,
            "ACF1": x.autocorr(lag=1),
            "LjungBox10_p": lb_p,
            "asimetría": stats.skew(x),
            "curtosis_exceso": stats.kurtosis(x),
        })

    indicadores = pd.DataFrame(filas).set_index("transformación")

    # 6. Integrar todos los diagnósticos
    tabla = (
        estac[
            ["n", "ADF_p", "PP_p", "KPSS_p", "estacionaria"]
        ]
        .join(indicadores)
        .join(estac_estacional)
    )

    # 7. Sugerir transformación según estacionariedad
    estacionarias = tabla.index[tabla["estacionaria"]].tolist()

    rho_d = tabla.loc["diferencia", "Spearman_rho"]
    p_d = tabla.loc["diferencia", "Spearman_p"]

    proporcional = (
        positiva
        and lam < 0.5
        and rho_d > 0
        and p_d < alfa
    )

    if not estacionarias:
        sugerida = "ninguna"
    elif proporcional and "retorno_log" in estacionarias:
        sugerida = "retorno_log"
    elif "diferencia" in estacionarias:
        sugerida = "diferencia"
    else:
        sugerida = estacionarias[0]

    tabla["sugerida"] = sugerida
    tabla.index.name = "transformación"

    return (
        tabla
        .assign(variable=nombre)
        .reset_index()
        .set_index(["variable", "transformación"])
    )




# PROMPT: "Para el análisis exploratorio de las series WTI, genera gráficos de asimetría y
#   exceso de curtosis, histogramas y QQ-plots frente a la normal; además, crea boxplots
#   y gráficos ACF y PACF para los retornos. Para la ACF, calcula
#   también la prueba Ljung-Box en los rezagos que consideres; para la PACF, reporta los
#   coeficientes por rezago y sus p-valores aproximados. Devuelve las tablas de resultados
#   correspondientes."

def graficar_asimetria_curtosis(datos):
    """Grafica la asimetría y la curtosis de una serie o de cada columna.

    La curtosis mostrada es el exceso de curtosis: una distribución normal
    tiene valor 0. Se ignoran valores nulos e infinitos.
    """
    if isinstance(datos, pd.Series):
        datos = datos.to_frame(name=datos.name or "serie")
    columnas = datos.select_dtypes(include="number").columns
    if len(columnas) == 0:
        raise ValueError("Se necesita al menos una columna numérica.")

    asimetria, curtosis = {}, {}
    for columna in columnas:
        valores = datos[columna].replace([np.inf, -np.inf], np.nan).dropna()
        if valores.empty:
            asimetria[columna] = np.nan
            curtosis[columna] = np.nan
        else:
            asimetria[columna] = stats.skew(valores)
            curtosis[columna] = stats.kurtosis(valores)  # exceso (Fisher)

    fig, axes = plt.subplots(1, 2, figsize=(12, max(4, 0.45 * len(columnas))))
    pd.Series(asimetria).sort_values().plot.barh(ax=axes[0], color="steelblue")
    axes[0].axvline(0, color="black", lw=0.8)
    axes[0].set_title("Asimetría")
    axes[0].set_xlabel("Asimetría de Fisher")
    pd.Series(curtosis).sort_values().plot.barh(ax=axes[1], color="darkorange")
    axes[1].axvline(0, color="black", lw=0.8, label="Normal = 0")
    axes[1].set_title("Curtosis (exceso)")
    axes[1].set_xlabel("Exceso de curtosis")
    axes[1].legend()
    fig.tight_layout()
    plt.show()
    return fig, axes


def graficar_histograma(serie, bins=30, nombre=None):
    """Grafica el histograma de una Serie o de cada columna numérica de un DataFrame."""
    es_serie = isinstance(serie, pd.Series)
    datos = serie.to_frame(name=serie.name or "Serie") if es_serie else serie
    if not isinstance(datos, pd.DataFrame):
        datos = pd.Series(datos, name=nombre or "Serie").to_frame()
    columnas = datos.select_dtypes(include="number").columns
    if len(columnas) == 0:
        raise ValueError("Se necesita al menos una columna numérica.")

    ncols = 1 if es_serie else min(3, len(columnas))
    nrows = int(np.ceil(len(columnas) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 3.8 * nrows), squeeze=False)
    for ax, columna in zip(axes.ravel(), columnas):
        valores = datos[columna].replace([np.inf, -np.inf], np.nan).dropna()
        if valores.empty:
            ax.set_title(f"{columna}: sin valores válidos")
            ax.axis("off")
            continue
        etiqueta = nombre or str(columna)
        ax.hist(valores, bins=bins, edgecolor="white", alpha=0.8)
        ax.set(title=f"Histograma de {etiqueta}", xlabel=etiqueta, ylabel="Frecuencia")
        ax.grid(axis="y", alpha=0.25)
    for ax in axes.ravel()[len(columnas):]:
        ax.axis("off")
    fig.tight_layout()
    plt.show()
    return fig, axes.ravel()[0] if es_serie else axes


def graficar_qqplot(serie, nombre=None):
    """Compara con una normal los cuantiles de una Serie o columnas numéricas."""
    es_serie = isinstance(serie, pd.Series)
    datos = serie.to_frame(name=serie.name or "Serie") if es_serie else serie
    if not isinstance(datos, pd.DataFrame):
        datos = pd.Series(datos, name=nombre or "Serie").to_frame()
    columnas = datos.select_dtypes(include="number").columns
    if len(columnas) == 0:
        raise ValueError("Se necesita al menos una columna numérica.")

    ncols = 1 if es_serie else min(3, len(columnas))
    nrows = int(np.ceil(len(columnas) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 5 * nrows), squeeze=False)
    for ax, columna in zip(axes.ravel(), columnas):
        valores = datos[columna].replace([np.inf, -np.inf], np.nan).dropna()
        titulo = nombre or str(columna)
        if len(valores) < 2:
            ax.set_title(f"{titulo}: menos de dos valores válidos")
            ax.axis("off")
            continue
        sm.qqplot(valores, line="45", ax=ax, fit=True)
        ax.set_title(f"QQ-plot normal de {titulo}")
    for ax in axes.ravel()[len(columnas):]:
        ax.axis("off")
    fig.tight_layout()
    plt.show()
    return fig, axes.ravel()[0] if es_serie else axes


def graficar_boxplot_anual(px):
    """Boxplot por año de cada serie: cambios de nivel y de dispersión entre años."""
    cols = list(px.columns)
    anios = sorted(px.index.year.unique())
    fig, axes = plt.subplots(len(cols), 1, figsize=(12, 2.4 * len(cols)), sharex=True)
    for ax, c in zip(np.atleast_1d(axes), cols):
        ax.boxplot([px.loc[px.index.year == a, c].values for a in anios])
        ax.set_ylabel(c); ax.grid(alpha=0.3)
        ax.set_xticks(range(1, len(anios) + 1)); ax.set_xticklabels(anios)
    plt.tight_layout(); plt.show()




def graficar_acf_con_pvalores(ret, lags=40, rezagos_prueba=(5, 21, 252), etiqueta="r_t"):
    """Grafica ACF de r_t y calcula pruebas Ljung–Box para varios rezagos.

    Ljung–Box contrasta conjuntamente H0: las autocorrelaciones hasta el
    rezago indicado son cero. Devuelve (figura, ejes, tabla de resultados).
    """
    es_serie = isinstance(ret, pd.Series)
    datos = ret.to_frame(name=ret.name or "serie") if es_serie else ret
    if not isinstance(datos, pd.DataFrame):
        datos = pd.DataFrame(datos)
    columnas = datos.select_dtypes(include="number").columns
    if len(columnas) == 0:
        raise ValueError("Se necesita al menos una columna numérica.")

    rezagos_prueba = sorted(set(int(k) for k in rezagos_prueba if int(k) > 0))
    if not rezagos_prueba:
        raise ValueError("rezagos_prueba debe incluir al menos un entero positivo.")

    fig, axes = plt.subplots(len(columnas), 1, figsize=(10, 3.5 * len(columnas)), squeeze=False)
    filas = []
    for ax, columna in zip(axes.ravel(), columnas):
        r = datos[columna].replace([np.inf, -np.inf], np.nan).dropna()
        if len(r) < 3:
            raise ValueError(f"La columna {columna!r} tiene menos de 3 observaciones válidas.")
        max_lag = min(int(lags), len(r) // 2)
        sm.graphics.tsa.plot_acf(
            r, lags=max_lag, ax=ax, zero=False, alpha=0.05,
            bartlett_confint=False, title=f"{columna}: ACF de {etiqueta}",
        )
        ax.set_xlabel("Rezago")
        ax.set_ylabel("Autocorrelación")
        ax.grid(alpha=0.2)

        validos = [k for k in rezagos_prueba if k < len(r)]
        if not validos:
            raise ValueError(f"Ningún rezago de prueba es menor que el tamaño de {columna!r}.")
        prueba = acorr_ljungbox(r, lags=validos, return_df=True)
        fila = {"serie": columna, "n": len(r)}
        for k in validos:
            fila[f"LB_Q({k})"] = prueba.loc[k, "lb_stat"]
            fila[f"LB_p({k})"] = prueba.loc[k, "lb_pvalue"]
        filas.append(fila)

    fig.tight_layout()
    plt.show()
    resultados = pd.DataFrame(filas).set_index("serie").round(4)
    return fig, axes.ravel(), resultados



def graficar_pacf_con_pvalores(ret, lags=40):
    """Grafica la PACF y devuelve sus coeficientes y p-valores aproximados.

    Los p-valores usan la aproximación normal con error estándar 1/sqrt(n);
    evalúan cada rezago por separado, no de forma conjunta.
    """
    es_serie = isinstance(ret, pd.Series)
    datos = ret.to_frame(name=ret.name or "serie") if es_serie else ret
    if not isinstance(datos, pd.DataFrame):
        datos = pd.DataFrame(datos)
    columnas = datos.select_dtypes(include="number").columns
    if len(columnas) == 0:
        raise ValueError("Se necesita al menos una columna numérica.")

    fig, axes = plt.subplots(len(columnas), 1, figsize=(10, 3.5 * len(columnas)), squeeze=False)
    filas = []
    for ax, columna in zip(axes.ravel(), columnas):
        r = datos[columna].replace([np.inf, -np.inf], np.nan).dropna()
        if len(r) < 3:
            raise ValueError(f"La columna {columna!r} tiene menos de 3 observaciones válidas.")
        max_lag = min(int(lags), len(r) // 2 - 1)
        if max_lag < 1:
            raise ValueError(f"No hay suficientes observaciones para calcular la PACF de {columna!r}.")

        coeficientes = sm.tsa.stattools.pacf(r, nlags=max_lag, method="ywm")
        sm.graphics.tsa.plot_pacf(
            r, lags=max_lag, ax=ax, zero=False, alpha=0.05, method="ywm",
            title=f"{columna}: PACF de retornos r_t",
        )
        ax.set_xlabel("Rezago")
        ax.set_ylabel("Autocorrelación parcial")
        ax.grid(alpha=0.2)

        se = 1 / np.sqrt(len(r))
        for k, coef in enumerate(coeficientes[1:], start=1):
            filas.append({
                "serie": columna,
                "rezago": k,
                "PACF": coef,
                "p_aprox": 2 * stats.norm.sf(abs(coef / se)),
            })

    fig.tight_layout()
    plt.show()
    resultados = pd.DataFrame(filas).set_index(["serie", "rezago"]).round(4)
    return fig, axes.ravel(), resultados





# Prompt (Claude, 11-nov-2026): " Ayúdame con la función para graficar la desviación estándar móvil con
#   ventanas de 21 y 63 días."


def graficar_volatilidad_movil(ret, ventanas=(21, 63)):
    """Grafica desviación estándar móvil de una Serie o de columnas numéricas."""
    datos = ret.to_frame(name=ret.name or "serie") if isinstance(ret, pd.Series) else ret
    if not isinstance(datos, pd.DataFrame):
        datos = pd.DataFrame(datos)
    columnas = datos.select_dtypes(include="number").columns
    ventanas = tuple(int(w) for w in ventanas if int(w) > 1)
    if len(columnas) == 0 or not ventanas:
        raise ValueError("Se requieren columnas numéricas y ventanas mayores que 1.")

    fig, axes = plt.subplots(len(columnas), 1, figsize=(12, 3 * len(columnas)), squeeze=False)
    for ax, columna in zip(axes.ravel(), columnas):
        s = datos[columna].replace([np.inf, -np.inf], np.nan)
        for w in ventanas:
            ax.plot(s.rolling(w).std(), lw=1, label=f"Ventana {w}")
        ax.set_title(f"{columna}: volatilidad móvil")
        ax.set_ylabel("Desviación estándar")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    plt.show()
    return fig, axes.ravel()


# PROMPT: "Ayúdame con una función que evalúe los residuos de una o varias ecuaciones de media con la prueba ARCH-LM,
#   usando un número configurable de rezagos, y devuelve por serie el número de observaciones,
#   los estadísticos y valores p de las pruebas LM y F."

def diagnostico_arch_lm(residuos_media, lags=10):
    """Aplica ARCH-LM a residuos de una ecuación de media, por serie.

    H0: no hay efectos ARCH hasta el número de rezagos especificado.
    """
    datos = (residuos_media.to_frame(name=residuos_media.name or "serie")
             if isinstance(residuos_media, pd.Series) else residuos_media)
    if not isinstance(datos, pd.DataFrame):
        datos = pd.DataFrame(datos)
    columnas = datos.select_dtypes(include="number").columns
    if len(columnas) == 0:
        raise ValueError("Se necesita al menos una columna numérica de residuos.")
    if int(lags) < 1:
        raise ValueError("lags debe ser un entero positivo.")

    filas = []
    for columna in columnas:
        s = datos[columna].replace([np.inf, -np.inf], np.nan).dropna()
        if len(s) <= int(lags) + 1:
            raise ValueError(f"No hay suficientes residuos válidos en {columna!r} para lags={lags}.")
        lm_stat, lm_p, f_stat, f_p = het_arch(s, nlags=int(lags))
        filas.append({
            "serie": columna,
            "n": len(s),
            "ARCH_LM_stat": lm_stat,
            "ARCH_LM_p": lm_p,
            "ARCH_F_stat": f_stat,
            "ARCH_F_p": f_p,
            "lags": int(lags),
        })
    return pd.DataFrame(filas).set_index("serie").round(4)


# PROMPT: "Ayúdame a crear una función que identifique y devuelva los valores atípicos
# de una serie cuando su |z-score| supere un k. Si no se especifica k"

def outliers_z(r, k=None):
    """Observaciones con |z| > k, con media y desviación de la propia serie que se pase (train)."""
    k = cfg.umbral_outlier_z if k is None else k
    r = r.dropna()
    return r[(r - r.mean()).abs() > k * r.std()]





# Prompt (Claude, 29-dic-2026): bloques walk-forward para el ajuste de hiperparámetros y
#   para la evaluación fuera de muestra con reestimación periódica.
def bloques_walk_forward(val_ini, val_fin, meses=cfg.meses_bloque,
                         train_ini=cfg.DEV_INI, ventana_anios=cfg.ventana_rolling_anios):
    """
    Divide el periodo [val_ini, val_fin] en ventanas consecutivas de `meses` meses.

    En cada ventana, el modelo se entrena con los datos anteriores al inicio de la ventana
    y pronostica a un día cada sesión de la ventana, sin reestimarse dentro de ella.

    Parameters
    ----------
    val_ini, val_fin : str o pd.Timestamp
        Inicio y fin del periodo que se divide en ventanas (validación o test).
    meses : int
        Largo de cada ventana en meses (= frecuencia de reestimación).
    train_ini : str o pd.Timestamp
        Primera fecha del entrenamiento.
    ventana_anios : int o None
        None usa ventana expansiva (el train siempre empieza en train_ini).
        Un número usa ventana móvil de ese largo en años.

    Returns
    -------
    pd.DataFrame
        Una fila por ventana con: bloque, train_ini, train_fin, val_ini, val_fin.
        La última ventana se recorta en val_fin si no completa los `meses`.
    """
    filas = []
    inicio = pd.Timestamp(val_ini)
    fin_total = pd.Timestamp(val_fin)
    bloque = 1

    while inicio <= fin_total:
        # Fin de la ventana: `meses` meses después, sin pasar de val_fin
        fin = min(inicio + pd.DateOffset(months=meses) - pd.Timedelta(days=1), fin_total)

        # Inicio del train: fijo (expansiva) o `ventana_anios` antes del inicio (móvil)
        if ventana_anios is None:
            t_ini = pd.Timestamp(train_ini)
        else:
            t_ini = max(pd.Timestamp(train_ini), inicio - pd.DateOffset(years=ventana_anios))

        filas.append({
            "bloque": bloque,
            "train_ini": t_ini,
            "train_fin": inicio - pd.Timedelta(days=1),   # el train termina el día anterior a la ventana
            "val_ini": inicio,
            "val_fin": fin,
        })
        inicio = fin + pd.Timedelta(days=1)
        bloque += 1

    return pd.DataFrame(filas)






























































































































































































































































