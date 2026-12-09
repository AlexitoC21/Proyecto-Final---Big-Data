import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd
import streamlit as st


def obtener_raiz_proyecto() -> Path:
    actual = Path(__file__).resolve()
    for padre in [actual.parent, *actual.parents]:
        if (padre / "results" / "analisis" / "manifiesto_entrega.json").exists():
            return padre
    raise FileNotFoundError("No se encontró results/analisis/manifiesto_entrega.json")


RAIZ = obtener_raiz_proyecto()
RUTA_ANALISIS = RAIZ / "results" / "analisis"
RUTA_PROCESADOS = RAIZ / "data" / "processed"
RUTA_MODELOS = RUTA_ANALISIS / "modelos"


def configurar_java_home():
    jvm_dir = Path("/usr/lib/jvm")
    for preferido in ("java-21-openjdk-amd64", "java-17-openjdk-amd64"):
        ruta = jvm_dir / preferido
        if (ruta / "bin" / "java").exists():
            os.environ["JAVA_HOME"] = str(ruta)
            os.environ["PATH"] = f"{ruta}/bin:" + os.environ.get("PATH", "")
            return

    java_bin = shutil.which("java")
    if java_bin:
        os.environ["JAVA_HOME"] = str(Path(java_bin).resolve().parent.parent)


@st.cache_data(show_spinner=False)
def cargar_manifiesto() -> dict:
    with open(RUTA_ANALISIS / "manifiesto_entrega.json", "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def cargar_tablas_analisis() -> dict[str, pd.DataFrame]:
    archivos_csv = {
        "brawlers": "estadisticas_brawlers.csv",
        "mapas": "estadisticas_mapas.csv",
        "rendimiento_mapa": "rendimiento_brawler_mapa.csv",
        "enfrentamientos": "enfrentamientos_brawlers.csv",
        "poder": "estadisticas_poder.csv",
        "ventaja_sala": "estadisticas_ventaja_sala.csv",
        "brackets_trofeos": "estadisticas_brackets_trofeos.csv",
        "evolucion_mensual": "evolucion_mensual_ranked.csv",
        "comparacion_modelos": "comparacion_modelos.csv",
        "calibracion": "calibracion_modelos.csv",
        "importancias_rf": "importancias_random_forest.csv",
        "coeficientes_lr": "coeficientes_regresion_logistica.csv",
    }
    datos = {}
    for clave, nombre_archivo in archivos_csv.items():
        ruta = RUTA_ANALISIS / nombre_archivo
        if ruta.exists():
            datos[clave] = pd.read_csv(ruta)

    datos["cat_brawlers"] = pd.read_parquet(RUTA_PROCESADOS / "brawlers.parquet")
    datos["cat_mapas"] = pd.read_parquet(RUTA_PROCESADOS / "mapas.parquet")
    return datos


@st.cache_data(show_spinner=False)
def cargar_muestra_predicciones(max_filas: int = 50000) -> pd.DataFrame:
    ruta_pred = RUTA_ANALISIS / "predicciones_test.parquet"
    df = pd.read_parquet(ruta_pred)
    if len(df) > max_filas:
        df = df.sample(n=max_filas, random_state=42)
    return df


@st.cache_resource(show_spinner="Inicializando motor de inferencia PySpark...")
def cargar_modelos_spark():
    configurar_java_home()

    os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    for var in ("HADOOP_CONF_DIR", "YARN_CONF_DIR", "SPARK_CONF_DIR"):
        os.environ.pop(var, None)

    from pyspark.ml import PipelineModel
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder
        .appName("BrawlDashboard_Inferencia")
        .master("local[2]")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.enabled", "false")
        .config("spark.hadoop.fs.defaultFS", "file:///")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    modelos = {
        "rf_con_trofeos": PipelineModel.load(str(RUTA_MODELOS / "rf_con_trofeos")),
        "rf_sin_trofeos": PipelineModel.load(str(RUTA_MODELOS / "rf_sin_trofeos")),
    }
    return spark, modelos
