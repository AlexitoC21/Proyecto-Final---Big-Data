# Documentación Técnica — Aplicación Web Brawl Stars Analytics & ML

## 1. Arquitectura del Sistema
La aplicación corresponde al módulo de visualización, inferencia predictiva y recomendación (Integrante 3) del proyecto de análisis sobre partidas *ranked* del modo Supervivencia Solo (*Solo Showdown*) de Brawl Stars.

### Estructura de Módulos (`app/`)
* **`app/data_loader.py`**: Gestiona la resolución de rutas del proyecto, la carga en caché (`@st.cache_data`) de los resultados agregados en formato CSV y Parquet, la configuración automática de `JAVA_HOME` (OpenJDK 17) y la inicialización única de `SparkSession` en modo local (`127.0.0.1`) mediante `@st.cache_resource` para cargar los modelos serializados `PipelineModel` (`rf_con_trofeos` y `rf_sin_trofeos`).
* **`app/recommender.py`**: Reconstruye el vector de 17 características (`VectorAssembler`) compatible con los *pipelines* de Spark MLlib, ejecuta inferencia por lotes y calcula el índice compuesto de recomendación combinando la probabilidad predicha por Random Forest ($P(\text{Top 4})$) con la tasa histórica de superioridad posicional frente a rivales seleccionados.
* **`app/main.py`**: Implementa la interfaz web multipestaña en Streamlit y las visualizaciones interactivas con Plotly.

## 2. Flujo de Datos e Inferencia
1. **Capa analítica**: Lee directamente los artefactos generados en `results/analisis/` (`estadisticas_brawlers.csv`, `estadisticas_mapas.csv`, `rendimiento_brawler_mapa.csv`, `enfrentamientos_brawlers.csv`, `comparacion_modelos.csv`, `calibracion_modelos.csv`, `importancias_random_forest.csv` y `predicciones_test.parquet`).
2. **Capa predictiva en vivo**: Al recibir parámetros desde el simulador o el recomendador, construye las variables individuales y relativas de sala, ejecuta `PipelineModel.transform()` en PySpark y extrae la probabilidad de clasificación en Top 4.
3. **Fórmula del sistema de recomendación**: Para todos los personajes con al menos 100 participaciones en el mapa elegido, evalúa:
   `Score = (1 - w) * Prob_RF_Top4 + w * Ventaja_vs_Rivales`
   donde `w = 0.35` si el usuario selecciona brawlers rivales frecuentes y `w = 0.0` en caso contrario.

## 3. Requisitos y Ejecución
* **Sistema operativo**: Ubuntu Linux
* **Dependencias**: Python 3.10+, OpenJDK 17 (`openjdk-17-jdk-headless`), `pyspark==4.0.1`, `streamlit`, `plotly`, `pandas`, `pyarrow`.
* **Comando de arranque**:
  `source .venv/bin/activate && streamlit run app/main.py`
