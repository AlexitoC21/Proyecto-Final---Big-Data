# Brawl Stars Analytics & ML — Predicción Competitiva en *Solo Showdown*

Pipeline de ingeniería de datos, análisis exploratorio, modelado predictivo distribuido con **Apache Spark (PySpark / MLlib)** y aplicación web interactiva en **Streamlit** para evaluar el rendimiento competitivo y predecir la clasificación **Top 4** en partidas *ranked* del modo Supervivencia Solo (*Solo Showdown*) de *Brawl Stars*.

El proyecto procesa **1,012,131 partidas competitivas** (**10,121,310 participaciones individuales**) mediante una partición cronológica 80/20 libre de fuga de datos, comparando **Regresión Logística** y **Random Forest** bajo escenarios con y sin trofeos del jugador.

---

## Resultados Principales

| Modelo | Escenario | Variables | ROC-AUC | PR-AUC | Log-Loss | Brier Score | Hit@4 (Sala) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Línea Base (Azar $p=0.40$) | Referencia | — | 0.50000 | 0.40000 | 0.67301 | 0.24000 | 40.00 % |
| Regresión Logística | Sin Trofeos | 15 | 0.59350 | 0.48882 | 0.65925 | 0.23344 | 48.22 % |
| Regresión Logística | Con Trofeos | 17 | 0.60063 | 0.49535 | 0.65742 | 0.23257 | 48.40 % |
| Random Forest | Sin Trofeos | 15 | 0.59712 | 0.49424 | 0.65785 | 0.23281 | 48.40 % |
| **Random Forest** | **Con Trofeos** | **17** | **0.60509** | **0.50227** | **0.65579** | **0.23181** | **48.93 %** |

---

## Estructura del Repositorio

```text
.
├── app/                         # Aplicación web interactiva en Streamlit
│   ├── data_loader.py           # Carga en caché de artefactos, SparkSession y modelos MLlib
│   ├── main.py                  # Interfaz multipestaña y visualizaciones con Plotly
│   └── recommender.py           # Reconstrucción de features (17 vars) e inferencia en vivo
├── data/                        # Carpeta de almacenamiento de datos (excluida de Git por tamaño)
│   ├── data.txt                 # Archivo con el enlace de descarga en Google Drive
│   └── raw/                     # Carpeta destino para descomprimir el dataset crudo (y procesado)
├── docs/                        # Documentación detallada del sistema y uso
│   ├── DOCUMENTACION_TECNICA.md # Arquitectura, flujo de datos y fórmula de recomendación
│   └── MANUAL_USUARIO.md        # Guía paso a paso por pestaña del dashboard
├── models/                      # Directorio auxiliar para exportación de modelos
├── notebooks/                   # Pipelines principales de procesamiento y modelado
│   ├── ingenieria_datos.ipynb   # Limpieza, auditoría de calidad, Parquet y benchmarks Spark
│   └── analisis_y_ml.ipynb      # Análisis del meta, feature engineering, entrenamiento y evaluación
├── results/                     # Artefactos generados por los notebooks y consumidos por la app
│   ├── analisis/                # Métricas CSV, gráficas PNG, features Parquet y modelos entrenados
│   ├── benchmark/               # Pruebas de escalabilidad por núcleos y formatos (JSONL vs Parquet)
│   ├── calidad/                 # Reportes de validación de esquemas y registros rechazados
│   └── validacion/              # Resultados de validación de ingestión
├── scripts/                     # Scripts auxiliares de verificación de datos
│   ├── validar_brawl.py
│   └── validacion_brawl.json
├── requeriments.txt             # Dependencias de Python del proyecto
└── validacion_brawl.json
```

---

## Requisitos del Sistema

- **Sistema operativo:** Ubuntu Linux (o entorno compatible con Linux/WSL2).
- **Java:** OpenJDK 17 (`openjdk-17-jdk-headless`), requerido por PySpark.
- **Python:** Python 3.10 o superior.
- **Librerías principales:** `pyspark==4.0.1`, `streamlit`, `plotly`, `pandas`, `pyarrow`, `scikit-learn`, `matplotlib`, `seaborn`.

### Instalación del Entorno

1. **Instalar OpenJDK 17** (si aún no está instalado):
   ```bash
   sudo apt update && sudo apt install -y openjdk-17-jdk-headless
   ```

2. **Clonar el repositorio y crear el entorno virtual:**
   ```bash
   git clone <URL_DEL_REPOSITORIO>
   cd <NOMBRE_DEL_REPOSITORIO>
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Instalar dependencias:**
   ```bash
   pip install --upgrade pip
   pip install -r requeriments.txt
   ```

---

## Instrucciones de Ejecución

### 1. Descargar y descomprimir el dataset en `data/`
Debido al tamaño de los archivos de partidas, el dataset completo no se aloja directamente en GitHub. Su ubicación está registrada en [`data/data.txt`](data/data.txt) y disponible en el siguiente enlace de Google Drive:

- **Enlace al dataset (crudo y procesado):** [Google Drive — Dataset Brawl Stars](https://drive.google.com/drive/folders/1qBbAOz8dHvTHrrOqpHPnzqvjboj7FEPi?usp=sharing)

El enlace contiene **tanto el dataset crudo (`raw`) como el dataset ya procesado**:

1. Descarga las carpetas/archivos comprimidos desde Google Drive.
2. Descomprime el contenido dentro de la carpeta `data/` del proyecto (asegurándote de que los archivos crudos queden dentro de `data/raw/`):
   ```bash
   mkdir -p data/raw
   # Si descargaste el archivo comprimido en formato .zip:
   unzip <archivo_dataset>.zip -d data/
   # O si los archivos crudos vienen comprimidos por separado:
   # unzip <dataset_raw>.zip -d data/raw/
   ```

> **Notas:**
> - Si descargas también la carpeta del **dataset procesado** desde Google Drive y la colocas en `data/`, puedes omitir la ejecución del primer *notebook* (`ingenieria_datos.ipynb`) y pasar directamente a `analisis_y_ml.ipynb`.
> - Si únicamente deseas levantar la aplicación web (`app/main.py`) utilizando los artefactos y modelos ya entrenados incluidos en `results/analisis/`, puedes pasar directamente al **Paso 3**.

### 2. Ejecutar los Notebooks (Ingeniería de Datos y ML)
Con el entorno virtual activo (`.venv`), abre Jupyter Notebook o VS Code y ejecuta los *notebooks* en orden:

1. **`notebooks/ingenieria_datos.ipynb`**
   - Audita esquemas y filtra partidas competitivas (`ranked`) válidas de *Solo Showdown* a partir de `data/raw/`.
   - Transforma los datos crudos a formato columnar **Parquet**.
   - Genera reportes de calidad (`results/calidad/`) y *benchmarks* de escalabilidad (`results/benchmark/`).

2. **`notebooks/analisis_y_ml.ipynb`**
   - Calcula estadísticas de *brawlers*, mapas, sinergias suavizadas y enfrentamientos directos.
   - Realiza la partición cronológica **80/20** a nivel de `battle_id` y construye las matrices de características (15 variables base y 17 variables con trofeos).
   - Entrena y evalúa **Regresión Logística** y **Random Forest** en Spark MLlib, guardando los modelos (`PipelineModel`) y resultados en `results/analisis/`.

### 3. Iniciar la Aplicación Web Interactiva (Streamlit)
Desde la raíz del proyecto, activa el entorno virtual y ejecuta la aplicación:

```bash
source .venv/bin/activate && streamlit run app/main.py
```

Abre tu navegador en **`http://localhost:8501`**.

---

## Módulos de la Aplicación Web (`app/`)

1. **Panorama Competitivo y Mapas:** KPIs globales del dataset, impacto del nivel de poder (1–11), ventaja relativa frente al *lobby* y volumen de partidas por mapa.
2. **Brawlers y Enfrentamientos:** Cruce entre popularidad (*pick rate*) y efectividad (*Top 4 rate*), mejores/peores emparejamientos por personaje y matriz de enfrentamientos directos.
3. **Evaluación del Modelo ML:** Comparativa de métricas (`ROC-AUC`, `PR-AUC`, `Log-Loss`, `Brier Score`, `Hit@4`), importancia de variables Gini, curvas de calibración y distribución de probabilidades en *test*.
4. **Simulador de Partida (ML):** Inferencia en vivo con PySpark (`PipelineModel.transform()`) para estimar la probabilidad de Top 4 según *brawler*, mapa, nivel de poder, trofeos y composición de la sala.
5. **Sistema de Recomendación:** Ranking de los mejores *brawlers* para un mapa, nivel de poder y trofeos dados, combinando la probabilidad predicha por Random Forest con la ventaja histórica frente a hasta 3 rivales frecuentes seleccionados.

---

## Documentación Adicional

- [`docs/DOCUMENTACION_TECNICA.md`](docs/DOCUMENTACION_TECNICA.md): Arquitectura de los módulos en `app/`, flujo de inferencia en PySpark y formulación del índice de recomendación.
- [`docs/MANUAL_USUARIO.md`](docs/MANUAL_USUARIO.md): Guía detallada de navegación y uso por pestaña del dashboard.
