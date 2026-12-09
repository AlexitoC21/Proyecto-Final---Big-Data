# Manual de Usuario — Dashboard Interactivo Brawl Stars (Supervivencia Solo)

## 1. Inicio de la Aplicación
1. Abra una terminal en el directorio `ProyectoBigDataF`.
2. Active el entorno virtual con `source .venv/bin/activate`.
3. Ejecute `streamlit run app/main.py` y abra `http://localhost:8501` en su navegador.

## 2. Guía por Pestañas

### 1. Panorama Competitivo y Mapas
* **Indicadores clave (KPIs)**: Muestra el total de partidas analizadas (1,012,131), participaciones (10,121,310), tasa base de Top 4 (40.0%) y métricas del mejor modelo (`Random Forest Con Trofeos`, ROC AUC = 0.6051).
* **Impacto de poder y ventaja de sala**: Gráficas interactivas que muestran cómo cambia la tasa de Top 4 según el nivel de poder (1 a 11) y la diferencia de poder frente al promedio de la sala.
* **Estadísticas por mapa**: Control deslizante para filtrar los mapas con mayor volumen de partidas, mostrando el personaje más utilizado y el nivel de poder promedio.

### 2. Brawlers y Enfrentamientos
* **Meta competitivo**: Gráfica de dispersión que cruza la popularidad (*pick rate* por partida) contra la efectividad (*Top 4 rate*), con filtros por mínimo de participaciones y buscador por nombre.
* **Enfrentamientos directos**: Selecciona un *brawler* para visualizar sus 10 mejores y 10 peores emparejamientos posicionales, además de una matriz de calor entre los 15 personajes más populares.

### 3. Evaluación del Modelo ML
* Presenta la tabla comparativa de algoritmos (Regresión Logística vs Random Forest, con y sin trofeos), la importancia Gini de las variables, la curva de calibración por deciles y el histograma de probabilidades predichas sobre el conjunto de prueba cronológico.

### 4. Simulador de Partida (ML)
* Permite configurar tu **Brawler**, **Mapa**, **Nivel de Poder (1–11)**, **Trofeos** y condiciones promedio de la sala (poder promedio de rivales, rivales en Poder 11 y rivales usando el mismo personaje).
* Al pulsar **Calcular Predicción con Modelos Spark**, devuelve la probabilidad estimada de quedar en Top 4 bajo ambos escenarios de Random Forest y su diferencia frente al azar (40%).

### 5. Sistema de Recomendación
* Selecciona el **Mapa**, tu **Nivel de Poder**, tu **Rango de Trofeos** y, de manera opcional, hasta **3 Brawlers rivales** frecuentes en ese mapa.
* Al pulsar **Generar Recomendaciones**, el sistema despliega una tabla y gráfica comparativa con los mejores candidatos ordenados por el Índice de Recomendación.
