import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_loader import (
    cargar_manifiesto,
    cargar_modelos_spark,
    cargar_muestra_predicciones,
    cargar_tablas_analisis,
)
from recommender import construir_fila_features, predecir_lote_spark, recomendar_brawlers

st.set_page_config(
    page_title="Brawl Stars Analytics & ML — Solo Showdown",
    page_icon="🏆",
    layout="wide",
)

manifiesto = cargar_manifiesto()
tablas = cargar_tablas_analisis()

st.title("Brawl Stars — Analítica Competitiva, Predicción y Recomendación (Supervivencia Solo)")
st.caption(
    f"Dataset Ranked: {manifiesto['dataset']['total_partidas']:,} partidas "
    f"({manifiesto['dataset']['total_participaciones']:,} participaciones) | "
    f"Corte cronológico UTC: {manifiesto['dataset']['corte_cronologico_utc']}"
)

tabs = st.tabs([
    "1. Panorama Competitivo y Mapas",
    "2. Brawlers y Enfrentamientos",
    "3. Evaluación del Modelo ML",
    "4. Simulador de Partida (ML)",
    "5. Sistema de Recomendación",
])

# ==============================================================================
# TAB 1: PANORAMA COMPETITIVO Y MAPAS
# ==============================================================================
with tabs[0]:
    ds = manifiesto["dataset"]
    mm = manifiesto["mejor_modelo"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Partidas Analizadas", f"{ds['total_partidas']:,}", "Modo Solo Showdown")
    c2.metric("Participaciones", f"{ds['total_participaciones']:,}", "10 jugadores / sala")
    c3.metric("Tasa Base Top 4", f"{ds['tasa_base_top4']*100:.1f}%", f"Win Rate Base: {ds['tasa_base_win']*100:.1f}%")
    c4.metric("Mejor Modelo ML", mm["nombre"], f"ROC AUC: {mm['roc_auc']:.4f}")

    st.divider()

    col_izq, col_der = st.columns(2)
    with col_izq:
        st.subheader("Impacto de la Ventaja de Poder en la Sala")
        df_ventaja = tablas["ventaja_sala"]
        fig_ventaja = px.bar(
            df_ventaja,
            x="grupo_diferencia_poder",
            y=["top4_rate", "win_rate"],
            barmode="group",
            labels={"value": "Tasa", "grupo_diferencia_poder": "Diferencia de Poder vs Promedio Sala", "variable": "Métrica"},
            color_discrete_map={"top4_rate": "#2E86C1", "win_rate": "#F39C12"},
        )
        fig_ventaja.add_hline(y=0.40, line_dash="dash", line_color="gray", annotation_text="Azar Top-4 (40%)")
        st.plotly_chart(fig_ventaja, use_container_width=True)

    with col_der:
        st.subheader("Rendimiento por Nivel de Poder (1 a 11)")
        df_poder = tablas["poder"]
        fig_poder = px.line(
            df_poder,
            x="nivel_poder",
            y="top4_rate",
            markers=True,
            error_y="se_top4",
            labels={"nivel_poder": "Nivel de Poder", "top4_rate": "Tasa Top 4"},
        )
        fig_poder.add_hline(y=0.40, line_dash="dash", line_color="gray")
        st.plotly_chart(fig_poder, use_container_width=True)

    st.subheader("Estadísticas por Mapa de Supervivencia")
    df_mapas = tablas["mapas"].sort_values("partidas", ascending=False)
    top_n_mapas = st.slider("Cantidad de mapas a graficar (por volumen de partidas)", 5, len(df_mapas), 15)
    fig_mapas = px.bar(
        df_mapas.head(top_n_mapas),
        x="map_name",
        y="partidas",
        color="poder_promedio",
        hover_data=["pct_partidas", "trofeos_promedio", "brawler_mas_usado", "pick_rate_lider_pct"],
        labels={"map_name": "Mapa", "partidas": "Total de Partidas", "poder_promedio": "Poder Promedio"},
        color_continuous_scale="Viridis",
    )
    st.plotly_chart(fig_mapas, use_container_width=True)
    st.dataframe(df_mapas, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 2: BRAWLERS Y ENFRENTAMIENTOS
# ==============================================================================
with tabs[1]:
    df_brawlers = tablas["brawlers"].copy()
    df_enf = tablas["enfrentamientos"]

    st.subheader("Meta Competitivo de Brawlers (Popularidad vs Efectividad Top 4)")
    col_f1, col_f2 = st.columns(2)
    min_part = col_f1.number_input("Mínimo de participaciones", min_value=0, max_value=500000, value=10000, step=5000)
    busqueda_brawler = col_f2.text_input("Filtrar brawler por nombre", "")

    df_b_filtrado = df_brawlers[df_brawlers["participaciones"] >= min_part]
    if busqueda_brawler.strip():
        df_b_filtrado = df_b_filtrado[
            df_b_filtrado["brawler_name"].str.contains(busqueda_brawler.strip().upper(), na=False)
        ]

    fig_scatter = px.scatter(
        df_b_filtrado,
        x="pick_rate_partida_pct",
        y="top4_rate",
        size="participaciones",
        color="win_rate",
        text="brawler_name",
        hover_data=["poder_promedio", "trofeos_reg_promedio", "top4_ic95_inf", "top4_ic95_sup"],
        labels={
            "pick_rate_partida_pct": "Tasa de Aparición por Partida (%)",
            "top4_rate": "Tasa Top 4",
            "win_rate": "Win Rate (1°)",
        },
        color_continuous_scale="Turbo",
    )
    fig_scatter.update_traces(textposition="top center", textfont_size=9)
    fig_scatter.add_hline(y=0.40, line_dash="dash", line_color="gray", annotation_text="Base Top-4 (0.40)")
    st.plotly_chart(fig_scatter, use_container_width=True)

    st.dataframe(
        df_b_filtrado.sort_values("top4_rate", ascending=False),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.subheader("Análisis de Enfrentamientos Directos (Matchups Posicionales)")
    lista_nombres_b = sorted(df_brawlers["brawler_name"].unique().tolist())
    col_m1, col_m2 = st.columns([1, 2])

    with col_m1:
        brawler_sel = st.selectbox(
            "Selecciona un Brawler para analizar sus enfrentamientos",
            lista_nombres_b,
            index=lista_nombres_b.index("SHELLY") if "SHELLY" in lista_nombres_b else 0,
        )
        min_coincidencias = st.slider("Mínimo de coincidencias en sala", 100, 50000, 5000, step=500)

    b_id_sel = int(df_brawlers[df_brawlers["brawler_name"] == brawler_sel]["brawler_id"].iloc[0])

    # Unificar enfrentamientos donde el brawler seleccionado aparece como A o como B
    como_a = df_enf[df_enf["brawler_a_id"] == b_id_sel][
        ["brawler_b_name", "coincidencias", "tasa_a_supera_b"]
    ].rename(columns={"brawler_b_name": "rival", "tasa_a_supera_b": "tasa_supera"})

    como_b = df_enf[df_enf["brawler_b_id"] == b_id_sel][
        ["brawler_a_name", "coincidencias", "tasa_a_supera_b"]
    ].rename(columns={"brawler_a_name": "rival"})
    como_b["tasa_supera"] = 1.0 - como_b["tasa_a_supera_b"]
    como_b = como_b[["rival", "coincidencias", "tasa_supera"]]

    matchups_b = pd.concat([como_a, como_b], ignore_index=True)
    matchups_b = matchups_b[matchups_b["coincidencias"] >= min_coincidencias].sort_values("tasa_supera", ascending=False)

    with col_m2:
        if not matchups_b.empty:
            c_best, c_worst = st.columns(2)
            with c_best:
                st.markdown(f"**Mejores enfrentamientos para {brawler_sel} (Top 10)**")
                st.dataframe(matchups_b.head(10), use_container_width=True, hide_index=True)
            with c_worst:
                st.markdown(f"**Peores enfrentamientos para {brawler_sel} (Bottom 10)**")
                st.dataframe(matchups_b.tail(10).sort_values("tasa_supera"), use_container_width=True, hide_index=True)
        else:
            st.info("No hay enfrentamientos con ese mínimo de coincidencias.")

    # Matriz de calor Top 15 brawlers más populares
    st.markdown("**Matriz de Enfrentamientos entre los 15 Brawlers más populares (Tasa en que Fila supera en rango a Columna)**")
    top15_ids = df_brawlers.sort_values("participaciones", ascending=False).head(15)["brawler_id"].tolist()
    top15_names = df_brawlers.sort_values("participaciones", ascending=False).head(15)["brawler_name"].tolist()
    id_to_name = dict(zip(df_brawlers["brawler_id"], df_brawlers["brawler_name"]))

    matriz = pd.DataFrame(0.50, index=top15_names, columns=top15_names)
    sub_enf = df_enf[df_enf["brawler_a_id"].isin(top15_ids) & df_enf["brawler_b_id"].isin(top15_ids)]
    for _, r in sub_enf.iterrows():
        na = id_to_name[r["brawler_a_id"]]
        nb = id_to_name[r["brawler_b_id"]]
        tasa = float(r["tasa_a_supera_b"])
        matriz.loc[na, nb] = round(tasa, 4)
        matriz.loc[nb, na] = round(1.0 - tasa, 4)

    fig_heat = px.imshow(
        matriz,
        text_auto=".2f",
        color_continuous_scale="RdBu",
        zmin=0.35,
        zmax=0.65,
        aspect="auto",
    )
    st.plotly_chart(fig_heat, use_container_width=True)

# ==============================================================================
# TAB 3: EVALUACIÓN DEL MODELO ML
# ==============================================================================
with tabs[2]:
    st.subheader("Comparación de Algoritmos y Escenarios (Conjunto Test Cronológico)")
    df_comp = tablas["comparacion_modelos"]
    st.dataframe(df_comp, use_container_width=True, hide_index=True)

    c_ml1, c_ml2 = st.columns(2)
    with c_ml1:
        st.markdown("**Importancia de Variables (Random Forest)**")
        escenario_imp = st.radio("Escenario", ["Con Trofeos", "Sin Trofeos"], horizontal=True)
        df_imp = tablas["importancias_rf"][tablas["importancias_rf"]["escenario"] == escenario_imp].sort_values(
            "importancia_gini", ascending=True
        )
        fig_imp = px.bar(
            df_imp,
            x="importancia_gini",
            y="variable",
            orientation="h",
            labels={"importancia_gini": "Importancia Gini", "variable": "Característica"},
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    with c_ml2:
        st.markdown("**Curva de Calibración por Deciles (Probabilidad Predicha vs Real)**")
        df_cal = tablas["calibracion"]
        fig_cal = px.line(
            df_cal,
            x="prob_predicha_media",
            y="tasa_top4_real",
            color="modelo",
            markers=True,
            labels={"prob_predicha_media": "Probabilidad Predicha Media", "tasa_top4_real": "Tasa Top 4 Real"},
        )
        fig_cal.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Calibración Perfecta", line=dict(dash="dash", color="gray"))
        )
        st.plotly_chart(fig_cal, use_container_width=True)

    st.markdown("**Distribución de Probabilidades en Test (`predicciones_test.parquet`)**")
    df_preds = cargar_muestra_predicciones(30000)
    df_preds["Resultado Real"] = df_preds["label"].map({1.0: "Top 4 (Éxito)", 0.0: "Posición 5-10"})
    fig_hist = px.histogram(
        df_preds,
        x="p_rf_con",
        color="Resultado Real",
        barmode="overlay",
        nbins=40,
        opacity=0.65,
        labels={"p_rf_con": "Probabilidad Predicha Top 4 (Random Forest Con Trofeos)"},
    )
    st.plotly_chart(fig_hist, use_container_width=True)

# ==============================================================================
# TAB 4: SIMULADOR DE PARTIDA (INFERENCIA ML EN VIVO)
# ==============================================================================
with tabs[3]:
    st.subheader("Simulador de Probabilidad de Top 4 (Inferencia PySpark MLlib)")
    st.write("Configura tu participación y las condiciones promedio de la sala para evaluar los modelos entrenados.")

    df_b = tablas["brawlers"].sort_values("brawler_name")
    df_m = tablas["mapas"].sort_values("map_name")

    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        brawler_sim_name = st.selectbox("Tu Brawler", df_b["brawler_name"].tolist(), key="sim_brawler")
        mapa_sim_name = st.selectbox("Mapa de Supervivencia", df_m["map_name"].tolist(), key="sim_mapa")
    with col_s2:
        power_sim = st.slider("Tu Nivel de Poder", 1, 11, 11, key="sim_power")
        trophies_sim = st.number_input("Tus Trofeos con este Brawler", min_value=0, max_value=3000, value=1000, step=50)
    with col_s3:
        avg_power_riv = st.slider("Poder promedio de los rivales en sala", 1.0, 11.0, 10.2, step=0.1)
        n_p11_riv = st.slider("Rivales con Poder 11 en sala", 0, 9, 5)
        n_mismo_riv = st.slider("Rivales usando tu mismo Brawler", 0, 9, 1)

    if st.button("Calcular Predicción con Modelos Spark", type="primary"):
        spark, modelos = cargar_modelos_spark()
        b_id = int(df_b[df_b["brawler_name"] == brawler_sim_name]["brawler_id"].iloc[0])
        m_id = str(df_m[df_m["map_name"] == mapa_sim_name]["map_id"].iloc[0])

        fila = construir_fila_features(
            brawler_id=b_id,
            map_id=m_id,
            power=power_sim,
            trophies=trophies_sim,
            avg_power_rivales=avg_power_riv,
            max_power_rivales=11 if n_p11_riv > 0 else int(round(avg_power_riv)),
            n_power11_rivales=n_p11_riv,
            n_mismo_brawler_rivales=n_mismo_riv,
            avg_prior_rivales=0.40,
            df_brawlers=tablas["brawlers"],
            df_rend_mapa=tablas["rendimiento_mapa"],
        )
        res = predecir_lote_spark(spark, modelos, [fila]).iloc[0]

        p_con = float(res["prob_top4_con_trofeos"])
        p_sin = float(res["prob_top4_sin_trofeos"])

        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Prob. Top 4 (RF Con Trofeos)",
            f"{p_con*100:.2f}%",
            f"{(p_con - 0.40)*100:+.2f}% vs azar (40%)",
        )
        m2.metric(
            "Prob. Top 4 (RF Sin Trofeos)",
            f"{p_sin*100:.2f}%",
            f"{(p_sin - 0.40)*100:+.2f}% vs azar (40%)",
        )
        m3.metric(
            "Prior Histórico Brawler-Mapa",
            f"{res['brawler_mapa_top4_prior']*100:.2f}%",
            f"Sinergia Mapa: {res['sinergia_mapa_lift']*100:+.2f}%",
        )

# ==============================================================================
# TAB 5: SISTEMA DE RECOMENDACIÓN
# ==============================================================================
with tabs[4]:
    st.subheader("Recomendador Inteligente de Brawler por Mapa y Rivales")
    st.write(
        "Combina el rendimiento histórico suavizado en el mapa seleccionado, la probabilidad estimada por el modelo "
        "Random Forest y la tasa de victoria posicional frente a los brawlers rivales frecuentes."
    )

    df_b_rec = tablas["brawlers"].sort_values("brawler_name")
    df_m_rec = tablas["mapas"].sort_values("map_name")

    col_r1, col_r2, col_r3 = st.columns(3)
    with col_r1:
        mapa_rec_name = st.selectbox("Mapa a jugar", df_m_rec["map_name"].tolist(), key="rec_mapa")
        top_k = st.slider("Cantidad de recomendaciones", 3, 10, 5)
    with col_r2:
        power_rec = st.slider("Nivel de Poder disponible", 1, 11, 11, key="rec_power")
        trophies_rec = st.number_input("Rango de Trofeos", min_value=0, max_value=3000, value=1000, step=50, key="rec_trophies")
    with col_r3:
        rivales_sel = st.multiselect(
            "Brawlers rivales frecuentes en el meta del mapa (opcional, máx. 3)",
            df_b_rec["brawler_name"].tolist(),
            max_selections=3,
        )

    if st.button("Generar Recomendaciones", type="primary"):
        spark, modelos = cargar_modelos_spark()
        m_id_rec = str(df_m_rec[df_m_rec["map_name"] == mapa_rec_name]["map_id"].iloc[0])
        rivales_ids = [
            int(df_b_rec[df_b_rec["brawler_name"] == nom]["brawler_id"].iloc[0])
            for nom in rivales_sel
        ]

        recs = recomendar_brawlers(
            spark=spark,
            modelos=modelos,
            map_id=m_id_rec,
            power=power_rec,
            trophies=trophies_rec,
            rivales_ids=rivales_ids,
            tablas=tablas,
            top_n=top_k,
        )

        st.success(f"Top {len(recs)} Brawlers recomendados para **{mapa_rec_name}**")
        cols_mostrar = [
            "brawler_name",
            "score_recomendacion",
            "prob_top4_con_trofeos",
            "top4_rate_suavizado",
            "lift_top4_vs_global",
            "ventaja_vs_rivales",
            "win_rate",
            "participaciones",
        ]
        df_show = recs[cols_mostrar].rename(
            columns={
                "brawler_name": "Brawler",
                "score_recomendacion": "Índice Recomendación",
                "prob_top4_con_trofeos": "Prob. ML Top 4",
                "top4_rate_suavizado": "Top 4 en Mapa (Suavizado)",
                "lift_top4_vs_global": "Ventaja en Mapa (Lift)",
                "ventaja_vs_rivales": "Tasa vs Rivales",
                "win_rate": "Win Rate (1°)",
                "participaciones": "Muestra en Mapa",
            }
        )
        st.dataframe(df_show, use_container_width=True)

        fig_rec = px.bar(
            df_show,
            x="Brawler",
            y=["Prob. ML Top 4", "Top 4 en Mapa (Suavizado)", "Tasa vs Rivales"],
            barmode="group",
            title=f"Desglose de Métricas para los Mejores Candidatos en {mapa_rec_name}",
        )
        fig_rec.add_hline(y=0.40, line_dash="dash", line_color="gray", annotation_text="Base Top-4 (40%)")
        st.plotly_chart(fig_rec, use_container_width=True)
