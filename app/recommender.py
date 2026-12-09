import math
import pandas as pd
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

FEATURES_SIN_TROFEOS = [
    "power", "es_power_11", "hora_utc", "dia_semana",
    "brawler_top4_prior", "brawler_win_prior",
    "brawler_mapa_top4_prior", "sinergia_mapa_lift",
    "delta_power_sala", "diff_max_power_sala", "std_power_sala",
    "n_power11_rivales", "n_mismo_brawler_rivales",
    "avg_brawler_prior_rivales", "delta_prior_vs_rivales",
]

FEATURES_CON_TROFEOS = FEATURES_SIN_TROFEOS + ["trophies", "log_trophies"]


def construir_fila_features(
    brawler_id: int,
    map_id: str,
    power: int,
    trophies: int,
    avg_power_rivales: float,
    max_power_rivales: int,
    n_power11_rivales: int,
    n_mismo_brawler_rivales: int,
    avg_prior_rivales: float,
    df_brawlers: pd.DataFrame,
    df_rend_mapa: pd.DataFrame,
    hora_utc: int = 18,
    dia_semana: int = 6,
) -> dict:
    fila_b = df_brawlers[df_brawlers["brawler_id"] == brawler_id]
    brawler_top4_prior = float(fila_b["top4_rate"].iloc[0]) if not fila_b.empty else 0.40
    brawler_win_prior = float(fila_b["win_rate"].iloc[0]) if not fila_b.empty else 0.10

    fila_bm = df_rend_mapa[
        (df_rend_mapa["brawler_id"] == brawler_id) & (df_rend_mapa["map_id"] == map_id)
    ]
    if not fila_bm.empty:
        brawler_mapa_top4_prior = float(fila_bm["top4_rate_suavizado"].iloc[0])
        sinergia_mapa_lift = float(fila_bm["lift_top4_vs_global"].iloc[0])
    else:
        brawler_mapa_top4_prior = brawler_top4_prior
        sinergia_mapa_lift = 0.0

    avg_power_sala = (power + 9.0 * avg_power_rivales) / 10.0
    max_power_sala = max(power, max_power_rivales)
    std_power_sala = abs(power - avg_power_rivales) * 0.45

    return {
        "brawler_id": int(brawler_id),
        "power": float(power),
        "es_power_11": 1.0 if power == 11 else 0.0,
        "hora_utc": float(hora_utc),
        "dia_semana": float(dia_semana),
        "brawler_top4_prior": brawler_top4_prior,
        "brawler_win_prior": brawler_win_prior,
        "brawler_mapa_top4_prior": brawler_mapa_top4_prior,
        "sinergia_mapa_lift": sinergia_mapa_lift,
        "delta_power_sala": float(power - avg_power_sala),
        "diff_max_power_sala": int(power - max_power_sala),
        "std_power_sala": float(std_power_sala),
        "n_power11_rivales": float(n_power11_rivales),
        "n_mismo_brawler_rivales": float(n_mismo_brawler_rivales),
        "avg_brawler_prior_rivales": float(avg_prior_rivales),
        "delta_prior_vs_rivales": float(brawler_top4_prior - avg_prior_rivales),
        "trophies": float(trophies),
        "log_trophies": float(math.log1p(max(0, trophies))),
    }


def predecir_lote_spark(spark, modelos: dict, filas_features: list[dict]) -> pd.DataFrame:
    pdf = pd.DataFrame(filas_features)
    sdf = spark.createDataFrame(pdf)

    pred_con = modelos["rf_con_trofeos"].transform(sdf)
    pred_con = pred_con.withColumn("prob_top4_con_trofeos", vector_to_array(F.col("prob_rf_con"))[1])

    pred_sin = modelos["rf_sin_trofeos"].transform(pred_con)
    pred_sin = pred_sin.withColumn("prob_top4_sin_trofeos", vector_to_array(F.col("prob_rf_sin"))[1])

    res = pred_sin.select(
        "brawler_id",
        "brawler_top4_prior",
        "brawler_mapa_top4_prior",
        "sinergia_mapa_lift",
        "prob_top4_con_trofeos",
        "prob_top4_sin_trofeos",
    ).toPandas()
    return res


def calcular_ventaja_contra_rivales(
    brawler_id: int,
    rivales_ids: list[int],
    df_enfrentamientos: pd.DataFrame,
) -> float:
    if not rivales_ids:
        return 0.50

    tasas = []
    for rival_id in rivales_ids:
        if rival_id == brawler_id:
            tasas.append(0.50)
            continue

        directo = df_enfrentamientos[
            (df_enfrentamientos["brawler_a_id"] == brawler_id)
            & (df_enfrentamientos["brawler_b_id"] == rival_id)
        ]
        if not directo.empty:
            tasas.append(float(directo["tasa_a_supera_b"].iloc[0]))
            continue

        inverso = df_enfrentamientos[
            (df_enfrentamientos["brawler_a_id"] == rival_id)
            & (df_enfrentamientos["brawler_b_id"] == brawler_id)
        ]
        if not inverso.empty:
            tasas.append(1.0 - float(inverso["tasa_a_supera_b"].iloc[0]))
        else:
            tasas.append(0.50)

    return sum(tasas) / len(tasas)


def recomendar_brawlers(
    spark,
    modelos: dict,
    map_id: str,
    power: int,
    trophies: int,
    rivales_ids: list[int],
    tablas: dict[str, pd.DataFrame],
    top_n: int = 5,
    min_participaciones_mapa: int = 100,
) -> pd.DataFrame:
    df_brawlers = tablas["brawlers"]
    df_rend_mapa = tablas["rendimiento_mapa"]
    df_mapas = tablas["mapas"]
    df_enfrentamientos = tablas["enfrentamientos"]

    info_mapa = df_mapas[df_mapas["map_id"] == map_id]
    avg_power_sala = float(info_mapa["poder_promedio"].iloc[0]) if not info_mapa.empty else 10.0

    candidatos_mapa = df_rend_mapa[
        (df_rend_mapa["map_id"] == map_id)
        & (df_rend_mapa["participaciones"] >= min_participaciones_mapa)
    ].copy()

    if candidatos_mapa.empty:
        candidatos_mapa = df_brawlers[["brawler_id", "brawler_name", "top4_rate", "win_rate", "pick_rate_partida_pct"]].copy()
        candidatos_mapa["top4_rate_suavizado"] = candidatos_mapa["top4_rate"]
        candidatos_mapa["lift_top4_vs_global"] = 0.0
        candidatos_mapa["pick_rate_mapa_pct"] = candidatos_mapa["pick_rate_partida_pct"]

    if rivales_ids:
        priors_rivales = df_brawlers[df_brawlers["brawler_id"].isin(rivales_ids)]["top4_rate"]
        avg_prior_rivales = float(priors_rivales.mean()) if not priors_rivales.empty else 0.40
    else:
        avg_prior_rivales = 0.40

    n_power11_rivales = 5 if avg_power_sala >= 10.0 else 2
    max_power_rivales = 11 if avg_power_sala >= 9.5 else 10

    filas_eval = []
    for _, row in candidatos_mapa.iterrows():
        b_id = int(row["brawler_id"])
        mismo_brawler = rivales_ids.count(b_id)
        filas_eval.append(
            construir_fila_features(
                brawler_id=b_id,
                map_id=map_id,
                power=power,
                trophies=trophies,
                avg_power_rivales=avg_power_sala,
                max_power_rivales=max_power_rivales,
                n_power11_rivales=n_power11_rivales,
                n_mismo_brawler_rivales=mismo_brawler,
                avg_prior_rivales=avg_prior_rivales,
                df_brawlers=df_brawlers,
                df_rend_mapa=df_rend_mapa,
            )
        )

    predicciones = predecir_lote_spark(spark, modelos, filas_eval)
    resultado = candidatos_mapa.merge(predicciones, on="brawler_id", how="inner", suffixes=("", "_pred"))

    resultado["ventaja_vs_rivales"] = resultado["brawler_id"].apply(
        lambda bid: calcular_ventaja_contra_rivales(int(bid), rivales_ids, df_enfrentamientos)
    )

    # Índice compuesto: probabilidad del Random Forest + ajuste por enfrentamientos directos contra rivales seleccionados
    peso_matchup = 0.35 if rivales_ids else 0.0
    resultado["score_recomendacion"] = (
        (1.0 - peso_matchup) * resultado["prob_top4_con_trofeos"]
        + peso_matchup * resultado["ventaja_vs_rivales"]
    )

    resultado = resultado.sort_values("score_recomendacion", ascending=False).head(top_n).reset_index(drop=True)
    resultado.index = resultado.index + 1
    return resultado
