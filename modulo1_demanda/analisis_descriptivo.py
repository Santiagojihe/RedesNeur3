"""Análisis descriptivo del módulo 1: series, descomposición y contraste de hipótesis sobre la demanda.

Hipótesis (formuladas ANTES de modelar; se contrastan con el periodo de entrenamiento, días válidos):
  H1 Día de la semana: viernes y domingo tienen más pasajeros que martes-miércoles.
  H2 Festivos y puentes: los días de puente (y su víspera) tienen más demanda que un día hábil normal.
  H3 Vacaciones escolares: la demanda media es mayor en las ventanas de vacaciones escolares.
  H4 Semana Santa: la demanda es mayor que en las semanas normales cercanas.
  H5 Fin de año: la temporada 15-dic a Reyes y el regreso de enero tienen la mayor demanda del año.
  H6 Recuperación pospandemia: el nivel de 2021 es inferior al de 2022-2023 (tendencia creciente que se estabiliza).
Medidas (por ruta, días válidos, IC bootstrap 95 %):
  (a) demanda / media móvil centrada de 28 días: aísla efectos de días puntuales (H1, H2), pero ABSORBE las
      temporadas largas (la media móvil sube con la temporada), por lo que subestima H3 y H5;
  (b) demanda / media anual de la ruta: adecuada para temporadas largas (H3, H4, H5).

Uso:  python -m modulo1_demanda.analisis_descriptivo
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import MSTL

from modulo1_demanda.construir_series import RUTA_RESUMEN_CONSTRUCCION, cargar_serie_diaria
from utilidades_comunes.configuracion import cargar_configuracion_yaml
from utilidades_comunes.rutas_proyecto import DIRECTORIO_CONFIGURACIONES, DIRECTORIO_RESULTADOS, asegurar_directorio

DIRECTORIO_FIGURAS = DIRECTORIO_RESULTADOS / "modulo1" / "figuras"
DIRECTORIO_TABLAS = DIRECTORIO_RESULTADOS / "modulo1" / "tablas"
NOMBRES_DIAS = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]
COLORES_RUTAS = plt.get_cmap("tab10").colors


def razon_con_intervalo(valores_condicion: np.ndarray, generador: np.random.Generator, repeticiones: int = 2000) -> tuple[float, float, float]:
    """Media de razones (demanda / tendencia local) con intervalo bootstrap percentil 95 %."""
    valores_condicion = valores_condicion[~np.isnan(valores_condicion)]
    if len(valores_condicion) < 3:
        return np.nan, np.nan, np.nan
    medias_bootstrap = [generador.choice(valores_condicion, len(valores_condicion)).mean() for _ in range(repeticiones)]
    return float(valores_condicion.mean()), float(np.quantile(medias_bootstrap, 0.025)), float(np.quantile(medias_bootstrap, 0.975))


def contrastar_hipotesis(serie: pd.DataFrame, fin_entrenamiento: str) -> pd.DataFrame:
    generador = np.random.default_rng(0)
    datos = serie[(serie["fecha"] <= fin_entrenamiento)].copy()
    datos["tendencia_local"] = datos.groupby("identificador_ruta")["pasajeros_para_entradas"].transform(lambda x: x.rolling(28, center=True, min_periods=14).mean())
    datos["razon_sobre_tendencia"] = datos["pasajeros_observados"] / datos["tendencia_local"]
    datos.loc[datos["excluir_de_la_perdida"] == 1, "razon_sobre_tendencia"] = np.nan
    datos["pasajeros_validos"] = datos["pasajeros_observados"].where(datos["excluir_de_la_perdida"] == 0)
    datos["razon_sobre_media_anual"] = datos["pasajeros_validos"] / datos.groupby(["identificador_ruta", datos["fecha"].dt.year])["pasajeros_validos"].transform("mean")
    es_dia_normal = (datos[["es_festivo", "es_puente_festivo", "es_vispera_de_puente", "es_semana_santa", "es_temporada_fin_de_anio",
                            "es_vacacion_escolar", "es_regreso_de_vacaciones_enero"]].sum(axis=1) == 0)
    condiciones = {
        "H1 viernes (vs. mar-mié normales)": (datos["dia_semana"] == 4) & es_dia_normal,
        "H1 domingo (vs. mar-mié normales)": (datos["dia_semana"] == 6) & es_dia_normal,
        "H1 martes-miércoles normales (referencia)": datos["dia_semana"].isin([1, 2]) & es_dia_normal,
        "H2 días de puente festivo": datos["es_puente_festivo"] == 1,
        "H2 víspera de puente": datos["es_vispera_de_puente"] == 1,
        "H2 último día de puente (regreso)": datos["es_ultimo_dia_de_puente"] == 1,
        "H3 vacaciones escolares (sin fin de año)": (datos["es_vacacion_escolar"] == 1) & (datos["es_temporada_fin_de_anio"] == 0),
        "H4 Semana Santa": datos["es_semana_santa"] == 1,
        "H5 temporada de fin de año": datos["es_temporada_fin_de_anio"] == 1,
        "H5 regreso de vacaciones de enero": datos["es_regreso_de_vacaciones_enero"] == 1,
        "Días normales (referencia)": es_dia_normal,
    }
    filas = []
    for nombre_condicion, mascara in condiciones.items():
        media, limite_inferior, limite_superior = razon_con_intervalo(datos.loc[mascara, "razon_sobre_tendencia"].to_numpy(), generador)
        media_anual, inferior_anual, superior_anual = razon_con_intervalo(datos.loc[mascara, "razon_sobre_media_anual"].to_numpy(), generador)
        filas.append({"hipotesis_condicion": nombre_condicion, "dias_ruta": int(mascara.sum()), "razon_media_sobre_tendencia": media,
                      "ic95_inferior": limite_inferior, "ic95_superior": limite_superior, "razon_media_sobre_media_anual": media_anual,
                      "ic95_inferior_anual": inferior_anual, "ic95_superior_anual": superior_anual})
    # H6: nivel anual relativo a 2023 (media de días válidos por ruta)
    datos_validos = datos[datos["excluir_de_la_perdida"] == 0]
    nivel_anual = datos_validos.groupby(["identificador_ruta", datos_validos["fecha"].dt.year])["pasajeros_observados"].mean().unstack()
    dias_validos_por_anio = datos_validos.groupby(datos_validos["fecha"].dt.year).size()
    for anio in [anio for anio in nivel_anual.columns if dias_validos_por_anio[anio] >= 200 * len(nivel_anual)]:
        razones = (nivel_anual[anio] / nivel_anual[2023]).to_numpy()
        filas.append({"hipotesis_condicion": f"H6 nivel medio {anio} / nivel 2023", "dias_ruta": int((datos_validos["fecha"].dt.year == anio).sum()),
                      "razon_media_sobre_tendencia": float(np.nanmean(razones)), "ic95_inferior": float(np.nanmin(razones)), "ic95_superior": float(np.nanmax(razones))})
    return pd.DataFrame(filas)


def figura_series(serie: pd.DataFrame, configuracion: dict) -> None:
    rutas = [ruta["identificador_ruta"] for ruta in configuracion["datos"]["rutas_analizadas"]]
    figura, ejes = plt.subplots(4, 2, figsize=(14, 12), sharex=True)
    particiones = configuracion["particiones_temporales"]
    for indice, (eje, ruta) in enumerate(zip(ejes.ravel(), rutas)):
        serie_ruta = serie[serie["identificador_ruta"] == ruta]
        eje.plot(serie_ruta["fecha"], serie_ruta["pasajeros_observados"], lw=0.6, color=COLORES_RUTAS[indice % 10], label="observado")
        imputados = serie_ruta[serie_ruta["es_valor_imputado"] == 1]
        eje.scatter(imputados["fecha"], imputados["pasajeros_para_entradas"], s=1, color="grey", label="imputado (solo entradas)")
        eje.axvspan(pd.Timestamp(particiones["inicio_validacion"]), pd.Timestamp(particiones["fin_validacion"]), color="orange", alpha=0.12)
        eje.axvspan(pd.Timestamp(particiones["inicio_prueba"]), pd.Timestamp(particiones["fin_prueba"]), color="red", alpha=0.12)
        eje.set_title(ruta, fontsize=10)
        eje.set_ylabel("pasajeros/día")
        eje.grid(alpha=0.3)
    ejes[0, 0].legend(fontsize=8, loc="upper left")
    figura.suptitle("Pasajeros diarios despachados en origen por ruta (2021-2026). Naranja: validación; rojo: prueba.\n"
                    "Fuente: Superintendencia de Transporte, datos.gov.co (eh75-8ah6); elaboración propia.", fontsize=10)
    figura.tight_layout()
    figura.savefig(DIRECTORIO_FIGURAS / "fig_m1_01_series_demanda_por_ruta.png", dpi=150)
    plt.close(figura)


def figura_descomposicion(serie: pd.DataFrame, ruta: str) -> None:
    serie_ruta = serie[serie["identificador_ruta"] == ruta].set_index("fecha")["pasajeros_para_entradas"]
    descomposicion = MSTL(np.log1p(serie_ruta), periods=(7, 365)).fit()
    figura, ejes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
    componentes = [("log(1 + pasajeros)", descomposicion.observed), ("Tendencia", descomposicion.trend),
                   ("Estacionalidad semanal (periodo 7)", descomposicion.seasonal["seasonal_7"]),
                   ("Estacionalidad anual (periodo 365)", descomposicion.seasonal["seasonal_365"])]
    for eje, (titulo, valores) in zip(ejes, componentes):
        eje.plot(valores.index, valores.to_numpy(), lw=0.7)
        eje.set_title(titulo, fontsize=10)
        eje.grid(alpha=0.3)
    figura.suptitle(f"Descomposición MSTL (Bandara et al., 2021) de la ruta {ruta}, escala logarítmica.\n"
                    "Fuente: elaboración propia con datos de la Superintendencia de Transporte.", fontsize=10)
    figura.tight_layout()
    figura.savefig(DIRECTORIO_FIGURAS / f"fig_m1_02_descomposicion_{ruta}.png", dpi=150)
    plt.close(figura)


def figura_perfiles(serie: pd.DataFrame, configuracion: dict, tabla_hipotesis: pd.DataFrame) -> None:
    datos = serie[(serie["excluir_de_la_perdida"] == 0) & (serie["fecha"] <= configuracion["particiones_temporales"]["fin_entrenamiento"])].copy()
    datos["razon_sobre_media_ruta"] = datos["pasajeros_observados"] / datos.groupby("identificador_ruta")["pasajeros_observados"].transform("mean")
    figura, (eje_semana, eje_hipotesis) = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1, 1.4]})
    perfil = datos.groupby(["identificador_ruta", "dia_semana"])["razon_sobre_media_ruta"].mean().unstack(0)
    for indice, ruta in enumerate(perfil.columns):
        eje_semana.plot(range(7), perfil[ruta], marker="o", label=ruta, color=COLORES_RUTAS[indice % 10])
    eje_semana.set_xticks(range(7), NOMBRES_DIAS)
    eje_semana.set_ylabel("demanda / media de la ruta")
    eje_semana.set_title("Perfil semanal por ruta (H1)")
    eje_semana.legend(fontsize=7)
    eje_semana.grid(alpha=0.3)
    tabla = tabla_hipotesis[~tabla_hipotesis["hipotesis_condicion"].str.startswith("H6")]
    posiciones = np.arange(len(tabla))
    eje_hipotesis.barh(posiciones + 0.2, tabla["razon_media_sobre_tendencia"], height=0.4, label="(a) / tendencia local 28 días",
                       xerr=[tabla["razon_media_sobre_tendencia"] - tabla["ic95_inferior"], tabla["ic95_superior"] - tabla["razon_media_sobre_tendencia"]], color="steelblue")
    eje_hipotesis.barh(posiciones - 0.2, tabla["razon_media_sobre_media_anual"], height=0.4, label="(b) / media anual de la ruta",
                       xerr=[tabla["razon_media_sobre_media_anual"] - tabla["ic95_inferior_anual"], tabla["ic95_superior_anual"] - tabla["razon_media_sobre_media_anual"]], color="darkorange")
    eje_hipotesis.legend(fontsize=8)
    eje_hipotesis.axvline(1, color="black", lw=0.8)
    eje_hipotesis.set_yticks(posiciones, tabla["hipotesis_condicion"], fontsize=8)
    eje_hipotesis.set_xlabel("razón de demanda (IC 95 % bootstrap)")
    eje_hipotesis.set_title("Contraste de hipótesis H1-H5 (periodo de entrenamiento)")
    figura.suptitle("Fuente: elaboración propia con datos de la Superintendencia de Transporte.", fontsize=9, y=0.02)
    figura.tight_layout()
    figura.savefig(DIRECTORIO_FIGURAS / "fig_m1_03_perfil_semanal_e_hipotesis.png", dpi=150)
    plt.close(figura)


def main() -> None:
    configuracion = cargar_configuracion_yaml(DIRECTORIO_CONFIGURACIONES / "modulo1_demanda.yaml")
    asegurar_directorio(DIRECTORIO_FIGURAS)
    asegurar_directorio(DIRECTORIO_TABLAS)
    serie = cargar_serie_diaria()
    tabla_hipotesis = contrastar_hipotesis(serie, configuracion["particiones_temporales"]["fin_entrenamiento"])
    tabla_hipotesis.to_csv(DIRECTORIO_TABLAS / "tabla_m1_contraste_hipotesis.csv", index=False)
    print(tabla_hipotesis.round(3).to_string(index=False))
    figura_series(serie, configuracion)
    figura_descomposicion(serie, "VILLAVICENCIO-BOGOTA")
    figura_perfiles(serie, configuracion, tabla_hipotesis)

    with open(RUTA_RESUMEN_CONSTRUCCION, encoding="utf-8") as archivo:
        resumen = json.load(archivo)
    filas = [{"ruta": ruta, "origen": datos["origen"], "destino": datos["destino"], "pasajeros_totales": datos["pasajeros_totales_origen"],
              "despachos_totales": datos["despachos_totales_origen"], "porcentaje_despachos_vacios": round(datos["porcentaje_despachos_con_cero_pasajeros"], 2),
              "dias_sin_registro": datos["dias_sin_registro"], "dias_anomalos": datos["dias_anomalos"], "dias_excluidos_de_la_perdida": datos["dias_excluidos_de_la_perdida"],
              "pasajeros_en_transito_no_usados": datos["pasajeros_totales_en_transito_excluidos"]} for ruta, datos in resumen["rutas"].items()]
    pd.DataFrame(filas).to_csv(DIRECTORIO_TABLAS / "tabla_m1_resumen_rutas.csv", index=False)
    print(pd.DataFrame(filas).to_string(index=False))


if __name__ == "__main__":
    main()
