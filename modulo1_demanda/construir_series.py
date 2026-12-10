"""Construcción de la serie objetivo: pasajeros por ruta y por día (despachos en ORIGEN).

Decisiones documentadas:
1. Agregación: se suman pasajeros y despachos de todas las terminales y clases de vehículo de la ruta, solo
   con tipo_despacho = ORIGEN (los registros en TRANSITO son pasajeros que suben en terminales intermedias).
2. Días sin registros: se marcan como faltantes (no como cero). El conjunto completo carece de casi todo 2024 y de
   diciembre de 2025: tratar esos días como cero inventaría caídas de demanda que no ocurrieron.
3. Anómalos: detección secuencial y causal (ver detectar_dias_anomalos): un día con menos del 25 % o más de 4 veces
   la mediana de los últimos 28 días VÁLIDOS se considera falla de reporte (p. ej., reportes parciales de 2024 o
   los ~20.000 pasajeros/día de Ipiales-Pasto en dic-2024). Los registros con cero pasajeros (despachos
   vacíos) no cambian la suma de pasajeros, pero se cuentan para el análisis de ocupación.
4. Imputación (solo para las ENTRADAS de los modelos, nunca como objetivo): valor del mismo día de la semana
   52·k semanas antes (k = 1, 2, 3), multiplicado por un factor de nivel calculado con días observados
   anteriores. Es causal: solo usa información anterior a la fecha imputada.
5. Los días faltantes, anómalos o dentro de periodos excluidos (Paro Nacional 2021) se marcan con
   excluir_de_la_perdida = 1 y no cuentan ni en el entrenamiento ni en la evaluación.

Uso:  python -m modulo1_demanda.construir_series
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from modulo1_demanda.calendario_colombia import cargar_calendario_colombia
from utilidades_comunes.configuracion import agregar_argumentos_de_configuracion, configuracion_desde_argumentos
from utilidades_comunes.rutas_proyecto import DIRECTORIO_CONFIGURACIONES, DIRECTORIO_DATOS_EXTERNOS, DIRECTORIO_DATOS_PROCESADOS

RUTA_DESPACHOS_AGREGADOS = DIRECTORIO_DATOS_PROCESADOS / "modulo1" / "despachos_agregados_por_ruta_terminal_clase_dia.parquet"
RUTA_SERIE_DIARIA = DIRECTORIO_DATOS_PROCESADOS / "modulo1" / "serie_diaria_pasajeros_por_ruta.parquet"
RUTA_RESUMEN_CONSTRUCCION = DIRECTORIO_DATOS_PROCESADOS / "modulo1" / "resumen_construccion_series.json"


def imputar_valores_faltantes_de_forma_causal(valores_originales: np.ndarray, es_valor_valido: np.ndarray) -> np.ndarray:
    """Imputación estacional (52·k semanas atrás) con ajuste de nivel. Recorre las fechas en orden cronológico."""
    valores_imputados = valores_originales.astype(float).copy()
    numero_dias = len(valores_imputados)
    DESFASE_ANUAL_EN_DIAS = 364  # 52 semanas: conserva el día de la semana
    for indice_dia in range(numero_dias):
        if es_valor_valido[indice_dia]:
            continue
        valor_estimado = np.nan
        for numero_anios_atras in (1, 2, 3):
            indice_referencia = indice_dia - numero_anios_atras * DESFASE_ANUAL_EN_DIAS
            if indice_referencia < 0 or not es_valor_valido[indice_referencia]:
                continue
            # Factor de nivel: mediana de y[t] / y[t - 364k] en los últimos días válidos anteriores al día imputado.
            cocientes_de_nivel = []
            for indice_previo in range(indice_dia - 1, max(indice_dia - 400, -1), -1):
                indice_previo_referencia = indice_previo - numero_anios_atras * DESFASE_ANUAL_EN_DIAS
                if indice_previo_referencia < 0:
                    break
                if es_valor_valido[indice_previo] and es_valor_valido[indice_previo_referencia] and valores_originales[indice_previo_referencia] > 0:
                    cocientes_de_nivel.append(valores_originales[indice_previo] / valores_originales[indice_previo_referencia])
                if len(cocientes_de_nivel) >= 28:
                    break
            factor_de_nivel = float(np.median(cocientes_de_nivel)) if len(cocientes_de_nivel) >= 7 else 1.0
            valor_estimado = valores_originales[indice_referencia] * factor_de_nivel
            break
        if np.isnan(valor_estimado):
            # Sin historia anual: mediana de los últimos 4 mismos días de la semana (ya imputados si hacía falta).
            indices_misma_semana = [indice_dia - 7 * semanas for semanas in range(1, 5) if indice_dia - 7 * semanas >= 0]
            valor_estimado = float(np.nanmedian(valores_imputados[indices_misma_semana])) if indices_misma_semana else 0.0
        valores_imputados[indice_dia] = valor_estimado
    return valores_imputados


def detectar_dias_anomalos(pasajeros_observados: np.ndarray, parametros: dict) -> np.ndarray:
    """Detección secuencial y causal de días anómalos (fallas de reporte).

    La referencia de cada día es la mediana de los últimos N días VÁLIDOS anteriores (no de los días crudos: así
    una racha de reportes parciales no arrastra la referencia hacia abajo, como ocurría con una mediana móvil
    simple en los reportes esporádicos de 2024). Un día es anómalo si su valor es menor que fraccion_minima·ref o
    mayor que multiplo_maximo·ref. Si un cambio de nivel se sostiene durante 'dias_para_aceptar_cambio_de_nivel'
    días calendario CONSECUTIVOS con datos, se acepta como real y la referencia se reancla.
    """
    ventana = parametros["ventana_mediana_movil_dias"]
    fraccion_minima = parametros["fraccion_minima_de_la_mediana"]
    multiplo_maximo = parametros["multiplo_maximo_de_la_mediana"]
    dias_para_aceptar = parametros["dias_para_aceptar_cambio_de_nivel"]
    es_anomalo = np.zeros(len(pasajeros_observados), dtype=int)
    valores_validos_recientes: list[float] = []
    racha_anomala: list[int] = []
    for indice, valor in enumerate(pasajeros_observados):
        if np.isnan(valor):
            racha_anomala = []          # un día sin datos rompe la racha (los reportes esporádicos no reanclan)
            continue
        if len(valores_validos_recientes) >= 7:
            referencia = float(np.median(valores_validos_recientes[-ventana:]))
            if valor < fraccion_minima * referencia or valor > multiplo_maximo * referencia:
                es_anomalo[indice] = 1
                racha_anomala.append(indice)
                if len(racha_anomala) >= dias_para_aceptar:
                    es_anomalo[racha_anomala] = 0
                    valores_validos_recientes += [float(pasajeros_observados[i]) for i in racha_anomala]
                    racha_anomala = []
                continue
        racha_anomala = []
        valores_validos_recientes.append(float(valor))
    return es_anomalo


def construir_series_diarias(configuracion: dict) -> tuple[pd.DataFrame, dict]:
    configuracion_datos = configuracion["datos"]
    tabla_despachos = pd.read_parquet(RUTA_DESPACHOS_AGREGADOS)
    tabla_despachos["fecha_despacho"] = pd.to_datetime(tabla_despachos["fecha_despacho"])
    divipola = pd.read_csv(DIRECTORIO_DATOS_EXTERNOS / "divipola_municipios_dane.csv", dtype=str)
    nombre_municipio_por_codigo = dict(zip(divipola["codigo_divipola_municipio"], divipola["nombre_municipio"]))

    rango_fechas = pd.date_range(configuracion_datos["fecha_inicio_series"], configuracion_datos["fecha_fin_series"], freq="D")
    calendario = cargar_calendario_colombia().set_index("fecha")
    series_por_ruta = []
    resumen_por_ruta = {}

    for ruta in configuracion_datos["rutas_analizadas"]:
        registros_ruta = tabla_despachos[
            (tabla_despachos["municipio_origen_ruta"] == ruta["codigo_divipola_origen"])
            & (tabla_despachos["municipio_destino_ruta"] == ruta["codigo_divipola_destino"])
        ]
        registros_origen = registros_ruta[registros_ruta["tipo_despacho"] == configuracion_datos["tipo_despacho_objetivo"]]
        registros_fuera_de_rango = registros_origen[~registros_origen["fecha_despacho"].isin(rango_fechas)]
        registros_origen = registros_origen[registros_origen["fecha_despacho"].isin(rango_fechas)]

        totales_diarios = registros_origen.groupby("fecha_despacho").agg(
            pasajeros_observados=("total_pasajeros", "sum"),
            despachos_observados=("total_despachos", "sum"),
            despachos_con_cero_pasajeros=("despachos_con_cero_pasajeros", "sum"),
        ).reindex(rango_fechas)
        totales_diarios.index.name = "fecha"
        serie_ruta = totales_diarios.reset_index()
        serie_ruta["identificador_ruta"] = ruta["identificador_ruta"]
        serie_ruta["corredor"] = ruta["corredor"]
        serie_ruta["es_dia_sin_registro"] = serie_ruta["pasajeros_observados"].isna().astype(int)

        serie_ruta["es_dia_anomalo"] = detectar_dias_anomalos(serie_ruta["pasajeros_observados"].to_numpy(), configuracion_datos["deteccion_anomalias"])

        serie_ruta["esta_en_periodo_excluido"] = 0
        for periodo in configuracion_datos["periodos_excluidos_de_la_perdida"]:
            serie_ruta.loc[serie_ruta["fecha"].between(periodo["inicio"], periodo["fin"]), "esta_en_periodo_excluido"] = 1

        es_valor_valido = (serie_ruta["es_dia_sin_registro"] == 0) & (serie_ruta["es_dia_anomalo"] == 0)
        serie_ruta["pasajeros_para_entradas"] = imputar_valores_faltantes_de_forma_causal(
            serie_ruta["pasajeros_observados"].fillna(0).to_numpy(), es_valor_valido.to_numpy()
        )
        serie_ruta["es_valor_imputado"] = (~es_valor_valido).astype(int)
        serie_ruta["excluir_de_la_perdida"] = ((~es_valor_valido) | (serie_ruta["esta_en_periodo_excluido"] == 1)).astype(int)
        series_por_ruta.append(serie_ruta)

        despachos_por_clase = registros_origen.groupby("clase_vehiculo").agg(
            despachos=("total_despachos", "sum"), pasajeros=("total_pasajeros", "sum"),
            maximo_pasajeros_en_un_registro=("maximo_pasajeros_en_un_registro", "max"),
        )
        despachos_por_clase["pasajeros_promedio_por_despacho"] = despachos_por_clase["pasajeros"] / despachos_por_clase["despachos"]
        resumen_por_ruta[ruta["identificador_ruta"]] = {
            "origen": f"{ruta['codigo_divipola_origen']} {nombre_municipio_por_codigo.get(ruta['codigo_divipola_origen'], '?')}",
            "destino": f"{ruta['codigo_divipola_destino']} {nombre_municipio_por_codigo.get(ruta['codigo_divipola_destino'], '?')}",
            "pasajeros_totales_origen": int(registros_origen["total_pasajeros"].sum()),
            "despachos_totales_origen": int(registros_origen["total_despachos"].sum()),
            "pasajeros_totales_en_transito_excluidos": int(registros_ruta.loc[registros_ruta["tipo_despacho"] != "ORIGEN", "total_pasajeros"].sum()),
            "registros_con_fecha_fuera_del_rango": int(len(registros_fuera_de_rango)),
            "despachos_con_cero_pasajeros": int(registros_origen["despachos_con_cero_pasajeros"].sum()),
            "porcentaje_despachos_con_cero_pasajeros": float(100 * registros_origen["despachos_con_cero_pasajeros"].sum() / registros_origen["total_despachos"].sum()),
            "dias_sin_registro": int(serie_ruta["es_dia_sin_registro"].sum()),
            "dias_anomalos": int(serie_ruta["es_dia_anomalo"].sum()),
            "dias_excluidos_de_la_perdida": int(serie_ruta["excluir_de_la_perdida"].sum()),
            "terminales_que_reportan": registros_origen.groupby("terminal")["total_pasajeros"].sum().astype(int).to_dict(),
            "despachos_por_clase_vehiculo": despachos_por_clase.round(2).reset_index().to_dict(orient="records"),
        }

    serie_diaria = pd.concat(series_por_ruta, ignore_index=True)
    serie_diaria = serie_diaria.merge(calendario.reset_index(), on="fecha", how="left")
    resumen = {
        "rango_fechas_series": [str(rango_fechas.min().date()), str(rango_fechas.max().date())],
        "numero_dias": len(rango_fechas),
        "rutas": resumen_por_ruta,
    }
    return serie_diaria, resumen


def cargar_serie_diaria() -> pd.DataFrame:
    return pd.read_parquet(RUTA_SERIE_DIARIA)


def main() -> None:
    analizador = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    agregar_argumentos_de_configuracion(analizador, DIRECTORIO_CONFIGURACIONES / "modulo1_demanda.yaml")
    configuracion = configuracion_desde_argumentos(analizador.parse_args())
    serie_diaria, resumen = construir_series_diarias(configuracion)
    serie_diaria.to_parquet(RUTA_SERIE_DIARIA, index=False)
    with open(RUTA_RESUMEN_CONSTRUCCION, "w", encoding="utf-8") as archivo:
        json.dump(resumen, archivo, ensure_ascii=False, indent=2)
    for identificador_ruta, resumen_ruta in resumen["rutas"].items():
        print(f"{identificador_ruta:22s} sin registro={resumen_ruta['dias_sin_registro']:4d}  anómalos={resumen_ruta['dias_anomalos']:3d}  "
              f"excluidos={resumen_ruta['dias_excluidos_de_la_perdida']:4d}  %despachos vacíos={resumen_ruta['porcentaje_despachos_con_cero_pasajeros']:.1f}")


if __name__ == "__main__":
    main()
