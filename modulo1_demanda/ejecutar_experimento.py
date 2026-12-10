"""Experimento principal del módulo 1 con un solo comando.

  python -m modulo1_demanda.ejecutar_experimento                      # completo: búsqueda + 30 semillas
  python -m modulo1_demanda.ejecutar_experimento --modo demostracion  # < 2 minutos
  python -m modulo1_demanda.ejecutar_experimento --modo demostracion --omitir_busqueda \
         --fijar red_secuencial.tasa_aprendizaje=0.01 --fijar red_secuencial.tipo_celda_recurrente=gru

Etapas: (1) ventanas con particiones temporales, (2) modelos de referencia, (3) búsqueda aleatoria de
hiperparámetros por familia de red, (4) configuración final entrenada con N semillas, (5) evaluación con
origen rodante en prueba, (6) pronóstico de los próximos 30 días después del último dato.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from modulo1_demanda import metricas_pronostico as metricas
from modulo1_demanda import modelos_referencia as referencia
from modulo1_demanda.calendario_colombia import VARIABLES_CALENDARIO_PARA_MODELOS, cargar_calendario_colombia
from modulo1_demanda.conjunto_ventanas import GeneradorVentanas
from modulo1_demanda.construir_series import cargar_serie_diaria
from modulo1_demanda.entrenamiento_redes import entrenar_red, muestrear_configuracion, pronosticar_con_red
from utilidades_comunes.configuracion import agregar_argumentos_de_configuracion, configuracion_desde_argumentos
from utilidades_comunes.rutas_proyecto import DIRECTORIO_CONFIGURACIONES, DIRECTORIO_MODELOS_ENTRENADOS, DIRECTORIO_RESULTADOS, asegurar_directorio
from utilidades_comunes.semillas import lista_de_semillas_independientes

LONGITUD_VENTANA_MAXIMA = 84  # todas las familias usan los mismos orígenes (comparación justa)
NOMBRE_SECCION_POR_FAMILIA = {"mlp": "red_mlp", "secuencial": "red_secuencial"}
NOMBRE_MODELO_POR_FAMILIA = {"mlp": "red_perceptron_multicapa", "secuencial": "red_secuencial_recurrente"}


def preparar_datos(configuracion: dict) -> dict:
    particiones = configuracion["particiones_temporales"]
    horizonte = particiones["horizonte_pronostico_dias"]
    serie_diaria = cargar_serie_diaria()
    lista_identificadores_ruta = [ruta["identificador_ruta"] for ruta in configuracion["datos"]["rutas_analizadas"]]
    generador = GeneradorVentanas(serie_diaria, lista_identificadores_ruta)

    origenes_entrenamiento = generador.posiciones_de_origen(configuracion["datos"]["fecha_inicio_series"], particiones["fin_entrenamiento"], horizonte, 1,
                                                            LONGITUD_VENTANA_MAXIMA, particiones["dias_minimos_de_historia_para_entrenar"])
    origenes_validacion = generador.posiciones_de_origen(particiones["inicio_validacion"], particiones["fin_validacion"], horizonte,
                                                         particiones["paso_entre_origenes_validacion_dias"], LONGITUD_VENTANA_MAXIMA)
    origenes_prueba = generador.posiciones_de_origen(particiones["inicio_prueba"], particiones["fin_prueba"], horizonte,
                                                     particiones["paso_entre_origenes_prueba_dias"], LONGITUD_VENTANA_MAXIMA)
    conjunto_entrenamiento = generador.construir(origenes_entrenamiento, LONGITUD_VENTANA_MAXIMA, horizonte, fraccion_minima_objetivo_valido=0.5)
    conjunto_validacion = generador.construir(origenes_validacion, LONGITUD_VENTANA_MAXIMA, horizonte, fraccion_minima_objetivo_valido=0.5)
    conjunto_prueba = generador.construir(origenes_prueba, LONGITUD_VENTANA_MAXIMA, horizonte)

    posicion_fin_entrenamiento = generador.posicion_por_fecha[np.datetime64(particiones["fin_entrenamiento"])]
    denominador_mase = dict(zip(lista_identificadores_ruta, metricas.denominador_mase_por_ruta(
        generador.pasajeros_observados[:, :posicion_fin_entrenamiento + 1], generador.excluir_de_la_perdida[:, :posicion_fin_entrenamiento + 1])))
    print(f"Muestras (ruta x origen): entrenamiento={len(conjunto_entrenamiento)}  validación={len(conjunto_validacion)}  prueba={len(conjunto_prueba)}")
    return {
        "generador": generador, "horizonte": horizonte, "rutas": lista_identificadores_ruta,
        "entrenamiento": conjunto_entrenamiento, "validacion": conjunto_validacion, "prueba": conjunto_prueba,
        "denominador_mase": denominador_mase,
    }


def mase_promedio(nombre, conjunto, pronostico_puntual, datos) -> float:
    tabla = metricas.tabla_errores_por_dia(nombre, conjunto, pronostico_puntual, {}, datos["rutas"])
    return float(metricas.metricas_agregadas(tabla, datos["denominador_mase"])["MASE"].iloc[0])


def ejecutar_modelos_referencia(datos: dict, configuracion: dict, incluir_suavizamiento: bool) -> tuple[list[pd.DataFrame], list[dict], dict]:
    horizonte, lista_cuantiles = datos["horizonte"], configuracion["cuantiles_estimados"]
    tablas_errores, registros_presupuesto, pronosticos_validacion = [], [], {}
    numero_rutas = len(datos["rutas"])

    # 1. Ingenuo estacional (sin hiperparámetros: 1 configuración).
    inicio = time.perf_counter()
    pronostico_validacion = referencia.pronosticar_ingenuo_estacional(datos["validacion"], horizonte)
    pronostico_prueba = referencia.pronosticar_ingenuo_estacional(datos["prueba"], horizonte)
    calibrador = referencia.CalibradorCuantilesPorResiduos(lista_cuantiles).ajustar(pronostico_validacion, datos["validacion"])
    tablas_errores.append(metricas.tabla_errores_por_dia("ingenuo_estacional", datos["prueba"], pronostico_prueba, calibrador.cuantiles(pronostico_prueba), datos["rutas"]))
    registros_presupuesto.append({"modelo": "ingenuo_estacional", "configuraciones_probadas": 1, "segundos_computo": time.perf_counter() - inicio,
                                  "numero_parametros_entrenables": 0, "mase_validacion": mase_promedio("ingenuo", datos["validacion"], pronostico_validacion, datos)})
    pronosticos_validacion["ingenuo_estacional"] = calibrador

    # 2. Regresión de Poisson con rezagos y calendario: búsqueda en rejilla de la regularización L2.
    inicio = time.perf_counter()
    mejor_mase, mejor_modelo = np.inf, None
    rejilla_regularizacion = [1e-6, 1e-4, 1e-2, 1e-1]
    for fuerza_regularizacion in rejilla_regularizacion:
        modelo_lineal = referencia.RegresionPoissonConRezagos(fuerza_regularizacion, numero_rutas, horizonte).ajustar(datos["entrenamiento"])
        mase_validacion = mase_promedio("glm", datos["validacion"], modelo_lineal.pronosticar(datos["validacion"]), datos)
        if mase_validacion < mejor_mase:
            mejor_mase, mejor_modelo = mase_validacion, modelo_lineal
    pronostico_validacion = mejor_modelo.pronosticar(datos["validacion"])
    pronostico_prueba = mejor_modelo.pronosticar(datos["prueba"])
    calibrador = referencia.CalibradorCuantilesPorResiduos(lista_cuantiles).ajustar(pronostico_validacion, datos["validacion"])
    tablas_errores.append(metricas.tabla_errores_por_dia(referencia.RegresionPoissonConRezagos.nombre_modelo, datos["prueba"], pronostico_prueba, calibrador.cuantiles(pronostico_prueba), datos["rutas"]))
    registros_presupuesto.append({"modelo": referencia.RegresionPoissonConRezagos.nombre_modelo, "configuraciones_probadas": len(rejilla_regularizacion),
                                  "segundos_computo": time.perf_counter() - inicio, "numero_parametros_entrenables": mejor_modelo.numero_parametros,
                                  "mase_validacion": mejor_mase, "hiperparametros": {"fuerza_regularizacion_l2": mejor_modelo.fuerza_regularizacion_l2}})
    pronosticos_validacion["regresion_lineal"] = (mejor_modelo, calibrador)

    # 3. Suavizamiento exponencial (se reajusta en cada origen; validación semanal para calibrar cuantiles).
    if incluir_suavizamiento:
        inicio = time.perf_counter()
        indices_validacion_semanal = np.where(pd.to_datetime(datos["validacion"].fecha_origen).day_of_week == pd.Timestamp(datos["prueba"].fecha_origen[0]).day_of_week)[0]
        validacion_semanal = datos["validacion"].subconjunto(indices_validacion_semanal)
        pronostico_validacion = referencia.pronosticar_suavizamiento_exponencial(datos["generador"], validacion_semanal, horizonte)
        pronostico_prueba = referencia.pronosticar_suavizamiento_exponencial(datos["generador"], datos["prueba"], horizonte)
        calibrador = referencia.CalibradorCuantilesPorResiduos(lista_cuantiles).ajustar(pronostico_validacion, validacion_semanal)
        tablas_errores.append(metricas.tabla_errores_por_dia("suavizamiento_exponencial", datos["prueba"], pronostico_prueba, calibrador.cuantiles(pronostico_prueba), datos["rutas"]))
        registros_presupuesto.append({"modelo": "suavizamiento_exponencial", "configuraciones_probadas": 1, "segundos_computo": time.perf_counter() - inicio,
                                      "numero_parametros_entrenables": referencia.NUMERO_PARAMETROS_SUAVIZAMIENTO_EXPONENCIAL * len(datos["rutas"]),
                                      "mase_validacion": mase_promedio("ets", validacion_semanal, pronostico_validacion, datos)})
    return tablas_errores, registros_presupuesto, pronosticos_validacion


def configuracion_base_de_familia(configuracion: dict, familia: str, epocas_maximas: int | None) -> dict:
    hiperparametros = dict(configuracion[NOMBRE_SECCION_POR_FAMILIA[familia]])
    if epocas_maximas is not None:
        hiperparametros["epocas_maximas"] = epocas_maximas
    return hiperparametros


def buscar_hiperparametros(datos, configuracion, familia, numero_configuraciones, epocas_maximas) -> tuple[dict, list[dict]]:
    generador_aleatorio = np.random.default_rng(configuracion["busqueda_hiperparametros"]["semilla_busqueda"] + (0 if familia == "mlp" else 1))
    configuracion_base = configuracion_base_de_familia(configuracion, familia, epocas_maximas)
    lista_cuantiles = configuracion["cuantiles_estimados"]
    registros_busqueda = []
    for indice_configuracion in range(numero_configuraciones):
        hiperparametros = configuracion_base if indice_configuracion == 0 else muestrear_configuracion(familia, generador_aleatorio, configuracion_base)
        resultado = entrenar_red(familia, hiperparametros, datos["entrenamiento"], datos["validacion"], lista_cuantiles, len(datos["rutas"]), datos["horizonte"],
                                 semilla=configuracion["busqueda_hiperparametros"]["semilla_busqueda"])
        pronostico_validacion, _ = pronosticar_con_red(resultado["modelo"], datos["validacion"], hiperparametros["longitud_ventana_rezagos_dias"], lista_cuantiles)
        mase_validacion = mase_promedio(familia, datos["validacion"], pronostico_validacion, datos)
        registros_busqueda.append({"familia": familia, "indice_configuracion": indice_configuracion, "mase_validacion": mase_validacion,
                                   "perdida_validacion": resultado["mejor_perdida_validacion"], "mejor_epoca": resultado["mejor_epoca"],
                                   "segundos_entrenamiento": resultado["segundos_entrenamiento"],
                                   "numero_parametros_entrenables": resultado["numero_parametros_entrenables"], **{f"hp_{k}": str(v) if isinstance(v, list) else v for k, v in hiperparametros.items()},
                                   "_hiperparametros": hiperparametros})
        print(f"  [{familia}] configuración {indice_configuracion + 1}/{numero_configuraciones}: MASE validación={mase_validacion:.3f} "
              f"(época {resultado['mejor_epoca']}, {resultado['segundos_entrenamiento']:.0f} s)")
    mejor_registro = min(registros_busqueda, key=lambda registro: registro["mase_validacion"])
    return mejor_registro["_hiperparametros"], registros_busqueda


def entrenar_con_semillas(datos, configuracion, familia, hiperparametros, lista_semillas) -> tuple[list[dict], dict, pd.DataFrame]:
    lista_cuantiles = configuracion["cuantiles_estimados"]
    registros_semillas, mejor_resultado, mejor_tabla = [], None, None
    for semilla in lista_semillas:
        resultado = entrenar_red(familia, hiperparametros, datos["entrenamiento"], datos["validacion"], lista_cuantiles, len(datos["rutas"]), datos["horizonte"], semilla)
        longitud_ventana = hiperparametros["longitud_ventana_rezagos_dias"]
        pronostico_validacion, _ = pronosticar_con_red(resultado["modelo"], datos["validacion"], longitud_ventana, lista_cuantiles)
        pronostico_prueba, cuantiles_prueba = pronosticar_con_red(resultado["modelo"], datos["prueba"], longitud_ventana, lista_cuantiles)
        tabla_prueba = metricas.tabla_errores_por_dia(NOMBRE_MODELO_POR_FAMILIA[familia], datos["prueba"], pronostico_prueba, cuantiles_prueba, datos["rutas"])
        metricas_prueba = metricas.metricas_agregadas(tabla_prueba, datos["denominador_mase"], configuracion["cuantil_alto_principal"]).iloc[0].to_dict()
        mase_validacion = mase_promedio(familia, datos["validacion"], pronostico_validacion, datos)
        registros_semillas.append({"familia": familia, "semilla": semilla, "mase_validacion": mase_validacion, "mejor_epoca": resultado["mejor_epoca"],
                                   "segundos_entrenamiento": resultado["segundos_entrenamiento"], **{f"prueba_{k}": v for k, v in metricas_prueba.items() if k != "modelo"}})
        print(f"  [{familia}] semilla {semilla}: MASE validación={mase_validacion:.3f}  MASE prueba={metricas_prueba['MASE']:.3f}")
        # El modelo que se despliega es el de mejor VALIDACIÓN (nunca se elige mirando la prueba).
        if mejor_resultado is None or mase_validacion < mejor_resultado["mase_validacion_seleccion"]:
            mejor_resultado = dict(resultado, mase_validacion_seleccion=mase_validacion)
            mejor_tabla = tabla_prueba
    return registros_semillas, mejor_resultado, mejor_tabla


def guardar_red(resultado: dict, directorio_modelos, lista_identificadores_ruta, lista_cuantiles, horizonte) -> None:
    nombre = NOMBRE_MODELO_POR_FAMILIA[resultado["familia"]]
    torch.save(resultado["modelo"].state_dict(), directorio_modelos / f"{nombre}.pt")
    with open(directorio_modelos / f"{nombre}.json", "w", encoding="utf-8") as archivo:
        json.dump({"familia": resultado["familia"], "hiperparametros": resultado["hiperparametros"], "semilla": resultado["semilla"],
                   "rutas": lista_identificadores_ruta, "cuantiles": lista_cuantiles, "horizonte": horizonte,
                   "numero_parametros_entrenables": resultado["numero_parametros_entrenables"], "mejor_epoca": resultado["mejor_epoca"],
                   "historial_perdida_entrenamiento": resultado["historial_perdida_entrenamiento"],
                   "historial_perdida_validacion": resultado["historial_perdida_validacion"]}, archivo, ensure_ascii=False, indent=2)


def pronosticar_proximos_dias(datos, configuracion, resultados_por_familia, modelo_lineal_y_calibrador) -> pd.DataFrame:
    """Pronóstico de los H días siguientes al último dato disponible (insumo de la aplicación y de la temporada alta)."""
    horizonte, lista_cuantiles = datos["horizonte"], configuracion["cuantiles_estimados"]
    generador = datos["generador"]
    calendario = cargar_calendario_colombia().set_index("fecha")
    fechas_futuras = pd.date_range(pd.Timestamp(generador.fechas[-1]) + pd.Timedelta(days=1), periods=horizonte, freq="D")
    calendario_futuro = calendario.loc[fechas_futuras, VARIABLES_CALENDARIO_PARA_MODELOS].to_numpy(dtype=np.float32)
    ventana = generador.ventana_para_pronostico_futuro(LONGITUD_VENTANA_MAXIMA, horizonte, calendario_futuro)
    tablas = []
    pronosticos = {}
    for familia, resultado in resultados_por_familia.items():
        pronosticos[NOMBRE_MODELO_POR_FAMILIA[familia]] = pronosticar_con_red(resultado["modelo"], ventana, resultado["hiperparametros"]["longitud_ventana_rezagos_dias"], lista_cuantiles)
    modelo_lineal, calibrador_lineal = modelo_lineal_y_calibrador
    puntual_lineal = modelo_lineal.pronosticar(ventana)
    pronosticos[referencia.RegresionPoissonConRezagos.nombre_modelo] = (puntual_lineal, calibrador_lineal.cuantiles(puntual_lineal))
    for nombre_modelo, (puntual, cuantiles) in pronosticos.items():
        for indice_ruta, identificador_ruta in enumerate(datos["rutas"]):
            tabla = pd.DataFrame({"modelo": nombre_modelo, "identificador_ruta": identificador_ruta, "fecha_objetivo": fechas_futuras,
                                  "horizonte_dias": np.arange(1, horizonte + 1), "pasajeros_pronosticados": puntual[indice_ruta]})
            for tau, valores in cuantiles.items():
                tabla[f"cuantil_{tau:.2f}"] = valores[indice_ruta]
            tablas.append(tabla)
    return pd.concat(tablas, ignore_index=True)


def resumen_semillas(tabla_semillas: pd.DataFrame) -> pd.DataFrame:
    columnas_metricas = [columna for columna in tabla_semillas.columns if columna.startswith("prueba_") and tabla_semillas[columna].dtype != object] + ["mase_validacion"]
    resumen = tabla_semillas.groupby("familia")[columnas_metricas].agg(["mean", "std", "min", "max"])
    resumen.columns = [f"{metrica}__{estadistico}" for metrica, estadistico in resumen.columns]
    return resumen.reset_index()


def main() -> None:
    analizador = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    agregar_argumentos_de_configuracion(analizador, DIRECTORIO_CONFIGURACIONES / "modulo1_demanda.yaml")
    analizador.add_argument("--modo", choices=["completo", "demostracion"], default="completo")
    analizador.add_argument("--omitir_busqueda", action="store_true", help="Usa los hiperparámetros del YAML sin búsqueda aleatoria.")
    analizador.add_argument("--familias", nargs="+", default=["mlp", "secuencial"], choices=["mlp", "secuencial"])
    argumentos = analizador.parse_args()
    configuracion = configuracion_desde_argumentos(argumentos)
    inicio_total = time.perf_counter()

    es_demostracion = argumentos.modo == "demostracion"
    parametros_demo = configuracion["modo_demostracion"]
    numero_configuraciones = parametros_demo["numero_configuraciones_por_familia"] if es_demostracion else configuracion["busqueda_hiperparametros"]["numero_configuraciones_por_familia"]
    numero_semillas = parametros_demo["numero_semillas"] if es_demostracion else configuracion["corridas_independientes"]["numero_semillas"]
    epocas_maximas = parametros_demo["epocas_maximas"] if es_demostracion else None
    directorio_resultados = asegurar_directorio(DIRECTORIO_RESULTADOS / "modulo1" / argumentos.modo)
    directorio_modelos = asegurar_directorio(DIRECTORIO_MODELOS_ENTRENADOS / "modulo1" / argumentos.modo)
    with open(directorio_resultados / "configuracion_usada.json", "w", encoding="utf-8") as archivo:
        json.dump(configuracion, archivo, ensure_ascii=False, indent=2)

    print("== 1. Datos y particiones temporales ==")
    datos = preparar_datos(configuracion)

    print("== 2. Modelos de referencia ==")
    tablas_errores, registros_presupuesto, objetos_referencia = ejecutar_modelos_referencia(datos, configuracion, incluir_suavizamiento=not es_demostracion)

    resultados_por_familia, todas_las_semillas, todos_los_registros_busqueda = {}, [], []
    for familia in argumentos.familias:
        print(f"== 3. Búsqueda de hiperparámetros: {familia} ==")
        inicio_familia = time.perf_counter()
        if argumentos.omitir_busqueda:
            mejores_hiperparametros, registros_busqueda = configuracion_base_de_familia(configuracion, familia, epocas_maximas), []
        else:
            mejores_hiperparametros, registros_busqueda = buscar_hiperparametros(datos, configuracion, familia, numero_configuraciones, epocas_maximas)
        todos_los_registros_busqueda += registros_busqueda
        print(f"== 4. {numero_semillas} semillas con la configuración final: {familia} ==")
        semillas = lista_de_semillas_independientes(numero_semillas, configuracion["corridas_independientes"]["semilla_base"])
        registros_semillas, mejor_resultado, mejor_tabla = entrenar_con_semillas(datos, configuracion, familia, mejores_hiperparametros, semillas)
        todas_las_semillas += registros_semillas
        resultados_por_familia[familia] = mejor_resultado
        tablas_errores.append(mejor_tabla)
        guardar_red(mejor_resultado, directorio_modelos, datos["rutas"], configuracion["cuantiles_estimados"], datos["horizonte"])
        registros_presupuesto.append({"modelo": NOMBRE_MODELO_POR_FAMILIA[familia], "configuraciones_probadas": max(len(registros_busqueda), 1),
                                      "corridas_con_semillas": numero_semillas, "segundos_computo": time.perf_counter() - inicio_familia,
                                      "numero_parametros_entrenables": mejor_resultado["numero_parametros_entrenables"],
                                      "mase_validacion": mejor_resultado["mase_validacion_seleccion"], "hiperparametros": mejores_hiperparametros})

    print("== 5. Evaluación en prueba (origen rodante) ==")
    tabla_errores_prueba = pd.concat(tablas_errores, ignore_index=True)
    tabla_errores_prueba.to_parquet(directorio_resultados / "errores_por_dia_prueba.parquet", index=False)
    cuantil_alto = configuracion["cuantil_alto_principal"]
    metricas.metricas_agregadas(tabla_errores_prueba, datos["denominador_mase"], cuantil_alto).to_csv(directorio_resultados / "metricas_agregadas_prueba.csv", index=False)
    metricas.resumir_metricas(tabla_errores_prueba, datos["denominador_mase"], cuantil_alto).to_csv(directorio_resultados / "metricas_por_ruta_prueba.csv", index=False)
    metricas.metricas_por_banda_de_horizonte(tabla_errores_prueba, datos["denominador_mase"], cuantil_alto).to_csv(directorio_resultados / "metricas_por_banda_horizonte_prueba.csv", index=False)
    metricas.resumir_metricas(tabla_errores_prueba, datos["denominador_mase"], cuantil_alto, ["modelo", "horizonte_dias"]).to_csv(directorio_resultados / "metricas_por_horizonte_prueba.csv", index=False)
    pd.DataFrame(todas_las_semillas).to_csv(directorio_resultados / "metricas_por_semilla.csv", index=False)
    if todas_las_semillas:
        resumen_semillas(pd.DataFrame(todas_las_semillas)).to_csv(directorio_resultados / "resumen_semillas.csv", index=False)
    pd.DataFrame([{k: v for k, v in registro.items() if k != "_hiperparametros"} for registro in todos_los_registros_busqueda]).to_csv(directorio_resultados / "busqueda_hiperparametros.csv", index=False)
    pd.DataFrame(registros_presupuesto).to_csv(directorio_resultados / "presupuesto_de_busqueda_y_complejidad.csv", index=False)
    with open(directorio_resultados / "denominador_mase_por_ruta.json", "w", encoding="utf-8") as archivo:
        json.dump(datos["denominador_mase"], archivo, indent=2)

    print("== 6. Pronóstico de los próximos 30 días ==")
    pronosticar_proximos_dias(datos, configuracion, resultados_por_familia, objetos_referencia["regresion_lineal"]).to_parquet(
        directorio_resultados / "pronostico_proximos_30_dias.parquet", index=False)
    import joblib
    joblib.dump(objetos_referencia["regresion_lineal"], directorio_modelos / "regresion_poisson_rezagos_calendario.joblib")

    print(metricas.metricas_agregadas(tabla_errores_prueba, datos["denominador_mase"], cuantil_alto).round(3).to_string(index=False))
    print(f"Tiempo total: {time.perf_counter() - inicio_total:.0f} s.  Resultados en {directorio_resultados}")


if __name__ == "__main__":
    main()
