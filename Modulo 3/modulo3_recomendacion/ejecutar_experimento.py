"""Experimento principal del módulo 3 con un solo comando.

  cd "Modulo 3"
  python -m modulo3_recomendacion.ejecutar_experimento                      # completo: búsqueda + 30 semillas
  python -m modulo3_recomendacion.ejecutar_experimento --modo demostracion  # < 2 minutos
  python -m modulo3_recomendacion.ejecutar_experimento --modo demostracion --omitir_busqueda \
         --fijar red_dos_torres.perdida=bce --fijar red_dos_torres.dimension_embedding=16 --fijar recomendacion.k_principal=5

Modelos: azar, popularidad, preferencias (solo contenido), vecinos ítem-ítem, factorización SVD y la red de dos torres, todos con la misma
partición y las mismas métricas. Flujo: (A) referencias, con su rejilla evaluada en validación; (B) búsqueda aleatoria de la red; (C) la mejor
configuración de la red con las 30 semillas (y, como ablación, la misma sin variables de contenido); (D) evaluación en prueba y en usuarios nuevos.
La semilla desplegada de la red es la de mayor NDCG@K de VALIDACIÓN; la prueba no interviene en ninguna selección.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from modulo3_recomendacion.comun import (DIRECTORIO_MODELOS_MODULO3, DIRECTORIO_RESULTADOS_MODULO3, ARCHIVO_CONFIGURACION, asegurar_directorio,
                                         asegurar_directorios_de_salida)
from modulo3_recomendacion.datos_recomendacion import cargar_datos
from modulo3_recomendacion.entrenamiento_recomendador import entrenar_dos_torres, muestrear_configuracion
from modulo3_recomendacion.metricas_recomendacion import evaluar, evaluar_por_actividad
from modulo3_recomendacion.modelos_referencia import (FactorizacionSVD, VecinosItemItem, puntuaciones_azar, puntuaciones_popularidad,
                                                      puntuaciones_preferencias)
from modulo3_recomendacion.recomendador_neuronal import puntuar
from utilidades_comunes.configuracion import agregar_argumentos_de_configuracion, configuracion_desde_argumentos
from utilidades_comunes.semillas import lista_de_semillas_independientes

MODELOS_REFERENCIA = ["popularidad", "preferencias", "vecinos_item_item", "factorizacion_svd"]
COLUMNAS_PROMEDIO = ["precision", "recall", "ndcg", "hit", "cobertura", "gini_recomendaciones"]


def main() -> None:
    analizador = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    agregar_argumentos_de_configuracion(analizador, ARCHIVO_CONFIGURACION)
    analizador.add_argument("--modo", choices=["completo", "demostracion"], default="completo")
    analizador.add_argument("--omitir_busqueda", action="store_true", help="Usa solo la configuración del YAML (sin búsqueda aleatoria).")
    argumentos = analizador.parse_args()
    configuracion = configuracion_desde_argumentos(argumentos)
    inicio_total = time.perf_counter()

    es_demostracion = argumentos.modo == "demostracion"
    demostracion = configuracion["modo_demostracion"]
    numero_configuraciones = 1 if argumentos.omitir_busqueda else (demostracion if es_demostracion else configuracion["busqueda_hiperparametros"])["numero_configuraciones"]
    numero_semillas = (demostracion if es_demostracion else configuracion["corridas_independientes"])["numero_semillas"]
    epocas_maximas = demostracion["epocas_maximas"] if es_demostracion else None
    asegurar_directorios_de_salida()
    directorio_resultados = asegurar_directorio(DIRECTORIO_RESULTADOS_MODULO3 / argumentos.modo)
    directorio_modelos = asegurar_directorio(DIRECTORIO_MODELOS_MODULO3 / argumentos.modo)
    with open(directorio_resultados / "configuracion_usada.json", "w", encoding="utf-8") as archivo:
        json.dump(configuracion, archivo, ensure_ascii=False, indent=2)

    recomendacion = configuracion["recomendacion"]
    ks, k_principal, desempate = recomendacion["valores_de_k"], recomendacion["k_principal"], recomendacion["semilla_desempate"]
    maximo_pocas = recomendacion["maximo_interacciones_de_pocas"]
    assert k_principal in ks, "k_principal debe estar en valores_de_k"
    print("== 1. Datos ==")
    datos = cargar_datos(configuracion)
    validacion, prueba, nuevos = (datos.conjuntos[n] for n in ("validacion", "prueba", "usuarios_nuevos"))
    print(f"Usuarios evaluados: validación={len(validacion.usuarios)}  prueba={len(prueba.usuarios)}  usuarios nuevos={len(nuevos.usuarios)}  "
          f"destinos={datos.numero_destinos}  positivos de entrenamiento={int(datos.matriz_entrenamiento.sum())}")
    semillas = lista_de_semillas_independientes(numero_semillas, configuracion["corridas_independientes"]["semilla_base"])
    ndcg_de = lambda puntuaciones, conjunto: evaluar(puntuaciones, conjunto, [k_principal], desempate)["por_k"][k_principal]["ndcg"]

    # ---------------- A. Referencias ----------------
    print("== 2. Modelos de referencia ==")
    puntuadores = {"popularidad": lambda u: puntuaciones_popularidad(datos, len(u)), "preferencias": lambda u: puntuaciones_preferencias(datos, u)}
    presupuesto = []
    inicio = time.perf_counter()
    mejor_k, mejor_valor = None, -1.0
    for vecinos in configuracion["modelos_referencia"]["rejilla_vecinos"]:
        modelo = VecinosItemItem(datos, vecinos)
        valor = ndcg_de(modelo.puntuaciones(validacion.usuarios), validacion)
        if valor > mejor_valor:
            mejor_k, mejor_valor, mejor_vecinos = vecinos, valor, modelo
    puntuadores["vecinos_item_item"] = mejor_vecinos.puntuaciones
    presupuesto.append({"modelo": "vecinos_item_item", "configuraciones_probadas": len(configuracion["modelos_referencia"]["rejilla_vecinos"]), "corridas_con_semillas": 1,
                        "segundos_computo": time.perf_counter() - inicio, "numero_parametros_entrenables": 0, "ndcg_validacion": mejor_valor, "hiperparametros": {"vecinos": mejor_k}})
    inicio = time.perf_counter()
    mejor_f, mejor_valor = None, -1.0
    for factores in configuracion["modelos_referencia"]["rejilla_factores"]:
        modelo = FactorizacionSVD(datos, factores, desempate)
        valor = ndcg_de(modelo.puntuaciones(validacion.usuarios), validacion)
        if valor > mejor_valor:
            mejor_f, mejor_valor, mejor_svd = factores, valor, modelo
    puntuadores["factorizacion_svd"] = mejor_svd.puntuaciones
    presupuesto.append({"modelo": "factorizacion_svd", "configuraciones_probadas": len(configuracion["modelos_referencia"]["rejilla_factores"]), "corridas_con_semillas": 1,
                        "segundos_computo": time.perf_counter() - inicio, "numero_parametros_entrenables": mejor_svd.numero_parametros, "ndcg_validacion": mejor_valor,
                        "hiperparametros": {"factores": mejor_f}})
    print(f"  vecinos: mejor k={mejor_k}   factorización: mejores factores={mejor_f}")
    for nombre in ("popularidad", "preferencias"):
        presupuesto.append({"modelo": nombre, "configuraciones_probadas": 1, "corridas_con_semillas": 1, "segundos_computo": 0.0, "numero_parametros_entrenables": 0,
                            "ndcg_validacion": ndcg_de(puntuadores[nombre](validacion.usuarios), validacion), "hiperparametros": {}})

    # El azar se evalúa con las mismas semillas independientes (su variabilidad también se reporta).
    registros_semillas = []
    metricas_azar = []
    for semilla in semillas:
        por_conjunto = {n: evaluar(puntuaciones_azar(len(c.usuarios), datos.numero_destinos, semilla), c, ks, desempate) for n, c in (("validacion", validacion), ("prueba", prueba), ("nuevos", nuevos))}
        metricas_azar.append(por_conjunto["prueba"]["por_k"])
        registros_semillas.append({"familia": "azar", "semilla": semilla, "ndcg_validacion": por_conjunto["validacion"]["por_k"][k_principal]["ndcg"],
                                   **{f"prueba_{m}": por_conjunto["prueba"]["por_k"][k_principal][m] for m in ("precision", "recall", "ndcg", "cobertura")},
                                   "nuevos_ndcg": por_conjunto["nuevos"]["por_k"][k_principal]["ndcg"], "mejor_epoca": np.nan, "segundos_entrenamiento": 0.0})
    presupuesto.append({"modelo": "azar", "configuraciones_probadas": 1, "corridas_con_semillas": len(semillas), "segundos_computo": 0.0, "numero_parametros_entrenables": 0,
                        "ndcg_validacion": float(np.mean([r["ndcg_validacion"] for r in registros_semillas])), "hiperparametros": {}})

    # ---------------- B. Búsqueda de la red de dos torres ----------------
    print(f"== 3. Búsqueda aleatoria de la red de dos torres ({numero_configuraciones} configuraciones) ==")
    base = dict(configuracion["red_dos_torres"])
    if epocas_maximas:
        base["epocas_maximas"] = epocas_maximas
    semilla_busqueda = configuracion["busqueda_hiperparametros"]["semilla_busqueda"]
    generador = np.random.default_rng(semilla_busqueda)
    registros_busqueda, mejor = [], None
    for indice in range(numero_configuraciones):
        hiperparametros = base if indice == 0 else muestrear_configuracion(generador, base)
        resultado = entrenar_dos_torres(datos, hiperparametros, semilla_busqueda, k_principal, desempate, epocas_maximas)
        registros_busqueda.append({"indice_configuracion": indice, "ndcg_validacion": resultado["ndcg_validacion"], "mejor_epoca": resultado["mejor_epoca"],
                                   "segundos_entrenamiento": resultado["segundos"], "numero_parametros_entrenables": resultado["numero_parametros_entrenables"],
                                   "hiperparametros_json": json.dumps(hiperparametros, sort_keys=True)})
        print(f"  configuración {indice + 1}/{numero_configuraciones}: NDCG@{k_principal} validación={resultado['ndcg_validacion']:.4f} (época {resultado['mejor_epoca']}, {resultado['segundos']:.1f} s)")
        if mejor is None or resultado["ndcg_validacion"] > mejor["ndcg_validacion"]:
            mejor = {**resultado, "hiperparametros": hiperparametros}
        del resultado
    mejores_hiperparametros = mejor["hiperparametros"]
    segundos_busqueda = sum(r["segundos_entrenamiento"] for r in registros_busqueda)
    pd.DataFrame(registros_busqueda).to_csv(directorio_resultados / "busqueda_hiperparametros.csv", index=False)

    # ---------------- C. Semillas independientes (red completa y ablación sin contenido) ----------------
    def correr_semillas(familia: str, hiperparametros: dict):
        despliegue = None
        for semilla in semillas:
            resultado = entrenar_dos_torres(datos, hiperparametros, semilla, k_principal, desempate, epocas_maximas)
            modelo = resultado["modelo"]
            met_prueba = evaluar(puntuar(modelo, datos, prueba.usuarios), prueba, [k_principal], desempate)["por_k"][k_principal]
            met_nuevos = evaluar(puntuar(modelo, datos, nuevos.usuarios), nuevos, [k_principal], desempate)["por_k"][k_principal]
            registros_semillas.append({"familia": familia, "semilla": semilla, "ndcg_validacion": resultado["ndcg_validacion"],
                                       **{f"prueba_{m}": met_prueba[m] for m in ("precision", "recall", "ndcg", "cobertura")}, "nuevos_ndcg": met_nuevos["ndcg"],
                                       "mejor_epoca": resultado["mejor_epoca"], "segundos_entrenamiento": resultado["segundos"]})
            print(f"  [{familia}] semilla {semilla}: NDCG@{k_principal} validación={resultado['ndcg_validacion']:.4f}  prueba={met_prueba['ndcg']:.4f}  ({resultado['segundos']:.1f} s)")
            if despliegue is None or resultado["ndcg_validacion"] > despliegue["ndcg_validacion"]:  # empate: la primera
                despliegue = resultado
        return despliegue
    print(f"== 4. {len(semillas)} semillas con la mejor configuración ==")
    despliegue = correr_semillas("dos_torres", mejores_hiperparametros)
    print(f"== 5. Ablación: la misma red sin variables de contenido ({len(semillas)} semillas) ==")
    despliegue_sin_contenido = correr_semillas("dos_torres_sin_contenido", {**mejores_hiperparametros, "usar_contenido": False})
    segundos_por_familia = {f: sum(r["segundos_entrenamiento"] for r in registros_semillas if r["familia"] == f) for f in ("dos_torres", "dos_torres_sin_contenido")}
    presupuesto.append({"modelo": "dos_torres", "configuraciones_probadas": numero_configuraciones, "corridas_con_semillas": len(semillas),
                        "segundos_computo": segundos_busqueda + segundos_por_familia["dos_torres"], "numero_parametros_entrenables": despliegue["numero_parametros_entrenables"],
                        "ndcg_validacion": despliegue["ndcg_validacion"], "hiperparametros": mejores_hiperparametros, "semilla_desplegada": despliegue["semilla"]})
    presupuesto.append({"modelo": "dos_torres_sin_contenido", "configuraciones_probadas": 0, "corridas_con_semillas": len(semillas),
                        "segundos_computo": segundos_por_familia["dos_torres_sin_contenido"], "numero_parametros_entrenables": despliegue_sin_contenido["numero_parametros_entrenables"],
                        "ndcg_validacion": despliegue_sin_contenido["ndcg_validacion"], "hiperparametros": {**mejores_hiperparametros, "usar_contenido": False},
                        "semilla_desplegada": despliegue_sin_contenido["semilla"]})

    # ---------------- D. Evaluación de los modelos finales ----------------
    print("== 6. Evaluación en prueba y en usuarios nuevos ==")
    puntuadores["dos_torres"] = lambda u: puntuar(despliegue["modelo"], datos, u)
    puntuadores["dos_torres_sin_contenido"] = lambda u: puntuar(despliegue_sin_contenido["modelo"], datos, u)
    filas_k, filas_actividad, filas_nuevos, filas_recomendaciones = [], [], [], []
    for k in ks:  # el azar se promedia sobre las semillas
        filas_k.append({"modelo": "azar", "k": k, "usuarios_evaluados": len(prueba.usuarios),
                        **{m: float(np.mean([r[k][m] for r in metricas_azar])) for m in COLUMNAS_PROMEDIO}})
    for nombre, puntuar_modelo in puntuadores.items():
        resultado = evaluar(puntuar_modelo(prueba.usuarios), prueba, ks, desempate)
        for k in ks:
            filas_k.append({"modelo": nombre, "k": k, "usuarios_evaluados": len(prueba.usuarios), **{m: resultado["por_k"][k][m] for m in COLUMNAS_PROMEDIO}})
        for grupo, valores in evaluar_por_actividad(puntuar_modelo(prueba.usuarios), prueba, k_principal, desempate, maximo_pocas).items():
            filas_actividad.append({"modelo": nombre, "grupo": grupo, "k": k_principal, **valores})
        resultado_nuevos = evaluar(puntuar_modelo(nuevos.usuarios), nuevos, ks, desempate)
        for k in ks:
            filas_nuevos.append({"modelo": nombre, "k": k, "usuarios_evaluados": len(nuevos.usuarios), **{m: resultado_nuevos["por_k"][k][m] for m in COLUMNAS_PROMEDIO}})
        for fila, usuario in enumerate(prueba.usuarios):
            for rango, destino in enumerate(resultado["top"][fila], start=1):
                filas_recomendaciones.append({"modelo": nombre, "UserID": int(datos.usuarios["UserID"].iloc[usuario]), "rango": rango,
                                              "DestinationID": int(datos.destinos["DestinationID"].iloc[destino]), "es_relevante": bool(prueba.relevantes[fila, destino])})
    for k in ks:
        filas_nuevos.append({"modelo": "azar", "k": k, "usuarios_evaluados": len(nuevos.usuarios), "ndcg": float(np.mean([r["nuevos_ndcg"] for r in registros_semillas if r["familia"] == "azar"])) if k == k_principal else np.nan})
    pd.DataFrame(filas_k).to_csv(directorio_resultados / "metricas_prueba.csv", index=False)
    pd.DataFrame(filas_actividad).to_csv(directorio_resultados / "metricas_por_actividad_prueba.csv", index=False)
    pd.DataFrame(filas_nuevos).to_csv(directorio_resultados / "metricas_usuarios_nuevos.csv", index=False)
    pd.DataFrame(filas_recomendaciones).to_csv(directorio_resultados / "recomendaciones_prueba.csv", index=False)
    pd.DataFrame(registros_semillas).to_csv(directorio_resultados / "metricas_por_semilla.csv", index=False)
    resumen = pd.DataFrame(registros_semillas).groupby("familia")[["ndcg_validacion", "prueba_precision", "prueba_recall", "prueba_ndcg", "prueba_cobertura", "nuevos_ndcg"]].agg(["mean", "std", "min", "max"])
    resumen.columns = [f"{m}__{e}" for m, e in resumen.columns]
    resumen.reset_index().to_csv(directorio_resultados / "resumen_semillas.csv", index=False)
    pd.DataFrame(presupuesto).to_csv(directorio_resultados / "presupuesto_de_busqueda_y_complejidad.csv", index=False)
    pd.DataFrame(despliegue["historial"]).to_csv(directorio_resultados / "curvas_aprendizaje_dos_torres.csv", index=False)

    # ---------------- Modelos guardados ----------------
    for nombre, resultado in (("red_dos_torres", despliegue), ("red_dos_torres_sin_contenido", despliegue_sin_contenido)):
        torch.save(resultado["modelo"].state_dict(), directorio_modelos / f"{nombre}.pt")
        with open(directorio_modelos / f"{nombre}.json", "w", encoding="utf-8") as archivo:
            json.dump({"hiperparametros": resultado["hiperparametros"], "semilla": resultado["semilla"], "k_principal": k_principal, "mejor_epoca": resultado["mejor_epoca"],
                       "numero_parametros_entrenables": resultado["numero_parametros_entrenables"], "historial": resultado["historial"],
                       "nombres_caracteristicas_usuario": datos.nombres_caracteristicas_usuario, "nombres_caracteristicas_destino": datos.nombres_caracteristicas_destino,
                       "definicion_positivo": configuracion["datos"]["definicion_positivo"]}, archivo, ensure_ascii=False, indent=2)

    principal = pd.DataFrame(filas_k).query("k == @k_principal").set_index("modelo")[["precision", "recall", "ndcg", "cobertura", "gini_recomendaciones"]]
    print(principal.round(4).to_string())
    print(resumen[["prueba_ndcg__mean", "prueba_ndcg__std", "prueba_ndcg__min", "prueba_ndcg__max"]].round(4).to_string())
    print(f"Tiempo total: {time.perf_counter() - inicio_total:.0f} s.  Resultados en {directorio_resultados}")


if __name__ == "__main__":
    main()
