"""Experimento principal del módulo 2 con un solo comando.

  python -m modulo2_conduccion.ejecutar_experimento                       # completo: búsqueda + 30 semillas
  python -m modulo2_conduccion.ejecutar_experimento --modo demostracion   # < 2 minutos
  python -m modulo2_conduccion.ejecutar_experimento --modo demostracion --omitir_busqueda --familias transferencia \
         --fijar red_transferencia.tasa_aprendizaje=0.002 --fijar alertas.umbral_probabilidad_alerta=0.3

Modelos: (0) regresión logística multinomial sobre embeddings de EfficientNet-B0 congelada; (a) CNN desde cero;
(b) EfficientNet-B0 con ajuste fino. Todos usan la misma partición sin fuga y el mismo preprocesamiento.
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from modulo2_conduccion.datos_imagenes import cargar_particion, cargar_tensor_imagenes
from modulo2_conduccion.entrenamiento_imagenes import entrenar_red_imagenes, muestrear_configuracion_imagenes, predecir_probabilidades
from modulo2_conduccion.evaluacion_clasificacion import analisis_de_alertas, metricas_clasificacion
from modulo2_conduccion.modelos_imagenes import DISPOSITIVO, extraer_embeddings_congelados
from utilidades_comunes.configuracion import agregar_argumentos_de_configuracion, configuracion_desde_argumentos
from utilidades_comunes.rutas_proyecto import DIRECTORIO_CONFIGURACIONES, DIRECTORIO_MODELOS_ENTRENADOS, DIRECTORIO_RESULTADOS, asegurar_directorio
from utilidades_comunes.semillas import lista_de_semillas_independientes

NOMBRE_SECCION_POR_FAMILIA = {"desde_cero": "red_desde_cero", "transferencia": "red_transferencia"}
NOMBRE_MODELO_POR_FAMILIA = {"desde_cero": "red_convolucional_desde_cero", "transferencia": "red_transferencia_efficientnet_b0"}
NOMBRE_MODELO_REFERENCIA = "regresion_logistica_sobre_embeddings"


def preparar_datos(configuracion: dict, fraccion_entrenamiento: float = 1.0) -> dict:
    particion = cargar_particion()
    clases = configuracion["datos"]["clases"]
    indice_por_clase = {clase: indice for indice, clase in enumerate(clases)}
    datos = {"clases": clases}
    for nombre in ["entrenamiento", "validacion", "prueba"]:
        tabla = particion[particion["particion"] == nombre].reset_index(drop=True)
        if nombre == "entrenamiento" and fraccion_entrenamiento < 1.0:
            tabla = tabla.groupby("clase", group_keys=False).sample(frac=fraccion_entrenamiento, random_state=0).reset_index(drop=True)
        imagenes = cargar_tensor_imagenes(tabla)
        datos[nombre] = {
            "tabla": tabla,
            "imagenes_cpu": imagenes,
            "imagenes": torch.from_numpy(imagenes).to(DISPOSITIVO),
            "etiquetas_numpy": tabla["clase"].map(indice_por_clase).to_numpy(),
        }
        datos[nombre]["etiquetas"] = torch.tensor(datos[nombre]["etiquetas_numpy"], device=DISPOSITIVO)
    print("Imágenes: " + ", ".join(f"{nombre}={len(datos[nombre]['tabla'])}" for nombre in ["entrenamiento", "validacion", "prueba"]))
    return datos


def ejecutar_modelo_referencia(datos: dict, configuracion: dict, directorio_modelos) -> tuple[np.ndarray, dict]:
    inicio = time.perf_counter()
    embeddings = {nombre: extraer_embeddings_congelados(datos[nombre]["imagenes_cpu"]) for nombre in ["entrenamiento", "validacion", "prueba"]}
    estandarizador = StandardScaler().fit(embeddings["entrenamiento"])
    mejor_f1, mejor_modelo, registros = -1.0, None, []
    for inverso_regularizacion in configuracion["modelo_referencia"]["rejilla_inverso_regularizacion_c"]:
        modelo = LogisticRegression(C=inverso_regularizacion, max_iter=3000)
        modelo.fit(estandarizador.transform(embeddings["entrenamiento"]), datos["entrenamiento"]["etiquetas_numpy"])
        f1_validacion = f1_score(datos["validacion"]["etiquetas_numpy"], modelo.predict(estandarizador.transform(embeddings["validacion"])), average="macro")
        registros.append({"inverso_regularizacion_c": inverso_regularizacion, "f1_macro_validacion": f1_validacion})
        if f1_validacion > mejor_f1:
            mejor_f1, mejor_modelo = f1_validacion, modelo
    joblib.dump({"estandarizador": estandarizador, "regresion_logistica": mejor_modelo}, directorio_modelos / f"{NOMBRE_MODELO_REFERENCIA}.joblib")
    probabilidades_prueba = mejor_modelo.predict_proba(estandarizador.transform(embeddings["prueba"]))
    presupuesto = {"modelo": NOMBRE_MODELO_REFERENCIA, "configuraciones_probadas": len(registros), "corridas_con_semillas": 1,
                   "segundos_computo": time.perf_counter() - inicio, "numero_parametros_entrenables": int(mejor_modelo.coef_.size + mejor_modelo.intercept_.size),
                   "f1_macro_validacion": mejor_f1, "hiperparametros": {"C": mejor_modelo.C}, "busqueda": registros}
    print(f"  Regresión logística: mejor C={mejor_modelo.C}  F1 macro validación={mejor_f1:.3f}")
    return probabilidades_prueba, presupuesto


def f1_macro_validacion(modelo, datos) -> float:
    probabilidades = predecir_probabilidades(modelo, datos["validacion"]["imagenes"])
    return float(f1_score(datos["validacion"]["etiquetas_numpy"], probabilidades.argmax(1), average="macro"))


def entrenar(datos, familia, hiperparametros, semilla, configuracion):
    return entrenar_red_imagenes(familia, hiperparametros, datos["entrenamiento"]["imagenes"], datos["entrenamiento"]["etiquetas"],
                                 datos["validacion"]["imagenes"], datos["validacion"]["etiquetas"], len(datos["clases"]), semilla,
                                 configuracion["datos"]["lado_imagen_entrada_px"])


def buscar_hiperparametros(datos, configuracion, familia, numero_configuraciones, epocas_maximas):
    generador_aleatorio = np.random.default_rng(configuracion["busqueda_hiperparametros"]["semilla_busqueda"] + (0 if familia == "desde_cero" else 1))
    configuracion_base = dict(configuracion[NOMBRE_SECCION_POR_FAMILIA[familia]])
    if epocas_maximas is not None:
        configuracion_base["epocas_maximas"] = epocas_maximas
    registros = []
    for indice in range(numero_configuraciones):
        hiperparametros = configuracion_base if indice == 0 else muestrear_configuracion_imagenes(familia, generador_aleatorio, configuracion_base)
        resultado = entrenar(datos, familia, hiperparametros, configuracion["busqueda_hiperparametros"]["semilla_busqueda"], configuracion)
        f1_validacion = f1_macro_validacion(resultado["modelo"], datos)
        registros.append({"familia": familia, "indice_configuracion": indice, "f1_macro_validacion": f1_validacion,
                          "perdida_validacion": resultado["mejor_perdida_validacion"], "mejor_epoca": resultado["mejor_epoca"],
                          "segundos_entrenamiento": resultado["segundos_entrenamiento"], "numero_parametros_entrenables": resultado["numero_parametros_entrenables"],
                          "hiperparametros_json": json.dumps(hiperparametros, ensure_ascii=False), "_hiperparametros": hiperparametros})
        print(f"  [{familia}] configuración {indice + 1}/{numero_configuraciones}: F1 macro validación={f1_validacion:.3f} "
              f"(época {resultado['mejor_epoca']}, {resultado['segundos_entrenamiento']:.0f} s)")
        del resultado
        torch.cuda.empty_cache()
    return max(registros, key=lambda registro: registro["f1_macro_validacion"])["_hiperparametros"], registros


def main() -> None:
    analizador = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    agregar_argumentos_de_configuracion(analizador, DIRECTORIO_CONFIGURACIONES / "modulo2_conduccion.yaml")
    analizador.add_argument("--modo", choices=["completo", "demostracion"], default="completo")
    analizador.add_argument("--omitir_busqueda", action="store_true")
    analizador.add_argument("--familias", nargs="+", default=["desde_cero", "transferencia"], choices=["desde_cero", "transferencia"])
    argumentos = analizador.parse_args()
    configuracion = configuracion_desde_argumentos(argumentos)
    inicio_total = time.perf_counter()

    es_demostracion = argumentos.modo == "demostracion"
    parametros_demo = configuracion["modo_demostracion"]
    numero_semillas = parametros_demo["numero_semillas"] if es_demostracion else configuracion["corridas_independientes"]["numero_semillas"]
    epocas_maximas = parametros_demo["epocas_maximas"] if es_demostracion else None
    directorio_resultados = asegurar_directorio(DIRECTORIO_RESULTADOS / "modulo2" / argumentos.modo)
    directorio_modelos = asegurar_directorio(DIRECTORIO_MODELOS_ENTRENADOS / "modulo2" / argumentos.modo)
    with open(directorio_resultados / "configuracion_usada.json", "w", encoding="utf-8") as archivo:
        json.dump(configuracion, archivo, ensure_ascii=False, indent=2)

    print("== 1. Datos (partición sin fuga) ==")
    datos = preparar_datos(configuracion, parametros_demo["fraccion_datos_entrenamiento"] if es_demostracion else 1.0)
    clases = datos["clases"]
    etiquetas_prueba = datos["prueba"]["etiquetas_numpy"]

    print("== 2. Modelo de referencia: regresión logística multinomial sobre embeddings congelados ==")
    probabilidades_referencia, presupuesto_referencia = ejecutar_modelo_referencia(datos, configuracion, directorio_modelos)
    probabilidades_por_modelo = {NOMBRE_MODELO_REFERENCIA: probabilidades_referencia}
    registros_presupuesto = [{k: v for k, v in presupuesto_referencia.items() if k != "busqueda"}]
    registros_busqueda_todos = [{"familia": "regresion_logistica", **registro} for registro in presupuesto_referencia["busqueda"]]
    registros_semillas = []

    for familia in argumentos.familias:
        inicio_familia = time.perf_counter()
        print(f"== 3. Búsqueda de hiperparámetros: {familia} ==")
        if argumentos.omitir_busqueda:
            hiperparametros_finales = dict(configuracion[NOMBRE_SECCION_POR_FAMILIA[familia]])
            if epocas_maximas is not None:
                hiperparametros_finales["epocas_maximas"] = epocas_maximas
            registros_busqueda = []
        else:
            numero_configuraciones = parametros_demo["numero_configuraciones_por_familia"] if es_demostracion else \
                configuracion["busqueda_hiperparametros"][f"numero_configuraciones_{familia}"]
            hiperparametros_finales, registros_busqueda = buscar_hiperparametros(datos, configuracion, familia, numero_configuraciones, epocas_maximas)
        registros_busqueda_todos += [{k: v for k, v in registro.items() if k != "_hiperparametros"} for registro in registros_busqueda]

        print(f"== 4. {numero_semillas} semillas con la configuración final: {familia} ==")
        mejor = None
        for semilla in lista_de_semillas_independientes(numero_semillas, configuracion["corridas_independientes"]["semilla_base"]):
            resultado = entrenar(datos, familia, hiperparametros_finales, semilla, configuracion)
            probabilidades_prueba = predecir_probabilidades(resultado["modelo"], datos["prueba"]["imagenes"])
            f1_validacion = f1_macro_validacion(resultado["modelo"], datos)
            metricas_prueba = metricas_clasificacion(etiquetas_prueba, probabilidades_prueba, clases)
            registros_semillas.append({"familia": familia, "semilla": semilla, "f1_macro_validacion": f1_validacion, "mejor_epoca": resultado["mejor_epoca"],
                                       "segundos_entrenamiento": resultado["segundos_entrenamiento"],
                                       "prueba_exactitud": metricas_prueba["exactitud"], "prueba_f1_macro": metricas_prueba["f1_macro"]})
            print(f"  [{familia}] semilla {semilla}: F1 macro validación={f1_validacion:.3f}  prueba: exactitud={metricas_prueba['exactitud']:.3f} "
                  f"F1 macro={metricas_prueba['f1_macro']:.3f}  ({resultado['segundos_entrenamiento']:.0f} s)")
            if mejor is None or f1_validacion > mejor["f1_validacion"]:  # se despliega el de mejor VALIDACIÓN
                if mejor is not None:
                    del mejor["resultado"]
                mejor = {"f1_validacion": f1_validacion, "resultado": resultado, "probabilidades_prueba": probabilidades_prueba}
            else:
                del resultado
            torch.cuda.empty_cache()
        resultado = mejor["resultado"]
        nombre_modelo = NOMBRE_MODELO_POR_FAMILIA[familia]
        torch.save(resultado["modelo"].state_dict(), directorio_modelos / f"{nombre_modelo}.pt")
        with open(directorio_modelos / f"{nombre_modelo}.json", "w", encoding="utf-8") as archivo:
            json.dump({"familia": familia, "hiperparametros": resultado["hiperparametros"], "semilla": resultado["semilla"], "clases": clases,
                       "mejor_epoca": resultado["mejor_epoca"], "historial": resultado["historial"],
                       "numero_parametros_entrenables": resultado["numero_parametros_entrenables"]}, archivo, ensure_ascii=False, indent=2)
        probabilidades_por_modelo[nombre_modelo] = mejor["probabilidades_prueba"]
        registros_presupuesto.append({"modelo": nombre_modelo, "configuraciones_probadas": max(len(registros_busqueda), 1),
                                      "corridas_con_semillas": numero_semillas, "segundos_computo": time.perf_counter() - inicio_familia,
                                      "numero_parametros_entrenables": resultado["numero_parametros_entrenables"],
                                      "f1_macro_validacion": mejor["f1_validacion"], "hiperparametros": resultado["hiperparametros"]})

    print("== 5. Evaluación en prueba ==")
    filas_metricas, filas_por_clase = [], []
    tabla_probabilidades = datos["prueba"]["tabla"][["identificador_imagen", "clase", "fuente_inferida", "ruta_imagen_procesada"]].copy()
    for nombre_modelo, probabilidades in probabilidades_por_modelo.items():
        metricas = metricas_clasificacion(etiquetas_prueba, probabilidades, clases)
        filas_metricas.append({"modelo": nombre_modelo, "exactitud": metricas["exactitud"], "f1_macro": metricas["f1_macro"]})
        filas_por_clase += [{"modelo": nombre_modelo, **fila} for fila in metricas["por_clase"]]
        pd.DataFrame(metricas["matriz_confusion"], index=clases, columns=clases).to_csv(directorio_resultados / f"matriz_confusion_{nombre_modelo}.csv")
        for indice, clase in enumerate(clases):
            tabla_probabilidades[f"{nombre_modelo}__prob_{clase}"] = probabilidades[:, indice]
        # Desempeño por procedencia inferida de la imagen (hipótesis de generalización).
        for fuente, indices_fuente in tabla_probabilidades.groupby("fuente_inferida").indices.items():
            filas_metricas.append({"modelo": nombre_modelo, "subconjunto": f"fuente={fuente}", "numero_imagenes": len(indices_fuente),
                                   "exactitud": accuracy_score(etiquetas_prueba[indices_fuente], probabilidades[indices_fuente].argmax(1)),
                                   "f1_macro": f1_score(etiquetas_prueba[indices_fuente], probabilidades[indices_fuente].argmax(1), average="macro")})
    pd.DataFrame(filas_metricas).to_csv(directorio_resultados / "metricas_prueba.csv", index=False)
    pd.DataFrame(filas_por_clase).to_csv(directorio_resultados / "metricas_por_clase_prueba.csv", index=False)
    tabla_probabilidades.to_csv(directorio_resultados / "probabilidades_prueba.csv", index=False)
    pd.DataFrame(registros_semillas).to_csv(directorio_resultados / "metricas_por_semilla.csv", index=False)
    if registros_semillas:
        resumen = pd.DataFrame(registros_semillas).groupby("familia")[["prueba_exactitud", "prueba_f1_macro", "f1_macro_validacion"]].agg(["mean", "std", "min", "max"])
        resumen.columns = [f"{metrica}__{estadistico}" for metrica, estadistico in resumen.columns]
        resumen.reset_index().to_csv(directorio_resultados / "resumen_semillas.csv", index=False)
    pd.DataFrame(registros_busqueda_todos).to_csv(directorio_resultados / "busqueda_hiperparametros.csv", index=False)
    pd.DataFrame(registros_presupuesto).to_csv(directorio_resultados / "presupuesto_de_busqueda_y_complejidad.csv", index=False)

    print("== 6. Política de alertas ==")
    mejor_red = max([m for m in probabilidades_por_modelo if m != NOMBRE_MODELO_REFERENCIA] or [NOMBRE_MODELO_REFERENCIA],
                    key=lambda m: next(r["f1_macro_validacion"] for r in registros_presupuesto if r["modelo"] == m))
    tabla_alertas, umbral_elegido = analisis_de_alertas(etiquetas_prueba, probabilidades_por_modelo[mejor_red], clases, configuracion["alertas"])
    tabla_alertas.insert(0, "modelo", mejor_red)
    tabla_alertas.to_csv(directorio_resultados / "analisis_umbral_alertas.csv", index=False)
    with open(directorio_resultados / "umbral_alerta_elegido.json", "w", encoding="utf-8") as archivo:
        json.dump({"modelo": mejor_red, **umbral_elegido}, archivo, ensure_ascii=False, indent=2)
    print(pd.DataFrame(filas_metricas).query("subconjunto.isna()", engine="python").round(3).to_string(index=False))
    print(f"Umbral de alerta elegido ({mejor_red}): {umbral_elegido}")
    print(f"Tiempo total: {time.perf_counter() - inicio_total:.0f} s.  Resultados en {directorio_resultados}")


if __name__ == "__main__":
    main()
