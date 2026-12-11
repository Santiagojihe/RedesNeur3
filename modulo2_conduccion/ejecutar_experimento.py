"""Experimento principal del módulo 2 con un solo comando.

  python -m modulo2_conduccion.ejecutar_experimento                       # completo: búsqueda + 30 semillas de la mejor configuración
  python -m modulo2_conduccion.ejecutar_experimento --modo demostracion   # < 2 minutos
  python -m modulo2_conduccion.ejecutar_experimento --modo demostracion --omitir_busqueda --familias transferencia \
         --fijar red_transferencia.tasa_aprendizaje=0.002 --fijar alertas.umbral_probabilidad_alerta=0.3

Modelos: (0) regresión logística multinomial sobre embeddings de EfficientNet-B0 congelada; (a) CNN desde cero;
(b) EfficientNet-B0 con ajuste fino. Todos usan la misma partición sin fuga y el mismo preprocesamiento.

Flujo: (A) cada configuración de la búsqueda aleatoria de cada familia se entrena una vez; (B) la mejor configuración
de todas (F1 macro de validación) se entrena con las 30 semillas independientes (ver corridas_independientes.familias_con_semillas).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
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


# ==============================================================================================
# Puntos de control: la corrida completa dura varias horas; si se interrumpe, al relanzarla se
# reanuda desde la última configuración o semilla terminada, sin repetir trabajo.
# ==============================================================================================
def preparar_directorio_puntos_de_control(directorio_resultados, configuracion: dict, reiniciar: bool):
    """Devuelve el directorio de puntos de control. Se vacía si se pide reiniciar o si la configuración cambió."""
    directorio_puntos = directorio_resultados / "puntos_de_control"
    huella_configuracion = hashlib.sha256(json.dumps(configuracion, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    archivo_huella = directorio_puntos / "huella_configuracion.txt"
    huella_guardada = archivo_huella.read_text(encoding="utf-8").strip() if archivo_huella.exists() else None
    if directorio_puntos.exists() and (reiniciar or huella_guardada != huella_configuracion):
        motivo = "se pidió reiniciar" if reiniciar else "la configuración cambió"
        print(f"  Puntos de control descartados ({motivo}).")
        shutil.rmtree(directorio_puntos)
    asegurar_directorio(directorio_puntos)
    archivo_huella.write_text(huella_configuracion, encoding="utf-8")
    return directorio_puntos


def leer_registros_jsonl(ruta_archivo) -> list[dict]:
    if not ruta_archivo.exists():
        return []
    with open(ruta_archivo, encoding="utf-8") as archivo:
        return [json.loads(linea) for linea in archivo if linea.strip()]


def agregar_registro_jsonl(ruta_archivo, registro: dict) -> None:
    with open(ruta_archivo, "a", encoding="utf-8") as archivo:
        archivo.write(json.dumps(registro, ensure_ascii=False) + "\n")
        archivo.flush()


def guardar_modelo_desplegado(resultado: dict, clases: list[str], directorio_modelos, nombre_modelo: str) -> None:
    torch.save(resultado["modelo"].state_dict(), directorio_modelos / f"{nombre_modelo}.pt")
    with open(directorio_modelos / f"{nombre_modelo}.json", "w", encoding="utf-8") as archivo:
        json.dump({"familia": resultado["familia"], "hiperparametros": resultado["hiperparametros"], "semilla": resultado["semilla"], "clases": clases,
                   "mejor_epoca": resultado["mejor_epoca"], "historial": resultado["historial"],
                   "numero_parametros_entrenables": resultado["numero_parametros_entrenables"]}, archivo, ensure_ascii=False, indent=2)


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


def buscar_hiperparametros(datos, configuracion, familia, numero_configuraciones, epocas_maximas, directorio_puntos, directorio_modelos):
    """Entrena UNA vez cada configuración (semilla de búsqueda). El modelo de la mejor configuración queda guardado como
    modelo desplegado de la familia y sus probabilidades de prueba en los puntos de control; si la familia gana, sus
    30 semillas lo reemplazan después por el de la mejor semilla."""
    semilla_busqueda = configuracion["busqueda_hiperparametros"]["semilla_busqueda"]
    generador_aleatorio = np.random.default_rng(semilla_busqueda + (0 if familia == "desde_cero" else 1))
    configuracion_base = dict(configuracion[NOMBRE_SECCION_POR_FAMILIA[familia]])
    if epocas_maximas is not None:
        configuracion_base["epocas_maximas"] = epocas_maximas
    archivo_puntos = directorio_puntos / f"busqueda_{familia}.jsonl"
    registros_guardados = {registro["indice_configuracion"]: registro for registro in leer_registros_jsonl(archivo_puntos)}
    registros = []
    for indice in range(numero_configuraciones):
        # Se muestrea siempre, aunque la configuración ya esté hecha, para que la secuencia aleatoria sea la misma al reanudar.
        hiperparametros = configuracion_base if indice == 0 else muestrear_configuracion_imagenes(familia, generador_aleatorio, configuracion_base)
        hiperparametros_json = json.dumps(hiperparametros, ensure_ascii=False, sort_keys=True)
        guardado = registros_guardados.get(indice)
        if guardado is not None and guardado["hiperparametros_json"] == hiperparametros_json:
            registros.append({**guardado, "_hiperparametros": hiperparametros})
            print(f"  [{familia}] configuración {indice + 1}/{numero_configuraciones}: F1 macro validación={guardado['f1_macro_validacion']:.3f} (reanudada)")
            continue
        resultado = entrenar(datos, familia, hiperparametros, semilla_busqueda, configuracion)
        f1_validacion = f1_macro_validacion(resultado["modelo"], datos)
        np.save(directorio_puntos / f"probabilidades_prueba_{familia}_configuracion_{indice}.npy",
                predecir_probabilidades(resultado["modelo"], datos["prueba"]["imagenes"]))
        mejor_validacion_previa = max((registro["f1_macro_validacion"] for registro in registros), default=-1.0)
        if f1_validacion > mejor_validacion_previa:  # se guarda antes del registro: un corte nunca deja un registro sin su modelo
            guardar_modelo_desplegado(resultado, datos["clases"], directorio_modelos, NOMBRE_MODELO_POR_FAMILIA[familia])
        registro = {"familia": familia, "indice_configuracion": indice, "f1_macro_validacion": f1_validacion,
                    "perdida_validacion": resultado["mejor_perdida_validacion"], "mejor_epoca": resultado["mejor_epoca"],
                    "segundos_entrenamiento": resultado["segundos_entrenamiento"], "numero_parametros_entrenables": resultado["numero_parametros_entrenables"],
                    "hiperparametros_json": hiperparametros_json}
        agregar_registro_jsonl(archivo_puntos, registro)
        registros.append({**registro, "_hiperparametros": hiperparametros})
        print(f"  [{familia}] configuración {indice + 1}/{numero_configuraciones}: F1 macro validación={f1_validacion:.3f} "
              f"(época {resultado['mejor_epoca']}, {resultado['segundos_entrenamiento']:.0f} s)")
        del resultado
        torch.cuda.empty_cache()
    return registros


def ejecutar_semillas(datos, configuracion, familia, hiperparametros_finales, numero_semillas, directorio_puntos, directorio_modelos):
    """Entrena la configuración elegida con cada semilla independiente; despliega la de mejor F1 de VALIDACIÓN."""
    clases, etiquetas_prueba = datos["clases"], datos["prueba"]["etiquetas_numpy"]
    nombre_modelo = NOMBRE_MODELO_POR_FAMILIA[familia]
    archivo_puntos_semillas = directorio_puntos / f"semillas_{familia}.jsonl"
    hiperparametros_finales_json = json.dumps(hiperparametros_finales, ensure_ascii=False, sort_keys=True)
    semillas_guardadas = {registro["semilla"]: registro for registro in leer_registros_jsonl(archivo_puntos_semillas)
                          if registro["hiperparametros_json"] == hiperparametros_finales_json}
    semillas_de_esta_corrida = lista_de_semillas_independientes(numero_semillas, configuracion["corridas_independientes"]["semilla_base"])
    for semilla in semillas_de_esta_corrida:
        guardado = semillas_guardadas.get(semilla)
        if guardado is not None:
            print(f"  [{familia}] semilla {semilla}: F1 macro validación={guardado['f1_macro_validacion']:.3f}  "
                  f"prueba: F1 macro={guardado['prueba_f1_macro']:.3f}  (reanudada)")
            continue
        resultado = entrenar(datos, familia, hiperparametros_finales, semilla, configuracion)
        probabilidades_prueba = predecir_probabilidades(resultado["modelo"], datos["prueba"]["imagenes"])
        f1_validacion = f1_macro_validacion(resultado["modelo"], datos)
        metricas_prueba = metricas_clasificacion(etiquetas_prueba, probabilidades_prueba, clases)
        np.save(directorio_puntos / f"probabilidades_prueba_{familia}_semilla_{semilla}.npy", probabilidades_prueba)
        registro_semilla = {"familia": familia, "semilla": semilla, "f1_macro_validacion": f1_validacion, "mejor_epoca": resultado["mejor_epoca"],
                            "segundos_entrenamiento": resultado["segundos_entrenamiento"],
                            "numero_parametros_entrenables": resultado["numero_parametros_entrenables"],
                            "prueba_exactitud": metricas_prueba["exactitud"], "prueba_f1_macro": metricas_prueba["f1_macro"],
                            "hiperparametros_json": hiperparametros_finales_json}
        print(f"  [{familia}] semilla {semilla}: F1 macro validación={f1_validacion:.3f}  prueba: exactitud={metricas_prueba['exactitud']:.3f} "
              f"F1 macro={metricas_prueba['f1_macro']:.3f}  ({resultado['segundos_entrenamiento']:.0f} s)")
        # La primera semilla reemplaza siempre al modelo de la búsqueda; después, solo una semilla con mejor validación.
        mejor_validacion_previa = max((r["f1_macro_validacion"] for r in semillas_guardadas.values()), default=-1.0)
        if f1_validacion > mejor_validacion_previa:
            guardar_modelo_desplegado(resultado, clases, directorio_modelos, nombre_modelo)
        agregar_registro_jsonl(archivo_puntos_semillas, registro_semilla)
        semillas_guardadas[semilla] = registro_semilla
        del resultado
        torch.cuda.empty_cache()
    registros_semillas = [semillas_guardadas[semilla] for semilla in semillas_de_esta_corrida]
    mejor_registro = max(registros_semillas, key=lambda registro: registro["f1_macro_validacion"])  # empate: la primera
    return registros_semillas, mejor_registro


def main() -> None:
    analizador = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    agregar_argumentos_de_configuracion(analizador, DIRECTORIO_CONFIGURACIONES / "modulo2_conduccion.yaml")
    analizador.add_argument("--modo", choices=["completo", "demostracion"], default="completo")
    analizador.add_argument("--omitir_busqueda", action="store_true")
    analizador.add_argument("--familias", nargs="+", default=["desde_cero", "transferencia"], choices=["desde_cero", "transferencia"])
    analizador.add_argument("--reiniciar", action="store_true",
                            help="Descarta los puntos de control y repite todo (el modo demostración siempre empieza de cero).")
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
    directorio_puntos = preparar_directorio_puntos_de_control(directorio_resultados, configuracion, argumentos.reiniciar or es_demostracion)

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

    # ---------------- Fase A: cada configuración de cada familia se entrena una vez ----------------
    registros_busqueda_por_familia = {}
    for familia in argumentos.familias:
        print(f"== 3. Búsqueda de hiperparámetros: {familia} (una corrida por configuración) ==")
        if argumentos.omitir_busqueda:
            numero_configuraciones = 1  # solo la configuración del YAML
        elif es_demostracion:
            numero_configuraciones = parametros_demo["numero_configuraciones_por_familia"]
        else:
            numero_configuraciones = configuracion["busqueda_hiperparametros"][f"numero_configuraciones_{familia}"]
        registros_busqueda = buscar_hiperparametros(datos, configuracion, familia, numero_configuraciones, epocas_maximas, directorio_puntos, directorio_modelos)
        registros_busqueda_por_familia[familia] = registros_busqueda
        registros_busqueda_todos += [{k: v for k, v in registro.items() if k != "_hiperparametros"} for registro in registros_busqueda]

    # ---------------- Fase B: las semillas independientes ----------------
    # Política (corridas_independientes.familias_con_semillas): "mejor" = solo la mejor configuración de todas las
    # familias (por F1 macro de VALIDACIÓN) recibe las semillas; "todas" = la mejor configuración de cada familia.
    mejor_configuracion_por_familia = {familia: max(registros, key=lambda registro: registro["f1_macro_validacion"])
                                       for familia, registros in registros_busqueda_por_familia.items()}
    politica_semillas = configuracion["corridas_independientes"].get("familias_con_semillas", "mejor")
    if politica_semillas == "todas":
        familias_con_semillas = list(argumentos.familias)
    else:
        familias_con_semillas = [max(mejor_configuracion_por_familia, key=lambda f: mejor_configuracion_por_familia[f]["f1_macro_validacion"])]
    print(f"  Mejor configuración por familia (F1 macro validación): "
          + ", ".join(f"{f}={r['f1_macro_validacion']:.3f}" for f, r in mejor_configuracion_por_familia.items())
          + f".  Reciben {numero_semillas} semillas: {', '.join(familias_con_semillas)}")

    semilla_busqueda = configuracion["busqueda_hiperparametros"]["semilla_busqueda"]
    for familia in argumentos.familias:
        nombre_modelo = NOMBRE_MODELO_POR_FAMILIA[familia]
        registros_busqueda = registros_busqueda_por_familia[familia]
        mejor_configuracion = mejor_configuracion_por_familia[familia]
        segundos_busqueda = sum(registro["segundos_entrenamiento"] for registro in registros_busqueda)
        if familia in familias_con_semillas:
            print(f"== 4. {numero_semillas} semillas con la mejor configuración: {familia} ==")
            registros_familia, mejor_registro = ejecutar_semillas(datos, configuracion, familia, mejor_configuracion["_hiperparametros"],
                                                                  numero_semillas, directorio_puntos, directorio_modelos)
            registros_semillas += [{clave: valor for clave, valor in registro.items() if clave not in ("hiperparametros_json", "numero_parametros_entrenables")}
                                   for registro in registros_familia]
            probabilidades_por_modelo[nombre_modelo] = np.load(directorio_puntos / f"probabilidades_prueba_{familia}_semilla_{mejor_registro['semilla']}.npy")
            corridas_con_semillas, semilla_desplegada = len(registros_familia), mejor_registro["semilla"]
            segundos_semillas = sum(registro["segundos_entrenamiento"] for registro in registros_familia)
        else:
            print(f"== 4. {familia}: sin semillas adicionales; se usa su mejor configuración de la búsqueda (semilla {semilla_busqueda}) ==")
            mejor_registro = mejor_configuracion
            probabilidades_por_modelo[nombre_modelo] = np.load(
                directorio_puntos / f"probabilidades_prueba_{familia}_configuracion_{mejor_configuracion['indice_configuracion']}.npy")
            corridas_con_semillas, semilla_desplegada, segundos_semillas = 0, semilla_busqueda, 0.0
        registros_presupuesto.append({"modelo": nombre_modelo, "configuraciones_probadas": len(registros_busqueda),
                                      "corridas_con_semillas": corridas_con_semillas, "segundos_computo": segundos_busqueda + segundos_semillas,
                                      "numero_parametros_entrenables": mejor_registro["numero_parametros_entrenables"],
                                      "f1_macro_validacion": mejor_registro["f1_macro_validacion"], "semilla_desplegada": semilla_desplegada,
                                      "hiperparametros": mejor_configuracion["_hiperparametros"]})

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
