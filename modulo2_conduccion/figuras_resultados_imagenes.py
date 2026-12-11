"""Figuras y tablas de resultados del módulo 2 (usa modelos y resultados guardados; no reentrena).

  python -m modulo2_conduccion.figuras_resultados_imagenes --modo completo
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from modulo2_conduccion.datos_imagenes import preparar_lote_evaluacion
from modulo2_conduccion.modelos_imagenes import DISPOSITIVO, calcular_grad_cam, construir_red_imagenes
from utilidades_comunes.rutas_proyecto import DIRECTORIO_DATOS_PROCESADOS, DIRECTORIO_MODELOS_ENTRENADOS, DIRECTORIO_RESULTADOS, asegurar_directorio

FUENTE = "Fuente: elaboración propia con el Multi-Class Driver Behavior Image Dataset (Afridi et al., 2025)."
MODELOS_RED = {"red_convolucional_desde_cero": "CNN desde cero", "red_transferencia_efficientnet_b0": "EfficientNet-B0 ajuste fino"}
NOMBRES_CORTOS = {"regresion_logistica_sobre_embeddings": "Regresión logística (embeddings)", **MODELOS_RED}
ABREVIATURAS = {"conduccion_segura": "segura", "giro": "giro", "escribir_en_telefono": "escribir", "hablar_por_telefono": "hablar", "otros_comportamientos_riesgosos": "otros"}


def cargar_red(nombre_modelo: str, modo: str):
    directorio = DIRECTORIO_MODELOS_ENTRENADOS / "modulo2" / modo
    with open(directorio / f"{nombre_modelo}.json", encoding="utf-8") as archivo:
        metadatos = json.load(archivo)
    red = construir_red_imagenes(metadatos["familia"], metadatos["hiperparametros"], len(metadatos["clases"]), cargar_pesos=False)
    red.load_state_dict(torch.load(directorio / f"{nombre_modelo}.pt", map_location=DISPOSITIVO))
    return red.to(DISPOSITIVO).eval(), metadatos


def cargar_imagen_uint8(ruta_relativa: str) -> np.ndarray:
    return np.asarray(Image.open(DIRECTORIO_DATOS_PROCESADOS / ruta_relativa).convert("RGB"))


def guardar(figura, nombre, directorio):
    figura.tight_layout()
    figura.savefig(directorio / nombre, dpi=140)
    plt.close(figura)


def main() -> None:
    analizador = argparse.ArgumentParser(description=__doc__)
    analizador.add_argument("--modo", choices=["completo", "demostracion"], default="completo")
    argumentos = analizador.parse_args()
    directorio_resultados = DIRECTORIO_RESULTADOS / "modulo2" / argumentos.modo
    # En modo demostración las salidas van a una subcarpeta para no sobrescribir las del modo completo.
    subcarpeta_modo = "" if argumentos.modo == "completo" else argumentos.modo
    directorio_figuras = asegurar_directorio(DIRECTORIO_RESULTADOS / "modulo2" / "figuras" / subcarpeta_modo)
    directorio_tablas = asegurar_directorio(DIRECTORIO_RESULTADOS / "modulo2" / "tablas" / subcarpeta_modo)

    probabilidades = pd.read_csv(directorio_resultados / "probabilidades_prueba.csv")
    presupuesto = pd.read_csv(directorio_resultados / "presupuesto_de_busqueda_y_complejidad.csv")
    metricas = pd.read_csv(directorio_resultados / "metricas_prueba.csv")
    semillas = pd.read_csv(directorio_resultados / "metricas_por_semilla.csv")
    busqueda = pd.read_csv(directorio_resultados / "busqueda_hiperparametros.csv")
    alertas = pd.read_csv(directorio_resultados / "analisis_umbral_alertas.csv")
    with open(directorio_resultados / "umbral_alerta_elegido.json", encoding="utf-8") as archivo:
        umbral_elegido = json.load(archivo)
    with open(directorio_resultados / "configuracion_usada.json", encoding="utf-8") as archivo:
        configuracion = json.load(archivo)
    clases = configuracion["datos"]["clases"]
    mejor_red = umbral_elegido["modelo"]

    # Tablas para el reporte
    metricas.to_csv(directorio_tablas / "tabla_m2_metricas_prueba.csv", index=False)
    pd.read_csv(directorio_resultados / "metricas_por_clase_prueba.csv").to_csv(directorio_tablas / "tabla_m2_metricas_por_clase.csv", index=False)
    presupuesto.to_csv(directorio_tablas / "tabla_m2_presupuesto_y_complejidad.csv", index=False)
    alertas.to_csv(directorio_tablas / "tabla_m2_umbral_alertas.csv", index=False)
    if (directorio_resultados / "resumen_semillas.csv").exists():
        pd.read_csv(directorio_resultados / "resumen_semillas.csv").to_csv(directorio_tablas / "tabla_m2_resumen_semillas.csv", index=False)

    # Matriz de confusión del mejor modelo
    matriz = pd.read_csv(directorio_resultados / f"matriz_confusion_{mejor_red}.csv", index_col=0).to_numpy()
    figura, eje = plt.subplots(figsize=(7, 6))
    matriz_normalizada = matriz / matriz.sum(1, keepdims=True)
    eje.imshow(matriz_normalizada, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(clases)):
        for j in range(len(clases)):
            eje.text(j, i, f"{matriz[i, j]}\n({matriz_normalizada[i, j]:.0%})", ha="center", va="center", fontsize=8, color="white" if matriz_normalizada[i, j] > 0.5 else "black")
    eje.set_xticks(range(len(clases)), [ABREVIATURAS[c] for c in clases])
    eje.set_yticks(range(len(clases)), [ABREVIATURAS[c] for c in clases])
    eje.set_xlabel("clase predicha")
    eje.set_ylabel("clase real")
    eje.set_title(f"Matriz de confusión en prueba: {NOMBRES_CORTOS[mejor_red]}\n{FUENTE}", fontsize=9)
    guardar(figura, "fig_m2_04_matriz_confusion_mejor_modelo.png", directorio_figuras)

    # Falsas alarmas y no detectadas según el umbral
    figura, eje = plt.subplots(figsize=(9, 5))
    eje.plot(alertas["umbral"], alertas["falsas_alarmas_por_1000_imagenes"], marker="o", label="falsas alarmas / 1.000 imágenes")
    eje.plot(alertas["umbral"], alertas["distracciones_no_detectadas_por_1000_imagenes"], marker="s", label="distracciones no detectadas / 1.000 imágenes")
    eje.plot(alertas["umbral"], alertas["costo_relativo_por_1000_imagenes"], ls="--", color="grey", label=f"costo relativo (no detectada = {umbral_elegido['costo_relativo_distraccion_no_detectada']:g} falsas alarmas)")
    eje.axvline(umbral_elegido["umbral_de_minimo_costo"], color="red", ls=":", label=f"umbral elegido = {umbral_elegido['umbral_de_minimo_costo']}")
    eje.set_xlabel("umbral sobre P(alerta) = P(escribir) + P(hablar) + P(otros)")
    eje.set_ylabel("por cada 1.000 imágenes de prueba")
    eje.set_title(f"Política de alertas ({NOMBRES_CORTOS[mejor_red]}).\n{FUENTE}", fontsize=9)
    eje.legend(fontsize=8)
    eje.grid(alpha=0.3)
    guardar(figura, "fig_m2_05_falsas_alarmas_y_no_detectadas_por_umbral.png", directorio_figuras)

    # Aciertos y errores
    columnas_probabilidad = [f"{mejor_red}__prob_{clase}" for clase in clases]
    probabilidades["prediccion"] = np.array(clases)[probabilidades[columnas_probabilidad].to_numpy().argmax(1)]
    probabilidades["confianza"] = probabilidades[columnas_probabilidad].max(axis=1)
    aciertos = probabilidades[probabilidades["prediccion"] == probabilidades["clase"]].groupby("clase").head(2).head(10)
    errores = probabilidades[probabilidades["prediccion"] != probabilidades["clase"]].sort_values("confianza", ascending=False).groupby("clase").head(2).head(10)
    for nombre, tabla, titulo in [("fig_m2_06_ejemplos_bien_clasificados.png", aciertos, "bien clasificadas"), ("fig_m2_07_ejemplos_mal_clasificados.png", errores, "mal clasificadas (mayor confianza)")]:
        figura, ejes = plt.subplots(2, 5, figsize=(15, 6.8))
        for eje, (_, registro) in zip(ejes.ravel(), tabla.iterrows()):
            eje.imshow(cargar_imagen_uint8(registro["ruta_imagen_procesada"]))
            eje.set_title(f"real: {ABREVIATURAS[registro['clase']]} | pred: {ABREVIATURAS[registro['prediccion']]}\np={registro['confianza']:.2f} | {registro['fuente_inferida']}", fontsize=7.5)
        for eje in ejes.ravel():
            eje.axis("off")
        figura.suptitle(f"10 imágenes de prueba {titulo}: {NOMBRES_CORTOS[mejor_red]}. {FUENTE}", fontsize=9)
        guardar(figura, nombre, directorio_figuras)
    errores.to_csv(directorio_tablas / "tabla_m2_errores_mostrados.csv", index=False)

    # Grad-CAM sobre aciertos y errores, para las dos redes
    seleccion = pd.concat([aciertos.head(4), errores.head(4)])
    redes = {nombre: cargar_red(nombre, argumentos.modo)[0] for nombre in MODELOS_RED if (DIRECTORIO_MODELOS_ENTRENADOS / "modulo2" / argumentos.modo / f"{nombre}.pt").exists()}
    figura, ejes = plt.subplots(1 + len(redes), len(seleccion), figsize=(2.3 * len(seleccion), 2.5 * (1 + len(redes))))
    for columna, (_, registro) in enumerate(seleccion.iterrows()):
        imagen = cargar_imagen_uint8(registro["ruta_imagen_procesada"])
        ejes[0, columna].imshow(imagen)
        ejes[0, columna].set_title(f"{'ACIERTO' if columna < 4 else 'ERROR'}\nreal: {ABREVIATURAS[registro['clase']]}", fontsize=8)
        tensor = preparar_lote_evaluacion(torch.from_numpy(imagen[None]).to(DISPOSITIVO))
        imagen_224 = np.asarray(Image.fromarray(imagen).resize((224, 224)))
        for fila, (nombre_red, red) in enumerate(redes.items(), start=1):
            mapa, indice_predicho = calcular_grad_cam(red, tensor)
            ejes[fila, columna].imshow(imagen_224)
            ejes[fila, columna].imshow(mapa, cmap="jet", alpha=0.45)
            ejes[fila, columna].set_title(f"{MODELOS_RED[nombre_red][:16]}\npred: {ABREVIATURAS[clases[indice_predicho]]}", fontsize=7.5)
    for eje in ejes.ravel():
        eje.axis("off")
    figura.suptitle(f"Grad-CAM (Selvaraju et al., 2017) de la clase predicha, sobre aciertos y errores. {FUENTE}", fontsize=9)
    guardar(figura, "fig_m2_08_grad_cam_aciertos_y_errores.png", directorio_figuras)

    # Curvas de aprendizaje
    figura, ejes = plt.subplots(1, len(redes), figsize=(6.5 * len(redes), 4.5), squeeze=False)
    for eje, nombre_red in zip(ejes[0], redes):
        _, metadatos = cargar_red(nombre_red, argumentos.modo)
        historial = metadatos["historial"]
        epocas = np.arange(1, len(historial["perdida_entrenamiento"]) + 1)
        eje.plot(epocas, historial["perdida_entrenamiento"], label="entrenamiento (con aumento y suavizado)")
        eje.plot(epocas, historial["perdida_validacion"], label="validación")
        eje.axvline(metadatos["mejor_epoca"], color="red", ls="--", label=f"parada temprana: mejor época {metadatos['mejor_epoca']}")
        eje.set_title(f"{MODELOS_RED[nombre_red]} (semilla {metadatos['semilla']})", fontsize=10)
        eje.set_xlabel("época")
        eje.set_ylabel("entropía cruzada")
        eje.legend(fontsize=8)
        eje.grid(alpha=0.3)
    figura.suptitle("Curvas de aprendizaje de las redes finales (módulo 2). Fuente: elaboración propia.", fontsize=10)
    guardar(figura, "fig_m2_10_curvas_aprendizaje.png", directorio_figuras)

    # Búsqueda de hiperparámetros
    figura, eje = plt.subplots(figsize=(9, 4.5))
    for familia, datos in busqueda.groupby("familia"):
        valores = datos["f1_macro_validacion"].sort_values(ascending=False).to_numpy()
        eje.plot(np.arange(1, len(valores) + 1), valores, marker="o", label=familia)
    eje.set_xlabel("configuración (ordenada por desempeño)")
    eje.set_ylabel("F1 macro en validación")
    eje.set_title("Búsqueda aleatoria de hiperparámetros: desempeño en validación. Fuente: elaboración propia.", fontsize=9)
    eje.legend()
    eje.grid(alpha=0.3)
    guardar(figura, "fig_m2_11_busqueda_hiperparametros.png", directorio_figuras)

    # Comparación entre semillas
    figura, eje = plt.subplots(figsize=(8, 5))
    familias_con_semillas = list(semillas["familia"].drop_duplicates())
    eje.boxplot([semillas.loc[semillas["familia"] == f, "prueba_f1_macro"] for f in familias_con_semillas], showmeans=True)
    nombre_por_familia = {"desde_cero": "CNN desde cero", "transferencia": "EfficientNet-B0 ajuste fino"}
    modelo_por_familia = {"desde_cero": "red_convolucional_desde_cero", "transferencia": "red_transferencia_efficientnet_b0"}
    metricas_globales = metricas[metricas["subconjunto"].isna()].set_index("modelo")["f1_macro"]
    etiquetas_eje_x = [f"{nombre_por_familia[f]}\n({(semillas['familia'] == f).sum()} semillas)" for f in familias_con_semillas]
    # Las familias que no ganaron la búsqueda se entrenaron una sola vez: se muestran como un punto, no como caja.
    familias_sin_semillas = [f for f in nombre_por_familia if f not in familias_con_semillas and modelo_por_familia[f] in metricas_globales.index]
    for posicion, familia in enumerate(familias_sin_semillas, start=len(familias_con_semillas) + 1):
        f1_corrida_unica = metricas_globales[modelo_por_familia[familia]]
        eje.scatter([posicion], [f1_corrida_unica], marker="D", s=60, color="tab:orange", zorder=3)
        eje.annotate(f"{f1_corrida_unica:.3f}", (posicion, f1_corrida_unica), textcoords="offset points", xytext=(10, -3), fontsize=8)
        etiquetas_eje_x.append(f"{nombre_por_familia[familia]}\n(1 corrida, sin semillas)")
    eje.set_xticks(range(1, len(etiquetas_eje_x) + 1), etiquetas_eje_x)
    f1_referencia = metricas_globales["regresion_logistica_sobre_embeddings"]
    eje.axhline(f1_referencia, ls="--", color="grey", label=f"Regresión logística (embeddings): {f1_referencia:.3f}")
    eje.set_ylabel("F1 macro en prueba")
    eje.set_title("F1 macro en prueba por semilla frente a la corrida única y la referencia.\nFuente: elaboración propia.", fontsize=9)
    eje.legend(fontsize=8)
    eje.grid(alpha=0.3)
    guardar(figura, "fig_m2_12_comparacion_semillas.png", directorio_figuras)

    # Desempeño por procedencia
    por_fuente = metricas[metricas["subconjunto"].notna()].copy()
    figura, eje = plt.subplots(figsize=(10, 4.5))
    tabla_fuente = por_fuente.pivot(index="subconjunto", columns="modelo", values="f1_macro")
    tabla_fuente.columns = [NOMBRES_CORTOS[c] for c in tabla_fuente.columns]
    tabla_fuente.plot.bar(ax=eje)
    eje.set_ylabel("F1 macro en prueba")
    eje.set_xlabel("")
    eje.tick_params(axis="x", rotation=0, labelsize=8)
    eje.set_title(f"Desempeño por procedencia inferida de la imagen (n en tabla_m2_metricas_prueba.csv).\n{FUENTE}", fontsize=9)
    eje.grid(alpha=0.3, axis="y")
    guardar(figura, "fig_m2_13_desempeno_por_procedencia.png", directorio_figuras)

    # Diagramas de arquitectura
    figura, ejes = plt.subplots(1, 2, figsize=(15, 7))
    for eje, nombre_red in zip(ejes, MODELOS_RED):
        if nombre_red not in redes:
            continue
        _, metadatos = cargar_red(nombre_red, argumentos.modo)
        hp = metadatos["hiperparametros"]
        if metadatos["familia"] == "desde_cero":
            bloques = ["Entrada 3x224x224 (normalización ImageNet)"]
            lado, canales_entrada = 224, 3
            for canales in hp["canales_por_bloque"]:
                parametros = sum((9 * (canales_entrada if k == 0 else canales) * canales + 2 * canales) for k in range(hp["convoluciones_por_bloque"]))
                lado //= 2
                bloques.append(f"[Conv3x3 {canales_entrada}→{canales} + BN + ReLU] x{hp['convoluciones_por_bloque']} + MaxPool 2x2\nsalida {canales}x{lado}x{lado}; {parametros:,} parámetros")
                canales_entrada = canales
            bloques.append(f"Promedio global → {canales_entrada} + Dropout({hp['tasa_dropout']})")
            bloques.append(f"Densa {canales_entrada}→5 + softmax ({canales_entrada * 5 + 5} parámetros)")
        else:
            bloques = ["Entrada 3x224x224 (normalización ImageNet)", "Conv 3x3 stride 2, 32 canales + BN + SiLU → 32x112x112",
                       "16 bloques MBConv (inverted residual + squeeze-excitation, SiLU)\n→ 320x7x7", "Conv 1x1 320→1280 + BN + SiLU → 1280x7x7 (capa de Grad-CAM)",
                       f"Promedio global → 1280 + Dropout({hp['tasa_dropout']})", "Densa 1280→5 + softmax (6.405 parámetros, nueva)",
                       f"Ajuste fino: {hp['capas_descongeladas']}; tasa base = {hp.get('factor_tasa_aprendizaje_base', 1)} x tasa de la cabeza"]
        for indice, texto in enumerate(bloques):
            y = 1 - (indice + 0.5) / len(bloques)
            eje.text(0.5, y, texto, ha="center", va="center", fontsize=8.5, bbox=dict(boxstyle="round", fc="#eef6ea", ec="#3c8a3c"))
        eje.set_title(f"{MODELOS_RED[nombre_red]}: {metadatos['numero_parametros_entrenables']:,} parámetros entrenables", fontsize=11)
        eje.axis("off")
    figura.suptitle("Arquitecturas finales del módulo 2. Fuente: elaboración propia; EfficientNet-B0 según Tan y Le (2019).", fontsize=10)
    guardar(figura, "fig_m2_09_arquitecturas_redes.png", directorio_figuras)
    print(metricas.round(3).to_string(index=False))
    print(alertas.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
