"""Análisis descriptivo del módulo 2: balance de clases, resolución, procedencia, iluminación y duplicados.

Uso:  python -m modulo2_conduccion.analisis_descriptivo_imagenes
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from modulo2_conduccion.datos_imagenes import RUTA_INVENTARIO, cargar_particion
from utilidades_comunes.rutas_proyecto import DIRECTORIO_DATOS_PROCESADOS, DIRECTORIO_RESULTADOS, asegurar_directorio

DIRECTORIO_FIGURAS = DIRECTORIO_RESULTADOS / "modulo2" / "figuras"
DIRECTORIO_TABLAS = DIRECTORIO_RESULTADOS / "modulo2" / "tablas"
FUENTE = "Fuente: elaboración propia con el Multi-Class Driver Behavior Image Dataset (Afridi et al., 2025)."
ORDEN_CLASES = ["conduccion_segura", "giro", "escribir_en_telefono", "hablar_por_telefono", "otros_comportamientos_riesgosos"]


def main() -> None:
    asegurar_directorio(DIRECTORIO_FIGURAS)
    asegurar_directorio(DIRECTORIO_TABLAS)
    inventario = pd.read_csv(RUTA_INVENTARIO)
    particion = cargar_particion()
    legibles = inventario[inventario["es_archivo_legible"] == 1].merge(particion[["identificador_imagen", "fuente_inferida", "grupo_escena", "particion"]], on="identificador_imagen")
    legibles["resolucion"] = legibles["ancho_original_px"].astype(int).astype(str) + "x" + legibles["alto_original_px"].astype(int).astype(str)

    # ------------------------- Tablas -------------------------
    tabla_clases = inventario.groupby("clase").agg(imagenes_en_archivo=("identificador_imagen", "size"), archivos_ilegibles=("es_archivo_legible", lambda x: int((x == 0).sum())))
    tabla_clases["imagenes_legibles"] = tabla_clases["imagenes_en_archivo"] - tabla_clases["archivos_ilegibles"]
    tabla_clases = tabla_clases.join(pd.crosstab(legibles["clase"], legibles["fuente_inferida"])).join(pd.crosstab(legibles["clase"], legibles["particion"]))
    tabla_clases.loc["total"] = tabla_clases.sum()
    tabla_clases.to_csv(DIRECTORIO_TABLAS / "tabla_m2_imagenes_por_clase_fuente_y_particion.csv")
    tabla_resoluciones = legibles.groupby(["resolucion", "formato", "fuente_inferida"]).size().rename("imagenes").reset_index().sort_values("imagenes", ascending=False)
    tabla_resoluciones.to_csv(DIRECTORIO_TABLAS / "tabla_m2_resoluciones_y_formatos.csv", index=False)
    tabla_procedencia = legibles.groupby("fuente_inferida").agg(
        imagenes=("identificador_imagen", "size"), patron_nombre_mas_frecuente=("patron_nombre_archivo", lambda x: x.value_counts().index[0]),
        fecha_archivo_minima=("fecha_modificacion_archivo", "min"), fecha_archivo_maxima=("fecha_modificacion_archivo", "max"),
        con_exif_de_camara=("exif_modelo_camara", lambda x: int(x.notna().sum())), modelos_camara=("exif_modelo_camara", lambda x: ", ".join(sorted(x.dropna().unique()))),
        brillo_medio=("brillo_medio", "mean"), fraccion_vertical=("orientacion", lambda x: float((x == "vertical").mean())))
    tabla_procedencia.to_csv(DIRECTORIO_TABLAS / "tabla_m2_procedencia_inferida.csv")
    tamanos_grupo = particion.groupby("grupo_escena").size()
    resumen_duplicados = {
        "archivos_ilegibles": inventario.loc[inventario["es_archivo_legible"] == 0, ["clase", "archivo_original", "fecha_modificacion_archivo"]].to_dict(orient="records"),
        "imagenes_con_phash_identico_a_otra": int(legibles["hash_perceptual"].duplicated(keep=False).sum()),
        "valores_de_phash_repetidos_en_clases_distintas": int((legibles.groupby("hash_perceptual")["clase"].nunique() > 1).sum()),
        "numero_grupos_de_escena": int(len(tamanos_grupo)), "imagenes_en_grupos_de_tamano_1": int((tamanos_grupo == 1).sum()),
        "tamano_grupo_mediano": float(tamanos_grupo.median()), "tamano_grupo_maximo": int(tamanos_grupo.max()),
        "grupos_con_mas_de_una_clase": int((particion.groupby("grupo_escena")["clase"].nunique() > 1).sum()),
    }
    with open(DIRECTORIO_TABLAS / "resumen_m2_duplicados_y_grupos.json", "w", encoding="utf-8") as archivo:
        json.dump(resumen_duplicados, archivo, ensure_ascii=False, indent=2)

    # ------------------------- Figura 1: clases por partición y por fuente -------------------------
    figura, (eje_particion, eje_fuente) = plt.subplots(1, 2, figsize=(14, 5))
    conteo_particion = pd.crosstab(legibles["clase"], legibles["particion"]).loc[ORDEN_CLASES, ["entrenamiento", "validacion", "prueba"]]
    conteo_particion.plot.bar(stacked=True, ax=eje_particion, color=["#4c72b0", "#dd8452", "#c44e52"])
    eje_particion.set_title("Imágenes por clase y partición (partición por grupos de escena)", fontsize=10)
    conteo_fuente = pd.crosstab(legibles["clase"], legibles["fuente_inferida"]).loc[ORDEN_CLASES]
    conteo_fuente.plot.bar(stacked=True, ax=eje_fuente)
    eje_fuente.set_title("Imágenes por clase y procedencia inferida de los metadatos", fontsize=10)
    for eje in (eje_particion, eje_fuente):
        eje.set_xlabel("")
        eje.set_ylabel("imágenes")
        eje.tick_params(axis="x", rotation=20, labelsize=8)
        eje.grid(alpha=0.3, axis="y")
        eje.set_ylim(0, 2100)
        eje.legend(loc="upper right", fontsize=8, ncol=3)
    figura.suptitle(FUENTE, fontsize=9)
    figura.tight_layout()
    figura.savefig(DIRECTORIO_FIGURAS / "fig_m2_01_distribucion_clases_particion_fuente.png", dpi=150)
    plt.close(figura)

    # ------------------------- Figura 2: ejemplos por clase -------------------------
    generador = np.random.default_rng(3)
    figura, ejes = plt.subplots(len(ORDEN_CLASES), 5, figsize=(13, 13))
    for fila, clase in enumerate(ORDEN_CLASES):
        datos_clase = legibles[legibles["clase"] == clase]
        seleccion = pd.concat([datos_clase[datos_clase["fuente_inferida"] == fuente].sample(min(n, (datos_clase["fuente_inferida"] == fuente).sum()), random_state=int(generador.integers(1e6)))
                               for fuente, n in [("640x480_lote_2019", 3), ("png_683x384_lote_2019", 1), ("celular_2024", 1)]])
        for columna, (_, registro) in enumerate(seleccion.iterrows()):
            ejes[fila, columna].imshow(Image.open(DIRECTORIO_DATOS_PROCESADOS / registro["ruta_imagen_procesada"]))
            ejes[fila, columna].set_title(f"{clase}\n{registro['fuente_inferida']}", fontsize=7)
        for eje in ejes[fila]:
            eje.axis("off")
    figura.suptitle(f"Ejemplos representativos de cada clase (copia procesada 256x256).\n{FUENTE}", fontsize=10)
    figura.tight_layout()
    figura.savefig(DIRECTORIO_FIGURAS / "fig_m2_02_ejemplos_por_clase.png", dpi=130)
    plt.close(figura)

    # ------------------------- Figura 3: variabilidad -------------------------
    figura, ejes = plt.subplots(1, 3, figsize=(16, 4.5))
    for fuente, datos_fuente in legibles.groupby("fuente_inferida"):
        ejes[0].hist(datos_fuente["brillo_medio"], bins=40, alpha=0.5, density=True, label=f"{fuente} (n={len(datos_fuente)})")
    ejes[0].set_xlabel("brillo medio (0-255)")
    ejes[0].set_title("Iluminación por procedencia", fontsize=10)
    ejes[0].legend(fontsize=7)
    for clase in ORDEN_CLASES:
        ejes[1].hist(legibles.loc[legibles["clase"] == clase, "brillo_medio"], bins=40, histtype="step", density=True, label=clase)
    ejes[1].set_xlabel("brillo medio (0-255)")
    ejes[1].set_title("Iluminación por clase", fontsize=10)
    ejes[1].legend(fontsize=7)
    ejes[2].hist(tamanos_grupo, bins=40, color="slateblue")
    ejes[2].set_yscale("log")
    ejes[2].set_xlabel("imágenes por grupo de escena (conductor-vehículo-sesión)")
    ejes[2].set_ylabel("número de grupos")
    ejes[2].set_title(f"{len(tamanos_grupo)} grupos; ninguno cruza particiones", fontsize=10)
    figura.suptitle(FUENTE, fontsize=9)
    figura.tight_layout()
    figura.savefig(DIRECTORIO_FIGURAS / "fig_m2_03_iluminacion_y_grupos_de_escena.png", dpi=150)
    plt.close(figura)

    print(tabla_clases.to_string())
    print(tabla_procedencia.to_string())
    print(json.dumps({k: v for k, v in resumen_duplicados.items() if k != "archivos_ilegibles"}, indent=2))


if __name__ == "__main__":
    main()
