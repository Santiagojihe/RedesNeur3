"""Inventario y preprocesamiento de las imágenes del Multi-Class Driver Behavior Image Dataset (Afridi et al., 2025).

Una sola pasada (en paralelo) por las 7.286 imágenes originales:
- metadatos: clase, archivo, formato, modo de color, ancho, alto, tamaño en disco, EXIF (fabricante, modelo,
  fecha) y patrón del nombre de archivo (sirve para rastrear la procedencia de las imágenes);
- iluminación: brillo medio y contraste (desviación estándar) en escala de grises;
- hashes perceptuales (pHash y dHash de 64 bits) de la imagen y de su reflejo horizontal: permiten detectar
  duplicados y versiones aumentadas (volteo, recorte o rotación leves) de una misma foto;
- copia procesada de 256x256 px (JPEG calidad 90, se corrige la orientación EXIF): es la versión que se guarda
  en el repositorio y que usan todos los modelos del módulo (mismo preprocesamiento).

Uso:  python -m modulo2_conduccion.preparar_imagenes
"""
from __future__ import annotations

import argparse
import re
from multiprocessing import Pool
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import ExifTags, Image, ImageOps

from utilidades_comunes.rutas_proyecto import DIRECTORIO_DATOS_CRUDOS, DIRECTORIO_DATOS_PROCESADOS, asegurar_directorio

DIRECTORIO_IMAGENES_ORIGINALES = DIRECTORIO_DATOS_CRUDOS / "modulo2_conduccion" / "extraido" / "Multi-Class Driver Behavior Image Dataset"
DIRECTORIO_IMAGENES_PROCESADAS = DIRECTORIO_DATOS_PROCESADOS / "modulo2" / "imagenes_256"
RUTA_INVENTARIO = DIRECTORIO_DATOS_PROCESADOS / "modulo2" / "inventario_imagenes.csv"
LADO_IMAGEN_PROCESADA = 256

NOMBRES_CLASES_EN_ESPANOL = {
    "safe_driving": "conduccion_segura", "turning": "giro", "texting_phone": "escribir_en_telefono",
    "talking_phone": "hablar_por_telefono", "other_activities": "otros_comportamientos_riesgosos",
}
ETIQUETAS_EXIF = {nombre: codigo for codigo, nombre in ExifTags.TAGS.items()}


def patron_de_nombre(nombre_archivo: str) -> str:
    """Reemplaza dígitos por '9' para agrupar convenciones de nombre (p. ej. img_99999 o IMG_99999999_999999999_HD)."""
    patron = re.sub(r"\d+", lambda coincidencia: "9" * len(coincidencia.group()), Path(nombre_archivo).stem)
    return re.sub(r"\s*\(9\)$", " (copia)", patron)


def procesar_una_imagen(argumentos: tuple[str, str]) -> dict:
    clase_original, ruta_texto = argumentos
    ruta_imagen = Path(ruta_texto)
    identificador_imagen = f"{clase_original}__{ruta_imagen.stem}".replace(" ", "_")
    registro_base = {
        "identificador_imagen": identificador_imagen, "clase_original": clase_original,
        "clase": NOMBRES_CLASES_EN_ESPANOL[clase_original], "archivo_original": ruta_imagen.name,
        "patron_nombre_archivo": patron_de_nombre(ruta_imagen.name),
        "fecha_modificacion_archivo": pd.Timestamp(ruta_imagen.stat().st_mtime, unit="s").strftime("%Y-%m-%d"),
        "tamano_archivo_kb": round(ruta_imagen.stat().st_size / 1024, 1),
    }
    try:
        return {**registro_base, "es_archivo_legible": 1, **leer_y_procesar(ruta_imagen, identificador_imagen, clase_original)}
    except (OSError, ValueError) as error:
        return {**registro_base, "es_archivo_legible": 0, "error_lectura": str(error)[:120]}


def leer_y_procesar(ruta_imagen: Path, identificador_imagen: str, clase_original: str) -> dict:
    with Image.open(ruta_imagen) as imagen_original:
        formato = imagen_original.format
        modo_color = imagen_original.mode
        ancho_original, alto_original = imagen_original.size
        exif = imagen_original.getexif()
        fabricante = str(exif.get(ETIQUETAS_EXIF["Make"], "")).strip("\x00 ")
        modelo_camara = str(exif.get(ETIQUETAS_EXIF["Model"], "")).strip("\x00 ")
        fecha_exif = str(exif.get(ETIQUETAS_EXIF["DateTime"], "")).strip("\x00 ")
        orientacion_exif = int(exif.get(ETIQUETAS_EXIF["Orientation"], 1) or 1)
        imagen = ImageOps.exif_transpose(imagen_original).convert("RGB")
    imagen_procesada = imagen.resize((LADO_IMAGEN_PROCESADA, LADO_IMAGEN_PROCESADA), Image.BICUBIC)
    ruta_salida = DIRECTORIO_IMAGENES_PROCESADAS / NOMBRES_CLASES_EN_ESPANOL[clase_original] / f"{identificador_imagen}.jpg"
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    imagen_procesada.save(ruta_salida, quality=90)

    escala_grises = np.asarray(imagen_procesada.convert("L"), dtype=np.float32)
    imagen_reflejada = ImageOps.mirror(imagen_procesada)
    return {
        "formato": formato,
        "modo_color": modo_color,
        "ancho_original_px": ancho_original,
        "alto_original_px": alto_original,
        "orientacion": "vertical" if alto_original > ancho_original else ("horizontal" if ancho_original > alto_original else "cuadrada"),
        "orientacion_exif": orientacion_exif,
        "exif_fabricante": fabricante,
        "exif_modelo_camara": modelo_camara,
        "exif_fecha": fecha_exif,
        "brillo_medio": float(escala_grises.mean()),
        "contraste_desviacion": float(escala_grises.std()),
        "hash_perceptual": str(imagehash.phash(imagen_procesada)),
        "hash_perceptual_reflejado": str(imagehash.phash(imagen_reflejada)),
        "hash_diferencial": str(imagehash.dhash(imagen_procesada)),
        "ruta_imagen_procesada": ruta_salida.relative_to(DIRECTORIO_DATOS_PROCESADOS).as_posix(),
    }


def main() -> None:
    analizador = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    analizador.add_argument("--procesos", type=int, default=8)
    argumentos = analizador.parse_args()
    asegurar_directorio(DIRECTORIO_IMAGENES_PROCESADAS)
    lista_tareas = [
        (directorio_clase.name, str(ruta_archivo))
        for directorio_clase in sorted(DIRECTORIO_IMAGENES_ORIGINALES.iterdir()) if directorio_clase.is_dir()
        for ruta_archivo in sorted(directorio_clase.iterdir()) if ruta_archivo.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    print(f"Procesando {len(lista_tareas)} imágenes con {argumentos.procesos} procesos...")
    with Pool(argumentos.procesos) as grupo_procesos:
        registros = grupo_procesos.map(procesar_una_imagen, lista_tareas, chunksize=32)
    inventario = pd.DataFrame(registros)
    inventario.to_csv(RUTA_INVENTARIO, index=False, encoding="utf-8")
    print(inventario.groupby("clase").size())
    print(inventario.groupby(["formato", "patron_nombre_archivo"]).size().sort_values(ascending=False).head(15))


if __name__ == "__main__":
    main()
