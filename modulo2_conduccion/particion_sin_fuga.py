"""Partición entrenamiento / validación / prueba SIN fuga de información.

Problema: el conjunto contiene muchas fotos del mismo conductor en el mismo vehículo y escena, tomadas en
ráfaga (y posiblemente versiones aumentadas de una misma foto). Una partición aleatoria por imagen pondría
fotos casi idénticas en entrenamiento y prueba e inflaría las métricas.

Método:
1. Embeddings de EfficientNet-B0 preentrenada y congelada (ImageNet), normalizados; la similitud entre dos
   imágenes es el máximo entre cos(a, b) y cos(a, reflejo(b)) para detectar también aumentos por volteo.
2. Grupos de escena: agrupamiento jerárquico de enlace completo con distancia máxima 0.20 dentro del grupo.
3. Casi-duplicados y cuadros de una misma sesión: se unen (union-find) los grupos de pares con similitud >= 0.97
   o con error cuadrático medio de píxeles (32x32, gris) < 0.008 (opcionalmente también por pHash, desactivado
   por defecto: en este conjunto el pHash colisiona entre escenas distintas).
4. Partición estratificada por grupos (StratifiedGroupKFold): ningún grupo queda repartido entre particiones.
5. Verificación INDEPENDIENTE (otro método): para cada imagen de validación y prueba se busca la imagen de
   entrenamiento más cercana por dHash y por error cuadrático medio de píxeles (32x32, gris) y se cuentan los pares
   por debajo de los umbrales de alarma. El reporte queda en resultados/modulo2/verificacion_particion.json.

Uso:  python -m modulo2_conduccion.particion_sin_fuga
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.cluster import AgglomerativeClustering
from sklearn.model_selection import StratifiedGroupKFold

from modulo2_conduccion.datos_imagenes import cargar_inventario_legible, cargar_tensor_imagenes
from modulo2_conduccion.modelos_imagenes import extraer_embeddings_congelados
from utilidades_comunes.configuracion import agregar_argumentos_de_configuracion, configuracion_desde_argumentos
from utilidades_comunes.rutas_proyecto import DIRECTORIO_CONFIGURACIONES, DIRECTORIO_DATOS_PROCESADOS, DIRECTORIO_RESULTADOS, asegurar_directorio

RUTA_PARTICION = DIRECTORIO_DATOS_PROCESADOS / "modulo2" / "particion_imagenes.csv"


def hash_hexadecimal_a_bits(lista_hashes: pd.Series) -> np.ndarray:
    return np.array([[int(bit) for bit in bin(int(valor, 16))[2:].zfill(64)] for valor in lista_hashes], dtype=np.uint8)


def matriz_distancias_hamming(bits_a: np.ndarray, bits_b: np.ndarray) -> np.ndarray:
    bits_a, bits_b = bits_a.astype(np.int32), bits_b.astype(np.int32)
    return bits_a @ (1 - bits_b).T + (1 - bits_a) @ bits_b.T


def error_cuadratico_medio_por_pares(vectores_a: np.ndarray, vectores_b: np.ndarray) -> np.ndarray:
    """ECM entre todas las parejas sin materializar (n_a, n_b, d): ||a-b||² = ||a||² + ||b||² - 2 a·b."""
    vectores_a, vectores_b = vectores_a.astype(np.float64), vectores_b.astype(np.float64)
    suma_cuadrados = (vectores_a ** 2).sum(1)[:, None] + (vectores_b ** 2).sum(1)[None, :] - 2 * vectores_a @ vectores_b.T
    return np.maximum(suma_cuadrados, 0) / vectores_a.shape[1]


class UnionBuscar:
    def __init__(self, numero_elementos: int):
        self.padre = list(range(numero_elementos))

    def buscar(self, elemento: int) -> int:
        while self.padre[elemento] != elemento:
            self.padre[elemento] = self.padre[self.padre[elemento]]
            elemento = self.padre[elemento]
        return elemento

    def unir(self, elemento_a: int, elemento_b: int) -> None:
        self.padre[self.buscar(elemento_a)] = self.buscar(elemento_b)


def fuente_inferida(inventario: pd.DataFrame) -> pd.Series:
    """Procedencia inferida a partir de metadatos (no declarada por los autores; ver reporte)."""
    fuente = pd.Series("640x480_lote_2019", index=inventario.index)
    fuente[inventario["formato"] == "PNG"] = "png_683x384_lote_2019"
    fuente[inventario["fecha_modificacion_archivo"].str.startswith("2024")] = "celular_2024"
    return fuente


def main() -> None:
    analizador = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    agregar_argumentos_de_configuracion(analizador, DIRECTORIO_CONFIGURACIONES / "modulo2_conduccion.yaml")
    configuracion = configuracion_desde_argumentos(analizador.parse_args())
    parametros = configuracion["particion"]

    inventario = cargar_inventario_legible()
    imagenes_uint8 = cargar_tensor_imagenes(inventario)
    print("Embeddings de la red preentrenada congelada...")
    embeddings, embeddings_reflejados = extraer_embeddings_congelados(imagenes_uint8, incluir_reflejo=True)
    similitud = np.maximum(embeddings @ embeddings.T, np.maximum(embeddings @ embeddings_reflejados.T, embeddings_reflejados @ embeddings.T))
    np.fill_diagonal(similitud, 1.0)

    print("Grupos de escena (enlace completo)...")
    etiquetas_escena = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="complete",
                                               distance_threshold=parametros["distancia_maxima_dentro_de_grupo_escena"]).fit_predict(1 - similitud)

    print("Unión de casi-duplicados...")
    union = UnionBuscar(len(inventario))
    for indice, etiqueta in enumerate(etiquetas_escena):
        union.unir(indice, int(np.where(etiquetas_escena == etiqueta)[0][0]))
    bits_phash = hash_hexadecimal_a_bits(inventario["hash_perceptual"])
    bits_phash_reflejado = hash_hexadecimal_a_bits(inventario["hash_perceptual_reflejado"])
    distancia_phash = np.minimum(matriz_distancias_hamming(bits_phash, bits_phash), matriz_distancias_hamming(bits_phash, bits_phash_reflejado))
    gris_32 = torch.nn.functional.interpolate(torch.tensor(imagenes_uint8).permute(0, 3, 1, 2).float().mean(1, keepdim=True) / 255,
                                             size=32, mode="area").flatten(1).numpy()
    error_pixeles_todos = error_cuadratico_medio_por_pares(gris_32, gris_32)
    np.fill_diagonal(error_pixeles_todos, 1.0)
    es_casi_duplicado = (similitud >= parametros["similitud_coseno_casi_duplicado"]) | (error_pixeles_todos < parametros["error_cuadratico_pixeles_mismo_grupo"])
    if parametros["distancia_hamming_phash_casi_duplicado"] >= 0:
        es_casi_duplicado |= distancia_phash <= parametros["distancia_hamming_phash_casi_duplicado"]
    pares_casi_duplicados = np.argwhere(np.triu(es_casi_duplicado, k=1))
    for indice_a, indice_b in pares_casi_duplicados:
        union.unir(int(indice_a), int(indice_b))
    grupo_final = np.array([union.buscar(indice) for indice in range(len(inventario))])
    _, grupo_final = np.unique(grupo_final, return_inverse=True)
    tamanos_grupo = np.bincount(grupo_final)
    print(f"  grupos de escena: {etiquetas_escena.max() + 1}; pares casi-duplicados: {len(pares_casi_duplicados)}; "
          f"grupos finales: {len(tamanos_grupo)} (mayor: {tamanos_grupo.max()} imágenes)")

    # Partición estratificada por grupos.
    numero_pliegues = int(round(1 / parametros["fracciones"]["prueba"]))
    divisor = StratifiedGroupKFold(n_splits=numero_pliegues, shuffle=True, random_state=parametros["semilla_particion"])
    pliegue_por_imagen = np.zeros(len(inventario), dtype=int)
    for numero_pliegue, (_, indices_pliegue) in enumerate(divisor.split(np.zeros(len(inventario)), inventario["clase"], grupo_final)):
        pliegue_por_imagen[indices_pliegue] = numero_pliegue
    particion = np.where(pliegue_por_imagen == 0, "prueba", np.where(pliegue_por_imagen == 1, "validacion", "entrenamiento"))

    tabla_particion = inventario[["identificador_imagen", "clase", "ruta_imagen_procesada"]].copy()
    tabla_particion["fuente_inferida"] = fuente_inferida(inventario).to_numpy()
    tabla_particion["grupo_escena"] = grupo_final
    tabla_particion["particion"] = particion
    tabla_particion.to_csv(RUTA_PARTICION, index=False, encoding="utf-8")

    # ------------------------------ Verificación ------------------------------
    print("Verificación de fuga entre particiones...")
    muestra_entrenamiento = np.random.default_rng(0).choice(np.where(particion == "entrenamiento")[0], 800, replace=False)
    reporte_referencia_pixeles = np.quantile(error_pixeles_todos[muestra_entrenamiento][:, particion == "entrenamiento"].min(1), [0.05, 0.5, 0.95]).tolist()
    reporte = {"referencia_dentro_de_entrenamiento_minimo_error_pixeles_cuantiles_5_50_95": reporte_referencia_pixeles,
               "numero_imagenes_legibles": len(inventario), "numero_grupos": int(len(tamanos_grupo)),
               "imagenes_por_particion_y_clase": pd.crosstab(tabla_particion["clase"], tabla_particion["particion"]).to_dict(),
               "grupos_repartidos_en_mas_de_una_particion": int((tabla_particion.groupby("grupo_escena")["particion"].nunique() > 1).sum())}
    indices_entrenamiento = np.where(particion == "entrenamiento")[0]
    bits_dhash = hash_hexadecimal_a_bits(inventario["hash_diferencial"])
    for nombre_particion in ["validacion", "prueba"]:
        indices_particion = np.where(particion == nombre_particion)[0]
        distancias_dhash = matriz_distancias_hamming(bits_dhash[indices_particion], bits_dhash[indices_entrenamiento])
        minimo_dhash = distancias_dhash.min(axis=1)
        diferencias = error_cuadratico_medio_por_pares(gris_32[indices_particion], gris_32[indices_entrenamiento])
        minimo_error_pixeles = diferencias.min(axis=1)
        # Alarma por dHash CONFIRMADA si además la diferencia de píxeles del mismo par es pequeña.
        alarmas_confirmadas = (distancias_dhash <= parametros["distancia_hamming_dhash_alarma"]) & (diferencias < 5 * parametros["error_cuadratico_pixeles_alarma"])
        pares_mas_cercanos = [(int(indices_particion[i]), int(indices_entrenamiento[j])) for i, j in
                              zip(np.argsort(minimo_error_pixeles)[:6], diferencias.argmin(axis=1)[np.argsort(minimo_error_pixeles)[:6]])]
        maxima_similitud = similitud[np.ix_(indices_particion, indices_entrenamiento)].max(axis=1)
        reporte[f"verificacion_{nombre_particion}_contra_entrenamiento"] = {
            "imagenes_con_alarma_dhash_menor_o_igual_al_umbral": int((minimo_dhash <= parametros["distancia_hamming_dhash_alarma"]).sum()),
            "alarmas_dhash_confirmadas_por_pixeles": int(alarmas_confirmadas.any(axis=1).sum()),
            "pares_mas_cercanos_por_pixeles_identificadores": [(inventario["identificador_imagen"][a], inventario["identificador_imagen"][b]) for a, b in pares_mas_cercanos],
            "imagenes_con_error_pixeles_menor_al_umbral": int((minimo_error_pixeles < parametros["error_cuadratico_pixeles_alarma"]).sum()),
            "imagenes_con_similitud_coseno_mayor_o_igual_a_casi_duplicado": int((maxima_similitud >= parametros["similitud_coseno_casi_duplicado"]).sum()),
            "minimo_dhash_cuantiles_5_50_95": np.quantile(minimo_dhash, [0.05, 0.5, 0.95]).tolist(),
            "minimo_error_pixeles_cuantiles_5_50_95": np.quantile(minimo_error_pixeles, [0.05, 0.5, 0.95]).tolist(),
            "maxima_similitud_coseno_cuantiles_5_50_95": np.quantile(maxima_similitud, [0.05, 0.5, 0.95]).tolist(),
        }
    # Referencia: la misma medida DENTRO de entrenamiento (vecino más cercano distinto de sí mismo).
    muestra = np.random.default_rng(0).choice(indices_entrenamiento, 800, replace=False)
    similitud_interna = similitud[np.ix_(muestra, indices_entrenamiento)].copy()
    similitud_interna[similitud_interna >= 0.99999] = -1
    reporte["referencia_dentro_de_entrenamiento_maxima_similitud_cuantiles_5_50_95"] = np.quantile(similitud_interna.max(1), [0.05, 0.5, 0.95]).tolist()

    asegurar_directorio(DIRECTORIO_RESULTADOS / "modulo2")
    with open(DIRECTORIO_RESULTADOS / "modulo2" / "verificacion_particion.json", "w", encoding="utf-8") as archivo:
        json.dump(reporte, archivo, ensure_ascii=False, indent=2)
    print(json.dumps({clave: valor for clave, valor in reporte.items() if clave != "imagenes_por_particion_y_clase"}, ensure_ascii=False, indent=2))
    print(pd.crosstab(tabla_particion["clase"], tabla_particion["particion"], margins=True))


if __name__ == "__main__":
    main()
