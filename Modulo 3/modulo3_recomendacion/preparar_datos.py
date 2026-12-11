"""Prepara los datos del módulo 3: une reseñas e historial en una tabla de interacciones y documenta el conjunto.

  (desde la carpeta "Modulo 3")  python -m modulo3_recomendacion.preparar_datos

Entrada : los 4 CSV de Kaggle en la carpeta indicada por datos.directorio_crudos (no se modifican).
Salida  : datos_procesados/{interacciones,usuarios,destinos}.csv y resumen_datos.json
          resultados/tablas/tabla_m3_resumen_datos.csv
Una interacción es un par (usuario, destino) con una reseña (Reviews) o una visita (UserHistory); ambas llevan una
calificación de 1 a 5. Las dos fuentes se unen porque las dos expresan que el usuario conoció el destino.
"""
from __future__ import annotations

import json

import pandas as pd

from modulo3_recomendacion.comun import (DIRECTORIO_PROCESADOS_MODULO3, DIRECTORIO_TABLAS_MODULO3, asegurar_directorios_de_salida,
                                         configuracion_desde_linea_de_comandos, directorio_crudos)


def leer_csv_crudos(configuracion: dict) -> dict[str, pd.DataFrame]:
    carpeta = directorio_crudos(configuracion)
    return {nombre: pd.read_csv(carpeta / archivo) for nombre, archivo in configuracion["datos"]["archivos"].items()}


def construir_interacciones(resenas: pd.DataFrame, historial: pd.DataFrame) -> pd.DataFrame:
    de_resenas = pd.DataFrame({"UserID": resenas["UserID"], "DestinationID": resenas["DestinationID"], "Calificacion": resenas["Rating"],
                               "Fuente": "resena", "FechaVisita": pd.NaT})
    de_historial = pd.DataFrame({"UserID": historial["UserID"], "DestinationID": historial["DestinationID"],
                                 "Calificacion": historial["ExperienceRating"], "Fuente": "historial",
                                 "FechaVisita": pd.to_datetime(historial["VisitDate"])})
    interacciones = pd.concat([de_resenas, de_historial], ignore_index=True)
    return interacciones.sort_values(["UserID", "DestinationID", "Fuente"]).reset_index(drop=True)


def construir_usuarios(usuarios: pd.DataFrame, preferencia_a_tipo: dict) -> pd.DataFrame:
    usuarios = usuarios.copy()
    tipos = sorted(set(preferencia_a_tipo.values()))
    lista_preferencias = usuarios["Preferences"].str.split(",").apply(lambda partes: [preferencia_a_tipo[p.strip()] for p in partes])
    for tipo in tipos:
        usuarios[f"prefiere_{tipo}"] = lista_preferencias.apply(lambda lista: int(tipo in lista))
    usuarios["numero_preferencias"] = lista_preferencias.apply(len)
    return usuarios


def main() -> None:
    configuracion = configuracion_desde_linea_de_comandos(__doc__)
    asegurar_directorios_de_salida()
    crudos = leer_csv_crudos(configuracion)
    destinos, resenas, historial, usuarios = crudos["destinos"], crudos["resenas"], crudos["historial"], crudos["usuarios"]

    # --- Integridad referencial -------------------------------------------------------------------------------------
    identificadores_usuario, identificadores_destino = set(usuarios["UserID"]), set(destinos["DestinationID"])
    huerfanos = {"resenas_usuario": int((~resenas["UserID"].isin(identificadores_usuario)).sum()),
                 "resenas_destino": int((~resenas["DestinationID"].isin(identificadores_destino)).sum()),
                 "historial_usuario": int((~historial["UserID"].isin(identificadores_usuario)).sum()),
                 "historial_destino": int((~historial["DestinationID"].isin(identificadores_destino)).sum())}
    assert sum(huerfanos.values()) == 0, f"Hay claves que no existen en las tablas de usuarios o destinos: {huerfanos}"

    interacciones_brutas = construir_interacciones(resenas, historial)
    pares_repetidos = int(interacciones_brutas.duplicated(["UserID", "DestinationID"]).sum())
    interacciones = interacciones_brutas.drop_duplicates(["UserID", "DestinationID"], keep="first").reset_index(drop=True)
    usuarios_procesados = construir_usuarios(usuarios, configuracion["datos"]["preferencia_a_tipo_destino"])

    interacciones.to_csv(DIRECTORIO_PROCESADOS_MODULO3 / "interacciones.csv", index=False)
    usuarios_procesados.to_csv(DIRECTORIO_PROCESADOS_MODULO3 / "usuarios.csv", index=False)
    destinos.to_csv(DIRECTORIO_PROCESADOS_MODULO3 / "destinos.csv", index=False)

    # --- Resumen ----------------------------------------------------------------------------------------------------
    numero_usuarios, numero_destinos = len(usuarios), len(destinos)
    usuarios_con_interaccion, destinos_con_interaccion = interacciones["UserID"].nunique(), interacciones["DestinationID"].nunique()
    resumen = {
        "numero_usuarios": numero_usuarios,
        "numero_destinos_filas": numero_destinos,
        "numero_destinos_nombres_distintos": int(destinos["Name"].nunique()),
        "numero_tipos_destino": int(destinos["Type"].nunique()),
        "numero_resenas": len(resenas),
        "numero_visitas_historial": len(historial),
        "numero_interacciones_unicas": len(interacciones),
        "pares_usuario_destino_repetidos_entre_fuentes": pares_repetidos,
        "usuarios_con_alguna_interaccion": usuarios_con_interaccion,
        "destinos_con_alguna_interaccion": destinos_con_interaccion,
        "usuarios_sin_interacciones": numero_usuarios - usuarios_con_interaccion,
        "escala_calificacion": [int(interacciones["Calificacion"].min()), int(interacciones["Calificacion"].max())],
        "calificacion_media": round(float(interacciones["Calificacion"].mean()), 4),
        "distribucion_calificacion": {int(k): int(v) for k, v in interacciones["Calificacion"].value_counts().sort_index().items()},
        "densidad_matriz_todos": len(interacciones) / (numero_usuarios * numero_destinos),
        "densidad_matriz_con_interaccion": len(interacciones) / (usuarios_con_interaccion * destinos_con_interaccion),
        "variables_usuario": [c for c in usuarios.columns if c not in ("UserID",)],
        "variables_destino": [c for c in destinos.columns if c not in ("DestinationID",)],
        "claves_huerfanas": huerfanos,
        # Señales de que los datos son sintéticos (se contrastan con la documentación de Kaggle en el reporte):
        "nombres_de_usuario_distintos": int(usuarios["Name"].nunique()),
        "correos_distintos": int(usuarios["Email"].nunique()),
        "preferencias_distintas": int(usuarios["Preferences"].nunique()),
        "fechas_de_visita_distintas": int(historial["VisitDate"].nunique()),
        "textos_de_resena_distintos": int(resenas["ReviewText"].nunique()),
        "destinos_por_nombre": {nombre: int(n) for nombre, n in destinos["Name"].value_counts().items()},
    }
    with open(DIRECTORIO_PROCESADOS_MODULO3 / "resumen_datos.json", "w", encoding="utf-8") as archivo:
        json.dump(resumen, archivo, ensure_ascii=False, indent=2)
    pd.DataFrame([{"indicador": clave, "valor": json.dumps(valor, ensure_ascii=False) if isinstance(valor, (dict, list)) else valor}
                  for clave, valor in resumen.items()]).to_csv(DIRECTORIO_TABLAS_MODULO3 / "tabla_m3_resumen_datos.csv", index=False)

    print(f"Usuarios: {numero_usuarios}  Destinos (filas): {numero_destinos} ({resumen['numero_destinos_nombres_distintos']} nombres distintos)")
    print(f"Interacciones únicas: {len(interacciones)} (reseñas {len(resenas)} + visitas {len(historial)}; repetidas entre fuentes: {pares_repetidos})")
    print(f"Usuarios con interacción: {usuarios_con_interaccion}  Destinos con interacción: {destinos_con_interaccion}")
    print(f"Escala de calificación: {resumen['escala_calificacion']}  Densidad (todos): {resumen['densidad_matriz_todos']:.4f}")
    print(f"Salidas en {DIRECTORIO_PROCESADOS_MODULO3}")


if __name__ == "__main__":
    main()
