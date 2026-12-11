"""Partición de las interacciones del módulo 3, sin fuga de información.

  (desde la carpeta "Modulo 3")  python -m modulo3_recomendacion.particion

No hay fechas útiles (solo 3 fechas de visita en el historial y ninguna en las reseñas), así que no se puede partir por tiempo.
Se parte por interacción, por usuario:
  1. Usuarios nuevos: una fracción de los usuarios con interacciones se aparta COMPLETA (`prueba_usuarios_nuevos`). Sirve para simular el
     arranque en frío: el modelo nunca vio a esos usuarios.
  2. Usuarios con historial: de cada uno, 1 interacción al azar va a `prueba` (si tiene al menos 2) y otra a `validacion` (si tiene al menos 3).
     El resto es `entrenamiento`. Un usuario con 1 sola interacción aporta esa interacción al entrenamiento y no se evalúa.
Ninguna interacción de validación o prueba se usa para entrenar: se verifica y se guarda el resultado.

Salida: datos_procesados/particion.csv, verificacion_particion.json y resultados/tablas/tabla_m3_particion.csv
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from modulo3_recomendacion.comun import (DIRECTORIO_PROCESADOS_MODULO3, DIRECTORIO_TABLAS_MODULO3, asegurar_directorios_de_salida,
                                         cargar_tablas_procesadas, configuracion_desde_linea_de_comandos)

NOMBRES_PARTICION = ["entrenamiento", "validacion", "prueba", "prueba_usuarios_nuevos"]


def particionar(interacciones: pd.DataFrame, configuracion_particion: dict) -> pd.DataFrame:
    generador = np.random.default_rng(configuracion_particion["semilla_particion"])
    por_prueba = configuracion_particion["interacciones_prueba_por_usuario"]
    por_validacion = configuracion_particion["interacciones_validacion_por_usuario"]
    usuarios_con_interacciones = np.sort(interacciones["UserID"].unique())
    numero_nuevos = int(round(configuracion_particion["fraccion_usuarios_nuevos"] * len(usuarios_con_interacciones)))
    usuarios_nuevos = set(generador.choice(usuarios_con_interacciones, size=numero_nuevos, replace=False).tolist())

    particion = pd.Series("entrenamiento", index=interacciones.index, dtype=object)
    particion[interacciones["UserID"].isin(usuarios_nuevos)] = "prueba_usuarios_nuevos"
    for usuario, indices in interacciones[~interacciones["UserID"].isin(usuarios_nuevos)].groupby("UserID").groups.items():
        indices = generador.permutation(np.array(indices))
        n = len(indices)
        if n >= por_prueba + 1:  # queda al menos una interacción para entrenar
            particion[indices[:por_prueba]] = "prueba"
            if n >= por_prueba + por_validacion + 1:
                particion[indices[por_prueba:por_prueba + por_validacion]] = "validacion"
    resultado = interacciones[["UserID", "DestinationID", "Calificacion", "Fuente"]].copy()
    resultado["particion"] = particion.to_numpy()
    return resultado


def verificar(particion: pd.DataFrame) -> dict:
    por_nombre = {nombre: particion[particion["particion"] == nombre] for nombre in NOMBRES_PARTICION}
    pares = {nombre: set(zip(tabla["UserID"], tabla["DestinationID"])) for nombre, tabla in por_nombre.items()}
    usuarios = {nombre: set(tabla["UserID"]) for nombre, tabla in por_nombre.items()}
    verificacion = {
        "interacciones_por_particion": {nombre: len(tabla) for nombre, tabla in por_nombre.items()},
        "usuarios_por_particion": {nombre: len(u) for nombre, u in usuarios.items()},
        "pares_repetidos_en_total": int(particion.duplicated(["UserID", "DestinationID"]).sum()),
        "pares_de_validacion_en_entrenamiento": len(pares["validacion"] & pares["entrenamiento"]),
        "pares_de_prueba_en_entrenamiento": len(pares["prueba"] & pares["entrenamiento"]),
        "pares_de_prueba_en_validacion": len(pares["prueba"] & pares["validacion"]),
        "usuarios_nuevos_con_interacciones_de_entrenamiento": len(usuarios["prueba_usuarios_nuevos"] & usuarios["entrenamiento"]),
        "usuarios_nuevos_con_interacciones_de_validacion_o_prueba": len(usuarios["prueba_usuarios_nuevos"] & (usuarios["validacion"] | usuarios["prueba"])),
        "usuarios_de_prueba_sin_historial_de_entrenamiento": len(usuarios["prueba"] - usuarios["entrenamiento"]),
        "usuarios_de_validacion_sin_historial_de_entrenamiento": len(usuarios["validacion"] - usuarios["entrenamiento"]),
    }
    violaciones = [clave for clave in ("pares_repetidos_en_total", "pares_de_validacion_en_entrenamiento", "pares_de_prueba_en_entrenamiento",
                                       "pares_de_prueba_en_validacion", "usuarios_nuevos_con_interacciones_de_entrenamiento",
                                       "usuarios_nuevos_con_interacciones_de_validacion_o_prueba",
                                       "usuarios_de_prueba_sin_historial_de_entrenamiento", "usuarios_de_validacion_sin_historial_de_entrenamiento")
                   if verificacion[clave] != 0]
    verificacion["sin_fuga_de_informacion"] = not violaciones
    verificacion["verificaciones_que_fallan"] = violaciones
    return verificacion


def main() -> None:
    configuracion = configuracion_desde_linea_de_comandos(__doc__)
    asegurar_directorios_de_salida()
    interacciones = cargar_tablas_procesadas()["interacciones"]
    particion = particionar(interacciones, configuracion["particion"])
    verificacion = verificar(particion)
    particion.to_csv(DIRECTORIO_PROCESADOS_MODULO3 / "particion.csv", index=False)
    with open(DIRECTORIO_PROCESADOS_MODULO3 / "verificacion_particion.json", "w", encoding="utf-8") as archivo:
        json.dump(verificacion, archivo, ensure_ascii=False, indent=2)
    tabla = pd.DataFrame({"particion": NOMBRES_PARTICION, "interacciones": [verificacion["interacciones_por_particion"][n] for n in NOMBRES_PARTICION],
                          "usuarios": [verificacion["usuarios_por_particion"][n] for n in NOMBRES_PARTICION]})
    tabla.to_csv(DIRECTORIO_TABLAS_MODULO3 / "tabla_m3_particion.csv", index=False)
    print(tabla.to_string(index=False))
    print(f"Sin fuga de información: {verificacion['sin_fuga_de_informacion']}  {verificacion['verificaciones_que_fallan']}")
    assert verificacion["sin_fuga_de_informacion"], "La partición tiene fuga de información."


if __name__ == "__main__":
    main()
