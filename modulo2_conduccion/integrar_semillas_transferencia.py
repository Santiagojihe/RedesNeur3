"""Integra las 30 semillas de la EfficientNet-B0 (semillas_transferencia.py) a los resultados de resultados/modulo2/completo/.

  python -m modulo2_conduccion.integrar_semillas_transferencia
  python -m modulo2_conduccion.figuras_resultados_imagenes          # después, para regenerar las figuras

Hace lo mismo que el experimento principal hace con la CNN: la semilla con mejor F1 macro de VALIDACIÓN pasa a ser la
semilla desplegada. Concretamente:
  1. Copia de seguridad (una sola vez) en resultados/modulo2/completo/respaldo_antes_de_integrar_semillas/ y
     modelos_entrenados/modulo2/completo/respaldo_antes_de_integrar_semillas/.
  2. Anexa las 30 filas a metricas_por_semilla.csv y regenera resumen_semillas.csv.
  3. Recalcula con la probabilidad de prueba de la semilla desplegada: metricas_prueba.csv, metricas_por_clase_prueba.csv,
     matriz_confusion_*.csv y las columnas de probabilidades_prueba.csv de esa red.
  4. Actualiza su fila en presupuesto_de_busqueda_y_complejidad.csv.
  5. Copia el modelo de esa semilla a modelos_entrenados/modulo2/completo/.
No toca la CNN, la regresión logística ni la política de alertas (se verifica que la red elegida para alertas siga siendo la misma).
Es idempotente: se puede ejecutar de nuevo sin duplicar filas.
"""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from modulo2_conduccion.evaluacion_clasificacion import metricas_clasificacion
from utilidades_comunes.configuracion import cargar_configuracion_yaml
from utilidades_comunes.rutas_proyecto import DIRECTORIO_CONFIGURACIONES, DIRECTORIO_MODELOS_ENTRENADOS, DIRECTORIO_RESULTADOS

FAMILIA = "transferencia"
MODELO = "red_transferencia_efficientnet_b0"
MODELO_CNN = "red_convolucional_desde_cero"


def main() -> None:
    clases = cargar_configuracion_yaml(DIRECTORIO_CONFIGURACIONES / "modulo2_conduccion.yaml")["datos"]["clases"]
    completo = DIRECTORIO_RESULTADOS / "modulo2" / "completo"
    nuevas = DIRECTORIO_RESULTADOS / "modulo2" / "semillas_transferencia"
    modelos_completo = DIRECTORIO_MODELOS_ENTRENADOS / "modulo2" / "completo"
    modelos_nuevos = DIRECTORIO_MODELOS_ENTRENADOS / "modulo2" / "semillas_transferencia"

    # 1. Copia de seguridad (solo si no existe, para no pisar el respaldo original al repetir).
    respaldo, respaldo_modelos = completo / "respaldo_antes_de_integrar_semillas", modelos_completo / "respaldo_antes_de_integrar_semillas"
    if not respaldo.exists():
        respaldo.mkdir()
        for archivo in completo.glob("*.*"):
            shutil.copy2(archivo, respaldo / archivo.name)
        respaldo_modelos.mkdir()
        for archivo in modelos_completo.glob(f"{MODELO}.*"):
            shutil.copy2(archivo, respaldo_modelos / archivo.name)
        print(f"Copia de seguridad creada en {respaldo}")
    else:
        print("La copia de seguridad ya existía; no se sobrescribe.")

    # 2. Semillas.
    semillas_nuevas = pd.read_csv(nuevas / "metricas_por_semilla_transferencia.csv")
    assert len(semillas_nuevas) == 30 and semillas_nuevas["semilla"].is_unique, "Se esperaban 30 semillas distintas."
    semillas = pd.read_csv(completo / "metricas_por_semilla.csv")
    semillas = pd.concat([semillas[semillas["familia"] != FAMILIA], semillas_nuevas], ignore_index=True)
    semillas.to_csv(completo / "metricas_por_semilla.csv", index=False)
    resumen = semillas.groupby("familia")[["prueba_exactitud", "prueba_f1_macro", "f1_macro_validacion"]].agg(["mean", "std", "min", "max"])
    resumen.columns = [f"{metrica}__{estadistico}" for metrica, estadistico in resumen.columns]
    resumen.reset_index().to_csv(completo / "resumen_semillas.csv", index=False)

    # 3. Métricas con la semilla desplegada (mejor F1 macro de validación; empate: la primera, como en el experimento principal).
    mejor = semillas_nuevas.loc[semillas_nuevas["f1_macro_validacion"].idxmax()]
    semilla = int(mejor["semilla"])
    probabilidades = np.load(nuevas / "puntos_de_control" / f"probabilidades_prueba_{FAMILIA}_semilla_{semilla}.npy")
    tabla = pd.read_csv(completo / "probabilidades_prueba.csv")
    indice_por_clase = {clase: i for i, clase in enumerate(clases)}
    etiquetas = tabla["clase"].map(indice_por_clase).to_numpy()
    assert probabilidades.shape == (len(tabla), len(clases)), "Las probabilidades no coinciden con la tabla de prueba."
    metricas = metricas_clasificacion(etiquetas, probabilidades, clases)
    assert abs(metricas["f1_macro"] - mejor["prueba_f1_macro"]) < 1e-9, "El F1 recalculado no coincide con el de la corrida."

    for indice, clase in enumerate(clases):
        tabla[f"{MODELO}__prob_{clase}"] = probabilidades[:, indice]
    tabla.to_csv(completo / "probabilidades_prueba.csv", index=False)
    pd.DataFrame(metricas["matriz_confusion"], index=clases, columns=clases).to_csv(completo / f"matriz_confusion_{MODELO}.csv")

    filas = [{"modelo": MODELO, "exactitud": metricas["exactitud"], "f1_macro": metricas["f1_macro"]}]
    for fuente, indices in tabla.groupby("fuente_inferida").indices.items():
        filas.append({"modelo": MODELO, "subconjunto": f"fuente={fuente}", "numero_imagenes": float(len(indices)),
                      "exactitud": accuracy_score(etiquetas[indices], probabilidades[indices].argmax(1)),
                      "f1_macro": f1_score(etiquetas[indices], probabilidades[indices].argmax(1), average="macro")})
    otras = pd.read_csv(completo / "metricas_prueba.csv")
    otras = otras[otras["modelo"] != MODELO]
    pd.concat([otras, pd.DataFrame(filas)], ignore_index=True).to_csv(completo / "metricas_prueba.csv", index=False)

    por_clase = pd.read_csv(completo / "metricas_por_clase_prueba.csv")
    por_clase = por_clase[por_clase["modelo"] != MODELO]
    nuevas_por_clase = pd.DataFrame([{"modelo": MODELO, **fila} for fila in metricas["por_clase"]])
    pd.concat([por_clase, nuevas_por_clase], ignore_index=True).to_csv(completo / "metricas_por_clase_prueba.csv", index=False)

    # 4. Presupuesto y complejidad.
    presupuesto = pd.read_csv(completo / "presupuesto_de_busqueda_y_complejidad.csv")
    fila = presupuesto["modelo"] == MODELO
    segundos_busqueda = float(pd.read_csv(completo / "busqueda_hiperparametros.csv").query("familia == @FAMILIA")["segundos_entrenamiento"].sum())
    presupuesto.loc[fila, "corridas_con_semillas"] = len(semillas_nuevas)
    presupuesto.loc[fila, "segundos_computo"] = segundos_busqueda + float(semillas_nuevas["segundos_entrenamiento"].sum())
    presupuesto.loc[fila, "f1_macro_validacion"] = float(mejor["f1_macro_validacion"])
    presupuesto.loc[fila, "semilla_desplegada"] = float(semilla)
    presupuesto.to_csv(completo / "presupuesto_de_busqueda_y_complejidad.csv", index=False)

    # Verificación: la red elegida para la política de alertas no debe cambiar (la CNN debe seguir con mayor F1 de validación).
    f1_validacion = presupuesto.set_index("modelo")["f1_macro_validacion"]
    mejor_red = f1_validacion[[MODELO, MODELO_CNN]].idxmax()
    assert mejor_red == MODELO_CNN, f"Ahora la red elegida para alertas sería {mejor_red}: hay que regenerar analisis_umbral_alertas.csv."

    # 5. Modelo desplegado.
    for extension in ("pt", "json"):
        shutil.copy2(modelos_nuevos / f"{MODELO}.{extension}", modelos_completo / f"{MODELO}.{extension}")
    with open(modelos_completo / f"{MODELO}.json", encoding="utf-8") as archivo:
        assert json.load(archivo)["semilla"] == semilla, "El modelo copiado no es el de la semilla desplegada."

    print(f"Semilla desplegada de la EfficientNet-B0: {semilla} (F1 macro validación {mejor['f1_macro_validacion']:.3f}, "
          f"prueba {metricas['f1_macro']:.3f}). Red elegida para alertas: {mejor_red} (sin cambios).")
    print(resumen.round(4).T.to_string())
    print("Siguiente paso: python -m modulo2_conduccion.figuras_resultados_imagenes")


if __name__ == "__main__":
    main()
