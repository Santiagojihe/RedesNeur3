"""Semillas independientes de la EfficientNet-B0 (ajuste fino) con su mejor configuración ya encontrada.

  python -m modulo2_conduccion.semillas_transferencia
  python -m modulo2_conduccion.semillas_transferencia --numero_semillas 2      # prueba rápida

No repite la búsqueda ni toca la CNN ni nada de resultados/modulo2/completo/ ni de modelos_entrenados/modulo2/completo/.
Lee la mejor configuración de modelos_entrenados/modulo2/completo/red_transferencia_efficientnet_b0.json y entrena las
semillas 1000, 1001, ..., con la misma partición y el mismo preprocesamiento del experimento principal.
Es reanudable: si se interrumpe, al relanzar continúa desde la última semilla terminada.

Salidas (carpeta aparte): resultados/modulo2/semillas_transferencia/
  metricas_por_semilla_transferencia.csv  (mismo formato que metricas_por_semilla.csv)
  resumen_semillas_transferencia.csv      (media, desviación, mínimo y máximo)
  puntos_de_control/                      (probabilidades de prueba por semilla)
y el modelo de la mejor semilla (por F1 macro de VALIDACIÓN) en modelos_entrenados/modulo2/semillas_transferencia/.
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from modulo2_conduccion.ejecutar_experimento import ejecutar_semillas, preparar_datos
from utilidades_comunes.configuracion import agregar_argumentos_de_configuracion, configuracion_desde_argumentos
from utilidades_comunes.rutas_proyecto import DIRECTORIO_CONFIGURACIONES, DIRECTORIO_MODELOS_ENTRENADOS, DIRECTORIO_RESULTADOS, asegurar_directorio

FAMILIA = "transferencia"


def main() -> None:
    analizador = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    agregar_argumentos_de_configuracion(analizador, DIRECTORIO_CONFIGURACIONES / "modulo2_conduccion.yaml")
    analizador.add_argument("--numero_semillas", type=int, default=None, help="Por defecto, corridas_independientes.numero_semillas del YAML (30).")
    analizador.add_argument("--modelo_con_mejor_configuracion", default=str(
        DIRECTORIO_MODELOS_ENTRENADOS / "modulo2" / "completo" / "red_transferencia_efficientnet_b0.json"),
        help="JSON del modelo guardado por la búsqueda; de ahí se toman los hiperparámetros.")
    argumentos = analizador.parse_args()
    configuracion = configuracion_desde_argumentos(argumentos)
    numero_semillas = argumentos.numero_semillas or configuracion["corridas_independientes"]["numero_semillas"]

    with open(argumentos.modelo_con_mejor_configuracion, encoding="utf-8") as archivo:
        metadatos = json.load(archivo)
    assert metadatos["familia"] == FAMILIA, "El JSON indicado no es de la familia transferencia."
    hiperparametros = metadatos["hiperparametros"]
    print(f"Configuración tomada de la búsqueda (semilla {metadatos['semilla']}): {json.dumps(hiperparametros, ensure_ascii=False)}")

    directorio_resultados = asegurar_directorio(DIRECTORIO_RESULTADOS / "modulo2" / "semillas_transferencia")
    directorio_modelos = asegurar_directorio(DIRECTORIO_MODELOS_ENTRENADOS / "modulo2" / "semillas_transferencia")
    directorio_puntos = asegurar_directorio(directorio_resultados / "puntos_de_control")

    inicio = time.perf_counter()
    datos = preparar_datos(configuracion)
    registros, mejor = ejecutar_semillas(datos, configuracion, FAMILIA, hiperparametros, numero_semillas, directorio_puntos, directorio_modelos)

    tabla = pd.DataFrame([{clave: valor for clave, valor in registro.items() if clave not in ("hiperparametros_json", "numero_parametros_entrenables")}
                          for registro in registros])
    tabla.to_csv(directorio_resultados / "metricas_por_semilla_transferencia.csv", index=False)
    resumen = tabla.groupby("familia")[["prueba_exactitud", "prueba_f1_macro", "f1_macro_validacion"]].agg(["mean", "std", "min", "max"])
    resumen.columns = [f"{metrica}__{estadistico}" for metrica, estadistico in resumen.columns]
    resumen.reset_index().to_csv(directorio_resultados / "resumen_semillas_transferencia.csv", index=False)

    print(resumen.round(4).T.to_string())
    print(f"Semilla con mejor F1 macro de validación: {mejor['semilla']} ({mejor['f1_macro_validacion']:.3f}). "
          f"Tiempo total: {time.perf_counter() - inicio:.0f} s. Resultados en {directorio_resultados}")


if __name__ == "__main__":
    main()
