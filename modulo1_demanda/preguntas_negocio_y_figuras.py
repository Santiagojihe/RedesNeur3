"""Preguntas de negocio y figuras de resultados del módulo 1 (no reentrena: usa resultados y modelos guardados).

  python -m modulo1_demanda.preguntas_negocio_y_figuras --modo completo
  python -m modulo1_demanda.preguntas_negocio_y_figuras --fijar operacion.ocupacion_objetivo=0.75 --columna_planeacion cuantil_0.90

Genera en resultados/modulo1/{figuras,tablas}:
  Q1 plan de flota por corredor y día (30 días) + sensibilidad (±10 % de demanda y parámetros operativos);
  Q2 conductores en turno y en nómina;
  Q3 valor del pronóstico en prueba: pasajeros sin atender y vehículos-día sobrantes (puntual vs. cuantiles,
     mejor red vs. mejor referencia) y decisión según el costo relativo;
  Q4 temporada alta: vehículos y conductores adicionales frente a una semana normal.
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from modulo1_demanda import dimensionamiento_operacion as operacion_flota
from modulo1_demanda.construir_series import RUTA_RESUMEN_CONSTRUCCION, cargar_serie_diaria
from modulo1_demanda.metricas_pronostico import resumir_metricas
from utilidades_comunes.configuracion import agregar_argumentos_de_configuracion, configuracion_desde_argumentos
from utilidades_comunes.rutas_proyecto import DIRECTORIO_CONFIGURACIONES, DIRECTORIO_MODELOS_ENTRENADOS, DIRECTORIO_RESULTADOS, asegurar_directorio

MODELOS_RED = ["red_perceptron_multicapa", "red_secuencial_recurrente"]
NOMBRES_CORTOS = {"ingenuo_estacional": "Ingenuo estacional", "regresion_poisson_rezagos_calendario": "Regresión Poisson",
                  "suavizamiento_exponencial": "Holt-Winters", "red_perceptron_multicapa": "MLP", "red_secuencial_recurrente": "Red recurrente"}
FUENTE = "Fuente: elaboración propia con datos de la Superintendencia de Transporte (datos.gov.co, eh75-8ah6)."


def guardar_figura(figura, nombre: str, directorio) -> None:
    figura.tight_layout()
    figura.savefig(directorio / nombre, dpi=150)
    plt.close(figura)


def elegir_mejores_modelos(presupuesto: pd.DataFrame) -> tuple[str, str]:
    """Selección por MASE de VALIDACIÓN (la prueba no interviene en ninguna elección)."""
    redes = presupuesto[presupuesto["modelo"].isin(MODELOS_RED)]
    referencias = presupuesto[~presupuesto["modelo"].isin(MODELOS_RED) & (presupuesto["modelo"] != "ingenuo_estacional")]
    return redes.loc[redes["mase_validacion"].idxmin(), "modelo"], referencias.loc[referencias["mase_validacion"].idxmin(), "modelo"]


# ----------------------------------------------------------------------------------------------
# Figuras de evaluación
# ----------------------------------------------------------------------------------------------
def figura_pronostico_vs_real(errores: pd.DataFrame, serie: pd.DataFrame, mejor_red: str, mejor_referencia: str, fecha_origen, cuantil_alto: float, nombre, directorio):
    rutas = list(errores["identificador_ruta"].drop_duplicates())
    figura, ejes = plt.subplots(4, 2, figsize=(14, 12))
    columna_cuantil = f"cuantil_{cuantil_alto:.2f}"
    for eje, ruta in zip(ejes.ravel(), rutas):
        historia = serie[(serie["identificador_ruta"] == ruta) & (serie["fecha"] > pd.Timestamp(fecha_origen) - pd.Timedelta(days=28)) &
                         (serie["fecha"] <= pd.Timestamp(fecha_origen) + pd.Timedelta(days=30))]
        # Los días sin reporte o con reporte incompleto (p. ej. dic-2025) no se dibujan como demanda real: se muestra la
        # entrada imputada que recibieron los modelos, para no sugerir una caída de demanda que solo es falta de registro.
        demanda_valida = historia["pasajeros_observados"].where(historia["excluir_de_la_perdida"] == 0)
        historia_previa = historia[historia["fecha"] <= pd.Timestamp(fecha_origen)]
        eje.plot(historia_previa["fecha"], historia_previa["pasajeros_para_entradas"], color="grey", lw=1.0, ls="--", label="entrada del modelo (con imputación)")
        eje.plot(historia["fecha"], demanda_valida, color="black", lw=1.2, label="demanda real (días con reporte válido)")
        for modelo, color in [(mejor_red, "tab:red"), (mejor_referencia, "tab:blue")]:
            tabla = errores[(errores["modelo"] == modelo) & (errores["identificador_ruta"] == ruta) & (errores["fecha_origen"] == fecha_origen)].sort_values("fecha_objetivo")
            eje.plot(tabla["fecha_objetivo"], tabla["pasajeros_pronosticados"], color=color, lw=1.2, label=f"{NOMBRES_CORTOS[modelo]} (puntual)")
            if modelo == mejor_red:
                eje.fill_between(tabla["fecha_objetivo"], tabla["cuantil_0.50"], tabla[columna_cuantil], color=color, alpha=0.2, label=f"banda P50-P{int(cuantil_alto * 100)}")
            else:
                eje.plot(tabla["fecha_objetivo"], tabla[columna_cuantil], color=color, lw=0.8, ls="--", label=f"{NOMBRES_CORTOS[modelo]} P{int(cuantil_alto * 100)}")
        eje.axvline(pd.Timestamp(fecha_origen), color="grey", ls=":")
        eje.set_title(ruta, fontsize=10)
        eje.tick_params(axis="x", labelsize=7, rotation=30)
        eje.grid(alpha=0.3)
    ejes[0, 0].legend(fontsize=7)
    figura.suptitle(f"Pronóstico a 30 días desde el origen {pd.Timestamp(fecha_origen).date()} frente a la demanda real (prueba). "
                    f"Dic-2025 casi no tiene reporte en la fuente: la línea gris es la entrada imputada.\n{FUENTE}", fontsize=10)
    guardar_figura(figura, nombre, directorio)


def figura_error_por_horizonte(errores: pd.DataFrame, denominador_mase: dict, directorio):
    tabla = resumir_metricas(errores, denominador_mase, agrupar_por=["modelo", "horizonte_dias"])
    figura, eje = plt.subplots(figsize=(10, 5))
    for modelo, datos_modelo in tabla.groupby("modelo"):
        eje.plot(datos_modelo["horizonte_dias"], datos_modelo["MASE"], marker="o", ms=3, label=NOMBRES_CORTOS.get(modelo, modelo))
    for limite in (7.5, 14.5):
        eje.axvline(limite, color="grey", ls=":")
    eje.set_xlabel("horizonte (días después del origen)")
    eje.set_ylabel("MASE (prueba, 8 rutas)")
    eje.set_title(f"Error según el horizonte, días 1 a 30.\n{FUENTE}", fontsize=10)
    eje.legend()
    eje.grid(alpha=0.3)
    guardar_figura(figura, "fig_m1_06_error_por_horizonte.png", directorio)


def figura_curvas_aprendizaje(modo: str, directorio):
    figura, ejes = plt.subplots(1, 2, figsize=(13, 4.5))
    for eje, nombre_modelo in zip(ejes, MODELOS_RED):
        with open(DIRECTORIO_MODELOS_ENTRENADOS / "modulo1" / modo / f"{nombre_modelo}.json", encoding="utf-8") as archivo:
            metadatos = json.load(archivo)
        epocas = np.arange(1, len(metadatos["historial_perdida_entrenamiento"]) + 1)
        eje.plot(epocas, metadatos["historial_perdida_entrenamiento"], label="entrenamiento")
        eje.plot(epocas, metadatos["historial_perdida_validacion"], label="validación")
        eje.axvline(metadatos["mejor_epoca"], color="red", ls="--", label=f"parada temprana: mejor época {metadatos['mejor_epoca']}")
        eje.set_title(f"{NOMBRES_CORTOS[nombre_modelo]} (semilla {metadatos['semilla']})", fontsize=10)
        eje.set_xlabel("época")
        eje.set_ylabel("pérdida Poisson + pinball")
        eje.legend(fontsize=8)
        eje.grid(alpha=0.3)
    figura.suptitle("Curvas de aprendizaje de las redes finales (módulo 1). Fuente: elaboración propia.", fontsize=10)
    guardar_figura(figura, "fig_m1_08_curvas_aprendizaje.png", directorio)


def figura_busqueda(busqueda: pd.DataFrame, presupuesto: pd.DataFrame, directorio):
    if busqueda.empty:
        return
    figura, ejes = plt.subplots(1, 2, figsize=(13, 4.5))
    for familia, datos_familia in busqueda.groupby("familia"):
        ordenados = datos_familia.sort_values("mase_validacion").reset_index(drop=True)
        ejes[0].plot(np.arange(1, len(ordenados) + 1), ordenados["mase_validacion"], marker="o", label=familia)
        ejes[1].scatter(datos_familia["hp_tasa_aprendizaje"], datos_familia["mase_validacion"], label=familia)
    for _, fila in presupuesto[~presupuesto["modelo"].isin(MODELOS_RED)].iterrows():
        ejes[0].axhline(fila["mase_validacion"], ls=":", color="grey")
        ejes[0].text(len(busqueda) / 2, fila["mase_validacion"], NOMBRES_CORTOS.get(fila["modelo"], fila["modelo"]), fontsize=7)
    ejes[0].set_xlabel("configuración (ordenada por desempeño)")
    ejes[0].set_ylabel("MASE de validación")
    ejes[1].set_xscale("log")
    ejes[1].set_xlabel("tasa de aprendizaje")
    ejes[1].set_ylabel("MASE de validación")
    for eje in ejes:
        eje.legend(fontsize=8)
        eje.grid(alpha=0.3)
    figura.suptitle("Búsqueda aleatoria de hiperparámetros: desempeño en validación. Fuente: elaboración propia.", fontsize=10)
    guardar_figura(figura, "fig_m1_09_busqueda_hiperparametros.png", directorio)


def figura_semillas(semillas: pd.DataFrame, metricas_agregadas: pd.DataFrame, directorio):
    if semillas.empty:
        return
    figura, eje = plt.subplots(figsize=(8, 5))
    familias = list(semillas["familia"].drop_duplicates())
    eje.boxplot([semillas.loc[semillas["familia"] == familia, "prueba_MASE"] for familia in familias], showmeans=True)
    eje.set_xticks(range(1, len(familias) + 1), [NOMBRES_CORTOS[{"mlp": "red_perceptron_multicapa", "secuencial": "red_secuencial_recurrente"}[f]] + f"\n({(semillas['familia'] == f).sum()} semillas)" for f in familias])
    estilos = iter(["--", "-.", ":"])
    for _, fila in metricas_agregadas[~metricas_agregadas["modelo"].isin(MODELOS_RED)].iterrows():
        eje.axhline(fila["MASE"], ls=next(estilos, ":"), color="grey", label=f"{NOMBRES_CORTOS.get(fila['modelo'], fila['modelo'])}: {fila['MASE']:.3f}")
    eje.set_ylabel("MASE en prueba")
    eje.set_title("Variabilidad entre semillas de las redes frente a los modelos de referencia (deterministas).\nFuente: elaboración propia.", fontsize=10)
    eje.legend(fontsize=8)
    eje.grid(alpha=0.3)
    guardar_figura(figura, "fig_m1_10_comparacion_semillas.png", directorio)


def figura_arquitecturas(modo: str, directorio):
    figura, ejes = plt.subplots(1, 2, figsize=(15, 7))
    for eje, nombre_modelo in zip(ejes, MODELOS_RED):
        with open(DIRECTORIO_MODELOS_ENTRENADOS / "modulo1" / modo / f"{nombre_modelo}.json", encoding="utf-8") as archivo:
            metadatos = json.load(archivo)
        hp = metadatos["hiperparametros"]
        longitud, horizonte, numero_cuantiles, numero_rutas = hp["longitud_ventana_rezagos_dias"], metadatos["horizonte"], len(metadatos["cuantiles"]), len(metadatos["rutas"])
        if metadatos["familia"] == "mlp":
            dimension_entrada = 2 * longitud + 13 * horizonte + numero_rutas
            bloques = [f"Entrada ({dimension_entrada})\nlog(1+y/escala) x {longitud} + imputado x {longitud}\n+ calendario futuro 13 x {horizonte} + ruta one-hot ({numero_rutas})"]
            dimension_anterior = dimension_entrada
            for unidades in hp["capas_ocultas"]:
                bloques.append(f"Densa {dimension_anterior}→{unidades} + {hp['funcion_activacion']} + Dropout({hp['tasa_dropout']:.2f})\n{dimension_anterior * unidades + unidades:,} parámetros")
                dimension_anterior = unidades
            bloques.append(f"Densa {dimension_anterior}→{horizonte}x{1 + numero_cuantiles}\n{dimension_anterior * horizonte * (1 + numero_cuantiles) + horizonte * (1 + numero_cuantiles):,} parámetros")
        else:
            celda, unidades = hp["tipo_celda_recurrente"].upper(), hp["unidades_ocultas_recurrentes"]
            bloques = [f"Secuencia de entrada ({longitud} pasos x 15)\n[log(1+y/escala), imputado, calendario 13]",
                       f"{celda} x {hp['numero_capas_recurrentes']} capa(s), {unidades} unidades\n→ estado final h_T ({unidades})",
                       f"Para cada día h=1..{horizonte}: [h_T, calendario_h (13), h/H, ruta ({numero_rutas})]\n= {unidades + 14 + numero_rutas} entradas (cabeza compartida)"]
            dimension_anterior = unidades + 14 + numero_rutas
            for capa in hp["capas_ocultas_cabeza"]:
                bloques.append(f"Densa {dimension_anterior}→{capa} + {hp['funcion_activacion']} + Dropout({hp['tasa_dropout']:.2f})")
                dimension_anterior = capa
            bloques.append(f"Densa {dimension_anterior}→{1 + numero_cuantiles} por día")
        bloques.append(f"Salida por día: log-tasa η (Poisson: λ = escala·e^η)\n+ {numero_cuantiles} cuantiles crecientes {metadatos['cuantiles']} (softplus acumulado)")
        for indice, texto in enumerate(bloques):
            y = 1 - (indice + 0.5) / len(bloques)
            eje.text(0.5, y, texto, ha="center", va="center", fontsize=8.5, bbox=dict(boxstyle="round", fc="#e8f0fb", ec="#3b6ea8"))
            if indice < len(bloques) - 1:
                eje.annotate("", xy=(0.5, y - 0.5 / len(bloques) + 0.035), xytext=(0.5, y - 0.035), xycoords="axes fraction", arrowprops=dict(arrowstyle="->"))
        eje.set_title(f"{NOMBRES_CORTOS[nombre_modelo]}: {metadatos['numero_parametros_entrenables']:,} parámetros entrenables", fontsize=11)
        eje.axis("off")
    figura.suptitle("Arquitecturas finales del módulo 1. Fuente: elaboración propia.", fontsize=10)
    guardar_figura(figura, "fig_m1_07_arquitecturas_redes.png", directorio)


# ----------------------------------------------------------------------------------------------
# Preguntas de negocio
# ----------------------------------------------------------------------------------------------
def pregunta_valor_del_pronostico(errores, mejor_red, mejor_referencia, configuracion, clases, directorio_tablas, directorio_figuras):
    costos = configuracion["operacion"]["costos"]
    filas = []
    for modelo in [mejor_red, mejor_referencia]:
        errores_modelo = errores[errores["modelo"] == modelo]
        for columna in ["pasajeros_pronosticados"] + [c for c in errores_modelo.columns if c.startswith("cuantil_")]:
            evaluacion = operacion_flota.evaluar_plan_contra_demanda_real(errores_modelo, columna, configuracion, clases)
            filas.append({"modelo": modelo, "base_de_planeacion": "puntual (media)" if columna == "pasajeros_pronosticados" else columna.replace("cuantil_", "P").replace("0.", ""),
                          "columna": columna, "pasajeros_sin_atender": evaluacion["pasajeros_sin_atender"].sum(),
                          "porcentaje_pasajeros_sin_atender": 100 * evaluacion["pasajeros_sin_atender"].sum() / evaluacion["pasajeros_reales"].sum(),
                          "vehiculos_dia_sobrantes": evaluacion["vehiculos_dia_sobrantes"].sum(),
                          "vehiculos_dia_faltantes": evaluacion["vehiculos_dia_faltantes"].sum(),
                          "vehiculos_dia_planificados": evaluacion["vehiculos_dia_planificados"].sum(),
                          "costo_total_cop": operacion_flota.costo_operativo(evaluacion["pasajeros_sin_atender"].sum(), evaluacion["vehiculos_dia_sobrantes"].sum(),
                                                                            costos["margen_perdido_por_pasajero_no_atendido"], costos["costo_vehiculo_dia_ocioso"])})
    tabla = pd.DataFrame(filas)
    tabla.to_csv(directorio_tablas / "tabla_m1_valor_del_pronostico_prueba.csv", index=False)

    # Decisión según el costo relativo: se varía el costo por pasajero no atendido con el costo del vehículo fijo.
    costos_por_pasajero = np.geomspace(2_000, 400_000, 60)
    figura, eje = plt.subplots(figsize=(10, 5))
    mejores = []
    for _, fila in tabla.iterrows():
        costo = fila["pasajeros_sin_atender"] * costos_por_pasajero + fila["vehiculos_dia_sobrantes"] * costos["costo_vehiculo_dia_ocioso"]
        eje.plot(costos_por_pasajero / costos["costo_vehiculo_dia_ocioso"], costo / 1e6, lw=1, label=f"{NOMBRES_CORTOS[fila['modelo']]} - {fila['base_de_planeacion']}",
                 ls="-" if fila["modelo"] == mejor_red else "--")
    for costo_pasajero in costos_por_pasajero:
        costo_opciones = tabla["pasajeros_sin_atender"] * costo_pasajero + tabla["vehiculos_dia_sobrantes"] * costos["costo_vehiculo_dia_ocioso"]
        indice = costo_opciones.idxmin()
        mejores.append({"razon_costo_pasajero_sobre_vehiculo_dia": costo_pasajero / costos["costo_vehiculo_dia_ocioso"], "costo_por_pasajero_no_atendido": costo_pasajero,
                        "mejor_modelo": tabla.loc[indice, "modelo"], "mejor_base_de_planeacion": tabla.loc[indice, "base_de_planeacion"]})
    pd.DataFrame(mejores).to_csv(directorio_tablas / "tabla_m1_decision_segun_costo_relativo.csv", index=False)
    eje.axvline(costos["margen_perdido_por_pasajero_no_atendido"] / costos["costo_vehiculo_dia_ocioso"], color="black", ls=":", label="costos supuestos en la configuración")
    eje.set_xscale("log")
    eje.set_yscale("log")
    eje.set_xlabel("costo de un pasajero no atendido / costo de un vehículo-día ocioso")
    eje.set_ylabel("costo total en prueba (millones COP)")
    eje.set_title(f"Costo operativo en prueba según la base de planeación y el costo relativo de quedarse corto.\n{FUENTE}", fontsize=10)
    eje.legend(fontsize=7, ncol=2)
    eje.grid(alpha=0.3, which="both")
    guardar_figura(figura, "fig_m1_13_costo_segun_costo_relativo.png", directorio_figuras)
    return tabla


def pregunta_temporada_alta(pronostico_futuro, errores, mejor_red, configuracion, clases, calendario_por_fecha, columna_planeacion, directorio_tablas):
    """Compara días de temporada alta contra días normales: (a) en el pronóstico futuro (Semana Santa 2026) y
    (b) con la demanda REAL del periodo de prueba (regreso de vacaciones de enero 2026 vs. semanas normales de febrero)."""
    operacion = configuracion["operacion"]
    filas = []
    plan_futuro = operacion_flota.plan_operativo_desde_pronostico(pronostico_futuro[pronostico_futuro["modelo"] == mejor_red], columna_planeacion, configuracion, clases)
    plan_futuro = plan_futuro.merge(calendario_por_fecha, left_on="fecha_objetivo", right_on="fecha")
    banderas = ["es_festivo", "es_puente_festivo", "es_vispera_de_puente", "es_semana_santa", "es_temporada_fin_de_anio", "es_vacacion_escolar", "es_regreso_de_vacaciones_enero"]
    plan_futuro["tipo_dia"] = np.where(plan_futuro["es_semana_santa"] == 1, "Semana Santa 2026 (pronóstico)",
                                       np.where(plan_futuro[banderas].sum(axis=1) == 0, "días normales (pronóstico)", "otros"))
    reales = errores[(errores["modelo"] == mejor_red)].drop_duplicates(["identificador_ruta", "fecha_objetivo"])
    plan_real = operacion_flota.plan_operativo_desde_pronostico(reales, "pasajeros_reales", configuracion, clases).merge(calendario_por_fecha, left_on="fecha_objetivo", right_on="fecha")
    plan_real["tipo_dia"] = np.where(plan_real["es_regreso_de_vacaciones_enero"] == 1, "regreso de vacaciones ene-2026 (real)",
                                     np.where((plan_real[banderas].sum(axis=1) == 0) & (plan_real["fecha_objetivo"].dt.month == 2), "días normales de febrero (real)", "otros"))
    for plan in [plan_futuro, plan_real]:
        for (corredor, tipo_dia), datos in plan.groupby(["corredor", "tipo_dia"]):
            if tipo_dia == "otros":
                continue
            filas.append({"corredor": corredor, "tipo_dia": tipo_dia, "dias": len(datos),
                          "flota_media_por_dia": datos["flota_requerida_con_reserva"].mean(), "flota_maxima_por_dia": datos["flota_requerida_con_reserva"].max(),
                          "conductores_en_turno_medio": datos["conductores_en_turno"].mean(), "conductores_en_turno_maximo": datos["conductores_en_turno"].max(),
                          "conductores_nomina_equivalente": operacion_flota.conductores_en_nomina(datos["horas_conduccion"].to_numpy(), operacion)})
    tabla = pd.DataFrame(filas)
    tabla.to_csv(directorio_tablas / "tabla_m1_temporada_alta.csv", index=False)
    return tabla


def main() -> None:
    analizador = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    agregar_argumentos_de_configuracion(analizador, DIRECTORIO_CONFIGURACIONES / "modulo1_demanda.yaml")
    analizador.add_argument("--modo", choices=["completo", "demostracion"], default="completo")
    analizador.add_argument("--columna_planeacion", default=None, help="Columna para planear: pasajeros_pronosticados o cuantil_0.90 (por defecto, el cuantil alto principal).")
    argumentos = analizador.parse_args()
    configuracion = configuracion_desde_argumentos(argumentos)
    columna_planeacion = argumentos.columna_planeacion or f"cuantil_{configuracion['cuantil_alto_principal']:.2f}"
    directorio_resultados = DIRECTORIO_RESULTADOS / "modulo1" / argumentos.modo
    # En modo demostración las salidas van a una subcarpeta para no sobrescribir las del modo completo.
    subcarpeta_modo = "" if argumentos.modo == "completo" else argumentos.modo
    directorio_figuras = asegurar_directorio(DIRECTORIO_RESULTADOS / "modulo1" / "figuras" / subcarpeta_modo)
    directorio_tablas = asegurar_directorio(DIRECTORIO_RESULTADOS / "modulo1" / "tablas" / subcarpeta_modo)

    errores = pd.read_parquet(directorio_resultados / "errores_por_dia_prueba.parquet")
    pronostico_futuro = pd.read_parquet(directorio_resultados / "pronostico_proximos_30_dias.parquet")
    presupuesto = pd.read_csv(directorio_resultados / "presupuesto_de_busqueda_y_complejidad.csv")
    metricas_agregadas = pd.read_csv(directorio_resultados / "metricas_agregadas_prueba.csv")
    semillas = pd.read_csv(directorio_resultados / "metricas_por_semilla.csv")
    busqueda = pd.read_csv(directorio_resultados / "busqueda_hiperparametros.csv") if (directorio_resultados / "busqueda_hiperparametros.csv").stat().st_size > 2 else pd.DataFrame()
    with open(directorio_resultados / "denominador_mase_por_ruta.json", encoding="utf-8") as archivo:
        denominador_mase = json.load(archivo)
    with open(RUTA_RESUMEN_CONSTRUCCION, encoding="utf-8") as archivo:
        resumen_construccion = json.load(archivo)
    serie = cargar_serie_diaria()
    calendario_por_fecha = serie.drop_duplicates("fecha")[["fecha", "es_festivo", "es_puente_festivo", "es_vispera_de_puente", "es_semana_santa",
                                                            "es_temporada_fin_de_anio", "es_vacacion_escolar", "es_regreso_de_vacaciones_enero"]]
    from modulo1_demanda.calendario_colombia import construir_calendario_colombia
    calendario_completo = construir_calendario_colombia()[calendario_por_fecha.columns]
    calendario_por_fecha = calendario_completo

    mejor_red, mejor_referencia = elegir_mejores_modelos(presupuesto)
    clases = operacion_flota.clase_vehiculo_dominante_por_corredor(resumen_construccion, configuracion)
    print(f"Mejor red (validación): {mejor_red}; mejor referencia (validación): {mejor_referencia}; clases por corredor: {clases}")

    # Tablas de evaluación para el reporte
    metricas_agregadas.to_csv(directorio_tablas / "tabla_m1_metricas_agregadas_prueba.csv", index=False)
    pd.read_csv(directorio_resultados / "metricas_por_ruta_prueba.csv").to_csv(directorio_tablas / "tabla_m1_metricas_por_ruta_prueba.csv", index=False)
    pd.read_csv(directorio_resultados / "metricas_por_banda_horizonte_prueba.csv").to_csv(directorio_tablas / "tabla_m1_metricas_por_banda_horizonte.csv", index=False)
    presupuesto.to_csv(directorio_tablas / "tabla_m1_presupuesto_y_complejidad.csv", index=False)
    if (directorio_resultados / "resumen_semillas.csv").exists():
        pd.read_csv(directorio_resultados / "resumen_semillas.csv").to_csv(directorio_tablas / "tabla_m1_resumen_semillas.csv", index=False)

    # Figuras de evaluación
    origenes = sorted(errores["fecha_origen"].unique())
    figura_pronostico_vs_real(errores, serie, mejor_red, mejor_referencia, origenes[0], configuracion["cuantil_alto_principal"], "fig_m1_04_pronostico_vs_real_enero.png", directorio_figuras)
    figura_pronostico_vs_real(errores, serie, mejor_red, mejor_referencia, origenes[-1], configuracion["cuantil_alto_principal"], "fig_m1_05_pronostico_vs_real_marzo.png", directorio_figuras)
    figura_error_por_horizonte(errores, denominador_mase, directorio_figuras)
    figura_arquitecturas(argumentos.modo, directorio_figuras)
    figura_curvas_aprendizaje(argumentos.modo, directorio_figuras)
    figura_busqueda(busqueda, presupuesto, directorio_figuras)
    figura_semillas(semillas, metricas_agregadas, directorio_figuras)

    # Q1-Q2: plan de los próximos 30 días
    pronostico_red = pronostico_futuro[pronostico_futuro["modelo"] == mejor_red]
    planes = []
    for columna in ["pasajeros_pronosticados", columna_planeacion]:
        plan = operacion_flota.plan_operativo_desde_pronostico(pronostico_red, columna, configuracion, clases)
        plan.insert(0, "base_de_planeacion", columna)
        planes.append(plan)
    plan_30_dias = pd.concat(planes, ignore_index=True)
    plan_30_dias.to_csv(directorio_tablas / "tabla_m1_plan_flota_conductores_30_dias.csv", index=False)
    resumen_nomina = [{"corredor": corredor, "base_de_planeacion": base, "flota_maxima": datos["flota_requerida_con_reserva"].max(),
                       "flota_media": datos["flota_requerida_con_reserva"].mean(), "conductores_en_turno_maximo": datos["conductores_en_turno"].max(),
                       "conductores_en_nomina": operacion_flota.conductores_en_nomina(datos["horas_conduccion"].to_numpy(), configuracion["operacion"])}
                      for (corredor, base), datos in plan_30_dias.groupby(["corredor", "base_de_planeacion"])]
    pd.DataFrame(resumen_nomina).to_csv(directorio_tablas / "tabla_m1_resumen_flota_y_nomina_30_dias.csv", index=False)

    figura, ejes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    for eje, (corredor, datos) in zip(ejes.ravel(), plan_30_dias.groupby("corredor")):
        for base, estilo in [("pasajeros_pronosticados", "--"), (columna_planeacion, "-")]:
            datos_base = datos[datos["base_de_planeacion"] == base]
            eje.step(datos_base["fecha_objetivo"], datos_base["flota_requerida_con_reserva"], where="mid", ls=estilo, color="tab:blue", label=f"vehículos ({base})")
            eje.step(datos_base["fecha_objetivo"], datos_base["conductores_en_turno"], where="mid", ls=estilo, color="tab:green", label=f"conductores en turno ({base})")
        eje.set_title(f"{corredor} ({datos['clase_vehiculo'].iloc[0]})", fontsize=10)
        eje.tick_params(axis="x", rotation=30, labelsize=7)
        eje.grid(alpha=0.3)
    ejes[0, 0].legend(fontsize=7)
    figura.suptitle(f"Flota (con reserva) y conductores requeridos por día, próximos 30 días ({NOMBRES_CORTOS[mejor_red]}).\n{FUENTE}", fontsize=10)
    guardar_figura(figura, "fig_m1_11_flota_y_conductores_30_dias.png", directorio_figuras)

    sensibilidad = operacion_flota.sensibilidad_de_flota(pronostico_red, columna_planeacion, configuracion, clases)
    sensibilidad.to_csv(directorio_tablas / "tabla_m1_sensibilidad_flota.csv", index=False)
    figura, eje = plt.subplots(figsize=(9, 5))
    for parametro, datos in sensibilidad.groupby("parametro"):
        eje.plot(100 * datos["variacion_relativa"], 100 * datos["cambio_relativo_flota"], marker="o", label=parametro)
    eje.axhline(0, color="black", lw=0.6)
    eje.set_xlabel("variación relativa del insumo (%)")
    eje.set_ylabel("cambio en vehículos-día requeridos (%)")
    eje.set_title(f"Sensibilidad de la flota requerida (30 días, 4 corredores) a la demanda y a los parámetros operativos.\n{FUENTE}", fontsize=10)
    eje.legend()
    eje.grid(alpha=0.3)
    guardar_figura(figura, "fig_m1_12_sensibilidad_flota.png", directorio_figuras)

    # Q3 y Q4
    tabla_valor = pregunta_valor_del_pronostico(errores, mejor_red, mejor_referencia, configuracion, clases, directorio_tablas, directorio_figuras)
    tabla_temporada = pregunta_temporada_alta(pronostico_futuro, errores, mejor_red, configuracion, clases, calendario_por_fecha, columna_planeacion, directorio_tablas)
    print(tabla_valor.round(1).to_string(index=False))
    print(tabla_temporada.round(1).to_string(index=False))
    print(pd.DataFrame(resumen_nomina).round(1).to_string(index=False))
    print(sensibilidad[sensibilidad["variacion_relativa"].abs() == 0.1].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
