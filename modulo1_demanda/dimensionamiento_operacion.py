"""Dimensionamiento de flota y conductores a partir del pronóstico de demanda (preguntas de negocio del módulo 1).

Para un corredor con sentidos A→B y B→A, en el día d:
  capacidad efectiva por despacho      K = sillas(clase) · ocupación_objetivo
  despachos requeridos por sentido     D_s(d) = ⌈ demanda_s(d) / K ⌉
  tiempo de ciclo (ida y vuelta)       T_c = 2 · (duración_un_sentido + tiempo_en_terminal)
  vueltas posibles por vehículo-día    V = horas_operación / T_c        (puede ser < 1 en rutas largas)
  vehículos en servicio                F(d) = ⌈ max(D_AB(d), D_BA(d)) / V ⌉
      (cada vuelta produce un despacho en cada sentido; el sentido con más despachos es el que obliga.
       El excedente del otro sentido viaja con baja ocupación o vacío)
  flota requerida                      F_total(d) = ⌈ F(d) · (1 + fracción_reserva) ⌉
  horas de conducción                  H(d) = Σ_s D_s(d) · duración_un_sentido · c,  c = 2 si duración > 8 h (Res. 315/2013 art. 6)
  conductores en turno                 C(d) = ⌈ H(d) / (fracción_en_conducción · jornada_diaria) ⌉,
                                       jornada_diaria = jornada_semanal / días_laborables (42 h / 6 = 7 h)
  conductores en nómina                C_nómina = ⌈ max_semana Σ_d∈semana H(d) / fracción_en_conducción / jornada_semanal / (1 - ausentismo) ⌉

Evaluación del valor del pronóstico (periodo de prueba): con la demanda real y_s(d),
  pasajeros sin atender     = Σ max(0, y_s(d) - D_s^plan(d) · sillas)       (capacidad física, no la ocupación objetivo)
  vehículos-día sobrantes   = Σ max(0, F^plan(d) - F^necesaria(d)),  F^necesaria con la demanda real.
El cuantil que minimiza el costo esperado de quedarse corto (c_u) frente a sobrar (c_o) es τ* = c_u / (c_u + c_o)
(problema del vendedor de periódicos, Arrow et al., 1951).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def clase_vehiculo_dominante_por_corredor(resumen_construccion: dict, configuracion: dict) -> dict[str, str]:
    """'auto' -> clase con más despachos en ORIGEN del corredor (ambos sentidos)."""
    clases_elegidas = {}
    rutas_por_corredor = {}
    for ruta in configuracion["datos"]["rutas_analizadas"]:
        rutas_por_corredor.setdefault(ruta["corredor"], []).append(ruta["identificador_ruta"])
    for corredor, clase_configurada in configuracion["operacion"]["clase_vehiculo_por_corredor"].items():
        if clase_configurada != "auto":
            clases_elegidas[corredor] = clase_configurada
            continue
        despachos_por_clase = {}
        for identificador_ruta in rutas_por_corredor[corredor]:
            for fila in resumen_construccion["rutas"][identificador_ruta]["despachos_por_clase_vehiculo"]:
                despachos_por_clase[fila["clase_vehiculo"]] = despachos_por_clase.get(fila["clase_vehiculo"], 0) + fila["despachos"]
        clases_elegidas[corredor] = max(despachos_por_clase, key=despachos_por_clase.get)
    return clases_elegidas


def parametros_de_corredor(corredor: str, operacion: dict, clase_vehiculo: str) -> dict:
    duracion = operacion["duracion_viaje_un_sentido_horas"][corredor]
    tiempo_ciclo = 2 * (duracion + operacion["tiempo_en_terminal_por_llegada_horas"])
    conductores_por_despacho = 2 if duracion > operacion["conductores"]["umbral_horas_recorrido_segundo_conductor"] else 1
    return {
        "clase_vehiculo": clase_vehiculo,
        "sillas_por_vehiculo": operacion["capacidad_sillas_por_clase_vehiculo"][clase_vehiculo],
        "capacidad_efectiva_por_despacho": operacion["capacidad_sillas_por_clase_vehiculo"][clase_vehiculo] * operacion["ocupacion_objetivo"],
        "duracion_un_sentido_horas": duracion,
        "tiempo_ciclo_horas": tiempo_ciclo,
        "vueltas_posibles_por_vehiculo_dia": operacion["horas_operacion_vehiculo_por_dia"] / tiempo_ciclo,
        "conductores_por_despacho": conductores_por_despacho,
    }


def dimensionar_corredor(demanda_sentido_ida: np.ndarray, demanda_sentido_regreso: np.ndarray, parametros: dict, operacion: dict) -> pd.DataFrame:
    despachos_ida = np.ceil(np.maximum(demanda_sentido_ida, 0) / parametros["capacidad_efectiva_por_despacho"])
    despachos_regreso = np.ceil(np.maximum(demanda_sentido_regreso, 0) / parametros["capacidad_efectiva_por_despacho"])
    vehiculos_en_servicio = np.ceil(np.maximum(despachos_ida, despachos_regreso) / parametros["vueltas_posibles_por_vehiculo_dia"])
    flota_requerida = np.ceil(vehiculos_en_servicio * (1 + operacion["fraccion_flota_de_reserva"]))
    horas_conduccion = (despachos_ida + despachos_regreso) * parametros["duracion_un_sentido_horas"] * parametros["conductores_por_despacho"]
    parametros_conductores = operacion["conductores"]
    jornada_diaria = parametros_conductores["jornada_maxima_semanal_horas"] / parametros_conductores["dias_laborables_por_semana"]
    conductores_en_turno = np.ceil(horas_conduccion / (parametros_conductores["fraccion_jornada_en_conduccion"] * jornada_diaria))
    return pd.DataFrame({
        "despachos_sentido_ida": despachos_ida, "despachos_sentido_regreso": despachos_regreso,
        "vehiculos_en_servicio": vehiculos_en_servicio, "flota_requerida_con_reserva": flota_requerida,
        "horas_conduccion": horas_conduccion, "conductores_en_turno": conductores_en_turno,
    })


def conductores_en_nomina(horas_conduccion_diarias: np.ndarray, operacion: dict) -> int:
    """Personal contratado = máx(cota semanal, cota del día pico) / (1 - ausentismo).

    Cota semanal: horas de la semana pico / (fracción de conducción · jornada semanal).
    Cota del día pico: conductores en turno del día de mayor demanda; aunque los descansos se programen en los días
    de baja demanda, ese día deben estar todos los turnos cubiertos a la vez. Sin esta cota la nómina podría quedar
    por debajo de los conductores que se necesitan simultáneamente.
    """
    parametros = operacion["conductores"]
    horas = np.asarray(horas_conduccion_diarias, dtype=float)
    numero_semanas = int(np.ceil(len(horas) / 7))
    horas_semana_pico = max(horas[7 * semana: 7 * semana + 7].sum() * 7 / len(horas[7 * semana: 7 * semana + 7]) for semana in range(numero_semanas))
    conductores_cota_semanal = horas_semana_pico / (parametros["fraccion_jornada_en_conduccion"] * parametros["jornada_maxima_semanal_horas"])
    jornada_diaria = parametros["jornada_maxima_semanal_horas"] / parametros["dias_laborables_por_semana"]
    conductores_cota_dia_pico = np.ceil(horas.max() / (parametros["fraccion_jornada_en_conduccion"] * jornada_diaria))
    return int(np.ceil(max(conductores_cota_semanal, conductores_cota_dia_pico) / (1 - parametros["tasa_ausentismo"])))


def plan_operativo_desde_pronostico(tabla_pronostico: pd.DataFrame, columna_demanda: str, configuracion: dict, clases_por_corredor: dict) -> pd.DataFrame:
    """tabla_pronostico: columnas identificador_ruta, fecha_objetivo y la columna de demanda (puntual o cuantil)."""
    operacion = configuracion["operacion"]
    rutas_por_corredor = {}
    for ruta in configuracion["datos"]["rutas_analizadas"]:
        rutas_por_corredor.setdefault(ruta["corredor"], []).append(ruta["identificador_ruta"])
    tablas = []
    for corredor, (ruta_ida, ruta_regreso) in rutas_por_corredor.items():
        parametros = parametros_de_corredor(corredor, operacion, clases_por_corredor[corredor])
        demanda_ida = tabla_pronostico[tabla_pronostico["identificador_ruta"] == ruta_ida].set_index("fecha_objetivo")[columna_demanda]
        demanda_regreso = tabla_pronostico[tabla_pronostico["identificador_ruta"] == ruta_regreso].set_index("fecha_objetivo")[columna_demanda]
        fechas = demanda_ida.index.intersection(demanda_regreso.index).sort_values()
        plan = dimensionar_corredor(demanda_ida.loc[fechas].to_numpy(), demanda_regreso.loc[fechas].to_numpy(), parametros, operacion)
        plan.insert(0, "fecha_objetivo", fechas)
        plan.insert(0, "corredor", corredor)
        plan["demanda_sentido_ida"] = demanda_ida.loc[fechas].to_numpy()
        plan["demanda_sentido_regreso"] = demanda_regreso.loc[fechas].to_numpy()
        plan["clase_vehiculo"] = parametros["clase_vehiculo"]
        plan["vueltas_posibles_por_vehiculo_dia"] = parametros["vueltas_posibles_por_vehiculo_dia"]
        tablas.append(plan)
    return pd.concat(tablas, ignore_index=True)


def evaluar_plan_contra_demanda_real(tabla_errores_modelo: pd.DataFrame, columna_plan: str, configuracion: dict, clases_por_corredor: dict) -> dict:
    """Pasajeros sin atender y vehículos-día sobrantes en prueba, para cada origen rodante y ventana de 30 días."""
    operacion = configuracion["operacion"]
    resultados = []
    for fecha_origen, tabla_origen in tabla_errores_modelo.groupby("fecha_origen"):
        plan = plan_operativo_desde_pronostico(tabla_origen, columna_plan, configuracion, clases_por_corredor)
        necesario = plan_operativo_desde_pronostico(tabla_origen, "pasajeros_reales", configuracion, clases_por_corredor)
        combinado = plan.merge(necesario, on=["corredor", "fecha_objetivo"], suffixes=("_plan", "_real"))
        reales = tabla_origen.pivot_table(index="fecha_objetivo", columns="identificador_ruta", values="pasajeros_reales")
        for corredor, tabla_corredor in combinado.groupby("corredor"):
            rutas = [r["identificador_ruta"] for r in configuracion["datos"]["rutas_analizadas"] if r["corredor"] == corredor]
            sillas = operacion["capacidad_sillas_por_clase_vehiculo"][clases_por_corredor[corredor]]
            sin_atender = 0.0
            for ruta, columna_despachos in zip(rutas, ["despachos_sentido_ida_plan", "despachos_sentido_regreso_plan"]):
                demanda_real = reales.loc[tabla_corredor["fecha_objetivo"], ruta].to_numpy()
                sin_atender += np.nansum(np.maximum(demanda_real - tabla_corredor[columna_despachos].to_numpy() * sillas, 0))
            resultados.append({
                "fecha_origen": fecha_origen, "corredor": corredor,
                "pasajeros_sin_atender": sin_atender,
                "vehiculos_dia_sobrantes": float(np.maximum(tabla_corredor["flota_requerida_con_reserva_plan"] - tabla_corredor["flota_requerida_con_reserva_real"], 0).sum()),
                "vehiculos_dia_faltantes": float(np.maximum(tabla_corredor["flota_requerida_con_reserva_real"] - tabla_corredor["flota_requerida_con_reserva_plan"], 0).sum()),
                "vehiculos_dia_planificados": float(tabla_corredor["flota_requerida_con_reserva_plan"].sum()),
                "pasajeros_reales": float(np.nansum(reales.loc[tabla_corredor["fecha_objetivo"], rutas].to_numpy())),
            })
    return pd.DataFrame(resultados)


def costo_operativo(pasajeros_sin_atender: float, vehiculos_dia_sobrantes: float, costo_por_pasajero: float, costo_por_vehiculo_dia: float) -> float:
    return pasajeros_sin_atender * costo_por_pasajero + vehiculos_dia_sobrantes * costo_por_vehiculo_dia


def sensibilidad_de_flota(tabla_pronostico: pd.DataFrame, columna_demanda: str, configuracion: dict, clases_por_corredor: dict) -> pd.DataFrame:
    """Flota total (suma de vehículos-día en el horizonte) ante variaciones relativas de la demanda y de cada parámetro."""
    import copy

    variaciones_demanda = configuracion["operacion"]["analisis_sensibilidad"]["variaciones_relativas_demanda"]
    variaciones_parametros = configuracion["operacion"]["analisis_sensibilidad"]["variaciones_relativas_parametros"]
    base = plan_operativo_desde_pronostico(tabla_pronostico, columna_demanda, configuracion, clases_por_corredor)["flota_requerida_con_reserva"].sum()
    filas = []
    for variacion in variaciones_demanda:
        tabla_variada = tabla_pronostico.copy()
        tabla_variada[columna_demanda] = tabla_variada[columna_demanda] * (1 + variacion)
        total = plan_operativo_desde_pronostico(tabla_variada, columna_demanda, configuracion, clases_por_corredor)["flota_requerida_con_reserva"].sum()
        filas.append({"parametro": "demanda", "variacion_relativa": variacion, "vehiculos_dia_totales": total, "cambio_relativo_flota": total / base - 1})

    def variar(configuracion_variada, nombre_parametro, factor):
        operacion = configuracion_variada["operacion"]
        if nombre_parametro == "ocupacion_objetivo":
            operacion["ocupacion_objetivo"] = min(operacion["ocupacion_objetivo"] * factor, 1.0)
        elif nombre_parametro == "capacidad_sillas":
            operacion["capacidad_sillas_por_clase_vehiculo"] = {k: v * factor for k, v in operacion["capacidad_sillas_por_clase_vehiculo"].items()}
        elif nombre_parametro == "duracion_viaje":
            operacion["duracion_viaje_un_sentido_horas"] = {k: v * factor for k, v in operacion["duracion_viaje_un_sentido_horas"].items()}
        elif nombre_parametro == "horas_operacion":
            operacion["horas_operacion_vehiculo_por_dia"] = operacion["horas_operacion_vehiculo_por_dia"] * factor
        elif nombre_parametro == "tiempo_en_terminal":
            operacion["tiempo_en_terminal_por_llegada_horas"] = operacion["tiempo_en_terminal_por_llegada_horas"] * factor

    for nombre_parametro in ["ocupacion_objetivo", "capacidad_sillas", "duracion_viaje", "horas_operacion", "tiempo_en_terminal"]:
        for variacion in variaciones_parametros:
            configuracion_variada = copy.deepcopy(configuracion)
            variar(configuracion_variada, nombre_parametro, 1 + variacion)
            total = plan_operativo_desde_pronostico(tabla_pronostico, columna_demanda, configuracion_variada, clases_por_corredor)["flota_requerida_con_reserva"].sum()
            filas.append({"parametro": nombre_parametro, "variacion_relativa": variacion, "vehiculos_dia_totales": total, "cambio_relativo_flota": total / base - 1})
    return pd.DataFrame(filas)
