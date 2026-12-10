"""Calendario exógeno de Colombia: festivos, puentes, Semana Santa, fin de año y vacaciones escolares.

Todas estas variables se conocen con años de anticipación, de modo que están disponibles 30 días antes
de la decisión (no hay fuga de información).

Fuentes primarias:
- Ley 51 de 1983 ("Ley Emiliani"): traslada al lunes siguiente los festivos de Reyes (6-ene), San José (19-mar),
  San Pedro y San Pablo (29-jun), Asunción (15-ago), Día de la Raza (12-oct), Todos los Santos (1-nov),
  Independencia de Cartagena (11-nov), y los festivos móviles de Ascensión, Corpus Christi y Sagrado Corazón.
- Ley 37 de 1905 y Ley 35 de 1939: festivos de fecha fija (1-ene, 1-may, 20-jul, 7-ago, 8-dic, 25-dic).
- Los festivos móviles se calculan a partir del Domingo de Pascua (algoritmo anónimo gregoriano, Meeus, 1991).
- Vacaciones escolares (calendario A): Decreto 1075 de 2015, art. 2.4.3.4.1 (40 semanas lectivas y 12 de vacaciones
  de estudiantes). Las fechas exactas las fija cada entidad territorial certificada, por lo que aquí se usan
  ventanas APROXIMADAS (documentadas como supuesto): mitad de año ~ 3.ª semana de junio a 1.ª de julio,
  receso de octubre (semana del lunes festivo de la Raza) y fin de año ~ 1-dic a 2.ª semana de enero.

Uso:  python -m modulo1_demanda.calendario_colombia   (genera datos/externos/calendario_colombia.csv)
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from utilidades_comunes.rutas_proyecto import DIRECTORIO_DATOS_EXTERNOS, asegurar_directorio


def calcular_domingo_de_pascua(anio: int) -> dt.date:
    """Algoritmo anónimo gregoriano (Meeus/Jones/Butcher)."""
    a = anio % 19
    b, c = divmod(anio, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    mes = (h + l - 7 * m + 114) // 31
    dia = ((h + l - 7 * m + 114) % 31) + 1
    return dt.date(anio, mes, dia)


def trasladar_al_lunes_siguiente(fecha: dt.date) -> dt.date:
    """Regla de la Ley 51 de 1983: si no cae en lunes, el festivo se traslada al lunes siguiente."""
    dias_hasta_lunes = (7 - fecha.weekday()) % 7
    return fecha + dt.timedelta(days=dias_hasta_lunes)


def festivos_de_colombia(anio: int) -> dict[dt.date, str]:
    domingo_pascua = calcular_domingo_de_pascua(anio)
    festivos = {
        dt.date(anio, 1, 1): "Año Nuevo",
        dt.date(anio, 5, 1): "Día del Trabajo",
        dt.date(anio, 7, 20): "Independencia",
        dt.date(anio, 8, 7): "Batalla de Boyacá",
        dt.date(anio, 12, 8): "Inmaculada Concepción",
        dt.date(anio, 12, 25): "Navidad",
        domingo_pascua - dt.timedelta(days=3): "Jueves Santo",
        domingo_pascua - dt.timedelta(days=2): "Viernes Santo",
    }
    festivos_trasladables = {
        dt.date(anio, 1, 6): "Reyes Magos",
        dt.date(anio, 3, 19): "San José",
        dt.date(anio, 6, 29): "San Pedro y San Pablo",
        dt.date(anio, 8, 15): "Asunción de la Virgen",
        dt.date(anio, 10, 12): "Día de la Raza",
        dt.date(anio, 11, 1): "Todos los Santos",
        dt.date(anio, 11, 11): "Independencia de Cartagena",
        domingo_pascua + dt.timedelta(days=39): "Ascensión del Señor",
        domingo_pascua + dt.timedelta(days=60): "Corpus Christi",
        domingo_pascua + dt.timedelta(days=68): "Sagrado Corazón",
    }
    for fecha_original, nombre in festivos_trasladables.items():
        festivos[trasladar_al_lunes_siguiente(fecha_original)] = nombre
    return festivos


def construir_calendario_colombia(fecha_inicio: str = "2020-01-01", fecha_fin: str = "2027-12-31") -> pd.DataFrame:
    fechas = pd.date_range(fecha_inicio, fecha_fin, freq="D")
    anios = range(fechas.min().year, fechas.max().year + 1)
    diccionario_festivos = {}
    for anio in anios:
        diccionario_festivos.update(festivos_de_colombia(anio))

    calendario = pd.DataFrame({"fecha": fechas})
    calendario["dia_semana"] = calendario["fecha"].dt.day_of_week          # 0 = lunes
    calendario["dia_del_anio"] = calendario["fecha"].dt.day_of_year
    calendario["mes"] = calendario["fecha"].dt.month
    calendario["anio"] = calendario["fecha"].dt.year
    calendario["nombre_festivo"] = calendario["fecha"].dt.date.map(diccionario_festivos).fillna("")
    calendario["es_festivo"] = (calendario["nombre_festivo"] != "").astype(int)
    calendario["es_fin_de_semana"] = (calendario["dia_semana"] >= 5).astype(int)
    calendario["es_dia_no_laborable"] = ((calendario["es_festivo"] == 1) | (calendario["dia_semana"] == 6)).astype(int)

    # Puente festivo: bloque de >= 3 días no laborables consecutivos (sábado + domingo + lunes festivo, etc.).
    dias_no_laborables_con_sabado = ((calendario["es_dia_no_laborable"] == 1) | (calendario["dia_semana"] == 5)).astype(int)
    identificador_bloque = (dias_no_laborables_con_sabado != dias_no_laborables_con_sabado.shift()).cumsum()
    longitud_bloque = dias_no_laborables_con_sabado.groupby(identificador_bloque).transform("size")
    calendario["es_puente_festivo"] = ((dias_no_laborables_con_sabado == 1) & (longitud_bloque >= 3) & (calendario["fecha"].dt.month != 12)).astype(int)
    # Días hábiles inmediatamente antes (salida) y el último día del puente (regreso): picos de viaje.
    calendario["es_vispera_de_puente"] = ((calendario["es_puente_festivo"].shift(-1, fill_value=0) == 1) & (calendario["es_puente_festivo"] == 0)).astype(int)
    calendario["es_ultimo_dia_de_puente"] = ((calendario["es_puente_festivo"] == 1) & (calendario["es_puente_festivo"].shift(-1, fill_value=0) == 0)).astype(int)

    # Semana Santa: del Viernes de Dolores (Pascua - 9) al Domingo de Resurrección.
    calendario["es_semana_santa"] = 0
    for anio in anios:
        domingo_pascua = pd.Timestamp(calcular_domingo_de_pascua(anio))
        mascara = calendario["fecha"].between(domingo_pascua - pd.Timedelta(days=9), domingo_pascua)
        calendario.loc[mascara, "es_semana_santa"] = 1

    # Fin de año: del 15 de diciembre al lunes festivo de Reyes (incluido).
    calendario["es_temporada_fin_de_anio"] = 0
    for anio in anios:
        lunes_reyes_siguiente = trasladar_al_lunes_siguiente(dt.date(anio + 1, 1, 6))
        mascara = calendario["fecha"].between(pd.Timestamp(anio, 12, 15), pd.Timestamp(lunes_reyes_siguiente))
        calendario.loc[mascara, "es_temporada_fin_de_anio"] = 1
    # Regreso de vacaciones (semana posterior a Reyes): pico de retorno a las ciudades.
    calendario["es_regreso_de_vacaciones_enero"] = 0
    for anio in anios:
        lunes_reyes = pd.Timestamp(trasladar_al_lunes_siguiente(dt.date(anio, 1, 6)))
        mascara = calendario["fecha"].between(lunes_reyes - pd.Timedelta(days=4), lunes_reyes + pd.Timedelta(days=1))
        calendario.loc[mascara, "es_regreso_de_vacaciones_enero"] = 1

    # Vacaciones escolares aproximadas (calendario A). SUPUESTO documentado.
    calendario["es_vacacion_escolar"] = 0
    for anio in anios:
        ventanas_vacaciones = [
            (pd.Timestamp(anio, 6, 16), pd.Timestamp(anio, 7, 10)),
            (pd.Timestamp(anio, 12, 1), pd.Timestamp(anio, 12, 31)),
            (pd.Timestamp(anio, 1, 1), pd.Timestamp(anio, 1, 20)),
        ]
        lunes_dia_raza = pd.Timestamp(trasladar_al_lunes_siguiente(dt.date(anio, 10, 12)))
        ventanas_vacaciones.append((lunes_dia_raza - pd.Timedelta(days=2), lunes_dia_raza + pd.Timedelta(days=6)))
        for inicio_ventana, fin_ventana in ventanas_vacaciones:
            calendario.loc[calendario["fecha"].between(inicio_ventana, fin_ventana), "es_vacacion_escolar"] = 1

    # Codificación cíclica (sin saltos entre domingo y lunes, ni entre 31-dic y 1-ene).
    calendario["seno_dia_semana"] = np.sin(2 * np.pi * calendario["dia_semana"] / 7)
    calendario["coseno_dia_semana"] = np.cos(2 * np.pi * calendario["dia_semana"] / 7)
    calendario["seno_dia_anio"] = np.sin(2 * np.pi * calendario["dia_del_anio"] / 365.25)
    calendario["coseno_dia_anio"] = np.cos(2 * np.pi * calendario["dia_del_anio"] / 365.25)
    return calendario


# Variables de calendario que entran a los modelos (todas conocidas de antemano).
VARIABLES_CALENDARIO_PARA_MODELOS = [
    "seno_dia_semana", "coseno_dia_semana", "seno_dia_anio", "coseno_dia_anio",
    "es_festivo", "es_fin_de_semana", "es_puente_festivo", "es_vispera_de_puente", "es_ultimo_dia_de_puente",
    "es_semana_santa", "es_temporada_fin_de_anio", "es_regreso_de_vacaciones_enero", "es_vacacion_escolar",
]


def cargar_calendario_colombia() -> pd.DataFrame:
    ruta_calendario = DIRECTORIO_DATOS_EXTERNOS / "calendario_colombia.csv"
    if not ruta_calendario.exists():
        guardar_calendario()
    return pd.read_csv(ruta_calendario, parse_dates=["fecha"]).fillna({"nombre_festivo": ""})


def guardar_calendario() -> None:
    asegurar_directorio(DIRECTORIO_DATOS_EXTERNOS)
    construir_calendario_colombia().to_csv(DIRECTORIO_DATOS_EXTERNOS / "calendario_colombia.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    guardar_calendario()
    calendario_generado = cargar_calendario_colombia()
    print(calendario_generado.loc[calendario_generado["es_festivo"] == 1, ["fecha", "nombre_festivo"]].query("fecha.dt.year == 2026").to_string(index=False))
