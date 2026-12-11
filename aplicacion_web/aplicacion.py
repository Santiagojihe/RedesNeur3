"""Aplicación web del sistema inteligente de la empresa de transporte (módulos 1 y 2).

Se levanta localmente con un solo comando (desde la raíz del repositorio):
    streamlit run aplicacion_web/aplicacion.py
Usa SOLO modelos guardados en modelos_entrenados/ (no reentrena).
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
DIRECTORIO_MODULO3 = Path(__file__).resolve().parents[1] / "Modulo 3"  # el módulo 3 vive dentro de la carpeta "Modulo 3"
sys.path.insert(0, str(DIRECTORIO_MODULO3))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps

from modulo1_demanda import dimensionamiento_operacion as operacion_flota
from modulo1_demanda.construir_series import RUTA_RESUMEN_CONSTRUCCION
from utilidades_comunes.configuracion import cargar_configuracion_yaml
from utilidades_comunes.rutas_proyecto import DIRECTORIO_CONFIGURACIONES, DIRECTORIO_MODELOS_ENTRENADOS

ENLACES = {  # completar con los enlaces definitivos del equipo
    "Reporte técnico (blog)": "#",
    "Video promocional": "#",
    "Videos de contribución individual": "#",
    "Repositorio Git": "#",
}
NOMBRES_MODELOS_DEMANDA = {"red_secuencial_recurrente": "Red recurrente (LSTM/GRU)", "red_perceptron_multicapa": "Perceptrón multicapa",
                           "regresion_poisson_rezagos_calendario": "Regresión de Poisson (referencia)"}
NOMBRES_CLASES = {"conduccion_segura": "Conducción segura", "giro": "Giro", "escribir_en_telefono": "Escribir en el teléfono",
                  "hablar_por_telefono": "Hablar por teléfono", "otros_comportamientos_riesgosos": "Otros comportamientos riesgosos"}


def modo_disponible(modulo: str, archivo: str) -> str:
    return "completo" if (DIRECTORIO_MODELOS_ENTRENADOS / modulo / "completo" / archivo).exists() else "demostracion"


# ==============================================================================================
# Módulo 1
# ==============================================================================================
@st.cache_data(show_spinner="Calculando el pronóstico con el modelo guardado...")
def pronostico_en_cache(nombre_modelo: str, modo: str) -> pd.DataFrame:
    from modulo1_demanda.servicio_pronostico import pronosticar_proximos_dias
    return pronosticar_proximos_dias(nombre_modelo, modo)


@st.cache_data
def historia_en_cache() -> pd.DataFrame:
    from modulo1_demanda.servicio_pronostico import historia_reciente
    return historia_reciente(70)


def pestana_demanda() -> None:
    st.header("Demanda de pasajeros y planeación de la operación")
    st.caption("Pronóstico a 30 días desde el último dato disponible (Superintendencia de Transporte, datos.gov.co) y flota/conductores requeridos.")
    configuracion = cargar_configuracion_yaml(DIRECTORIO_CONFIGURACIONES / "modulo1_demanda.yaml")
    with open(RUTA_RESUMEN_CONSTRUCCION, encoding="utf-8") as archivo:
        resumen_construccion = json.load(archivo)
    corredores = {ruta["corredor"]: [] for ruta in configuracion["datos"]["rutas_analizadas"]}
    for ruta in configuracion["datos"]["rutas_analizadas"]:
        corredores[ruta["corredor"]].append(ruta["identificador_ruta"])

    columna_izquierda, columna_derecha = st.columns([1, 3])
    with columna_izquierda:
        corredor = st.selectbox("Corredor", list(corredores), format_func=lambda c: c.replace("_", " - "))
        ruta_mostrada = st.radio("Sentido para la gráfica", corredores[corredor])
        modo = modo_disponible("modulo1", "red_secuencial_recurrente.pt")
        nombre_modelo = st.selectbox("Modelo de pronóstico", list(NOMBRES_MODELOS_DEMANDA), format_func=NOMBRES_MODELOS_DEMANDA.get)
        base_planeacion = st.select_slider("Base para dimensionar (cuantil)", options=["puntual", "P50", "P75", "P90", "P95"], value="P90")
        st.markdown("**Parámetros operativos**")
        ocupacion_objetivo = st.slider("Ocupación objetivo", 0.50, 1.00, float(configuracion["operacion"]["ocupacion_objetivo"]), 0.05)
        horas_operacion = st.slider("Horas de operación por vehículo y día", 8, 24, int(configuracion["operacion"]["horas_operacion_vehiculo_por_dia"]))
        fraccion_reserva = st.slider("Flota de reserva", 0.0, 0.30, float(configuracion["operacion"]["fraccion_flota_de_reserva"]), 0.01)
        tasa_ausentismo = st.slider("Ausentismo de conductores", 0.0, 0.25, float(configuracion["operacion"]["conductores"]["tasa_ausentismo"]), 0.01)

    configuracion_usuario = copy.deepcopy(configuracion)
    configuracion_usuario["operacion"].update({"ocupacion_objetivo": ocupacion_objetivo, "horas_operacion_vehiculo_por_dia": horas_operacion,
                                               "fraccion_flota_de_reserva": fraccion_reserva})
    configuracion_usuario["operacion"]["conductores"]["tasa_ausentismo"] = tasa_ausentismo
    columna_demanda = {"puntual": "pasajeros_pronosticados", "P50": "cuantil_0.50", "P75": "cuantil_0.75", "P90": "cuantil_0.90", "P95": "cuantil_0.95"}[base_planeacion]
    pronostico = pronostico_en_cache(nombre_modelo, modo)
    historia = historia_en_cache()
    clases = operacion_flota.clase_vehiculo_dominante_por_corredor(resumen_construccion, configuracion_usuario)
    plan = operacion_flota.plan_operativo_desde_pronostico(pronostico, columna_demanda, configuracion_usuario, clases)
    plan_corredor = plan[plan["corredor"] == corredor]
    parametros = operacion_flota.parametros_de_corredor(corredor, configuracion_usuario["operacion"], clases[corredor])

    with columna_derecha:
        figura, eje = plt.subplots(figsize=(10, 3.8))
        historia_ruta = historia[historia["identificador_ruta"] == ruta_mostrada]
        eje.plot(historia_ruta["fecha"], historia_ruta["pasajeros_observados"], color="black", lw=1.2, label="demanda observada")
        pronostico_ruta = pronostico[pronostico["identificador_ruta"] == ruta_mostrada]
        eje.plot(pronostico_ruta["fecha_objetivo"], pronostico_ruta["pasajeros_pronosticados"], color="tab:red", label="pronóstico puntual")
        eje.fill_between(pronostico_ruta["fecha_objetivo"], pronostico_ruta["cuantil_0.50"], pronostico_ruta["cuantil_0.90"], color="tab:red", alpha=0.2, label="banda P50-P90")
        eje.plot(pronostico_ruta["fecha_objetivo"], pronostico_ruta["cuantil_0.95"], color="tab:red", ls=":", lw=0.8, label="P95")
        eje.set_ylabel("pasajeros por día")
        eje.legend(fontsize=8)
        eje.grid(alpha=0.3)
        st.pyplot(figura)
        nomina = operacion_flota.conductores_en_nomina(plan_corredor["horas_conduccion"].to_numpy(), configuracion_usuario["operacion"])
        indicador_1, indicador_2, indicador_3, indicador_4 = st.columns(4)
        indicador_1.metric("Flota máxima (con reserva)", int(plan_corredor["flota_requerida_con_reserva"].max()))
        indicador_2.metric("Flota promedio por día", f"{plan_corredor['flota_requerida_con_reserva'].mean():.1f}")
        indicador_3.metric("Conductores en turno (máx.)", int(plan_corredor["conductores_en_turno"].max()))
        indicador_4.metric("Conductores en nómina", nomina)
        st.caption(f"Vehículo: {parametros['clase_vehiculo']} ({parametros['sillas_por_vehiculo']} sillas) · capacidad efectiva {parametros['capacidad_efectiva_por_despacho']:.1f} pasajeros/despacho · "
                   f"ciclo {parametros['tiempo_ciclo_horas']:.1f} h · {parametros['vueltas_posibles_por_vehiculo_dia']:.2f} vueltas por vehículo-día · "
                   f"{parametros['conductores_por_despacho']} conductor(es) por despacho (Res. MinTransporte 315/2013, art. 6, si el recorrido supera 8 h).")
        figura, eje = plt.subplots(figsize=(10, 3))
        eje.step(plan_corredor["fecha_objetivo"], plan_corredor["flota_requerida_con_reserva"], where="mid", label="vehículos requeridos")
        eje.step(plan_corredor["fecha_objetivo"], plan_corredor["conductores_en_turno"], where="mid", label="conductores en turno")
        eje.legend(fontsize=8)
        eje.grid(alpha=0.3)
        st.pyplot(figura)
        with st.expander("Plan diario detallado"):
            st.dataframe(plan_corredor.drop(columns=["corredor"]).round({columna: 1 for columna in plan_corredor.select_dtypes("number").columns}), hide_index=True)
    st.info("Fórmula: despachos = ⌈demanda / (sillas · ocupación)⌉ por sentido; vehículos = ⌈máx(despachos ida, regreso) / vueltas por vehículo-día⌉ · (1 + reserva). "
            "Conductores: horas de conducción / (fracción de conducción · jornada diaria), con jornada de 42 h semanales (CST art. 161, Ley 2101 de 2021).")


# ==============================================================================================
# Módulo 2
# ==============================================================================================
@st.cache_resource(show_spinner="Cargando la red guardada...")
def red_clasificacion_en_cache(nombre_modelo: str, modo: str):
    from modulo2_conduccion.figuras_resultados_imagenes import cargar_red
    return cargar_red(nombre_modelo, modo)


def pestana_conduccion() -> None:
    from modulo2_conduccion.datos_imagenes import preparar_lote_evaluacion
    from modulo2_conduccion.evaluacion_clasificacion import probabilidad_de_alerta
    from modulo2_conduccion.modelos_imagenes import DISPOSITIVO, calcular_grad_cam

    st.header("Detección de conducción distractiva")
    configuracion = cargar_configuracion_yaml(DIRECTORIO_CONFIGURACIONES / "modulo2_conduccion.yaml")
    modo = modo_disponible("modulo2", "red_transferencia_efficientnet_b0.pt")
    umbral_sugerido = configuracion["alertas"]["umbral_probabilidad_alerta"]
    ruta_umbral = Path(__file__).resolve().parents[1] / "resultados" / "modulo2" / modo / "umbral_alerta_elegido.json"
    if ruta_umbral.exists():
        umbral_sugerido = json.loads(ruta_umbral.read_text(encoding="utf-8"))["umbral_de_minimo_costo"]
    columna_izquierda, columna_derecha = st.columns([1, 2])
    with columna_izquierda:
        nombre_modelo = st.selectbox("Red", ["red_transferencia_efficientnet_b0", "red_convolucional_desde_cero"],
                                     format_func={"red_transferencia_efficientnet_b0": "EfficientNet-B0 (ajuste fino)", "red_convolucional_desde_cero": "CNN desde cero"}.get)
        umbral = st.slider("Umbral de alerta sobre P(distracción)", 0.05, 0.95, float(umbral_sugerido), 0.05,
                           help="P(distracción) = P(escribir) + P(hablar) + P(otros). Conducción segura y giro no generan alerta.")
        archivo_subido = st.file_uploader("Sube una imagen del conductor", type=["jpg", "jpeg", "png"])
    if archivo_subido is None:
        columna_derecha.info("Sube una foto tomada desde el tablero o la ventana lateral, con el conductor y sus manos visibles.")
        return
    red, metadatos = red_clasificacion_en_cache(nombre_modelo, modo)
    clases = metadatos["clases"]
    imagen = ImageOps.exif_transpose(Image.open(archivo_subido)).convert("RGB").resize((256, 256), Image.BICUBIC)
    imagen_uint8 = np.asarray(imagen)
    tensor = preparar_lote_evaluacion(torch.from_numpy(imagen_uint8[None]).to(DISPOSITIVO))
    with torch.no_grad():
        probabilidades = torch.softmax(red(tensor).float(), dim=1).cpu().numpy()
    mapa, indice_predicho = calcular_grad_cam(red, tensor)
    p_alerta = float(probabilidad_de_alerta(probabilidades, clases, configuracion["alertas"]["clases_sin_alerta"])[0])
    with columna_derecha:
        if p_alerta >= umbral:
            st.error(f"ALERTA: posible distracción. P(distracción) = {p_alerta:.2f} ≥ umbral {umbral:.2f}")
        else:
            st.success(f"Sin alerta. P(distracción) = {p_alerta:.2f} < umbral {umbral:.2f}")
        st.subheader(f"Clase asignada: {NOMBRES_CLASES[clases[indice_predicho]]}")
        figura, (eje_imagen, eje_mapa, eje_barras) = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1, 1, 1.3]})
        eje_imagen.imshow(imagen.resize((224, 224)))
        eje_imagen.set_title("imagen (224 px)")
        eje_mapa.imshow(imagen.resize((224, 224)))
        eje_mapa.imshow(mapa, cmap="jet", alpha=0.45)
        eje_mapa.set_title("Grad-CAM de la clase asignada")
        for eje in (eje_imagen, eje_mapa):
            eje.axis("off")
        colores = ["tab:green" if c in configuracion["alertas"]["clases_sin_alerta"] else "tab:red" for c in clases]
        eje_barras.barh([NOMBRES_CLASES[c] for c in clases], probabilidades[0], color=colores)
        eje_barras.set_xlim(0, 1)
        eje_barras.set_title("probabilidad por clase (rojo = genera alerta)")
        figura.tight_layout()
        st.pyplot(figura)
        st.caption(f"Modelo: {nombre_modelo} ({modo}). Limitación: entrenado con imágenes mayoritariamente de un lote de 640x480 de 2019 y fotos de celular de Dhaka; "
                   "debe validarse con cámaras de la flota colombiana antes de usarse (ver reporte).")


# ==============================================================================================
# Módulo 3
# ==============================================================================================
NOMBRES_TIPO_DESTINO = {"Adventure": "Aventura", "Beach": "Playa", "City": "Ciudad", "Historical": "Histórico", "Nature": "Naturaleza"}


@st.cache_resource(show_spinner="Cargando la red de dos torres guardada...")
def servicio_recomendacion_en_cache():
    from modulo3_recomendacion.servicio_recomendacion import ServicioRecomendacion
    return ServicioRecomendacion.cargar()


def mostrar_recomendaciones(tabla: pd.DataFrame) -> None:
    visible = tabla.rename(columns={"rango": "Posición", "DestinationID": "ID del destino", "Name": "Destino", "State": "Estado", "Type": "Tipo",
                                    "BestTimeToVisit": "Mejor época", "puntaje": "Puntaje del modelo"})
    visible["Tipo"] = visible["Tipo"].map(NOMBRES_TIPO_DESTINO)
    st.dataframe(visible.round({"Puntaje del modelo": 3}), hide_index=True)


def pestana_recomendacion() -> None:
    from modulo3_recomendacion.servicio_recomendacion import ADVERTENCIA_SENAL, modo_modelo_disponible
    st.header("Recomendación de destinos turísticos")
    modo = modo_modelo_disponible()
    if not (DIRECTORIO_MODULO3 / "modelos_entrenados" / modo / "red_dos_torres.pt").exists():
        st.warning("No hay un modelo guardado. Ejecute primero: cd \"Modulo 3\" y python -m modulo3_recomendacion.ejecutar_experimento")
        return
    servicio = servicio_recomendacion_en_cache()
    st.caption(f"Red de dos torres guardada (modo {servicio.modo}, semilla {servicio.metadatos['semilla']}, {servicio.metadatos['numero_parametros_entrenables']:,} parámetros).".replace(",", "."))
    st.warning(ADVERTENCIA_SENAL)
    columna_izquierda, columna_derecha = st.columns([1, 2])
    with columna_izquierda:
        tipo_cliente = st.radio("Tipo de cliente", ["Cliente registrado", "Cliente nuevo (solo preferencias)"])
        k = st.slider("Número de destinos a recomendar", 1, 20, 10)
        if tipo_cliente == "Cliente registrado":
            usuarios = servicio.usuarios_disponibles()
            id_usuario = st.selectbox("Cliente", usuarios["UserID"].tolist(), format_func=lambda i: f"{i} - {usuarios.set_index('UserID').loc[i, 'Name']} ({usuarios.set_index('UserID').loc[i, 'Preferences']})")
        else:
            preferencias = st.multiselect("Preferencias declaradas", list(NOMBRES_TIPO_DESTINO), default=["Beach"], format_func=NOMBRES_TIPO_DESTINO.get)
            genero = st.selectbox("Género", ["Female", "Male"], format_func={"Female": "Femenino", "Male": "Masculino"}.get)
            adultos = st.number_input("Adultos", 1, 6, 2)
            ninos = st.number_input("Niños", 0, 6, 0)
    with columna_derecha:
        if tipo_cliente == "Cliente registrado":
            historial = servicio.historial(id_usuario)
            st.subheader("Destinos ya visitados (no se recomiendan de nuevo)")
            st.dataframe(historial.rename(columns={"DestinationID": "ID del destino", "Name": "Destino", "State": "Estado", "Type": "Tipo"}), hide_index=True)
            st.subheader(f"Top-{k} recomendado")
            mostrar_recomendaciones(servicio.recomendar_usuario(id_usuario, k))
        else:
            if not preferencias:
                st.info("Elija al menos una preferencia.")
            else:
                st.subheader(f"Top-{k} recomendado para un cliente sin historial")
                mostrar_recomendaciones(servicio.recomendar_perfil(preferencias, genero, int(adultos), int(ninos), k))
    ruta_metricas = DIRECTORIO_MODULO3 / "resultados" / servicio.modo / "metricas_prueba.csv"
    if ruta_metricas.exists():
        with st.expander("Qué tan bien recomienda (conjunto de prueba, K = 10)"):
            metricas = pd.read_csv(ruta_metricas).query("k == 10")[["modelo", "precision", "recall", "ndcg", "cobertura", "gini_recomendaciones"]]
            st.dataframe(metricas.round(4), hide_index=True)
            for nombre_figura in ("fig_m3_03_metricas_contra_k.png", "fig_m3_09_semillas_independientes.png"):
                ruta = DIRECTORIO_MODULO3 / "resultados" / ("figuras" if servicio.modo == "completo" else "figuras/demostracion") / nombre_figura
                if ruta.exists():
                    st.image(str(ruta))


def pestana_inicio() -> None:
    st.title("Sistema inteligente para una empresa de transporte intermunicipal")
    st.markdown("Tres herramientas basadas en redes neuronales: **pronóstico de demanda y planeación de flota**, "
                "**detección de conducción distractiva** y **recomendación de destinos** (módulo 3).")
    for nombre, enlace in ENLACES.items():
        st.markdown(f"- [{nombre}]({enlace})")
    st.markdown("**Cómo usarla:** elige una pestaña. En *Demanda y operación* selecciona un corredor y ajusta la ocupación objetivo y el cuantil "
                "para ver cómo cambian la flota y los conductores. En *Conducción distractiva* sube una foto y ajusta el umbral de alerta. "
                "En *Recomendación de destinos* elige un cliente registrado, o describe uno nuevo con sus preferencias.")


def main() -> None:
    st.set_page_config(page_title="Transporte inteligente", layout="wide")
    pestana_1, pestana_2, pestana_3, pestana_4 = st.tabs(["Inicio", "Demanda y operación", "Conducción distractiva", "Recomendación de destinos"])
    with pestana_1:
        pestana_inicio()
    with pestana_2:
        pestana_demanda()
    with pestana_3:
        pestana_conduccion()
    with pestana_4:
        pestana_recomendacion()


main()
