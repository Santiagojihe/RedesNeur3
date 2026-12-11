"""Preguntas de negocio y figuras del módulo 3 (usa los modelos ya guardados; no reentrena).

  (desde la carpeta "Modulo 3")  python -m modulo3_recomendacion.preguntas_negocio_y_figuras [--modo completo|demostracion]

Preguntas:
  P1  Usuarios nuevos (sin historial): ¿qué estrategia sirve para recomendarles? Se simulan 5 estrategias sobre los usuarios nuevos reservados.
  P2  Concentración: ¿hacia cuántos destinos se dirige la demanda según cada estrategia y qué ocurre si se limita la exposición de cada destino?
  P3  Campaña de un destino: ¿a cuántos clientes se le recomendaría, cuántas reservas se esperan y bajo qué costos valdría la pena?
  P4  Ejemplos: recomendaciones concretas para usuarios con historial.
Salidas: resultados/<modo>/negocio_*.csv, negocio_resumen.json y resultados/figuras/fig_m3_03 ... fig_m3_10 (figuras/demostracion/ en modo demostración).
"""
from __future__ import annotations

import argparse
import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import FancyBboxPatch
from scipy import stats

from modulo3_recomendacion.comun import (ARCHIVO_CONFIGURACION, DIRECTORIO_FIGURAS_MODULO3, DIRECTORIO_RESULTADOS_MODULO3, FUENTE_DATOS,
                                         asegurar_directorio, asegurar_directorios_de_salida)
from modulo3_recomendacion.metricas_recomendacion import coeficiente_de_gini, evaluar, metricas_por_usuario, ranking_top_k
from modulo3_recomendacion.modelos_referencia import puntuaciones_azar, puntuaciones_popularidad, puntuaciones_preferencias
from modulo3_recomendacion.recomendador_neuronal import puntuar
from modulo3_recomendacion.servicio_recomendacion import ServicioRecomendacion
from utilidades_comunes.configuracion import cargar_configuracion_yaml
from utilidades_comunes.semillas import lista_de_semillas_independientes

COLORES = {"azar": "#8a8a8a", "popularidad": "#257de0", "preferencias": "#f47230", "vecinos_item_item": "#00b894", "factorizacion_svd": "#ee7fac",
           "dos_torres": "#6a4ce2", "dos_torres_sin_contenido": "#b6a9f3"}
ETIQUETAS = {"azar": "Azar", "popularidad": "Popularidad", "preferencias": "Preferencias", "vecinos_item_item": "Vecinos ítem-ítem",
             "factorizacion_svd": "Factorización SVD", "dos_torres": "Dos torres", "dos_torres_sin_contenido": "Dos torres sin contenido"}
COLORES_TIPO = {"Adventure": "#f47230", "Beach": "#257de0", "City": "#8a8a8a", "Historical": "#ec4647", "Nature": "#008a17"}
NOMBRES_TIPO = {"Adventure": "Aventura", "Beach": "Playa", "City": "Ciudad", "Historical": "Histórico", "Nature": "Naturaleza"}


# ------------------------------------------------------------------------------------------------ utilidades estadísticas
def intervalo_wilson(exitos: float, ensayos: int, nivel: float = 0.95) -> tuple[float, float]:
    if ensayos == 0:
        return float("nan"), float("nan")
    z = stats.norm.ppf(0.5 + nivel / 2)
    p = exitos / ensayos
    centro = (p + z ** 2 / (2 * ensayos)) / (1 + z ** 2 / ensayos)
    mitad = z * math.sqrt(p * (1 - p) / ensayos + z ** 2 / (4 * ensayos ** 2)) / (1 + z ** 2 / ensayos)
    return max(0.0, centro - mitad), min(1.0, centro + mitad)


def intervalo_bootstrap(valores: np.ndarray, repeticiones: int, nivel: float, generador: np.random.Generator) -> tuple[float, float]:
    indices = generador.integers(0, len(valores), size=(repeticiones, len(valores)))
    medias = valores[indices].mean(axis=1)
    return float(np.quantile(medias, (1 - nivel) / 2)), float(np.quantile(medias, 1 - (1 - nivel) / 2))


def pie(figura, texto: str = FUENTE_DATOS) -> None:
    figura.text(0.01, 0.005, texto, fontsize=7, color="#666666", ha="left", va="bottom")


def guardar(figura, directorio, nombre: str) -> None:
    figura.savefig(directorio / nombre, dpi=160, bbox_inches="tight")
    plt.close(figura)
    print(f"  figura: {directorio.name}/{nombre}")


def estilo_ejes(eje) -> None:
    for lado in ("top", "right"):
        eje.spines[lado].set_visible(False)
    eje.grid(axis="y", alpha=0.25, lw=0.6)
    eje.set_axisbelow(True)


# ------------------------------------------------------------------------------------------------ política con tope de exposición
def asignar_con_tope(puntuaciones: np.ndarray, excluidos: np.ndarray, k: int, tope: int, semilla: int) -> np.ndarray:
    """Recomienda los k mejores destinos de cada usuario, pero ningún destino puede aparecer más de `tope` veces en total (usuarios en orden aleatorio fijo)."""
    generador = np.random.default_rng(semilla)
    permutacion = generador.permutation(puntuaciones.shape[1])
    exposicion = np.zeros(puntuaciones.shape[1], dtype=int)
    top = np.zeros((len(puntuaciones), k), dtype=int)
    for u in generador.permutation(len(puntuaciones)):
        ajustado = np.where(excluidos[u], -np.inf, puntuaciones[u].astype(np.float64))[permutacion]
        elegidos = []
        for posicion in np.argsort(-ajustado, kind="stable"):
            destino = permutacion[posicion]
            if exposicion[destino] < tope and np.isfinite(ajustado[posicion]):
                elegidos.append(destino); exposicion[destino] += 1
                if len(elegidos) == k:
                    break
        top[u] = elegidos
    return top


def resumen_de_top(top: np.ndarray, relevantes: np.ndarray, k: int, numero_destinos: int) -> dict:
    por_usuario = metricas_por_usuario(top, relevantes, k)
    conteos = np.bincount(top[:, :k].ravel(), minlength=numero_destinos)
    ordenados = np.sort(conteos)[::-1]
    return {"cobertura": float((conteos > 0).mean()), "gini": coeficiente_de_gini(conteos), "participacion_destino_mas_recomendado": float(ordenados[0] / conteos.sum()),
            "participacion_10_destinos_mas_recomendados": float(ordenados[:10].sum() / conteos.sum()), "tasa_de_acierto": float(por_usuario["hit"].mean()),
            "ndcg": float(por_usuario["ndcg"].mean())}


# ------------------------------------------------------------------------------------------------ principal
def main() -> None:
    analizador = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    analizador.add_argument("--modo", choices=["completo", "demostracion"], default="completo")
    argumentos = analizador.parse_args()
    configuracion = cargar_configuracion_yaml(ARCHIVO_CONFIGURACION)
    negocio, recomendacion = configuracion["negocio"], configuracion["recomendacion"]
    k, desempate, nivel = recomendacion["k_principal"], recomendacion["semilla_desempate"], negocio["nivel_confianza"]
    generador = np.random.default_rng(negocio["semilla"])
    asegurar_directorios_de_salida()
    salida = asegurar_directorio(DIRECTORIO_RESULTADOS_MODULO3 / argumentos.modo)
    figuras = asegurar_directorio(DIRECTORIO_FIGURAS_MODULO3 if argumentos.modo == "completo" else DIRECTORIO_FIGURAS_MODULO3 / "demostracion")

    servicio = ServicioRecomendacion.cargar(argumentos.modo)
    servicio_sin_contenido = ServicioRecomendacion.cargar(argumentos.modo, "red_dos_torres_sin_contenido")
    datos = servicio.datos
    prueba, nuevos = datos.conjuntos["prueba"], datos.conjuntos["usuarios_nuevos"]
    semillas = lista_de_semillas_independientes(configuracion["corridas_independientes"]["numero_semillas"] if argumentos.modo == "completo" else 2,
                                                configuracion["corridas_independientes"]["semilla_base"])
    resumen: dict = {"modo": argumentos.modo, "k": k}

    # ---- Comprobación: el modelo guardado reproduce las métricas registradas por ejecutar_experimento.py ----
    registrado = pd.read_csv(salida / "metricas_prueba.csv").query("modelo == 'dos_torres' and k == @k").iloc[0]
    recalculado = evaluar(puntuar(servicio.modelo, datos, prueba.usuarios), prueba, [k], desempate)["por_k"][k]
    diferencia = abs(recalculado["ndcg"] - registrado["ndcg"]) + abs(recalculado["recall"] - registrado["recall"])
    print(f"== 0. Comprobación del modelo guardado: NDCG@{k} recalculado={recalculado['ndcg']:.6f} registrado={registrado['ndcg']:.6f}  ->  {'COINCIDE' if diferencia < 1e-6 else 'NO COINCIDE'}")
    resumen["modelo_guardado_reproduce_metricas"] = bool(diferencia < 1e-6)

    def puntajes(estrategia: str, usuarios: np.ndarray, semilla: int | None = None) -> np.ndarray:
        if estrategia == "azar":
            return puntuaciones_azar(len(usuarios), datos.numero_destinos, semilla)
        if estrategia == "popularidad":
            return puntuaciones_popularidad(datos, len(usuarios))
        if estrategia == "preferencias":
            return puntuaciones_preferencias(datos, usuarios)
        return puntuar((servicio if estrategia == "dos_torres" else servicio_sin_contenido).modelo, datos, usuarios)

    estrategias = ["azar", "popularidad", "preferencias", "dos_torres_sin_contenido", "dos_torres"]

    # ================================================================ P1. Usuarios nuevos
    print(f"== P1. Usuarios nuevos ({len(nuevos.usuarios)} usuarios, {int(nuevos.relevantes.sum())} interacciones ocultas) ==")
    por_usuario_nuevos, filas = {}, []
    for estrategia in estrategias:
        if estrategia == "azar":  # promedio por usuario sobre las semillas (esperanza de la selección aleatoria)
            medidas = [metricas_por_usuario(evaluar(puntajes("azar", nuevos.usuarios, s), nuevos, [k], desempate)["top"], nuevos.relevantes, k) for s in semillas]
            por_usuario_nuevos[estrategia] = {m: np.mean([x[m] for x in medidas], axis=0) for m in ("hit", "ndcg", "recall")}
        else:
            top = evaluar(puntajes(estrategia, nuevos.usuarios), nuevos, [k], desempate)["top"]
            por_usuario_nuevos[estrategia] = metricas_por_usuario(top, nuevos.relevantes, k)
    for estrategia in estrategias:
        v = por_usuario_nuevos[estrategia]
        usuarios_con_acierto = float(v["hit"].sum())
        bajo, alto = intervalo_wilson(usuarios_con_acierto, len(v["hit"]), nivel)
        ndcg_bajo, ndcg_alto = intervalo_bootstrap(v["ndcg"], negocio["repeticiones_bootstrap"], nivel, generador)
        diferencia = v["ndcg"] - por_usuario_nuevos["azar"]["ndcg"]
        dif_bajo, dif_alto = intervalo_bootstrap(diferencia, negocio["repeticiones_bootstrap"], nivel, generador)
        filas.append({"estrategia": estrategia, "usuarios": len(v["hit"]), "usuarios_con_acierto": usuarios_con_acierto, "tasa_de_acierto": usuarios_con_acierto / len(v["hit"]),
                      "tasa_ic_inferior": bajo, "tasa_ic_superior": alto, "ndcg": float(v["ndcg"].mean()), "ndcg_ic_inferior": ndcg_bajo, "ndcg_ic_superior": ndcg_alto,
                      "ndcg_menos_azar": float(diferencia.mean()), "dif_ic_inferior": dif_bajo, "dif_ic_superior": dif_alto})
    tabla_nuevos = pd.DataFrame(filas)
    tabla_nuevos.to_csv(salida / "negocio_p1_usuarios_nuevos.csv", index=False)
    print(tabla_nuevos[["estrategia", "usuarios_con_acierto", "tasa_de_acierto", "tasa_ic_inferior", "tasa_ic_superior", "ndcg", "ndcg_menos_azar", "dif_ic_inferior", "dif_ic_superior"]].round(4).to_string(index=False))
    resumen["p1_alguna_estrategia_supera_al_azar"] = bool((tabla_nuevos.query("estrategia != 'azar'")["dif_ic_inferior"] > 0).any())

    # ================================================================ P2. Concentración
    print("== P2. Concentración de la demanda (usuarios de prueba) ==")
    destinos_n = datos.numero_destinos
    filas = []
    conteos_reales = np.asarray(datos.matriz_entrenamiento.sum(axis=0)).ravel()
    orden_real = np.sort(conteos_reales)[::-1]
    resumen["interacciones_entrenamiento_10pct_destinos_mas_visitados"] = float(orden_real[: destinos_n // 10].sum() / orden_real.sum())
    tope = int(math.ceil(negocio["tope_de_exposicion_factor"] * len(prueba.usuarios) * k / destinos_n))
    resumen["tope_de_exposicion"] = tope
    for estrategia in ("popularidad", "preferencias", "dos_torres"):
        matriz = puntajes(estrategia, prueba.usuarios)
        top_libre = ranking_top_k(matriz, prueba.excluidos, k, desempate)
        filas.append({"estrategia": estrategia, "politica": "sin_tope", **resumen_de_top(top_libre, prueba.relevantes, k, destinos_n)})
        top_tope = asignar_con_tope(matriz, prueba.excluidos, k, tope, negocio["semilla"])
        filas.append({"estrategia": estrategia, "politica": f"con_tope_{tope}", **resumen_de_top(top_tope, prueba.relevantes, k, destinos_n)})
    top_azar = ranking_top_k(puntajes("azar", prueba.usuarios, semillas[0]), prueba.excluidos, k, desempate)
    filas.append({"estrategia": "azar", "politica": "sin_tope", **resumen_de_top(top_azar, prueba.relevantes, k, destinos_n)})
    tabla_concentracion = pd.DataFrame(filas)
    tabla_concentracion.to_csv(salida / "negocio_p2_concentracion.csv", index=False)
    print(f"  tope de exposición = {tope} recomendaciones por destino;  10 % de destinos más visitados concentran "
          f"{resumen['interacciones_entrenamiento_10pct_destinos_mas_visitados']:.3f} de las interacciones de entrenamiento")
    print(tabla_concentracion.round(4).to_string(index=False))

    # ================================================================ P3. Campaña de un destino
    print("== P3. Campaña de un destino ==")
    campana = negocio["campana"]
    todos = np.arange(datos.numero_usuarios)
    indice_u = {u: i for i, u in enumerate(datos.usuarios["UserID"])}
    indice_d = {d: i for i, d in enumerate(datos.destinos["DestinationID"])}
    vistos = np.zeros((datos.numero_usuarios, destinos_n), dtype=bool)
    vistos[servicio.interacciones["UserID"].map(indice_u).to_numpy(), servicio.interacciones["DestinationID"].map(indice_d).to_numpy()] = True
    if campana["destino_id"] is None:
        sin_visitas = np.flatnonzero(conteos_reales == 0)
        destino = int(sin_visitas[np.argmax(datos.destinos["Popularity"].to_numpy()[sin_visitas])])
    else:
        destino = indice_d[campana["destino_id"]]
    ficha = datos.destinos.iloc[destino]
    print(f"  destino de la campaña: {ficha['Name']} (ID {int(ficha['DestinationID'])}, {ficha['State']}, tipo {ficha['Type']}), interacciones de entrenamiento: {int(conteos_reales[destino])}")
    metricas_prueba = pd.read_csv(salida / "metricas_prueba.csv").query("k == @k").set_index("modelo")
    n_ensayos = len(prueba.usuarios) * k
    filas = []
    for estrategia in ("azar", "popularidad", "preferencias", "dos_torres"):
        if estrategia == "azar":  # contacto masivo: se escribe a todos los clientes
            audiencia = datos.numero_usuarios - int(vistos[:, destino].sum())
        else:
            top = ranking_top_k(puntajes(estrategia, todos), vistos, k, desempate)
            audiencia = int((top == destino).any(axis=1).sum())
        precision = float(metricas_prueba.loc[estrategia, "precision"])
        aciertos_prueba = precision * n_ensayos
        bajo, alto = intervalo_wilson(aciertos_prueba, n_ensayos, nivel)
        costo = audiencia * campana["costo_por_contacto_cop"]
        filas.append({"estrategia": "contacto_masivo" if estrategia == "azar" else estrategia, "audiencia": audiencia, "precision_estimada": precision,
                      "precision_ic_inferior": bajo, "precision_ic_superior": alto, "reservas_esperadas": audiencia * precision,
                      "reservas_esperadas_cota_superior": audiencia * alto, "costo_cop": costo,
                      "ingreso_esperado_cop": audiencia * precision * campana["margen_por_reserva_cop"],
                      "ingreso_cota_superior_cop": audiencia * alto * campana["margen_por_reserva_cop"]})
    # Campaña segmentada: solo a los clientes que declaran preferir el tipo del destino y no lo han visitado (la práctica comercial habitual).
    columna_tipo = f"prefiere_{ficha['Type']}"
    audiencia_segmento = int(((datos.usuarios[columna_tipo].to_numpy() == 1) & ~vistos[:, destino]).sum())
    precision = float(metricas_prueba.loc["preferencias", "precision"]); bajo, alto = intervalo_wilson(precision * n_ensayos, n_ensayos, nivel)
    filas.append({"estrategia": "segmento_por_preferencia", "audiencia": audiencia_segmento, "precision_estimada": precision, "precision_ic_inferior": bajo, "precision_ic_superior": alto,
                  "reservas_esperadas": audiencia_segmento * precision, "reservas_esperadas_cota_superior": audiencia_segmento * alto, "costo_cop": audiencia_segmento * campana["costo_por_contacto_cop"],
                  "ingreso_esperado_cop": audiencia_segmento * precision * campana["margen_por_reserva_cop"], "ingreso_cota_superior_cop": audiencia_segmento * alto * campana["margen_por_reserva_cop"]})
    tabla_campana = pd.DataFrame(filas)
    tabla_campana["resultado_esperado_cop"] = tabla_campana["ingreso_esperado_cop"] - tabla_campana["costo_cop"]
    tabla_campana["resultado_cota_superior_cop"] = tabla_campana["ingreso_cota_superior_cop"] - tabla_campana["costo_cop"]
    tabla_campana.insert(0, "destino", f"{ficha['Name']} (ID {int(ficha['DestinationID'])})")
    tabla_campana.to_csv(salida / "negocio_p3_campana.csv", index=False)
    razon = campana["costo_por_contacto_cop"] / campana["margen_por_reserva_cop"]
    resumen["p3"] = {"destino_id": int(ficha["DestinationID"]), "razon_costo_margen_supuesta": razon,
                     "precision_maxima_plausible_dos_torres": float(tabla_campana.query("estrategia == 'dos_torres'")["precision_ic_superior"].iloc[0]),
                     "dos_torres_nunca_recomienda_el_destino_sin_historial": bool(tabla_campana.query("estrategia == 'dos_torres'")["audiencia"].iloc[0] == 0),
                     "supuestos": {"costo_por_contacto_cop": campana["costo_por_contacto_cop"], "margen_por_reserva_cop": campana["margen_por_reserva_cop"]}}
    print(tabla_campana.drop(columns=["destino"]).round(4).to_string(index=False))
    print(f"  Equilibrio: la campaña solo paga si la precisión por contacto supera costo/margen = {razon:.4f}; la cota superior de dos torres es "
          f"{resumen['p3']['precision_maxima_plausible_dos_torres']:.4f}.")

    # ================================================================ P4. Ejemplos de usuarios
    print("== P4. Ejemplos de usuarios ==")
    candidatos = np.flatnonzero(prueba.interacciones_entrenamiento >= 2)
    elegidos = generador.choice(candidatos, size=min(negocio["numero_usuarios_ejemplo"], len(candidatos)), replace=False)
    top_ejemplos = evaluar(puntuar(servicio.modelo, datos, prueba.usuarios), prueba, [k], desempate)["top"]
    filas = []
    nombre_de = lambda d: f"{datos.destinos['Name'].iloc[d]} (ID {int(datos.destinos['DestinationID'].iloc[d])})"
    for fila in elegidos:
        posicion = prueba.usuarios[fila]
        entrenamiento = np.flatnonzero(datos.matriz_entrenamiento[posicion].toarray().ravel() > 0)
        oculto = np.flatnonzero(prueba.relevantes[fila])
        filas.append({"UserID": int(datos.usuarios["UserID"].iloc[posicion]), "preferencias": datos.usuarios["Preferences"].iloc[posicion],
                      "historial_entrenamiento": "; ".join(nombre_de(d) for d in entrenamiento),
                      "recomendaciones_top5": "; ".join(nombre_de(d) for d in top_ejemplos[fila, :5]),
                      "destino_oculto_de_prueba": "; ".join(nombre_de(d) for d in oculto),
                      "acierto_en_top10": bool(prueba.relevantes[fila, top_ejemplos[fila, :k]].any())})
    tabla_ejemplos = pd.DataFrame(filas)
    tabla_ejemplos.to_csv(salida / "negocio_p4_ejemplos_usuarios.csv", index=False)
    print(tabla_ejemplos[["UserID", "preferencias", "historial_entrenamiento", "destino_oculto_de_prueba", "acierto_en_top10"]].to_string(index=False))

    with open(salida / "negocio_resumen.json", "w", encoding="utf-8") as archivo:
        json.dump(resumen, archivo, ensure_ascii=False, indent=2)

    # ================================================================ Figuras
    print("== Figuras ==")
    metricas = pd.read_csv(salida / "metricas_prueba.csv")
    semillas_df = pd.read_csv(salida / "metricas_por_semilla.csv")
    busqueda = pd.read_csv(salida / "busqueda_hiperparametros.csv")
    resumen_semillas = pd.read_csv(salida / "resumen_semillas.csv").set_index("familia")
    historial = pd.DataFrame(servicio.metadatos["historial"])
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9})

    # fig 03: métricas contra K
    figura, ejes = plt.subplots(1, 3, figsize=(13, 3.8))
    for eje, (columna, titulo) in zip(ejes, [("precision", "Precision@K"), ("recall", "Recall@K"), ("ndcg", "NDCG@K")]):
        for modelo, tabla in metricas.groupby("modelo"):
            destacado = modelo in ("dos_torres", "azar")
            eje.plot(tabla["k"], tabla[columna], marker="o", ms=3.5, lw=1.8 if destacado else 1.1, ls="--" if modelo == "azar" else "-", color=COLORES[modelo], label=ETIQUETAS[modelo], zorder=3 if modelo == "dos_torres" else 2)
        eje.set_xscale("log"); eje.set_xticks(recomendacion["valores_de_k"]); eje.set_xticklabels(recomendacion["valores_de_k"])
        eje.set_xlabel("K (destinos mostrados)"); eje.set_title(f"{titulo} en prueba"); estilo_ejes(eje)
    ejes[2].legend(fontsize=7, frameon=False, loc="upper left")
    figura.suptitle("Las curvas de todos los modelos se superponen con la del azar (513 usuarios de prueba, un destino oculto por usuario)", fontsize=10, y=1.02)
    pie(figura); figura.tight_layout(); guardar(figura, figuras, "fig_m3_03_metricas_contra_k.png")

    # fig 04: cobertura y concentración
    principal = metricas.query("k == @k").set_index("modelo").loc[[m for m in ETIQUETAS if m in set(metricas["modelo"])]]
    figura, (eje_a, eje_b) = plt.subplots(1, 2, figsize=(11, 3.6))
    for eje, columna, titulo in ((eje_a, "cobertura", f"Cobertura del catálogo@{k} (fracción de destinos recomendados)"), (eje_b, "gini_recomendaciones", f"Concentración de las recomendaciones@{k} (Gini)")):
        posiciones = np.arange(len(principal))
        eje.barh(posiciones, principal[columna], color=[COLORES[m] for m in principal.index], height=0.6)
        eje.set_yticks(posiciones); eje.set_yticklabels([ETIQUETAS[m] for m in principal.index]); eje.invert_yaxis()
        for p, v in zip(posiciones, principal[columna]):
            eje.text(v + 0.01, p, f"{v:.2f}", va="center", fontsize=8)
        eje.set_xlim(0, 1.1); eje.set_title(titulo, fontsize=9); estilo_ejes(eje); eje.grid(axis="y", alpha=0)
    pie(figura); figura.tight_layout(); guardar(figura, figuras, "fig_m3_04_cobertura_y_concentracion.png")

    # fig 05: t-SNE de los vectores de destino
    from sklearn.manifold import TSNE
    with torch.no_grad():
        vectores = servicio.modelo.vectores_destino().numpy()
    incrustacion = TSNE(n_components=2, perplexity=30, init="pca", random_state=negocio["semilla"]).fit_transform(vectores)
    figura, (eje_a, eje_b) = plt.subplots(1, 2, figsize=(12, 4.8))
    for tipo, color in COLORES_TIPO.items():
        mascara = datos.tipo_destino == tipo
        eje_a.scatter(incrustacion[mascara, 0], incrustacion[mascara, 1], s=9, color=color, label=NOMBRES_TIPO[tipo], alpha=0.8, linewidths=0)
    eje_a.legend(fontsize=7, frameon=False, markerscale=1.8); eje_a.set_title("Coloreado por tipo de destino")
    puntos = eje_b.scatter(incrustacion[:, 0], incrustacion[:, 1], s=9, c=conteos_reales, cmap="viridis", linewidths=0)
    figura.colorbar(puntos, ax=eje_b, label="interacciones de entrenamiento"); eje_b.set_title("Coloreado por número de interacciones de entrenamiento")
    for eje in (eje_a, eje_b):
        eje.set_xticks([]); eje.set_yticks([]); eje.set_xlabel("t-SNE 1"); eje.set_ylabel("t-SNE 2")
    figura.suptitle("Vectores de la torre de destino (1.000 filas del catálogo): el mapa separa los destinos sin interacciones de entrenamiento (vector de ID sin entrenar) "
                    "de los demás, y dentro de cada grupo se ordena por tipo", fontsize=9, y=1.0)
    pie(figura); figura.tight_layout(); guardar(figura, figuras, "fig_m3_05_tsne_vectores_destino.png")

    # fig 06: arquitectura
    figura, eje = plt.subplots(figsize=(11, 4.2)); eje.set_xlim(0, 11); eje.set_ylim(-0.7, 4.2); eje.axis("off")
    def caja(x, y, ancho, alto, texto, color="#eef0fb"):
        eje.add_patch(FancyBboxPatch((x, y), ancho, alto, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec="#555555", lw=0.8))
        eje.text(x + ancho / 2, y + alto / 2, texto, ha="center", va="center", fontsize=8)
    h = servicio.metadatos["hiperparametros"]; d = h["dimension_embedding"]; capas = " → ".join(str(c) for c in h["capas_ocultas"]) or "lineal"
    for fila, (nombre, entrada_id, entrada_x, color) in enumerate((("Usuario", "ID de usuario\n(o «desconocido»)", f"preferencias (5), género,\nadultos, niños  [{datos.caracteristicas_usuario.shape[1]}]", "#e6eefb"),
                                                                    ("Destino", "ID de destino", f"tipo, estado, época,\npopularidad  [{datos.caracteristicas_destino.shape[1]}]", "#fdeee6"))):
        y = 2.5 - 2.0 * fila
        caja(0.2, y + 0.55, 1.9, 0.7, entrada_id, color); caja(0.2, y - 0.25, 1.9, 0.7, entrada_x, color)
        caja(2.6, y + 0.1, 1.5, 0.8, f"embedding\n(dim. {d}) ‖ contenido", color)
        caja(4.6, y + 0.1, 1.9, 0.8, f"MLP de la torre\n{capas} → {d}", color)
        caja(7.0, y + 0.1, 1.5, 0.8, f"vector {'u' if fila == 0 else 'v'}\n(dim. {d})", color)
        for x0, x1 in ((2.1, 2.6), (4.1, 4.6), (6.5, 7.0)):
            eje.annotate("", xy=(x1, y + 0.5), xytext=(x0, y + 0.5), arrowprops={"arrowstyle": "->", "color": "#555555"})
        eje.text(0.2, y + 1.4, f"Torre de {nombre.lower()}", fontsize=9, weight="bold")
    caja(9.0, 1.6, 1.8, 0.9, "puntaje = u · v\n(producto punto)", "#e8f5e9")
    eje.annotate("", xy=(9.0, 2.2), xytext=(8.5, 3.0), arrowprops={"arrowstyle": "->", "color": "#555555"}); eje.annotate("", xy=(9.0, 1.9), xytext=(8.5, 1.0), arrowprops={"arrowstyle": "->", "color": "#555555"})
    eje.text(5.5, -0.45, f"Pérdida {h['perdida'].upper()} con {h['negativos_por_positivo']} negativos por positivo; al entrenar se oculta el ID de usuario con probabilidad {h['probabilidad_olvido_id_usuario']} "
                       f"(así se recomienda a usuarios nuevos).  Parámetros entrenables: {servicio.metadatos['numero_parametros_entrenables']:,}".replace(",", "."), ha="center", fontsize=7.5)
    pie(figura, "Fuente: elaboración propia."); guardar(figura, figuras, "fig_m3_06_arquitectura_dos_torres.png")

    # fig 07: curvas de aprendizaje
    figura, (eje_a, eje_b) = plt.subplots(1, 2, figsize=(11, 3.6))
    eje_a.plot(historial["epoca"], historial["perdida_entrenamiento"], color="#257de0", label="entrenamiento"); eje_a.plot(historial["epoca"], historial["perdida_validacion"], color="#ec4647", label="validación")
    eje_a.set_xlabel("época"); eje_a.set_ylabel(f"pérdida {h['perdida'].upper()}"); eje_a.set_title("Pérdida: la de validación sube mientras la de entrenamiento baja"); eje_a.legend(frameon=False, fontsize=8); estilo_ejes(eje_a)
    eje_b.plot(historial["epoca"], historial["ndcg_validacion"], color="#6a4ce2")
    mejor = servicio.metadatos["mejor_epoca"]
    eje_b.axvline(mejor, color="#666666", ls=":", lw=1); eje_b.text(mejor + 0.2, eje_b.get_ylim()[1] * 0.95, f"época elegida ({mejor})", fontsize=8, va="top")
    eje_b.set_xlabel("época"); eje_b.set_ylabel(f"NDCG@{k} de validación"); eje_b.set_title("NDCG de validación (muy ruidoso: pocos aciertos)")
    eje_b.xaxis.set_major_locator(plt.MaxNLocator(integer=True)); eje_a.xaxis.set_major_locator(plt.MaxNLocator(integer=True)); estilo_ejes(eje_b)
    pie(figura, FUENTE_DATOS + f"  Semilla desplegada: {servicio.metadatos['semilla']}."); figura.tight_layout(); guardar(figura, figuras, "fig_m3_07_curvas_de_aprendizaje.png")

    # fig 08: búsqueda de hiperparámetros
    figura, eje = plt.subplots(figsize=(7.5, 4))
    eje.scatter(busqueda["numero_parametros_entrenables"], busqueda["ndcg_validacion"], s=28, color="#6a4ce2", alpha=0.8, label="configuración probada (una semilla)")
    mejor_fila = busqueda.loc[busqueda["ndcg_validacion"].idxmax()]
    eje.scatter([mejor_fila["numero_parametros_entrenables"]], [mejor_fila["ndcg_validacion"]], s=90, facecolors="none", edgecolors="#191919", lw=1.4, label="la mejor (elegida)")
    media_semillas = resumen_semillas.loc["dos_torres", "ndcg_validacion__mean"]
    eje.axhline(media_semillas, color="#ec4647", ls="--", lw=1.2, label=f"la elegida con 30 semillas (media {media_semillas:.4f})")
    eje.axhline(resumen_semillas.loc["azar", "ndcg_validacion__mean"], color="#8a8a8a", ls=":", lw=1.2, label="azar (media de 30 semillas)")
    eje.set_xscale("log"); eje.set_xlabel("parámetros entrenables"); eje.set_ylabel(f"NDCG@{k} de validación"); eje.legend(frameon=False, fontsize=7.5); estilo_ejes(eje)
    eje.set_title("Búsqueda aleatoria: el máximo se desinfla al repetirlo con otras semillas")
    pie(figura); figura.tight_layout(); guardar(figura, figuras, "fig_m3_08_busqueda_hiperparametros.png")

    # fig 09: 30 semillas
    figura, ejes = plt.subplots(1, 2, figsize=(11, 3.8))
    familias = ["azar", "dos_torres_sin_contenido", "dos_torres"]
    for eje, columna, titulo in zip(ejes, ["ndcg_validacion", "prueba_ndcg"], [f"NDCG@{k} de validación (optimista: la red elige su mejor época con ella)", f"NDCG@{k} de prueba (sin selección: lo que se esperaría en producción)"]):
        datos_cajas = [semillas_df[semillas_df["familia"] == f][columna].dropna().to_numpy() for f in familias]
        cajas = eje.boxplot(datos_cajas, widths=0.45, patch_artist=True, showfliers=False, medianprops={"color": "#191919"})
        for parche, familia in zip(cajas["boxes"], familias):
            parche.set_facecolor(COLORES[familia]); parche.set_alpha(0.55)
        for i, valores in enumerate(datos_cajas, start=1):
            eje.scatter(i + generador.uniform(-0.12, 0.12, len(valores)), valores, s=8, color="#333333", alpha=0.6, zorder=3, linewidths=0)
        eje.set_xticks(range(1, len(familias) + 1)); eje.set_xticklabels([ETIQUETAS[f].replace(" sin contenido", "\nsin contenido") for f in familias]); eje.set_title(titulo, fontsize=8.5); estilo_ejes(eje)
    pie(figura, FUENTE_DATOS + "  Cada punto es una semilla independiente (30 por modelo)."); figura.tight_layout(); guardar(figura, figuras, "fig_m3_09_semillas_independientes.png")

    # fig 10: usuarios nuevos
    figura, eje = plt.subplots(figsize=(8, 3.6))
    for i, fila in tabla_nuevos.iterrows():
        eje.errorbar(fila["tasa_de_acierto"], i, xerr=[[fila["tasa_de_acierto"] - fila["tasa_ic_inferior"]], [fila["tasa_ic_superior"] - fila["tasa_de_acierto"]]], fmt="o", color=COLORES[fila["estrategia"]], capsize=3, lw=1.3)
        eje.text(fila["tasa_ic_superior"] + 0.004, i, f"{fila['usuarios_con_acierto']:.1f}".rstrip("0").rstrip(".") + f" de {int(fila['usuarios'])}", va="center", fontsize=8)
    eje.set_yticks(range(len(tabla_nuevos))); eje.set_yticklabels([ETIQUETAS[e] for e in tabla_nuevos["estrategia"]]); eje.invert_yaxis()
    eje.set_xlabel(f"proporción de usuarios nuevos con al menos un acierto en el top-{k} (intervalo de Wilson al {int(nivel * 100)} %)"); eje.set_xlim(0, max(0.15, tabla_nuevos["tasa_ic_superior"].max() + 0.04))
    eje.set_title("Usuarios nuevos: los intervalos se solapan por completo"); estilo_ejes(eje); eje.grid(axis="x", alpha=0.25); eje.grid(axis="y", alpha=0)
    pie(figura); figura.tight_layout(); guardar(figura, figuras, "fig_m3_10_usuarios_nuevos.png")
    print("Listo.")


if __name__ == "__main__":
    main()
