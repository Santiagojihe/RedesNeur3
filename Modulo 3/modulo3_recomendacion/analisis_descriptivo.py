"""Análisis descriptivo del módulo 3: cola larga, usuarios con pocas interacciones y contraste de hipótesis.

  (desde la carpeta "Modulo 3")  python -m modulo3_recomendacion.analisis_descriptivo

Entrada : datos_procesados/ (salida de preparar_datos.py)
Salida  : resultados/figuras/fig_m3_01_distribucion_interacciones.png, fig_m3_02_senal_en_calificaciones.png
          resultados/tablas/tabla_m3_distribucion_interacciones.csv, tabla_m3_contraste_hipotesis.csv

Hipótesis (formuladas antes de mirar los resultados; cada una dice qué esperaríamos si los datos fueran reales):
  H1  La calificación es mayor cuando el tipo del destino coincide con una preferencia declarada del usuario.
  H2  Los usuarios interactúan con destinos de sus tipos preferidos más de lo que ocurriría por azar.
  H3  La calificación sube con la popularidad del destino.
  H4  Los destinos más populares reciben más interacciones.
  H5  La calificación depende del tipo de destino.
  H6  Las interacciones se concentran en pocos destinos (cola larga) más de lo que ocurriría repartiéndolas al azar.
  D1  (diagnóstico) Las calificaciones no son uniformes entre 1 y 5.

Una hipótesis "se confirma" si su valor p ajustado por Bonferroni (7 contrastes) es menor que el nivel de significancia.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from modulo3_recomendacion.comun import (DIRECTORIO_FIGURAS_MODULO3, DIRECTORIO_TABLAS_MODULO3, FUENTE_DATOS, asegurar_directorios_de_salida,
                                         cargar_tablas_procesadas, configuracion_desde_linea_de_comandos)


def coeficiente_de_gini(valores: np.ndarray) -> float:
    ordenados = np.sort(valores.astype(float))
    n = len(ordenados)
    return float((2 * np.arange(1, n + 1) - n - 1) @ ordenados / (n * ordenados.sum()))


def participacion_del_decil_superior(conteos: np.ndarray) -> float:
    ordenados = np.sort(conteos)[::-1]
    return float(ordenados[: max(1, len(ordenados) // 10)].sum() / ordenados.sum())


def intervalo_bootstrap_diferencia_de_medias(a: np.ndarray, b: np.ndarray, remuestreos: int, generador: np.random.Generator) -> tuple[float, float]:
    diferencias = [generador.choice(a, len(a)).mean() - generador.choice(b, len(b)).mean() for _ in range(remuestreos)]
    return float(np.percentile(diferencias, 2.5)), float(np.percentile(diferencias, 97.5))


def main() -> None:
    configuracion = configuracion_desde_linea_de_comandos(__doc__)
    asegurar_directorios_de_salida()
    alfa = configuracion["analisis"]["nivel_significancia"]
    remuestreos = configuracion["analisis"]["remuestreos_bootstrap"]
    generador = np.random.default_rng(configuracion["analisis"]["semilla_analisis"])
    tablas = cargar_tablas_procesadas()
    interacciones, usuarios, destinos = tablas["interacciones"], tablas["usuarios"], tablas["destinos"]
    tipos = sorted(destinos["Type"].unique())
    columnas_preferencia = {tipo: f"prefiere_{tipo}" for tipo in tipos}

    # --- Distribución de interacciones (cola larga) -----------------------------------------------------------------
    por_usuario = interacciones["UserID"].value_counts().reindex(usuarios["UserID"], fill_value=0)
    por_destino = interacciones["DestinationID"].value_counts().reindex(destinos["DestinationID"], fill_value=0)
    filas = []
    for entidad, serie in (("usuario", por_usuario), ("destino", por_destino)):
        for numero, cantidad in serie.value_counts().sort_index().items():
            filas.append({"entidad": entidad, "interacciones": int(numero), "cantidad_de_entidades": int(cantidad)})
    pd.DataFrame(filas).to_csv(DIRECTORIO_TABLAS_MODULO3 / "tabla_m3_distribucion_interacciones.csv", index=False)
    pocas = {"usuarios_sin_interacciones": int((por_usuario == 0).sum()), "usuarios_con_1": int((por_usuario == 1).sum()),
             "usuarios_con_2": int((por_usuario == 2).sum()), "usuarios_con_3_o_mas": int((por_usuario >= 3).sum())}

    # --- Tabla unida para los contrastes ----------------------------------------------------------------------------
    unida = interacciones.merge(usuarios, on="UserID").merge(destinos, on="DestinationID")
    unida["coincide_preferencia"] = [bool(fila[columnas_preferencia[tipo]]) for tipo, (_, fila) in zip(unida["Type"], unida.iterrows())]
    contrastes = []

    def registrar(codigo, descripcion, estadistico, valor, inferior, superior, p_valor):
        contrastes.append({"hipotesis": codigo, "descripcion": descripcion, "estadistico": estadistico, "valor": valor, "ic95_inferior": inferior,
                           "ic95_superior": superior, "p_valor": p_valor})

    # H1: calificación según coincidencia con la preferencia
    con, sin = unida.loc[unida["coincide_preferencia"], "Calificacion"].to_numpy(), unida.loc[~unida["coincide_preferencia"], "Calificacion"].to_numpy()
    inferior, superior = intervalo_bootstrap_diferencia_de_medias(con, sin, remuestreos, generador)
    registrar("H1", f"Calificación media si el tipo coincide con la preferencia (n={len(con)}) menos si no coincide (n={len(sin)})",
              "diferencia de medias", float(con.mean() - sin.mean()), inferior, superior, float(stats.ttest_ind(con, sin, equal_var=False).pvalue))

    # H2: elección de tipos preferidos frente al azar (cada interacción tiene su probabilidad esperada de coincidir)
    tipos_por_destino = destinos["Type"].value_counts(normalize=True)
    probabilidad_azar = unida[[columnas_preferencia[t] for t in tipos]].to_numpy() @ tipos_por_destino.reindex(tipos).to_numpy()
    observadas, esperadas = int(unida["coincide_preferencia"].sum()), float(probabilidad_azar.sum())
    z = (observadas - esperadas) / np.sqrt((probabilidad_azar * (1 - probabilidad_azar)).sum())
    registrar("H2", f"Fracción de interacciones con tipo preferido: observada {observadas / len(unida):.3f} frente a {esperadas / len(unida):.3f} esperada por azar",
              "razón observada/esperada", observadas / esperadas, np.nan, np.nan, float(2 * stats.norm.sf(abs(z))))

    # H3 y H4: popularidad
    rho3, p3 = stats.spearmanr(unida["Popularity"], unida["Calificacion"])
    registrar("H3", "Correlación de Spearman entre la popularidad del destino y la calificación", "rho de Spearman", float(rho3), np.nan, np.nan, float(p3))
    rho4, p4 = stats.spearmanr(destinos.set_index("DestinationID")["Popularity"].reindex(por_destino.index), por_destino)
    registrar("H4", "Correlación de Spearman entre la popularidad del destino y su número de interacciones", "rho de Spearman", float(rho4), np.nan, np.nan, float(p4))

    # H5: calificación por tipo de destino
    grupos = [unida.loc[unida["Type"] == tipo, "Calificacion"].to_numpy() for tipo in tipos]
    h5 = stats.kruskal(*grupos)
    registrar("H5", "Prueba de Kruskal-Wallis de la calificación entre los tipos de destino", "H de Kruskal-Wallis", float(h5.statistic), np.nan, np.nan, float(h5.pvalue))

    # H6: concentración frente a repartir las interacciones al azar entre los destinos
    conteos = por_destino.to_numpy()
    observado_gini, observado_decil = coeficiente_de_gini(conteos), participacion_del_decil_superior(conteos)
    simulados = np.array([participacion_del_decil_superior(generador.multinomial(conteos.sum(), np.full(len(conteos), 1 / len(conteos)))) for _ in range(remuestreos)])
    p6 = float((simulados >= observado_decil).mean())
    registrar("H6", f"Participación del 10 % de destinos más visitados: observada {observado_decil:.3f}; al azar {simulados.mean():.3f} (Gini observado {observado_gini:.3f})",
              "participación del decil superior", observado_decil, float(np.percentile(simulados, 2.5)), float(np.percentile(simulados, 97.5)), p6)

    # D1: uniformidad de las calificaciones
    frecuencias = unida["Calificacion"].value_counts().sort_index()
    d1 = stats.chisquare(frecuencias.to_numpy())
    registrar("D1", f"Chi-cuadrado de las calificaciones frente a una distribución uniforme ({dict(frecuencias.items())})", "chi-cuadrado",
              float(d1.statistic), np.nan, np.nan, float(d1.pvalue))
    tabla_contrastes = pd.DataFrame(contrastes)
    # Se contrastan 7 hipótesis sobre los mismos datos: con alfa = 0,05 una de cada 20 saldría "significativa" por azar. Se corrige con Bonferroni.
    tabla_contrastes["p_valor_ajustado_bonferroni"] = (tabla_contrastes["p_valor"] * len(tabla_contrastes)).clip(upper=1.0)
    tabla_contrastes["se_confirma"] = np.where(tabla_contrastes["p_valor_ajustado_bonferroni"] < alfa, "Sí", "No")
    tabla_contrastes.to_csv(DIRECTORIO_TABLAS_MODULO3 / "tabla_m3_contraste_hipotesis.csv", index=False)

    # --- Figura 1: cola larga ---------------------------------------------------------------------------------------
    figura, ejes = plt.subplots(1, 3, figsize=(15, 4.3))
    for eje, serie, nombre in ((ejes[0], por_usuario, "usuario"), (ejes[1], por_destino, "destino")):
        distribucion = serie.value_counts().sort_index()
        eje.bar(distribucion.index, distribucion.values, color="#4C78A8")
        eje.set_xlabel(f"Interacciones por {nombre}"); eje.set_ylabel(f"Número de {nombre}s"); eje.set_title(f"Interacciones por {nombre}")
        eje.set_xticks(distribucion.index)
        for x, y in zip(distribucion.index, distribucion.values):
            eje.text(x, y, str(y), ha="center", va="bottom", fontsize=8)
    eje = ejes[2]
    acumulado = np.cumsum(np.sort(conteos)[::-1]) / conteos.sum()
    posiciones = np.arange(1, len(conteos) + 1) / len(conteos)
    simulaciones = np.array([np.cumsum(np.sort(generador.multinomial(conteos.sum(), np.full(len(conteos), 1 / len(conteos))))[::-1]) / conteos.sum() for _ in range(200)])
    eje.fill_between(posiciones, np.percentile(simulaciones, 2.5, axis=0), np.percentile(simulaciones, 97.5, axis=0), color="grey", alpha=0.35, label="Reparto al azar (IC 95 %)")
    eje.plot(posiciones, acumulado, color="#E45756", label="Observado")
    eje.set_xlabel("Fracción de destinos (de más a menos visitados)"); eje.set_ylabel("Fracción acumulada de interacciones")
    eje.set_title("Concentración de las interacciones"); eje.legend(fontsize=8)
    figura.suptitle(f"Distribución de interacciones por usuario y por destino. {FUENTE_DATOS}", fontsize=9)
    figura.tight_layout(); figura.savefig(DIRECTORIO_FIGURAS_MODULO3 / "fig_m3_01_distribucion_interacciones.png", dpi=150); plt.close(figura)

    # --- Figura 2: señal en las calificaciones ----------------------------------------------------------------------
    figura, ejes = plt.subplots(1, 2, figsize=(12, 4.3))
    eje = ejes[0]
    resumen_tipo = unida.groupby("Type")["Calificacion"].agg(["mean", "std", "count"]).reindex(tipos)
    error = 1.96 * resumen_tipo["std"] / np.sqrt(resumen_tipo["count"])
    eje.errorbar(range(len(tipos)), resumen_tipo["mean"], yerr=error, fmt="o", color="#4C78A8", capsize=4, label="Por tipo de destino")
    eje.axhline(unida["Calificacion"].mean(), color="grey", ls="--", label="Media general")
    eje.axhline(con.mean(), color="#54A24B", ls=":", label="Tipo coincide con preferencia")
    eje.axhline(sin.mean(), color="#E45756", ls=":", label="No coincide")
    eje.set_xticks(range(len(tipos))); eje.set_xticklabels(tipos); eje.set_ylabel("Calificación media (± IC 95 %)"); eje.set_ylim(1, 5)
    eje.set_title("Calificación media por tipo de destino"); eje.legend(fontsize=8)
    eje = ejes[1]
    eje.bar(frecuencias.index, frecuencias.values, color="#4C78A8", label="Observado")
    eje.axhline(frecuencias.sum() / 5, color="#E45756", ls="--", label="Uniforme (esperado)")
    eje.set_xlabel("Calificación"); eje.set_ylabel("Interacciones"); eje.set_title("Distribución de las calificaciones"); eje.legend(fontsize=8)
    figura.suptitle(f"¿Hay señal que aprender en las calificaciones? {FUENTE_DATOS}", fontsize=9)
    figura.tight_layout(); figura.savefig(DIRECTORIO_FIGURAS_MODULO3 / "fig_m3_02_senal_en_calificaciones.png", dpi=150); plt.close(figura)

    print(f"Usuarios por número de interacciones: {pocas}")
    print(tabla_contrastes[["hipotesis", "estadistico", "valor", "p_valor", "p_valor_ajustado_bonferroni", "se_confirma"]].round(4).to_string(index=False))
    print(f"Figuras en {DIRECTORIO_FIGURAS_MODULO3}; tablas en {DIRECTORIO_TABLAS_MODULO3}")


if __name__ == "__main__":
    main()
