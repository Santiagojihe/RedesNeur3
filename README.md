# Trabajo 3: Redes neuronales para series de tiempo, imágenes y recomendación

Sistema inteligente para una empresa de transporte intermunicipal: **(1)** pronóstico de demanda por ruta a 30 días y
dimensionamiento de flota y conductores; **(2)** clasificación de conducción distractiva a partir de imágenes;
**(3)** recomendación de destinos (módulo del resto del equipo). Curso Redes Neuronales y Algoritmos Bioinspirados,
Universidad Nacional de Colombia, 2026-02.

## Instalación

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt   # Python 3.13; PyTorch con CUDA 13.0 (para CPU, cambie el índice en requirements.txt)
```

Los datos procesados y los modelos entrenados están en el repositorio: **nada de lo siguiente requiere internet**
(salvo la descarga inicial opcional de los datos crudos).

## Estructura

| Carpeta | Contenido |
|---|---|
| `configuraciones/` | YAML de cada módulo: arquitectura, tasa de aprendizaje, regularización, épocas, cuantiles, parámetros operativos, umbral de alerta. Todo se puede cambiar con `--fijar clave=valor`. |
| `modulo1_demanda/` | Descarga (SoQL), series, calendario, modelos de referencia, MLP, red recurrente, evaluación con origen rodante, flota y conductores. |
| `modulo2_conduccion/` | Inventario de imágenes, partición sin fuga, regresión logística, CNN desde cero, EfficientNet-B0 con ajuste fino, Grad-CAM, alertas. |
| `utilidades_comunes/` | Configuración, semillas y rutas. |
| `aplicacion_web/` | Aplicación Streamlit (usa los modelos guardados). |
| `datos/procesados/`, `datos/externos/` | Datos que usan los modelos (versionados). `datos/crudos/` no se versiona. |
| `modelos_entrenados/` | Pesos y metadatos de los modelos finales (`completo/`) y de demostración. |
| `resultados/` | Tablas, figuras y métricas regenerables desde el código. |

## Ejecución con un solo comando

| Qué | Comando | Tiempo aprox. |
|---|---|---|
| Módulo 1, demostración | `python -m modulo1_demanda.ejecutar_experimento --modo demostracion` | ~30 s |
| Módulo 1, completo (24 configuraciones por familia + 30 semillas) | `python -m modulo1_demanda.ejecutar_experimento` | ~15 min (GPU) |
| Módulo 1, preguntas de negocio y figuras | `python -m modulo1_demanda.preguntas_negocio_y_figuras` | < 1 min |
| Módulo 2, demostración | `python -m modulo2_conduccion.ejecutar_experimento --modo demostracion` | ~45 s (GPU) |
| Módulo 2, completo (8 configuraciones por red, una corrida cada una + 30 semillas de la mejor) | `python -m modulo2_conduccion.ejecutar_experimento` | ~2 h 50 min (RTX 3060 Ti; depende de qué red gane la búsqueda) |
| Módulo 2, figuras (Grad-CAM, matriz de confusión, umbrales) | `python -m modulo2_conduccion.figuras_resultados_imagenes` | < 1 min |
| Aplicación web | `streamlit run aplicacion_web/aplicacion.py` | — |

**Semillas del módulo 2.** Cada configuración de la búsqueda de cada red se entrena una vez; la mejor configuración de
**cada** red recibe las 30 semillas (1000-1029). El experimento principal entrena las semillas de la mejor red por F1 macro de
validación (la CNN); las de la EfficientNet-B0 se corrieron aparte, sin repetir la búsqueda, y se integraron así:

```bash
python -m modulo2_conduccion.semillas_transferencia             # 30 semillas de la EfficientNet-B0 (~2 h 45 min en una GPU de 4 GB)
python -m modulo2_conduccion.integrar_semillas_transferencia    # integra a resultados/modulo2/completo/ (con copia de seguridad)
python -m modulo2_conduccion.figuras_resultados_imagenes
```

Con `--fijar corridas_independientes.familias_con_semillas=todas`, el experimento principal da 30 semillas a ambas redes en una sola corrida.

**Reanudación del módulo 2.** La corrida completa guarda cada configuración de la búsqueda y cada semilla en
`resultados/modulo2/completo/puntos_de_control/`; si se interrumpe, basta relanzar el mismo comando y continúa donde
iba (se descartan solos si cambia la configuración). `--reiniciar` obliga a empezar de cero.

Los scripts de figuras aceptan `--modo demostracion`; en ese caso escriben en `resultados/moduloN/figuras/demostracion/` y
`resultados/moduloN/tablas/demostracion/`, sin tocar las salidas del modo completo. La aplicación usa los modelos
`completo` si existen y, si no, los de demostración.

**Modificación en vivo** (ejemplos; no hay que editar código):

```bash
python -m modulo1_demanda.ejecutar_experimento --modo demostracion --omitir_busqueda --familias secuencial \
       --fijar red_secuencial.tipo_celda_recurrente=gru --fijar red_secuencial.tasa_aprendizaje=0.003
python -m modulo1_demanda.preguntas_negocio_y_figuras --fijar operacion.ocupacion_objetivo=0.75 --columna_planeacion cuantil_0.95
python -m modulo2_conduccion.ejecutar_experimento --modo demostracion --omitir_busqueda --familias transferencia \
       --fijar red_transferencia.tasa_aprendizaje=0.002 --fijar alertas.costo_relativo_distraccion_no_detectada=10
```

## Reconstrucción de los datos (opcional, requiere internet)

```bash
python -m modulo1_demanda.descargar_datos_supertransporte   # agrega ~49 M de registros en el servidor (SoQL)
python -m modulo1_demanda.calendario_colombia                 # festivos (Ley 51 de 1983), puentes, temporadas
python -m modulo1_demanda.construir_series                    # serie diaria, anómalos e imputación causal
python -m modulo1_demanda.analisis_descriptivo                # hipótesis y figuras descriptivas
# Módulo 2: descargar el zip de Mendeley Data (DOI 10.17632/mzb4b6dff3.1, SHA-256 427fec9d...af41c8c) y
# descomprimirlo en datos/crudos/modulo2_conduccion/extraido/
python -m modulo2_conduccion.preparar_imagenes                # inventario, hashes y copias de 256 px
python -m modulo2_conduccion.particion_sin_fuga               # grupos de escena y verificación de fuga
python -m modulo2_conduccion.analisis_descriptivo_imagenes
```

## Semillas


- Semilla global de búsquedas: `2026` (`busqueda_hiperparametros.semilla_busqueda`); partición de imágenes: `2026`.
- Corridas independientes: semillas `1000, 1001, ..., 1029` (`corridas_independientes.semilla_base` + índice).
- Se despliega la semilla con mejor métrica de **validación**; la prueba no interviene en ninguna selección.
