# Notas técnicas de los módulos 1 y 2 (insumo para el reporte)

Este documento resume las decisiones, los hallazgos sobre los datos, la fundamentación matemática y los
hallazgos para la sección «Cacería de la alucinación». Las cifras provienen de los archivos citados entre
paréntesis; todas se regeneran con los comandos del README.

---

## Módulo 1. Pronóstico de demanda y planeación de la operación

### Datos

- Conjunto: *Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera*,
  Superintendencia de Transporte, datos.gov.co, identificador `eh75-8ah6`. **49.202.812 registros, 10 variables**
  (`datos/procesados/modulo1/resumen_conjunto_supertransporte.json`, consultado el 10-dic-2026).
- DIVIPOLA: tabla `gdxc-w37w` de datos.gov.co, atribuida al DANE (`datos/externos/divipola_municipios_dane.csv`).
- Rutas analizadas (4 corredores, ambos sentidos = 8 series): Villavicencio (50001) ↔ Bogotá (11001),
  Pereira (66001) ↔ Armenia (63001), Pasto (52001) ↔ Ipiales (52356), Cali (76001) ↔ Bogotá (11001).
  Criterio: las rutas de mayor volumen cuyo sentido de regreso también se reporta, con duraciones distintas
  (1 h a 10 h) para que el dimensionamiento cubra rutas cortas y largas.
- Periodo de las series: 2021-01-01 a 2026-03-30 (el 31-mar-2026 ya es un reporte parcial).
- Agregación en el servidor con SoQL por ruta, tipo de despacho, terminal, clase de vehículo y día: 58.334 filas.

### Inconsistencias entre el diccionario y los datos (documentadas)

| Variable | Diccionario | Datos observados |
|---|---|---|
| `clase_vehiculo` | «Identificador numérico dado por el RUNT» | Texto: BUS, BUSETA, MICROBUS, CAMIONETA, CAMPERO, AUTOMOVIL |
| `nivel_servicio` | «1 BASICO - CORRIENTE 2 LUJO 3 CORRIENTE DIRECTO» | Texto: BASICO, LUJO y **PREFERENCIAL DE LUJO** (categoría no listada) |
| `tipo_despacho` | «1 = origen, 2 = tránsito» | Texto: ORIGEN, TRANSITO |
| `municipio_destino_ruta` | «Código Divipola del **departamento** de destino» | Códigos de **municipio** de 5 dígitos (p. ej. 11001) |
| `fecha_despacho` | «Datos disponibles desde 1 de enero de 2021» | Registros desde 2019-08-04 y fechas imposibles: 2202-02, 2222-09, **6202-04-13** |
| Cobertura | Serie diaria desde 2021 | **Ene-oct 2024 casi vacío** (≈3.500 registros/mes frente a ≈1.000.000) y **dic-2025** con 13.286 registros |

Consecuencias: (1) días faltantes ≠ cero pasajeros; (2) la prueba no puede incluir el fin de año 2025, por eso es
ene-mar 2026 (regreso de vacaciones, puentes de Reyes y San José, inicio de Semana Santa).

### Construcción de la serie objetivo

- `y_{r,d}` = suma de `pasajeros` con `tipo_despacho = ORIGEN` de todas las terminales y clases de la ruta r el día d.
  Los registros en TRÁNSITO (pasajeros que suben en terminales intermedias) se excluyen: en Cali↔Bogotá son
  2,7 y 3,6 millones de pasajeros, más que los de origen (`tabla_m1_resumen_rutas.csv`).
- Despachos con cero pasajeros: 14,0 % en Villavicencio→Bogotá y 13,1 % en sentido contrario, frente a 0,6-3,7 % en
  las demás rutas. No alteran la suma de pasajeros, pero inflarían la cuenta de despachos (ocupación).
- Anómalos (detección secuencial y causal): día con valor < 25 % o > 4 veces la mediana de los últimos 28 días
  **válidos**; un cambio sostenido 56 días seguidos se acepta como cambio de nivel.
- Imputación (solo para las entradas): valor de 52·k semanas antes con factor de nivel. Nunca se usa como objetivo.
- Excluidos de la pérdida y de las métricas: faltantes, anómalos y el Paro Nacional (28-abr a 30-jun de 2021).

### Hipótesis (contraste en entrenamiento, `tabla_m1_contraste_hipotesis.csv`, fig. `fig_m1_03`)

Razón de demanda sobre la media anual de la ruta (IC 95 % bootstrap). Referencia: martes-miércoles normales = 0,87.

| Hipótesis | Razón | ¿Se confirma? |
|---|---|---|
| H1 viernes > mar-mié | 1,01 vs 0,87 | Sí (en Pasto-Ipiales, Bogotá-Villavicencio y Pereira-Armenia el pico es el viernes/sábado; en Armenia-Pereira y Villavicencio-Bogotá, el domingo) |
| H2 puentes festivos / víspera / regreso | 1,12 / 1,28 / 1,17 | Sí: la víspera es el día de mayor demanda relativa |
| H3 vacaciones escolares (sin fin de año) | 1,14 | Sí |
| H4 Semana Santa | 1,16 | Sí |
| H5 fin de año / regreso de enero | 1,26 / 1,20 | Sí |
| H6 recuperación pospandemia | nivel 2021 = 0,68 del de 2023; 2022 = 0,97 | Sí: recuperación completa en 2022 |

Nota metodológica: con la razón sobre la media móvil centrada de 28 días, «fin de año» da 1,02 (no significativo)
porque la media móvil sube con la temporada y la absorbe. Para temporadas largas se usa la media anual.

### Modelos (misma ventana, mismos orígenes y mismas particiones para todos)

- Particiones sobre los días objetivo: entrenamiento hasta 2025-06-30; validación 2025-07-01 a 2025-11-29
  (orígenes diarios); prueba 2026-01-01 a 2026-03-30 (orígenes rodantes semanales, H = 30).
- Referencias: ingenuo estacional (misma semana anterior); regresión de Poisson (GLM log) con rezagos y
  calendario, con 4 valores de regularización; Holt-Winters amortiguado con estacionalidad semanal sobre log(1+y).
- Redes: modelo **global** (un solo modelo para las 8 rutas; la ruta entra como one-hot): comparte los
  patrones de calendario entre rutas, multiplica las muestras por 8 y permite aprender temporadas raras (Semana
  Santa aparece pocas veces por ruta). Cada muestra se escala por la media de los últimos 364 días de la ruta.
  - MLP sobre la ventana de rezagos aplanada + calendario futuro + ruta.
  - Red recurrente (LSTM o GRU, elegido en la búsqueda) que codifica el historial, más una cabeza densa compartida por cada día futuro.
- Salida: log-tasa de Poisson y 4 cuantiles no cruzados (P50, P75, P90, P95). Búsqueda aleatoria de 24
  configuraciones por familia (Bergstra y Bengio, 2012): con 8-11 hiperparámetros, la búsqueda aleatoria explora
  más valores distintos de los hiperparámetros importantes que una rejilla del mismo costo.

### Fundamentación matemática (resumen)

**Pérdida para conteos.** Si y ~ Poisson(λ), p(y|λ) = λ^y e^{-λ} / y!. La log-verosimilitud negativa es
−log p = λ − y log λ + log y!. Con λ = s·e^{η} (s = escala de la ruta, η = salida de la red):
ℓ(η) = s e^{η} − y(η + log s) + cte. Al dividir por s (para que las rutas grandes no dominen):
ℓ/s = e^{η} − (y/s) η + cte, que es la pérdida implementada. Su gradiente, ∂ℓ/∂η = e^{η} − y/s, se anula cuando
e^{η} = y/s: la red estima la media condicional. Se prefiere a MSE porque la varianza de un conteo crece con su
media (heterocedasticidad) y porque garantiza λ > 0.

**Pérdida cuantílica.** Si se busca q que minimice E[ρ_τ(Y − q)] con ρ_τ(u) = max(τu, (τ−1)u):
d/dq E[ρ_τ(Y−q)] = −τ P(Y > q) + (1−τ) P(Y ≤ q) = F(q) − τ = 0 ⇒ q = F^{-1}(τ). Equivale a la máxima verosimilitud
de una distribución de Laplace asimétrica (Koenker y Bassett, 1978; Yu y Moyeed, 2001).

**LSTM** (Hochreiter y Schmidhuber, 1997), para la entrada x_t y el estado anterior (h_{t−1}, c_{t−1}):
f_t = σ(W_f x_t + U_f h_{t−1} + b_f); i_t = σ(W_i x_t + U_i h_{t−1} + b_i); o_t = σ(W_o x_t + U_o h_{t−1} + b_o);
c̃_t = tanh(W_c x_t + U_c h_{t−1} + b_c); c_t = f_t ⊙ c_{t−1} + i_t ⊙ c̃_t; h_t = o_t ⊙ tanh(c_t).
**GRU** (Cho et al., 2014): z_t = σ(W_z x_t + U_z h_{t−1}); r_t = σ(W_r x_t + U_r h_{t−1});
h̃_t = tanh(W x_t + U(r_t ⊙ h_{t−1})); h_t = (1 − z_t) ⊙ h_{t−1} + z_t ⊙ h̃_t.

**Métricas.** MASE = MAE / [ (1/(n−7)) Σ_{t>7} |y_t − y_{t−7}| ] con el denominador calculado en entrenamiento
(Hyndman y Koehler, 2006). Cobertura_τ = (1/N) Σ 1{y ≤ q̂_τ}. Pérdida cuantílica = (1/N) Σ ρ_τ(y − q̂_τ).

**Flota y conductores** (`dimensionamiento_operacion.py`): D_s = ⌈ŷ_s / (sillas · ocupación)⌉;
T_c = 2(t_viaje + t_terminal); V = horas_operación / T_c; F = ⌈max(D_AB, D_BA) / V⌉ (1 + reserva);
horas de conducción H = Σ_s D_s · t_viaje · c, con c = 2 si t_viaje > 8 h;
conductores en turno = ⌈H / (fracción en conducción · 42/6)⌉; en nómina =
⌈max(H_semana pico / (fracción · 42), conductores en turno del día pico) / (1 − ausentismo)⌉. La segunda cota garantiza que
el día pico estén cubiertos todos los turnos a la vez (los descansos se programan en días de baja demanda).
Elección del cuantil: con costo c_u por pasajero no atendido y c_o por unidad de capacidad sobrante, el cuantil
óptimo es τ* = c_u / (c_u + c_o) (problema del vendedor de periódicos).

**Normativa citada (fuentes primarias):**
- Código Sustantivo del Trabajo, art. 161, modificado por la Ley 2101 de 2021: jornada máxima de 42 horas
  semanales desde julio de 2026 (reducción gradual 47-46-44-42).
- Resolución 315 de 2013 del Ministerio de Transporte, art. 6: los recorridos de más de 8 horas entre origen y
  destino deben contar con un segundo conductor, y las empresas deben garantizar los descansos necesarios. **No**
  fija un número máximo de horas de conducción (verificado en el texto, normograma de Colpensiones).
- **Reserva de flota (10 %): es un supuesto, no una norma.** La Resolución 315 de 2013 establece que el mantenimiento es
  preventivo y correctivo (art. 3) y un protocolo de alistamiento de los vehículos (art. 4), pero no fija un porcentaje de
  vehículos de reserva (se consultaron esos dos artículos en el normograma el 11-dic-2026; no aparece ninguno; conviene releer la resolución completa antes de entregar). El 10 % es una holgura de planeación de los autores.
  Igual ocurre con las sillas por clase de vehículo, la ocupación objetivo, la duración de los viajes, el tiempo en terminal, el
  ausentismo, la fracción de jornada en conducción y los costos: todos están en `modulo1_demanda.yaml` marcados como SUPUESTO.
  Los únicos valores tomados de una norma son la jornada de 42 horas semanales (CST art. 161, Ley 2101 de 2021) y el segundo
  conductor en recorridos de más de 8 horas (Res. 315 de 2013, art. 6).
- Ley 51 de 1983: traslado de festivos al lunes. Decreto 1075 de 2015, art. 2.4.3.4.1: calendario académico.

### Resultados en prueba (ene-mar 2026, 9 orígenes semanales × 8 rutas, 2.096 días-ruta evaluados)

Fuente: `resultados/modulo1/completo/metricas_agregadas_prueba.csv`, `resumen_semillas.csv` y las tablas `tabla_m1_*`.

| Modelo | Parámetros | Config. probadas | MASE | MAE | RMSE | Cobertura P90 | Pérdida cuantílica P90 |
|---|---|---|---|---|---|---|---|
| Ingenuo estacional | 0 | 1 | 1,221 | 373 | 637 | 0,920 | 119,0 |
| Regresión de Poisson (rezagos + calendario) | 30 | 4 | 0,925 | 276 | 419 | 0,876 | 69,5 |
| Holt-Winters amortiguado | 96 (12 por ruta) | 1 | 0,904 | 277 | 441 | 0,942 | 80,1 |
| MLP (semilla desplegada) | 431.510 | 24 | 0,815 | 250 | 411 | 0,856 | 62,8 |
| **LSTM (semilla desplegada)** | 84.229 | 24 | **0,739** | **236** | **388** | 0,843 | **54,1** |

30 semillas (1000-1029), en prueba: MLP MASE 0,808 ± 0,035 (mín. 0,750, máx. 0,890); LSTM 0,738 ± 0,017
(mín. 0,700, máx. 0,770). La peor semilla de la LSTM (0,770) es mejor que la mejor referencia (0,904). La semilla
desplegada es la de menor MASE de **validación**, no la de prueba.

- Por horizonte (MASE, días 1-7 / 8-14 / 15-30): LSTM 0,741 / 0,734 / 0,740; MLP 0,851 / 0,905 / 0,760;
  Holt-Winters 0,773 / 0,818 / 0,999; Poisson 0,908 / 0,902 / 0,942; ingenuo 1,019 / 1,208 / 1,315. Las redes no se
  degradan con el horizonte porque son directas (salida MIMO) y reciben el calendario futuro. Holt-Winters es
  competitivo en la primera semana y se degrada después.
- **Calibración**: la cobertura del P90 de las redes (0,84-0,87) está por debajo del 0,90 nominal. Las redes son
  algo sobreconfiadas, sobre todo en Ipiales→Pasto (0,68) y Villavicencio→Bogotá (0,67). Holt-Winters, calibrado
  con los residuos de validación, cubre el 0,94, pero con bandas más anchas (mayor pérdida cuantílica). Mejora
  posible: recalibrar los cuantiles de la red con los residuos de validación (como se hizo con las referencias).
- **Ruta más difícil, Villavicencio→Bogotá** (MASE ≈ 1,1 para todos los modelos). En los días de prueba, ≈ 30 % de
  los despachos (≈ 65-70 de ≈ 210) se reportan con **0 pasajeros** cada ~4 días (p. ej. 1, 5, 9, 13 y 14 de febrero de
  2026), frente a 0-3 % en los demás días; ese día los pasajeros caen de ~3.200 a ~1.400 sin cambio en los despachos.
  Es una rotación de reporte (probablemente una empresa que despacha sin registrar pasajeros), no demanda. La serie
  observada **subestima** la demanda esos días y ningún modelo puede anticiparlo. Mejora posible: imputar los
  pasajeros de los despachos con cero.
- El viernes 27-feb-2026 Villavicencio→Bogotá registra 5.390 pasajeros (2,3 veces la mediana del mes) y el
  sentido contrario también sube; no supera el umbral de anomalía (4 veces) y se conserva.

### Respuestas a las preguntas de negocio (próximos 30 días: 31-mar a 29-abr de 2026, LSTM)

Fuente: `tabla_m1_resumen_flota_y_nomina_30_dias.csv`, `tabla_m1_temporada_alta.csv`, `tabla_m1_sensibilidad_flota.csv`,
`tabla_m1_decision_segun_costo_relativo.csv`, `tabla_m1_valor_del_pronostico_prueba.csv`. Clase de vehículo: la
dominante en los despachos del corredor (microbús en Villavicencio, Pereira y Pasto; bus en Cali-Bogotá).

| Corredor | Flota máx. P90 (media) | Flota máx. puntual | Conductores en turno máx. P90 | Nómina P90 / puntual |
|---|---|---|---|---|
| Villavicencio-Bogotá | 223 (110,7) | 167 | 356 | 387 / 291 |
| Cali-Bogotá (10 h, 2 conductores) | 111 (57,5) | 88 | 550 | 598 / 474 |
| Pasto-Ipiales | 61 (45,8) | 50 | 127 | 141 / 116 |
| Pereira-Armenia | 50 (33,6) | 42 | 74 | 81 / 69 |

- **Temporada alta**: Semana Santa 2026 (29-mar a 5-abr) en el pronóstico exige, en Cali-Bogotá, 83 buses/día en
  promedio frente a 51 en días normales (+62 %) y 598 conductores en nómina frente a 346. En Villavicencio-Bogotá,
  139 frente a 104 vehículos/día (pico de 223 el domingo de regreso).
- **¿Puntual o P90?** En la prueba, planear con el P90 de la LSTM reduce los pasajeros sin atender de 59.324 (1,9 %)
  a 8.514 (0,3 %), pero eleva los vehículos-día sobrantes de 5.876 a 13.039. Con los costos supuestos (25.000 COP por
  pasajero no atendido y 350.000 COP por vehículo-día ocioso; razón 0,071), el plan más barato es el **puntual**
  (3.540 frente a 4.777 millones COP). Regla de decisión (fig. `fig_m1_13`): puntual o P50 si la razón es < 0,09; P75
  entre 0,09 y 0,25; P90 si es > 0,27. Es la lógica del vendedor de periódicos τ* = c_u / (c_u + c_o): como un
  vehículo-día ocioso cuesta 14 veces un pasajero perdido, conviene planear cerca de la mediana; si perder un
  pasajero costara más (multas por servicio no prestado, pérdida de clientes), conviene un cuantil alto.
- **Valor del pronóstico frente a la referencia**: con el mismo cuantil, la LSTM cuesta menos que Holt-Winters en
  todas las bases de planeación (puntual: 3.540 frente a 4.524 millones; P90: 4.777 frente a 7.451 millones).
- **Sensibilidad** (±10 %): la flota cambia ≈ ±10 % con la demanda, la ocupación objetivo, las sillas y las horas de
  operación; ≈ ±8 % con la duración del viaje; ≈ ±1,5 % con el tiempo en terminal.

### Limitaciones a discutir

1. Solo se registran los pasajeros que abordan en la terminal de origen (los de vía no aparecen; los de
   terminales intermedias están en TRÁNSITO y no se usan).
2. El sentido de regreso es otra serie: se incorpora en F = ⌈max(D_AB, D_BA)/V⌉ porque cada vuelta genera un
   despacho en cada sentido; el desbalance (p. ej. Villavicencio→Bogotá ≈ 2,3 veces Bogotá→Villavicencio) implica
   regresos con baja ocupación.
3. Demanda censurada por la oferta: si no hay sillas, el pasajero no aparece. El pronóstico aprende la demanda
   *atendida*; en temporada alta subestima la demanda real.

---

## Módulo 2. Clasificación de conducción distractiva

### Datos y procedencia

- Afridi, A. S., Kafy, A., Moon, M. N. N. y Shakil, M. S. (2025). A multi-class driver behavior dataset for real-time
  detection and road safety enhancement. *Data in Brief, 60*, 111529. https://doi.org/10.1016/j.dib.2025.111529
- Datos: Mendeley Data, DOI 10.17632/mzb4b6dff3.1 (zip de 2.556.850.881 bytes, SHA-256 verificado).
- El artículo declara 7.286 imágenes JPEG de 400×600 px, tomadas en octubre de 2024 en Savar/Ashulia (Dhaka) con un
  iPhone 11 y un Motorola Edge 50 Fusion, a 178 conductores. Describe el aumento de datos de forma contradictoria:
  «online» durante el entrenamiento (sec. 3.3), pero también una «expansión» guardada en las carpetas de cada
  clase (sec. 3.1 y 3.4), sin cifras de imágenes originales frente a aumentadas.
- **Lo que contiene el archivo** (`tabla_m2_procedencia_inferida.csv`, `tabla_m2_resoluciones_y_formatos.csv`):
  - 7.286 archivos con los conteos por clase del artículo, pero **10 ilegibles** (llenos de ceros, todos del lote de 2019).
  - **6.629 (91 %)**: JPEG de 640×480, nombres `img_NNNNN.jpg`, sin EXIF, fecha de archivo 22-oct-2019, cámara fija
    lateral en vehículos con volante a la izquierda. Ese patrón coincide con el del conjunto *State Farm Distracted
    Driver Detection* (Kaggle, 2016), que el artículo cita solo como comparación. Es una **hipótesis por
    metadatos**, no una verificación contra ese conjunto.
  - 183 PNG de 683×384 (`AAAA-MM-DDHH-MM-SS.png`, abril de 2019), de otra fuente no descrita.
  - **Solo 464 (6,4 %)** coinciden con la descripción (fotos de celular de sep-oct 2024; 436 con EXIF iPhone 11 o
    Motorola Edge 50 Fusion; el 75 % en vertical). El EXIF dice septiembre de 2024 en 324 casos, no octubre.
  - Ninguna imagen tiene 400×600 px.
- Implicación: el conjunto **no representa** buses de Dhaka y menos aún una flota colombiana. La proporción de
  procedencias cambia por clase (p. ej. «otros» tiene un 13 % de fotos de celular y «escribir» un 2,7 %), lo que
  abre un atajo: el modelo podría reconocer la fuente en lugar del comportamiento. Por eso se reportan métricas por
  procedencia (`fig_m2_13`).

### Partición sin fuga (`particion_sin_fuga.py`, `verificacion_particion.json`)

1. Primer intento, solo con pHash: incluso a distancia de Hamming ≤ 2, el pHash une 1.318 pares de **escenas
   distintas** (cámara fija y fondo dominante). Con distancia ≤ 6 forma un grupo de 3.755 imágenes. Se descarta
   como criterio de agrupamiento.
2. Segundo intento, con embeddings de EfficientNet-B0 congelada (enlace completo a distancia 0,20 y unión de pares
   con coseno ≥ 0,97): la verificación independiente por píxeles encontró cuadros **casi consecutivos del mismo
   conductor** en entrenamiento y prueba (p. ej. `talking_phone__img_27518` en prueba y `img_34413` en entrenamiento).
3. Método final: además se unen los pares con error cuadrático medio de píxeles (32×32, gris) < 0,008. Resultado:
   190 grupos (mediana 8, máximo 322 imágenes), partición estratificada por grupos 5.261 / 1.012 / 1.003, ningún
   grupo repartido. Verificación: 0 imágenes de validación o prueba con un vecino de entrenamiento por debajo de los
   umbrales de píxeles o de coseno; similitud máxima mediana prueba→entrenamiento de 0,87, frente a 0,975 dentro de
   entrenamiento.

### Modelos

- Referencia: regresión logística multinomial (C por rejilla de 7 valores) sobre embeddings de 1.280 dimensiones de
  EfficientNet-B0 congelada (ImageNet).
- (a) CNN desde cero: bloques [Conv3×3–BN–ReLU]×k + MaxPool, promedio global, dropout y capa densa.
- (b) EfficientNet-B0 con ajuste fino (Tan y Le, 2019): nueva cabeza densa y tasa de aprendizaje de la base = factor × tasa de la cabeza.
- **Presupuesto de búsqueda y semillas.** Cada una de las 8 configuraciones de la búsqueda aleatoria de cada red se
  entrena **una vez** (semilla 2026). La mejor configuración de **cada** red se entrena después con las **30 semillas**
  (1000-1029) y se reporta media, desviación, mínimo y máximo. La CNN se corrió dentro del experimento principal
  (`ejecutar_experimento.py`, política `mejor`); las 30 semillas de la EfficientNet-B0 se corrieron después, con su mejor
  configuración de la búsqueda, con `semillas_transferencia.py` y se integraron con `integrar_semillas_transferencia.py`
  (hay copia de seguridad del estado anterior). En ambas redes se despliega la semilla de mayor F1 macro de **validación**.
  Cómputo: CNN 8.763 s; EfficientNet-B0 9.905 s (búsqueda 1.144 s + 30 semillas 8.761 s, en una GPU de 4 GB).
- Aumento de datos en GPU: rotación, recorte-escala, reflejo opcional y brillo/contraste/saturación. Precisión
  mixta, OneCycle, suavizado de etiquetas y parada temprana con la pérdida de validación.

### Resultados (validación 1.012 imágenes, prueba 1.003 imágenes)

Fuente: `resultados/modulo2/completo/` (`busqueda_hiperparametros.csv`, `metricas_por_semilla.csv`,
`metricas_prueba.csv`, `metricas_por_clase_prueba.csv`, `analisis_umbral_alertas.csv`) y las tablas `tabla_m2_*`.

**Búsqueda (8 configuraciones por red, semilla 2026, F1 macro de validación).** CNN desde cero: mejor 0,815
(configuración 3), cuatro configuraciones por debajo de 0,32 (tasas de aprendizaje altas que no convergen).
EfficientNet-B0: mejor 0,780 (configuración 3), rango 0,45-0,78 (`fig_m2_11`). Ambas redes reciben luego 30 semillas
con su mejor configuración (`fig_m2_12`).

| Modelo | Parámetros entrenables | Corridas | F1 macro validación (semilla desplegada) | Exactitud prueba | F1 macro prueba (semilla desplegada) |
|---|---|---|---|---|---|
| Regresión logística sobre embeddings (C = 0,03) | 6.405 | 7 valores de C | 0,579 | 0,662 | 0,660 |
| CNN desde cero (semilla 1006) | 2.355.173 | 8 + 30 semillas | 0,856 | 0,835 | 0,829 |
| EfficientNet-B0 ajuste fino (semilla 1017) | 4.013.953 | 8 + 30 semillas | 0,825 | 0,871 | 0,869 |

30 semillas (1000-1029), media ± desviación (mín.-máx.), en prueba:

| Red | F1 macro prueba | Exactitud prueba | F1 macro validación |
|---|---|---|---|
| CNN desde cero | 0,793 ± 0,041 (0,707-0,868) | 0,801 ± 0,039 | 0,807 ± 0,022 |
| EfficientNet-B0 | **0,867 ± 0,019** (0,811-0,896) | 0,869 ± 0,019 | 0,784 ± 0,023 |

Cómputo: CNN 8.763 s, EfficientNet 9.905 s, referencia 41 s.

**Hallazgos que hay que reportar tal cual:**
- **La elección por validación no coincide con la prueba.** La CNN gana en validación (0,807 frente a 0,784 en la
  media de las semillas; 0,856 frente a 0,825 en la mejor), pero la EfficientNet obtiene en prueba 0,867 ± 0,019
  frente a 0,793 ± 0,041 de la CNN: unos 0,07 más, con la mitad de variabilidad. Su peor semilla (0,811) supera la
  media de la CNN. La regla de selección se fijó antes de ver la prueba y no se cambia después de verla: hacerlo
  sería elegir con la prueba. Se reporta la discrepancia y su causa probable. (Con una sola corrida de la EfficientNet,
  semilla 2026, se había obtenido 0,897: era una semilla favorable, cercana al máximo de las 30, 0,896.)
- **Causa probable: la procedencia de las imágenes** (`fig_m2_13`, `tabla_m2_metricas_prueba.csv`). Por fuente, la
  F1 macro en prueba es:

  | Fuente (n en prueba) | CNN desde cero | EfficientNet-B0 | Regresión logística |
  |---|---|---|---|
  | Lote 2019, 640×480 (868) | 0,919 | 0,930 | 0,702 |
  | Fotos de celular 2024 (128) | **0,166** | **0,520** | 0,387 |
  | PNG 683×384 (7) | 1,000 | 1,000 | 0,200 |

  La CNN aprende casi solo el lote de 2019 (la cámara fija) y en las fotos de celular rinde por debajo del azar
  (F1 macro ≈ 0,20 con 5 clases). La prueba tiene un 12,8 % de fotos de celular y la validación un 8,2 % (83 de 1.012), así que la
  validación premia a la red que más se ajusta a la cámara fija. El preentrenamiento en ImageNet le da a la
  EfficientNet rasgos más generales (cifras por fuente de las semillas desplegadas: CNN 1006, EfficientNet 1017). Para el caso de uso (cámaras nuevas en buses colombianos), la cifra relevante
  es la de las fotos de celular, y ahí ningún modelo es confiable (la mejor, la EfficientNet, queda en 0,52).
- **Semilla desplegada frente a media.** En la CNN, la semilla con mejor F1 de validación (1006: 0,856) da 0,829 en
  prueba, por encima de la media de las semillas (0,793). En la EfficientNet, la semilla 1017 (validación 0,825) da
  0,869, cercana a su media (0,867). La media ± desviación es la estimación honesta del desempeño esperado.
- **Por clase** (`tabla_m2_metricas_por_clase.csv`): la clase más difícil para todos es «otros comportamientos
  riesgosos» (F1 0,667 CNN, 0,742 EfficientNet), la más heterogénea. «Hablar por teléfono» es la más fácil (0,930 y
  0,974). La CNN clasifica 40 de las 170 imágenes de «otros» como «conducción segura» y 16 como «giro»
  (`fig_m2_04`, `fig_m2_07`); es el error más grave para la seguridad, porque no genera alerta.
- **Grad-CAM** (`fig_m2_08`): en los aciertos, ambas redes miran manos, volante y teléfono. En los errores con
  fotos de celular, la CNN se activa sobre el fondo (techo y ventanas del bus), señal de que no encontró el rasgo
  aprendido en la cámara fija.

**Política de alertas** (CNN desplegada, que es la elegida por la regla; `fig_m2_05`, `tabla_m2_umbral_alertas.csv`).
Se alerta si P(escribir) + P(hablar) + P(otros) ≥ umbral. Con un costo de 5 falsas alarmas por cada distracción no
detectada, el umbral de mínimo costo es **0,2**: 116,7 falsas alarmas y 18,9 distracciones no detectadas por cada
1.000 imágenes (costo relativo 211). Con el umbral ingenuo de 0,5 serían 40,9 y 85,7 (costo 470). El umbral bajo
reduce mucho las distracciones no detectadas, a cambio de unas 12 falsas alarmas por cada 100 imágenes, lo que en
operación produce fatiga de alertas (ver la sección de ética). El costo relativo 5 es un supuesto que debe fijar el
operador.

### Fundamentación matemática (resumen)

- Convolución: (X * K)_{i,j,c'} = Σ_c Σ_{u,v} X_{i+u, j+v, c} K_{u,v,c,c'} + b_{c'}. MaxPool 2×2: max sobre ventanas
  2×2 con paso 2. BatchNorm (Ioffe y Szegedy, 2015): x̂ = (x − μ_B)/√(σ²_B + ε), y = γ x̂ + β.
- Softmax: p_c = e^{z_c} / Σ_k e^{z_k}. Con y ~ Multinomial(1, p), la verosimilitud es Π_c p_c^{y_c}, y su
  logaritmo negativo, −Σ_c y_c log p_c, es la entropía cruzada. ∂L/∂z_c = p_c − y_c. Con suavizado de etiquetas
  (Szegedy et al., 2016), y_c ← (1 − ε) y_c + ε/K.
- Ajuste fino: θ = (θ_base, θ_cabeza) inicializados con ImageNet (la cabeza, aleatoria). Se minimiza la misma
  entropía cruzada con tasas η_base = factor·η y η_cabeza = η.
- Aumento: x' = T_θ(x) con T afín [s cosα, −s sinα, t_x; s sinα, s cosα, t_y], s ~ U(√a_min, 1), α ~ U(−α_max, α_max),
  y x'' = clip(c_s(c_c(b·x' − m) + m) ...) para brillo b, contraste c_c y saturación c_s.
- Grad-CAM (Selvaraju et al., 2017): α_k^c = (1/Z) Σ_{i,j} ∂y^c/∂A^k_{ij}; L^c = ReLU(Σ_k α_k^c A^k).
- Alerta: P(alerta|x) = p_escribir + p_hablar + p_otros; costo = FA + k·FN por cada 1.000 imágenes.

### Preguntas de negocio del módulo 2 (generalización y medidas preventivas)

La pregunta 1 (política de alertas, agrupación de clases y umbral) está en «Política de alertas», más arriba.

#### Pregunta 2. Generalización a una flota colombiana

Los datos de este trabajo no representan una flota colombiana: el 91 % de las imágenes (6.629 de 7.276 legibles) viene de un único
lote de 2019 con cámara fija lateral y solo el 6,4 % (464) son fotos de celular de 2024 (`tabla_m2_imagenes_por_clase_fuente_y_particion.csv`).
Por eso las siguientes son **hipótesis**, no resultados, y la primera tiene respaldo en nuestras propias métricas.

**Hipótesis sobre cómo cambiaría el desempeño**
1. *Cambio de cámara y de posición.* Es la hipótesis mejor respaldada. Cuando la fuente deja de ser la cámara fija del lote de 2019, el F1 macro
   en prueba cae de 0,919 a 0,166 en la CNN y de 0,930 a 0,520 en la EfficientNet-B0 (`fig_m2_13`; 128 imágenes de celular en prueba). Una cámara
   instalada en un bus colombiano será una tercera fuente, distinta de las dos, y es razonable esperar una caída del mismo tipo. La CNN, que
   aprendió casi solo la cámara fija, debería degradarse más que la red preentrenada.
2. *Iluminación.* El conjunto casi no cubre conducción nocturna, contraluz ni reflejos en los vidrios; la operación intermunicipal colombiana tiene
   viajes de madrugada y de noche. Se esperan más errores, probablemente más distracciones no detectadas.
3. *Vehículo, conductor y entorno.* Tipo de bus o buseta, posición del volante respecto de la cámara, uniformes, gafas, gorras, tonos de piel y tamaño de
   las manos pueden diferir de los del conjunto. Se desconoce si el desempeño es parejo entre subgrupos; no hay datos para afirmarlo.
4. *Comportamientos locales.* Una conducta como sostener el teléfono contra el hombro o apoyarlo en el tablero puede no parecerse a las que vio el modelo
   en «escribir» o «hablar», y caer en «otros», que ya es la clase más difícil.
5. *Calibración del umbral.* Si las probabilidades cambian con la fuente, el umbral de 0,2 elegido aquí (116,7 falsas alarmas y 18,9 distracciones
   no detectadas por cada 1.000 imágenes) dejaría de ser el de mínimo costo y habría que recalcularlo con datos locales.

**Cómo validarlo antes de una implementación real**
1. *Datos locales.* Recolectar y etiquetar un conjunto propio en buses de la empresa (con autorización y finalidad informada, Ley 1581 de 2012),
   que cubra día y noche, los tipos de vehículo y varios conductores, y que se mantenga separado: nada de ese conjunto se usa para entrenar la primera
   evaluación. La partición debe ser por conductor y por vehículo, para no repetir la fuga de información que ya encontramos en este trabajo.
2. *Evaluación sin reentrenar.* Medir el modelo actual sobre ese conjunto y reportar exactitud, F1 macro, la matriz de confusión y las falsas alarmas y
   distracciones no detectadas por cada 1.000 imágenes, **por subgrupo** (día/noche, tipo de vehículo, conductor, cámara).
3. *Ajuste fino con datos locales* y nueva evaluación en un conjunto aún no visto. Comparar con el modelo sin ajustar para saber cuánto aportan los datos locales.
4. *Piloto en sombra.* Instalar el sistema en pocos vehículos sin que emita alertas al conductor, y comparar sus detecciones con una revisión humana de los
   eventos. Es la única forma de medir falsas alarmas en operación real sin generar fatiga de alertas.
5. *Criterios de aprobación fijados antes de ver los resultados.* La empresa define la sensibilidad mínima exigida para distracciones y el máximo
   tolerable de falsas alarmas (es decir, el costo relativo *k* de la política de alertas) y no se despliega si no se cumplen, en ningún subgrupo
   relevante.
6. *Monitoreo posterior.* Revisar periódicamente una muestra de eventos etiquetados por personas para detectar deriva (cambios de cámara, de conductores o de rutas).

#### Pregunta 3. Medidas preventivas

**Qué dicen los datos.** Las cifras siguientes salen de las tablas del módulo; hay que leerlas con cuidado:
- *Frecuencia de las clases.* En el conjunto, «escribir en el teléfono» (1.561 imágenes, 21,5 %) y «hablar por teléfono» (1.513, 20,8 %) son, junto con «otros
  comportamientos riesgosos» (1.184, 16,3 %), las tres clases con alerta: suman el 58,5 % de las 7.276 imágenes legibles. **Esa proporción refleja cómo se
  armó el conjunto, no cuán frecuente es cada conducta en la operación real**, así que no sirve para estimar prevalencia en una flota. Sí indica que el uso
  del teléfono (escribir y hablar) es la conducta distractora más representada.
- *Errores del modelo.* La clase más difícil es «otros comportamientos riesgosos». Con la CNN, 56 de sus 170 imágenes de prueba (33 %) se clasifican como
  «conducción segura» (40) o «giro» (16), es decir, sin alerta; con la EfficientNet-B0 son 27 (16 %). La EfficientNet, en cambio, clasifica como «conducción segura» 22 de
  las 197 imágenes de «escribir en el teléfono» (11 %), frente a 7 de la CNN. Ningún modelo detecta todo, y los errores no son iguales entre redes.
- *Falsas alarmas.* Con el umbral de 0,2 son unas 12 por cada 100 imágenes, lo que en operación puede llevar a que los conductores ignoren las alertas.

**Medidas recomendadas, además de la alerta** (son recomendaciones razonadas, no resultados medidos con este modelo):
1. *Política y capacitación sobre el teléfono.* Prohibición clara de usar el teléfono manejando, capacitación específica y soportes de teléfono con manos libres. Es la conducta
   más representada en los datos.
2. *Reglas operativas.* Modo «no molestar» para los dispositivos de la empresa mientras el vehículo está en movimiento, y revisión de los procedimientos de despacho
   para que el conductor no necesite atender mensajes o llamadas en ruta.
3. *Fatiga y jornada.* Muchas conductas de «otros» (somnolencia, mirar hacia atrás) pueden asociarse con cansancio. Se conecta con el módulo 1: respetar la jornada, los
   descansos y el segundo conductor en recorridos de más de 8 horas (Res. 315 de 2013, art. 6), y revisar los turnos en los corredores largos.
4. *Revisión humana de los eventos.* Las alertas deben servir para prevenir y capacitar, no para sancionar de forma automática. Un supervisor debe revisar los eventos antes de
   cualquier consecuencia para el conductor, sobre todo porque el modelo comete errores en las clases ambiguas.
5. *No depender de una sola barrera.* Dado que parte de las distracciones no se detecta, combinar la cámara con otras medidas (mantenimiento de los vehículos,
   revisión de la ruta, retroalimentación periódica al conductor) y registrar las causas de los incidentes.
6. *Mejorar el sistema con los errores.* Etiquetar las imágenes que el modelo falla en operación (en especial «otros» y «escribir») y reentrenar con ellas;
   ajustar el umbral con los costos reales para evitar la fatiga de alertas.
7. *Privacidad desde el diseño.* Inferencia en el vehículo, sin guardar imágenes salvo eventos de alerta, retención limitada y acceso restringido (ver ética).

---

## Ética y uso responsable (insumo para la sección del reporte)

**Módulo 1.**
- Demanda censurada: el modelo aprende la demanda *atendida*. Si una ruta ya está desatendida (pocos despachos), el
  pronóstico la mantiene desatendida; dimensionar solo con él puede perpetuar el déficit de servicio en corredores
  rurales o de menor ingreso (p. ej. Pasto-Ipiales frente a Bogotá-Villavicencio).
- Calidad del reporte: las conclusiones dependen de que las empresas reporten bien (días sin reporte en 2024 y
  dic-2025, rotaciones con cero pasajeros). Un plan de flota basado en estos datos debe validarse con los aforos de
  las terminales.
- Conductores: el plan respeta la jornada legal y el segundo conductor en viajes de más de 8 horas. Usar el modelo
  para recortar personal por debajo de esos mínimos pondría en riesgo la seguridad vial. Se recomienda que la
  nómina incluya el ausentismo real y los descansos, no solo las horas de conducción.

**Módulo 2.**
- Vigilancia y privacidad: una cámara dirigida al conductor procesa datos personales e imágenes del rostro. En
  Colombia aplica la Ley 1581 de 2012 (protección de datos personales): finalidad informada, autorización,
  minimización y seguridad. Diseño recomendado: inferencia en el vehículo, sin almacenar imágenes salvo eventos de
  alerta, retención limitada y acceso restringido.
- Uso de las alertas: el modelo debe servir para *prevenir* (aviso en tiempo real, capacitación), no como prueba
  automática para sancionar. Toda sanción debe tener revisión humana del evento.
- Sesgo y generalización: el 91 % de las imágenes proviene de un único lote de 2019 con cámara fija; las fotos
  reales de 2024 son pocas y de un solo país. El desempeño en buses colombianos (otra posición de cámara,
  iluminación nocturna, volante, uniformes, tonos de piel) es **desconocido**. Antes de desplegar, hay que recolectar
  y etiquetar datos locales y reportar las métricas por subgrupo (día/noche, tipo de vehículo, conductor).
- Costos asimétricos: una distracción no detectada cuesta más que una falsa alarma, pero el exceso de falsas
  alarmas produce *fatiga de alertas* y hace que los conductores las ignoren. El umbral debe revisarse con los datos
  de operación.
- Licencia del conjunto: CC BY 4.0 (página de Mendeley Data, consultada el 10-dic-2026), que exige citar a los autores.

---

## Cacería de la alucinación: hallazgos de este trabajo (errores de la IA con evidencia)

Prompt literal con el que se generó el código: «trabaja el modulo 1 y 2 de este pdf, recuerda hacer las variables lo
mas descriptivas posibles» (con el PDF del enunciado adjunto). Cada hallazgo es un error real que cometió el
asistente de IA (Claude) durante el desarrollo y que se detectó con evidencia.

1. **Código / preprocesamiento defectuoso (módulo 1).** La IA implementó la detección de anómalos con una mediana
   móvil de los 28 días crudos anteriores y solo con cota inferior. *Sospecha:* en la figura de series,
   Ipiales→Pasto mostraba valores imputados de ~20.000 pasajeros/día (lo normal es ~2.000). *Evidencia:* en
   dic-2024 hay días de ~20.000 que no se marcaron, y los reportes parciales de 2024 bajaron la mediana hasta
   aceptar valores de ~50/día. *Corrección:* referencia con días válidos, cota superior (4×) y reanclaje solo con
   cambios sostenidos. *Lección:* graficar siempre la serie imputada junto a la observada antes de modelar.
2. **Código / fuga de información (módulo 2).** La IA agrupó casi-duplicados con pHash ≤ 6. *Sospecha:* un grupo
   de 3.755 imágenes (el 52 % del conjunto). *Evidencia:* con pHash ≤ 2 ya se unen 1.318 pares de escenas distintas
   (la hoja de contactos muestra a conductores distintos con hash idéntico). *Corrección:* el pHash pasa a ser
   solo una alarma. *Lección:* validar la herramienta de deduplicación con pares positivos y negativos conocidos.
3. **Código / fuga de información (módulo 2).** El segundo método (embeddings) dejó cuadros consecutivos del mismo
   conductor en entrenamiento y prueba. *Evidencia:* verificación independiente por píxeles; pares mostrados en
   la hoja de pares más cercanos. *Corrección:* unión adicional por error de píxeles < 0,008. *Lección:* verificar
   con un método distinto al usado para construir la partición.
4. **Matemáticas / métrica (módulo 1).** La IA midió el efecto de las temporadas como razón sobre una media móvil
   centrada de 28 días. *Evidencia:* «fin de año» dio 1,02 (IC 1,00-1,04), en contradicción con la serie; con la
   media anual da 1,26. La media móvil absorbe cualquier efecto que dure semanas. *Lección:* la ventana de la
   línea base debe ser más larga que el efecto que se mide.
5. **Datos del mundo real (módulo 2).** Al inicio, la IA describió las imágenes como «fotos de celular de
   conductores en Dhaka», siguiendo el artículo. *Evidencia:* metadatos (resolución, EXIF, fecha de archivo,
   patrón de nombre): el 91 % son 640×480 de 2019 sin EXIF y ninguna tiene los 400×600 px declarados.
   *Lección:* contrastar la documentación de un conjunto con un inventario de sus archivos.
6. **Código / rendimiento (módulo 2).** La IA activó el formato de memoria `channels_last` en el modelo y en los
   lotes «para acelerar» el entrenamiento con precisión mixta, una recomendación general de la documentación de
   PyTorch. *Sospecha:* la demostración del módulo 2 tardaba 187 s y cada lote de 64 imágenes 0,87 s.
   *Evidencia:* medición aislada con torch 2.14 + CUDA 13.0 en la RTX 3060 Ti: 0,99 s por lote con `channels_last`
   frente a 0,10 s sin él. *Corrección:* se quitó; la demostración bajó a 45 s. *Lección:* medir antes de aplicar
   una optimización «conocida»; depende de la versión de la librería y del hardware.

(Para cumplir el enunciado, cada integrante debe completar estos hallazgos con el texto literal de la respuesta de
la IA, tomado del historial de la conversación, y añadir al menos un hallazgo del módulo 3.)

## Referencias usadas en estos módulos (verificar formato APA final)

- Afridi, A. S., Kafy, A., Moon, M. N. N., & Shakil, M. S. (2025). A multi-class driver behavior dataset for real-time detection and road safety enhancement. *Data in Brief, 60*, 111529. https://doi.org/10.1016/j.dib.2025.111529
- Afridi, A. S., Kafy, A., Moon, N. N., & Shakil, M. S. (2024). *Multi-Class Driver Behavior Image Dataset* (Versión 1) [Conjunto de datos]. Mendeley Data. https://doi.org/10.17632/mzb4b6dff3.1 (licencia CC BY 4.0, publicado el 15-nov-2024).
- Congreso de la República de Colombia. (2012). *Ley Estatutaria 1581 de 2012, por la cual se dictan disposiciones generales para la protección de datos personales*.
- Bandara, K., Hyndman, R. J., & Bergmeir, C. (2021). MSTL: A seasonal-trend decomposition algorithm for time series with multiple seasonal patterns. *arXiv:2107.13462*.
- Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research, 13*, 281-305.
- Cho, K., et al. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. *EMNLP 2014*, 1724-1734.
- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735-1780.
- Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting, 22*(4), 679-688.
- Ioffe, S., & Szegedy, C. (2015). Batch normalization. *ICML 2015*, 448-456.
- Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica, 46*(1), 33-50.
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR 2019*.
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV 2017*, 618-626.
- Tan, M., & Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML 2019*, 6105-6114.
- Yu, K., & Moyeed, R. A. (2001). Bayesian quantile regression. *Statistics & Probability Letters, 54*(4), 437-447.
- Superintendencia de Transporte. (2026). *Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera* [Conjunto de datos]. datos.gov.co. https://www.datos.gov.co/d/eh75-8ah6
- Ministerio de Transporte. (2013). *Resolución 315 de 2013*. Diario Oficial 48.697.
- Congreso de la República de Colombia. (2021). *Ley 2101 de 2021*. Congreso de la República de Colombia. (1983). *Ley 51 de 1983*.
