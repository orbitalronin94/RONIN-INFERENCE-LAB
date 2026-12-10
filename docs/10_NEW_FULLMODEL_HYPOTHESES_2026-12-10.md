# Diez hipótesis nuevas de aceleración integral (H11–H20)

**Fecha:** 2026-12-10  
**Base experimental:** llama.cpp upstream `756aea708a097e27c1aa437c4f1a2059c592ab8a`  
**Modelo objetivo:** Qwen3.5-4B Q4_K_M, SHA-256 `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`  
**Estado:** hipótesis para implementar y medir; ninguna se presenta como mejora demostrada.

## Qué nos ha enseñado el último A/B

La repetición de T05 completó tres parejas de 50 prompts, con 50/50 respuestas válidas y paridad exacta en las tres. Las mejoras de decode fueron +3,75 %, +3,95 % y −8,07 %; la media geométrica fue −0,28 %. El gate rechazó T05 como victoria repetible. La ejecución usó un AMD EPYC 7763 virtualizado con 4 CPU lógicas, 2 cores físicos expuestos y SMT. Por tanto, la variación del runner es un factor que hay que medir, no ocultar.

Ejecución y artefactos: https://github.com/orbitalronin94/RONIN-INFERENCE-LAB/actions/runs/48560679504

Estas hipótesis son distintas de los experimentos ya rechazados o no concluyentes: LTO, `-fno-plt`, semantic interposition, loop unrolling, V8 scale-cache y el broadcast GDN aislado. No se debe reciclar una variante anterior cambiándole el nombre.

## Diez hipótesis nuevas

### H11 — GEMV Q4_K × Q8_K multi-row real (`nrc > 1`)

**Idea:** implementar una ruta de producto escalar que procese varias filas de pesos contra la misma activación cuantizada en una sola pasada. El scheduler actual conservado por Ronin fuerza `nrows=1`, `nrc=1`; eso puede dejar sin explotar reutilización de la activación y de sus bloques Q8_K.

**Trabajo redundante que intentamos eliminar:** volver a cargar/decodificar los mismos bloques de activación y repetir preparación por cada fila de salida.

**Riesgo:** más registros, spills, peor localidad o un patrón de trabajo que el scheduler no aproveche. No cambiar ABI ni fallback genérico sin pruebas.

**Prueba:** kernel x86 AVX2 específico, oracle escalar, tests de exactitud; después A/B del modelo completo. El microbenchmark solo depura, nunca decide promoción.

**Prioridad:** muy alta.

### H12 — Reutilizar la cuantización Q8_K de una activación entre proyecciones hermanas

**Idea:** auditar el grafo de Qwen3.5 para localizar operaciones GEMV/GEMM consecutivas que consuman exactamente el mismo tensor F32/F16. Si varias proyecciones cuantizan por separado la misma activación a Q8_K, crear un buffer temporal compartido con vida útil explícita.

**Redundancia objetivo:** cuantización, cálculo de escalas y escritura de bloques Q8_K repetidos para el mismo vector.

**Riesgo:** los consumidores pueden requerir formatos, strides o versiones distintas; el buffer compartido puede aumentar memoria y sincronización.

**Prueba:** instrumentar contador/hash de origen + formato para demostrar duplicados reales; solo entonces cachear por identidad de tensor, versión y formato. Cobrar asignación y preparación en el holdout completo.

**Prioridad:** máxima; primero auditar, luego implementar si hay duplicados demostrables.

### H13 — Fusionar RMSNorm/RMSNorm-RoPE con preparación de activación cuantizada

**Idea:** evitar materializar un tensor normalizado intermedio cuando el consumidor inmediato es una proyección cuantizada. Producir directamente bloques Q8_K desde la salida normalizada, reutilizando la suma de cuadrados y la escala.

**Redundancia objetivo:** una escritura/lectura completa de activación y una pasada adicional de conversión/cuantización.

**Riesgo:** cambiar orden de redondeo o precisión; la fusión puede empeorar el prefill o no ser válida para consumidores múltiples.

**Prueba:** activar solo para patrón de grafo exacto y shape conocido; comparar logits/tokens con tolerancia definida y paridad greedy; A/B integral.

**Prioridad:** muy alta.

### H14 — Desempaquetado Q4_K: compartir metadatos de escala/min entre subbloques

**Idea:** auditar los kernels AVX2 Q4_K × Q8_K y medir si escalas/mins de los grupos de 32 elementos se reconstruyen o cargan más veces de lo necesario. Mantener los metadatos en registros durante el procesamiento de varios subbloques.

**Redundancia objetivo:** cargas, shifts/masks y reconstrucción repetida de escalas/mins de los mismos bloques de pesos.

**Riesgo:** presión de registros, dependencias y spills; puede acelerar una fila y ralentizar multi-row.

**Prueba:** diff mínimo contra la función upstream exacta; tests exhaustivos de cuantización y oracle; A/B del modelo completo.

**Prioridad:** alta.

### H15 — Kernel Gated DeltaNet: fusionar operaciones recurrentes y evitar intermedios

**Idea:** Qwen3.5 usa muchos bloques Gated DeltaNet. Auditar el subgrafo recurrente por secuencias de elementwise, scaling, sigmoid/gating y actualización de estado que escriben y vuelven a leer buffers temporales. Fusionar únicamente operaciones adyacentes compatibles en un kernel CPU.

**Redundancia objetivo:** lecturas/escrituras intermedias y lanzamientos/scheduling de operaciones pequeñas por token.

**Riesgo:** la recurrencia es sensible a orden numérico; una fusión amplia puede romper exactitud o aumentar presión de registros.

**Prueba:** fijar primero un bloque y secuencia de tokens; comparar estado recurrente y logits tras cada paso; después holdout completo. No aceptar solo velocidad del kernel.

**Prioridad:** muy alta por frecuencia de esos bloques en el modelo.

### H16 — Evitar conversiones F32/F16 repetidas en el camino de activación

**Idea:** seguir tipos y conversiones de activaciones entre normalización, RoPE, operaciones recurrentes y proyecciones. Cuando dos operaciones consecutivas convierten al mismo tipo o hacen round-trip sin consumidor que necesite la precisión intermedia, mantener el formato adecuado y eliminar la conversión redundante.

**Redundancia objetivo:** conversiones y buffers temporales de precisión intermedia.

**Riesgo:** pérdida de precisión acumulada; no eliminar conversiones por inspección textual: demostrar que el consumidor acepta el tipo y cuantificar error.

**Prueba:** trazado de tipos por grafo, comparación de logits/tokens y benchmark integral.

**Prioridad:** alta.

### H17 — Partición de trabajo del scheduler adaptada al tamaño real de GEMV

**Idea:** revisar granularidad de tareas y barreras para las proyecciones de decode pequeñas. Con 4 CPU lógicas/2 cores físicos expuestos, repartir tareas diminutas entre hilos puede costar más que el trabajo. Probar partición por bloques contiguos y evitar crear tareas que no amortizan el coste.

**Redundancia objetivo:** coordinación, colas, barreras y trabajo fragmentado.

**Riesgo:** desbalance en prefill o matrices grandes; una política óptima para decode puede perjudicar batch.

**Prueba:** política condicionada por shape/tamaño, baseline H01 (4 decode / 1 batch), métricas separadas de prefill/decode y cinco pares intercalados.

**Prioridad:** alta.

### H18 — Eliminar zero-fill de workspace cuando la escritura completa está garantizada

**Idea:** localizar buffers temporales que se ponen a cero antes de una operación que sobrescribe todos sus elementos antes de leerlos. Si el contrato de la operación garantiza cobertura total, evitar el memset; conservar zero-fill para regiones parciales, padding observable o caminos de error.

**Redundancia objetivo:** escritura de ceros inmediatamente sobrescrita por el kernel productor.

**Riesgo:** lecturas de memoria no inicializada, errores intermitentes y sanitizers; solo es válido con prueba de cobertura completa.

**Prueba:** auditoría de cada tensor/stride/tail; tests ASan/UBSan y patrones de memoria envenenada; A/B completo.

**Prioridad:** alta si el profiler muestra memset relevante.

### H19 — Reutilización de workspace por vida útil del grafo, sin asignaciones ni copias extra

**Idea:** medir si buffers temporales de igual tamaño/formato se asignan por separado aunque sus intervalos de vida no se solapen. Reutilizar el mismo bloque de memoria mediante el allocator del grafo, sin introducir una caché global ni copias.

**Redundancia objetivo:** asignación/liberación, inicialización y presión de memoria/caché.

**Riesgo:** aliasing entre tensores vivos, sincronización entre workers y retención excesiva de memoria.

**Prueba:** análisis de intervalos de vida, comprobación de aliasing en todos los nodos y sanitizer; cargar modelo en frío y medir también RSS/TTFT.

**Prioridad:** media-alta.

### H20 — Afinidad y first-touch coherentes para los workers CPU

**Idea:** comprobar si el runner virtualizado migra workers entre SMT siblings y si las páginas del modelo/workspace se inicializan en un nodo/hilo distinto del que las consume. Probar afinidad estable y first-touch coordinado, sin asumir NUMA real donde no existe.

**Redundancia objetivo:** migración, pérdida de caché y accesos remotos/first-touch desfavorables; no reduce FLOPs, pero puede eliminar tiempo desperdiciado.

**Riesgo:** fijar workers en SMT siblings equivocados o empeorar la variabilidad entre runners.

**Prueba:** registrar CPU efectiva por worker, topology, migrations y page faults; comparar afinidad off/on en el mismo runner y orden alternado. No generalizar a otros hosts.

**Prioridad:** media; primero medir migraciones y topología.

## Orden de ejecución recomendado

1. **Auditoría/instrumentación primero:** H12, H14, H16, H18 y H19. No se implementa una optimización hasta demostrar que el trabajo redundante existe en este grafo/modelo.
2. **Primeras implementaciones:** H11 y H13, con pruebas numéricas y de memoria antes del holdout.
3. **Ruta específica de arquitectura:** H15, aislada y con verificación del estado recurrente.
4. **Coste de coordinación:** H17 y H20, calibrando variación del runner.
5. Cada hipótesis se deriva de la misma revisión upstream limpia. Nunca se apilan cambios de candidatos no ganadores.
6. A/B pareado e intercalado: mínimo cinco parejas tras calentamiento, 50 prompts por variante, mismo modelo/hash/flags/runner/thread split, salida exacta, cero fallos.
7. Guardar prefill, decode, TTFT, wall p50/p90, RSS, load/startup, CPU/topología y artefactos en bruto.
8. Una mejora de decode que empeora wall o prefill no pasa automáticamente. Exigir mejora neta integral y repetible.
9. Ningún cambio se mergea por un microbenchmark. Sin mejora clara, se descarta.

## No hacer

- No ejecutar diez compilaciones pesadas en paralelo sobre runners heterogéneos y comparar sus tiempos como si fueran pares.
- No mezclar candidatos: una hipótesis por variante, todas contra la misma baseline.
- No usar LTO, `-fno-plt`, semantic interposition, loop unrolling ni T05 como hipótesis nuevas: ya fueron probadas.
- No alterar simultáneamente thread split, compilador y kernel.
- No presentar estimaciones ni una ejecución aislada como victoria.
