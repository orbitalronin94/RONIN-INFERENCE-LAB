# Auditoría de ingeniería inversa del repositorio público llama.cpp

**Fecha:** 2026-12-11  
**Base de comparación:** `ggml-org/llama.cpp@756aea708a097e27c1aa437c4f1a2059c592ab8a`  
**Objetivo:** identificar cambios concretos para RoninCPU, no reimplementar llama.cpp ni optimizar una hipótesis aislada.  
**Estado:** auditoría estática inicial de árbol completo + lectura de rutas CPU, scheduler, graph, runtime y build. Aún no es un perfil dinámico ni una prueba de mejora.

## 1. Corrección del enfoque

La auditoría debe partir del repositorio upstream completo y seguir el recorrido real del token:

1. construcción del grafo de modelo;
2. asignación de operaciones y buffers;
3. selección del backend y del kernel;
4. planificación de hilos y partición del trabajo;
5. conversiones/repack de activaciones;
6. ejecución de kernels;
7. sincronización, KV/recurrent state y siguiente token.

Cada posible redundancia se debe rastrear desde el nodo GGML hasta la función que realmente se ejecuta en el host objetivo. No basta con encontrar una función de conversión en el código ni con instrumentar un único kernel.

## 2. Mapa del repositorio upstream inspeccionado

| Subsistema | Archivos principales | Qué gobierna |
|---|---|---|
| Runtime y grafo | `src/llama-context.cpp`, `src/llama-graph.cpp`, `src/llama-model.cpp` | Construcción del grafo, lifecycle, ejecución y reutilización del contexto |
| Scheduler/backend | `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-cpu/ggml-cpu.cpp` | Asignación de operaciones, splits, buffers y llamada al backend CPU |
| CPU compute | `ggml/src/ggml-cpu/ggml-cpu.c`, `ops.cpp` | Dispatch de operaciones, GEMM/GEMV, chunking y trabajo paralelo |
| Quant/repack | `ggml/src/ggml-cpu/repack.cpp`, `arch/x86/repack.cpp`, `arch/x86/quants.c` | Conversión de activaciones, layouts intercalados y kernels específicos de ISA |
| Hilos y sincronización | `ggml/src/ggml.c`, `ggml-cpu.c` | Threadpool, afinidad, barreras y reparto dinámico de chunks |
| Estado de modelo | `src/llama-kv-cache.cpp`, `src/llama-memory-*.cpp` | KV cache, estado recurrente y memoria por arquitectura |
| Builds CI | `.github/workflows/build-cpu.yml` y workflows por backend | Matriz de compilación y capacidades de plataforma |

Árbol completo inspeccionado en el commit fijado: 5.653 rutas, sin truncamiento del árbol.

## 3. Hallazgos confirmados en el código

### A. El dispatch de MUL_MAT tiene varias rutas

En `ggml_compute_forward_mul_mat()`, el CPU intenta primero `ggml_compute_forward_mul_mat_tiled()`. Si esa ruta acepta la operación, la ejecuta y retorna. Solo si no la acepta se continúa por el camino convencional, que selecciona `vec_dot_type`, `from_float`, número de filas por dot y la planificación por chunks.

**Implicación:** cualquier auditoría de conversiones o kernels que solo instrumente el camino convencional puede registrar cero eventos sin que eso signifique que no hubo conversiones. El camino tiled, el convencional, llamafile y las rutas de repack/ISA deben tratarse como dispatches distintos. La auditoría H12 anterior no es una base para concluir que no existe duplicación.

Fuente: [ggml-cpu.c, commit fijado](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/ggml/src/ggml-cpu/ggml-cpu.c).

### B. El kernel Q4_K x86 no es una referencia ingenua

El registro CPU de Q4_K selecciona Q8_K como tipo de activación para el producto escalar. La ruta x86 tiene implementación SIMD especializada y contrato de filas propio; en la configuración auditada, el kernel Q4_K x Q8_K x86 afirma `nrc == 1`. El scheduler adapta el reparto de filas y el layout temporal a `type_traits_cpu[type].nrows`.

**Implicación:** el antiguo kernel Ronin de cuatro filas no puede sustituir el kernel upstream cambiando únicamente un puntero o el valor de `nrows`. Debe implementar el contrato completo del scheduler, los temporales y la salida, y ganar en el modelo entero. La auditoría previa de Q4_K ya documenta que el kernel VNNI experimental de Ronin pierde claramente frente al x86 upstream; no debe reabrirse esa implementación sin un diseño distinto.

Fuentes:
- [CPU matmul y scheduler](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/ggml/src/ggml-cpu/ggml-cpu.c)
- [Q4_K x86 quant kernels](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8a/ggml/src/ggml-cpu/arch/x86/quants.c)

### C. El repositorio ya tiene cuantización/repack multi-fila

`ggml/src/ggml-cpu/repack.cpp` contiene cuantizadores Q8_K de varias filas y especializaciones de `ggml_quantize_mat_t`; `arch/x86/repack.cpp` proporciona implementaciones x86. Es una ruta diferente del `from_float` escalar usado por la ruta convencional.

**Implicación:** H12 debe auditar el punto de entrada efectivo de cuantización/repack, no inferir duplicación observando solamente `ggml_compute_forward_mul_mat`. También debe distinguir la misma activación lógica de buffers temporales que se reciclan y reutilizan en momentos distintos. La dirección del buffer por sí sola no prueba identidad semántica.

Fuentes:
- [repack.cpp](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8/ggml/src/ggml-cpu/repack.cpp)
- [x86 repack.cpp](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8/ggml/src/ggml-cpu/arch/x86/repack.cpp)

### D. El threadpool y el workspace ya evitan parte del coste obvio

El backend CPU conserva un `work_data` y solo lo vuelve a reservar cuando el tamaño requerido supera el existente. El cálculo del grafo puede reutilizar un threadpool persistente; la creación de un threadpool desechable es la ruta de fallback cuando no se suministra uno. El threadpool implementa barreras y un contador compartido para repartir chunks.

**Implicación:** no debemos proponer genéricamente “reutilizar buffers” o “evitar crear hilos” como si upstream no lo hiciera. La oportunidad está en medir los casos en que el grafo cambia de tamaño, el workspace crece, se crean pools desechables o el reparto dinámico/barrier cuesta más que el trabajo útil.

Fuentes:
- [CPU backend](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8/ggml/src/ggml-cpu/ggml-cpu.cpp)
- [threadpool y graph compute](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8/ggml/src/ggml-cpu/ggml-cpu.c)

### E. El scheduler conserva asignaciones y buffers, pero la construcción/split sigue siendo trabajo real

El scheduler separa el grafo por backend, prepara asignaciones y buffers y mantiene copias de ejecución. El contexto de llama.cpp intenta reutilizar el scheduler cuando los parámetros son compatibles y reserva el grafo para el tamaño esperado. La ejecución asíncrona solo vuelve a asignar el grafo cuando no está ya asignado.

**Implicación:** hay que medir por separado el coste de construcción del grafo, split/alloc, ejecución de kernels y sincronización. No atribuir el tiempo de inferencia al kernel sin contabilizar esos componentes, pero tampoco asumir que el split completo ocurre necesariamente en cada token.

Fuentes:
- [backend scheduler](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8/ggml/src/ggml-backend.cpp)
- [llama context scheduler reuse](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8/src/llama-context.cpp)

### F. Hay estructura compartida en FFN, pero no demuestra por sí sola una cuantización repetida

En `llm_graph_context::build_ffn()`, el modo paralelo construye las proyecciones `up` y `gate` usando el mismo tensor de entrada `cur`. Es una oportunidad clara para rastrear si los consumidores hacen trabajo de preparación repetido.

**Implicación:** el grafo prueba que el origen es el mismo tensor. No prueba que la ruta CPU cuantice dos veces: puede haber repack, batching o una ruta de matmul diferente. Se necesita correlación entre ID de nodo/tensor, operación consumidora, función de cuantización y ciclo de grafo.

Fuente: [llama-graph.cpp](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8/src/llama-graph.cpp).

## 4. Qué debemos cambiar en Ronin: prioridades de auditoría

| Prioridad | Área | Auditoría necesaria | Candidato de cambio |
|---|---|---|---|
| P0 | Perfil de ejecución completo | Muestrear stacks/counters y tiempos por op en decode y prefill | Elegir el cuello de botella real, no el más atractivo |
| P0 | Dispatch CPU Q4_K | Registrar ruta seleccionada, ISA, shape, nrows, tiled/repack/convencional | Mejorar solo la ruta caliente real |
| P1 | Conversión y repack de activaciones | Identidad de tensor + vida de grafo + consumidores + bytes cuantizados | Compartir preparación solo si se demuestra duplicación simultánea |
| P1 | GEMV y chunk scheduler | Medir filas por tarea, chunks, barreras, trabajo por hilo y colas | Ajustar granularidad de decode para 4 hilos lógicos/2 núcleos físicos |
| P1 | FFN up/gate | Seguir nodos compartidos hasta dispatch y buffers Q8_K | Fusión o preparación compartida, si la dependencia y layout lo permiten |
| P2 | Workspace y allocator | Contabilizar crecimiento, memset, alloc/free, reutilización y picos | Eliminar inicialización o asignación probadamente redundante |
| P2 | Threadpool y sincronización | Tiempo bloqueado, spin, barreras, migraciones y afinidad | Cambiar polling/afinidad/scheduler solo con perfiles |
| P2 | KV y estado recurrente | Bytes leídos/escritos por token, copias, reshape y conversiones | Reducir tráfico del estado sin alterar semántica |
| P3 | Graph/scheduler | Coste de build, reserve, split, copy y callbacks | Cachear solo estructuras invariantes y con invalidación correcta |
| P3 | Build y dispatch ISA | Flags efectivos, LTO, target attributes y dispatch dinámico | Perfil de build por CPU; no mezclar con cambios de kernel |

## 5. Plan de trabajo correcto

1. **Congelar el control:** upstream SHA, modelo SHA, compilador, flags, runner, afinidad, 4 decode / 1 batch y holdout de 50 prompts.
2. **Perfilar sin instrumentación intrusiva:** perfil de CPU de una ejecución completa; separar prompt processing y decode. Guardar flamegraph/perf stat si el runner lo permite.
3. **Añadir trazas de dispatch de bajo coste en una ejecución diagnóstica separada:** ruta de MUL_MAT, tiled vs convencional, función dot, ISA, shapes, nrows, tipo fuente y conversión/repack seleccionados.
4. **Auditar operaciones dominantes:** recorrer desde los stacks calientes hasta el grafo y localizar recomputación, copias, barreras, conversiones y accesos de memoria evitables.
5. **Convertir cada hallazgo en una hipótesis falsable:** código mínimo, fallback upstream intacto, prueba de paridad y benchmark pareado.
6. **Medir el modelo completo:** cinco repeticiones intercaladas, mismos 50 prompts, resultados exactos y tiempos de prefill/decode, TTFT, p50/p95 y RSS.
7. **Promover únicamente mejoras repetibles.** No combinar dos cambios antes de conocer el efecto individual.

## 6. Primeras tres líneas de investigación que sí merecen trabajo

### 1) Perfilar el camino crítico real del decode

No sabemos todavía qué porcentaje del tiempo está en Q4_K dot, conversión/repack, scheduling, barreras, operaciones de activación, memoria recurrente o sampling. Sin esa distribución, cambiar un kernel puede optimizar una fracción pequeña del tiempo total.

### 2) Mapear el dispatch completo de Q4_K

Construir una matriz por shape y fase (prefill/decode): tiled sí/no, repack sí/no, kernel dot, ISA, filas por dot, bytes convertidos y tiempo. Esta matriz resuelve de raíz la confusión de las instrumentaciones H12.

### 3) Investigar granularidad de trabajo y barreras en decode

El runner objetivo presenta 4 CPUs lógicas y 2 núcleos físicos. El coste de sincronización y el reparto de chunks puede ser desproporcionado para GEMV pequeño. Probar granularidades y 1/2/4 hilos con el mismo modelo completo, sin asumir que más hilos equivalen a más velocidad.

## 7. Decisiones y límites

- No se cambia todavía el runtime de producción.
- No se fusiona ni se elimina H12 por un recuento de eventos vacío: la instrumentación anterior no cubría todos los dispatches.
- No se adopta el kernel VNNI Ronin actual: la comparación documentada lo sitúa por detrás del kernel x86 upstream.
- No se vuelve a crear un runtime paralelo. Ronin debe modificar el camino real de upstream y mantener el fallback.
- El éxito se mide en tokens/s y latencia del modelo completo, no en operaciones aisladas.

## Fuentes upstream

Todas las fuentes de código de esta auditoría están fijadas al mismo commit para que las conclusiones sean reproducibles:

- [CPU matmul dispatch](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8/ggml/src/ggml-cpu/ggml-cpu.c)
- [CPU backend](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8/ggml/src/ggml-cpu/ggml-cpu.cpp)
- [CPU operations](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8/ggml/src/ggml-cpu/ops.cpp)
- [Generic repack](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8/ggml/src/ggml-cpu/repack.cpp)
- [x86 repack](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8/ggml/src/ggml-cpu/arch/x86/repack.cpp)
- [x86 quant kernels](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8/ggml/src/ggml-cpu/arch/x86/quants.c)
- [backend scheduler](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8/ggml/src/ggml-backend.cpp)
- [threadpool and graph compute](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8/ggml/src/ggml-cpu/ggml-cpu.c)
- [llama context](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8/src/llama-context.cpp)
- [model graph](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8/src/llama-graph.cpp)
- [KV cache](https://github.com/ggml-org/llama.cpp/blob/756aea708a097e27c1aa437c4f1a2059c592ab8/src/llama-kv-cache.cpp)
