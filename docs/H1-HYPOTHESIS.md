# Hipotesis H1 — plan por fase + pinning + overhead de grafo

Fecha: 2026-12-10. Objetivo: >=1,2x en modelo completo frente a llama.cpp
(Qwen3.5-4B Q4_K_M, base 756aea70, 4 hilos, contexto 2048, holdout de 50
prompts en espanol, 5 repeticiones tras warmup, A/B pareado).

## Perfil que la motiva (medido o derivado de la linea base)

- El decode es ~93% del wall: TTFT mediana 1,043 s frente a wall mediano
  14,530 s (EPYC 9V45). El 1,2x exige ~1,2x en decode.
- Ancho de banda efectivo en decode: 36,0 GB/s (9V45: 11,881 tok/s) y
  28,3 GB/s (7763: 9,331 tok/s). El 1,2x exige 43,2 / 34,0 GB/s efectivos,
  o menos bytes por token, o mas tokens por pasada de pesos.
- Prefill interactivo pierde un 24% frente a llama-bench (42,806 vs
  56,039 tok/s): ~0,19 s de coste fijo por request. Decode interactivo es
  casi igual a llama-bench (2,4% de diferencia): poco overhead de servidor
  en decode.
- Local (VM EPYC 9D25, 4 vCPU, 1,5 GHz): STREAM limpio triad 18,8 GB/s
  (4 hilos) y 24,1 GB/s (1 hilo); 1 hilo supera a 4 en streaming.
  La VM local no sirve para valores absolutos, solo para A/B relativos.
- Codigo fijado: ggml_vec_dot_q4_K_q8_K no tiene rama VNNI (AVX2
  maddubs+madd+FMA); VNNI solo existe en el dot Q2_0. nrows = 1 en x86.
  Defaults actuales: FlashAttention AUTO, KV cache F16, -t 4 -tb 4, sin pinning.

## Control

Exactamente la calibracion: llama-server -t 4 -tb 4, sin taskset, FA AUTO,
KV F16, OMP_NUM_THREADS=4, mismo modelo/commit/holdout.

## Candidato (un cambio por brazo)

- H1a: solo pinning, taskset -c 0-3 antes de cargar el modelo
  (first-touch NUMA-local, sin migracion de vCPU en runners compartidos).
- H1b: H1a + FlashAttention forzado (-fa 1).
- H1c: H1a + KV cache q8_0 (--cache-type-k q8_0 --cache-type-v q8_0).

## Break-even y expectativa honesta

Coste ~0 en todos los brazos (sin preparacion, sin memoria extra; KV q8_0
incluso reduce memoria). Expectativa: 0-5% en total, NO el 1,2x. El +21%
del informe SOTA era en un SPR de 40 cores/2 sockets, no en un runner de
4 vCPU y 1 NUMA. La funcion de H1 es cuantificar overhead/varianza y
cerrar la via de configuracion antes de tocar kernels.

## Gate A/B (el del repo)

5 repeticiones, 50 prompts, pareado/intercalado en el mismo tipo de runner,
tras 3 warmups en proceso. Se acepta un brazo solo si mediana de decode
>=1,05x y wall mediano >=1,05x, TTFT sin regresion >2%, salidas identicas
(temp 0, semilla 424242) y RSS sin aumento >1%.

## Estado y siguiente paso

- Calibracion de 5 runs en marcha: run 48507535442 (workflow_dispatch en
  main). Sin ella no hay A/B valida como gate.
- Para lanzar H1 hace falta anadir sus inputs a benchmark-llm-server.yml
  en esta rama. OJO: la App de GitHub instalada no tiene el permiso
  `workflows`, asi que los ficheros de .github/workflows/ no se pueden
  editar por conector; hace falta la UI del navegador o ampliar el permiso.
- Despues de H1: H2 speculative decoding (unica via que sube tokens por
  pasada de pesos) y H3 layout repackeado estilo VNNI4 para prefill.
