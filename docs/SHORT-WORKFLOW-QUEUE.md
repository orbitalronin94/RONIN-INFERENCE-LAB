# Cola de workflows cortos — iterar rápido hacia el 1,2×

Fecha: 2026-12-10. Rama: `ronin/muse-1-2x-work`. Objetivo único: ≥1,2× en modelo
completo frente a llama.cpp (Qwen3.5-4B Q4_K_M, base 756aea70, 4 hilos,
contexto 2048). Nada más: sin calibraciones largas ni perfilados exhaustivos.

## Método (corrección del usuario, 2026-12-10)

- **Pruebas cortas de un solo prompt para iterar:** 1 prompt por run
  (`prompts=1`), 1 repetición por defecto. Solo cuando una hipótesis apunte al
  1,2× se usa el holdout completo (50 prompts, 5 repeticiones) como puerta final A/B.
- **Artefactos congelados para arranque rápido:** modelo, harness y build de
  upstream ya cacheados y reutilizados (caché de Actions por SHA/commit/CPU/ISA);
  ningún job vuelve a pagar la descarga del modelo (3,03 GB) ni la compilación
  completa salvo cache-miss.
- **Una hipótesis cada vez, A/B pareado, estratificado por CPU** (nunca mezclar
  EPYC 9V45 y 7763). Cada run se documenta aquí con su URL y su ratio
  prefill/decode frente a upstream.
- **Lanzamiento:** por navegador (el conector GitHub no expone workflow_dispatch).
  Un workflow cada vez, en cadena: lanzar el siguiente solo cuando el anterior
  haya arrancado o terminado, y con lo aprendido de su resultado.
- **Calibración larga #1: CANCELADA por el usuario** (run 48507535442, Status
  Cancelled, 22m 12s). No relanzarla. Su artefacto
  `upstream-fullmodel-baseline-calibration-48507535442` (27,3 KB) puede contener
  datos parciales: descargarlo por navegador y revisarlo antes de descartarlo.

## Cola de lanzamiento (en orden, uno cada vez)

Los 5 micro-workflows NO aceptan inputs: corren su matriz fija de 3 réplicas.
Lanzar con ref `ronin/muse-1-2x-work`, sin inputs, por navegador.

| # | Workflow | ID | Duración aprox. | Qué mide | Run URL | Resultado (ratio vs upstream) |
|---|----------|----|-----------------|----------|---------|-------------------------------|
| 1 | `benchmark-ronincpu-gemv.yml` | 446902606 | ~30 min | Matriz GEMV por working-set — directo al cuello de botella de decode | | |
| 2 | `benchmark-ronincpu-projection.yml` | 447087835 | ~30 min | Layout/tile 4096×4096 | | |
| 3 | `benchmark-q4k-ggml-upstream.yml` | 447160000 | ~45 min | Kernel vs upstream | | |
| 4 | `benchmark-ronincpu-gguf-pack.yml` | 447113575 | ~20 min | Loader/pack del GGUF | | |
| 5 | `benchmark-q4k-real-tensor.yml` | 447578965 | ~90 min | V7 vs upstream en tensores reales (ya tiene 9/9 victorias de V8; solo si cambia el código) | | |
| 6 | `benchmark-short-single-prompt-ab.yml` | (nuevo, ver abajo) | ~15–30 min | **1 prompt, control vs brazo H1** + diagnóstico llama-bench por brazo | | |
| — | `benchmark-llm-server.yml` | 446886835 | ~360 min | Holdout completo — SOLO puerta final A/B (50 prompts, 5 reps) | | |
| — | `benchmark-llm-smoke.yml` | 446743098 | ~360 min | Torneo — despriorizado, no es corto | | |

No lanzables: `benchmark-q4k-real-gguf-gemv.yml` (447283050) y `test-qwen35-*.yml`
aparecen en la API de Actions pero sus ficheros no existen en main.

## Workflow corto de 1 prompt (nuevo)

Borrador en `docs/SHORT-SINGLE-PROMPT-AB-DRAFT.yml` (YAML validado). Para usarlo:
copiar a `.github/workflows/benchmark-short-single-prompt-ab.yml` por navegador
(la App no tiene permiso `workflows`), luego lanzar con ref
`ronin/muse-1-2x-work` e inputs `arm`, `prompts=1`, `repetitions=1`.
Brazos: `control` (solo baseline), `pinning`, `fa`, `kvq8` — misma mecánica que
H1 (taskset / LLAMA_ARG_FLASH_ATTN / LLAMA_ARG_CACHE_TYPE_K,V), verificada en el
upstream fijado (common/arg.cpp soporta LLAMA_ARG_*). Cada run incluye un
diagnóstico llama-bench por brazo (-p 512 -n 128 -r 3): de ahí sale el ratio
prefill/decode frente a upstream. Build de llama.cpp restaurada de caché
cuando es posible; modelo restaurado de caché por SHA-256.

Orden de brazos cortos: control → pinning → fa → kvq8 (un run cada vez).

## H1 (primera hipótesis, docs/H1-HYPOTHESIS.md)

Pinning / FlashAttention on / KV q8_0. Expectativa honesta: 0–5%, no el 1,2×.
Su función es cerrar la vía de configuración. Gate completo (50 prompts, 5 reps)
solo si un brazo corto apunta alto. El workflow H1 largo sigue en
`docs/H1-WORKFLOW-DRAFT.yml` para la puerta final.

## Medición local (VM EPYC 9D25, 4 vCPU — solo A/B relativos)

- Control llama-bench `-p 512 -n 128 -t 4 -r 3`, upstream 756aea70:
  **prefill 12,088 ±0,546 tok/s; decode 2,957 ±0,467 tok/s**; wall 324,7 s;
  RSS máx. 4278,5 MiB. BW efectivo en decode ~9,0 GB/s (~48% del STREAM
  triad local de 18,8 GB/s con 4 hilos).
- H1a local (taskset -c 0-3): el primer intento murió con un reinicio del
  runtime (sin resultado). Suite local H1a+H1b+H1c relanzada en segundo plano
  (~16 min); resultados pendientes.
- Flags verificados: `llama-bench -fa on` y `-ctk q8_0 -ctv q8_0`.

## Variables congeladas

Ver `docs/BOTTLENECK-FREEZE.md`.
