# Cola de workflows cortos — iterar rápido hacia el 1,2×

Fecha: 2026-12-10. Rama: `ronin/muse-1-2x-work`. Objetivo único: ≥1,2× en modelo
completo frente a llama.cpp (Qwen3.5-4B Q4_K_M, base 756aea70, 4 hilos,
contexto 2048). Nada más: sin calibraciones largas ni perfilados exhaustivos.

## Método (corrección del usuario, 2026-12-10)

- **Pruebas cortas para iterar:** subconjunto pequeño del holdout (5–10 prompts),
  1–3 repeticiones, un solo brazo por run. Solo cuando una hipótesis apunte al
  1,2× se usa el holdout completo (50 prompts, 5 repeticiones) como puerta final A/B.
- **Artefactos congelados para arranque rápido:** reutilizar el modelo, el harness
  y la build de upstream ya cacheados en el runner en vez de descargarlos y
  compilarlos en cada run. Ningún job debe pagar de nuevo la descarga del modelo
  (3,03 GB) ni la compilación completa de llama.cpp.
- **Una hipótesis cada vez, A/B pareado, estratificado por CPU** (nunca mezclar
  EPYC 9V45 y 7763). Cada run se documenta aquí con su URL y su ratio
  prefill/decode frente a upstream.
- **Lanzamiento:** por navegador (el conector GitHub no expone workflow_dispatch).
  Un workflow cada vez, en cadena: lanzar el siguiente solo cuando el anterior
  haya arrancado o terminado, y con lo aprendido de su resultado.
- **NO duplicar la calibración larga #1** (run 48507535442, en curso en main).

## Cola (cortos primero)

| # | Workflow | ID | Duración aprox. | Qué mide | Run URL | Resultado (ratio vs upstream) |
|---|----------|----|-----------------|----------|---------|-------------------------------|
| 1 | `benchmark-ronincpu-gguf-pack.yml` | 447113575 | ~20 min | Loader/pack del GGUF | | |
| 2 | `benchmark-ronincpu-gemv.yml` | 446902606 | ~30 min, 3 réplicas | Matriz GEMV por working-set — directo al cuello de botella de decode | | |
| 3 | `benchmark-ronincpu-projection.yml` | 447087835 | ~30 min, 3 réplicas | Layout/tile 4096×4096 | | |
| 4 | `benchmark-q4k-ggml-upstream.yml` | 447160000 | ~45 min, 3 réplicas | Kernel vs upstream | | |
| 5 | `benchmark-q4k-real-tensor.yml` | 447578965 | ~90 min, 3 réplicas | V7 vs upstream en tensores reales (ya tiene 9/9 victorias de V8; solo re-lanzar si cambia el código) | | |
| — | `benchmark-llm-server.yml` | 446886835 | ~360 min | Holdout completo en servidor — SOLO puerta final A/B (50 prompts, 5 reps). Vehículo de H1 cuando se añadan sus inputs. | | |
| — | `benchmark-llm-smoke.yml` | 446743098 | ~360 min | Torneo — despriorizado, no es corto | | |

No lanzables: `benchmark-q4k-real-gguf-gemv.yml` (447283050) y `test-qwen35-*.yml`
aparecen en la API de Actions pero sus ficheros no existen en main.

## H1 (primera hipótesis, docs/H1-HYPOTHESIS.md)

Pinning / FlashAttention on / KV q8_0, un brazo cada vez. Workflow A/B en
`docs/H1-WORKFLOW-DRAFT.yml` (copiar a `.github/workflows/benchmark-upstream-h1-ab.yml`
por navegador: la App no tiene permiso `workflows`). Gate: mediana decode ≥1,05×
y wall ≥1,05×, TTFT sin regresión >2%, salidas idénticas, RSS +≤1%.
Expectativa honesta: 0–5%, no el 1,2×. Su función es cerrar la vía de config.

## Medición local (VM EPYC 9D25, 4 vCPU — solo A/B relativos)

- Control llama-bench `-p 512 -n 128 -t 4 -r 3`, upstream 756aea70:
  **prefill 12,088 ±0,546 tok/s; decode 2,957 ±0,467 tok/s**; wall 324,7 s;
  RSS máx. 4278,5 MiB. Ancho de banda efectivo en decode: ~9,0 GB/s
  (3,03 GB × 2,957 tok/s), ~48% del STREAM triad local (18,8 GB/s, 4 hilos).
- H1a local (taskset -c 0-3, mismos args): en curso al escribir este doc.
- H1b/H1c locales: `llama-bench -fa on` y `-ctk q8_0 -ctv q8_0` (flags verificados).

## Variables congeladas

Ver `docs/BOTTLENECK-FREEZE.md`.
