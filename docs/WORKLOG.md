# Worklog

Rama ronin/muse-1-2x-work: trabajo para llegar a 1,2x en modelo completo frente a llama.cpp (Qwen3.5-4B Q4_K_M, 4 hilos, contexto 2048, holdout 50 prompts).

Calibracion de 5 runs pendiente de lanzar.

## 2026-12-10 — Fase 1: perfil + H1

- Permiso ampliado: todas las acciones y pruebas que hagan falta en esta rama hasta el 1,2x.
- Calibracion de 5 runs en marcha: run 48507535442 (workflow_dispatch en main, 08:44:47Z). Sin duplicar.
- Perfil: decode ~93% del wall; BW efectivo 36,0 GB/s (9V45) / 28,3 GB/s (7763); el 1,2x exige 43,2 / 34,0 GB/s. Local: STREAM triad 18,8 GB/s (4 hilos) / 24,1 GB/s (1 hilo); build upstream 756aea70 OK (llama-bench + llama-server).
- H1 (docs/H1-HYPOTHESIS.md): pinning / FA on / KV q8_0, expectativa honesta 0-5%. Workflow A/B pareado en docs/H1-WORKFLOW-DRAFT.yml: copiar a .github/workflows/benchmark-upstream-h1-ab.yml por navegador (la App no tiene permiso `workflows`) y lanzar con ref ronin/muse-1-2x-work, un brazo cada vez.
- Despues de H1: H2 speculative decoding, H3 layout VNNI4 para prefill.

## 2026-12-10 — Método: solo el 1,2×, pruebas cortas, artefactos congelados

- Corrección del usuario: solo luchar por el 1,2×. Iterar con subconjunto pequeño del holdout (5–10 prompts, 1–3 reps), modelo/harness/build congelados y reutilizados; holdout completo (50 prompts, 5 reps) solo para la puerta final A/B.
- Nuevos docs: docs/SHORT-WORKFLOW-QUEUE.md (cola de workflows cortos, en cadena, con columna de run URL y ratio) y docs/BOTTLENECK-FREEZE.md (variables congeladas; cuello de botella = decode GEMV Q4_K, bandwidth-bound).
- Medición local, control upstream 756aea70 (llama-bench -p 512 -n 128 -t 4 -r 3, VM EPYC 9D25, solo A/B relativos): prefill 12,088 ±0,546 tok/s; decode 2,957 ±0,467 tok/s; wall 324,7 s; RSS máx. 4278,5 MiB. BW efectivo en decode ~9,0 GB/s (~48% del STREAM triad local).
- H1a local (taskset -c 0-3, mismos args): en curso al actualizar este worklog. H1b/H1c locales con flags verificados: llama-bench -fa on y -ctk q8_0 -ctv q8_0.
- Calibración run 48507535442 sigue en curso (último estado conocido ~10:00 CET). Sin duplicar.
