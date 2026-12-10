# Congelación del cuello de botella

Fecha: 2026-12-10. Rama: `ronin/muse-1-2x-work`. Objetivo único: ≥1,2× en modelo
completo frente a llama.cpp. Este documento fija qué NO varía entre pruebas,
para que cada hipótesis se mida limpia contra el mismo cuello de botella.

## Variables congeladas (idénticas en control y en cada brazo)

| Variable | Valor congelado |
|----------|-----------------|
| Modelo | Qwen3.5-4B Q4_K_M, `ggml-org/Qwen3.5-4B-GGUF` rev `8d43d97`, 3.032.091.584 bytes, SHA-256 `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14` |
| Base upstream | llama.cpp `756aea708a097e27c1aa437c4f1a2059c592ab8a` (2026-12-09) |
| Hilos | 4 (`-t 4 -tb 4`) |
| Contexto | 2048 |
| Temperatura / semilla | temp 0, seed 424242 |
| Generación | máx. 256 tokens por prompt |
| Holdout | 50 prompts en español (completo solo para la puerta final A/B; 5–10 prompts para iterar) |
| Warmup | 3 en proceso por repetición; ≥5 repeticiones en la puerta final |
| Cuantización | Q4_K_M en pesos; KV cache F16 salvo el brazo que la cambie |
| CPU | estratificado: EPYC 9V45 y EPYC 7763 por separado, nunca mezclados |

Cambiar una sola de estas variables invalida la comparación con la línea base
y exige recalibrar. La variable bajo prueba en cada run es UNA sola (ver H1).

## Candidato a cuello de botella: decode GEMV Q4_K, bandwidth-bound

Evidencia (línea base + perfil fase 1, 2026-12-10):

- El decode es ~93% del wall: TTFT mediana 1,043 s frente a wall mediano
  14,530 s (EPYC 9V45). El 1,2× en modelo completo exige ~1,2× en decode.
- Ancho de banda efectivo en decode: 36,0 GB/s (9V45: 11,881 tok/s) y
  28,3 GB/s (7763: 9,331 tok/s). El 1,2× exige 43,2 / 34,0 GB/s efectivos,
  o menos bytes por token, o más tokens por pasada de pesos.
- Prefill interactivo pierde un 24% frente a llama-bench (~0,19 s de coste
  fijo por request); decode interactivo ≈ llama-bench (2,4% de diferencia):
  poco overhead de servidor en decode. El prefill NO es el cuello.
- Código fijado: `ggml_vec_dot_q4_K_q8_K` (quants.c:2167) no tiene rama VNNI
  (AVX2 maddubs+madd+FMA); VNNI solo existe en el dot Q2_0. `nrows = 1` en x86.
  El mejor kernel V8 ganó 1,074× en microbenchmark pero 0,9984× prefill /
  1,0034× decode en modelo completo y fue rechazado: el microbenchmark no
  predice el modelo completo.
- Medición local (VM EPYC 9D25, 4 vCPU, solo A/B relativos): control
  llama-bench `-p 512 -n 128 -t 4 -r 3` → prefill 12,088 ±0,546 tok/s,
  decode 2,957 ±0,467 tok/s, RSS máx. 4278,5 MiB. BW efectivo en decode
  ~9,0 GB/s, ~48% del STREAM triad local (18,8 GB/s con 4 hilos;
  24,1 GB/s con 1 hilo — 1 hilo supera a 4 en streaming en esta VM).
  STREAM limpio descarta que el límite local sea solo el hardware: hay
  margen entre el 48% alcanzado y el techo de streaming.

## Qué se varía, en orden (una hipótesis cada vez)

1. **H1 — config (en curso):** pinning (H1a), FlashAttention on (H1b),
   KV q8_0 (H1c). Expectativa honesta 0–5%. Cierra la vía de configuración.
2. **H2 — speculative decoding:** única vía SOTA que sube tokens por pasada
   de pesos (draft model + aceptación por categoría del holdout).
3. **H3 — layout VNNI4-interleaved repack para prefill** (solo si el perfil
   muestra que el prefill limita alguna categoría).

No probar primero: sparsity no estructurada, 2-bit/ternario, AMX (no está en
los runners AMD de GitHub ni en local), rutas ARM.

## Línea base de referencia

- EPYC 9V45: 56,039 prefill / 11,881 decode tok/s.
- EPYC 7763: 22,005 prefill / 9,331 decode tok/s.
- Calibración de 5 runs (run 48507535442, en curso en main): usar sus
  `baseline-calibration.json`/`.md` como base congelada cuando termine.
  No duplicarla.
