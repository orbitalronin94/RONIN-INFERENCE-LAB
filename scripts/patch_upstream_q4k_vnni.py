#!/usr/bin/env python3
"""Apply Ronin's opt-in AVX-512 VNNI Q4_K x Q8_K kernel to pinned llama.cpp.

The scheduler ABI, nrows=1, generic fallback and upstream AVX2 path are unchanged.
The helper is selected only at runtime when every required CPU feature is present.
"""
from pathlib import Path
import sys

path = Path(sys.argv[1] if len(sys.argv) > 1 else "ggml/src/ggml-cpu/arch/x86/quants.c")
source = path.read_text()

marker = "void ggml_vec_dot_q4_K_q8_K("
if "ggml_vec_dot_q4_K_q8_K_vnni" in source:
    raise SystemExit("VNNI patch already present; refusing a duplicate insertion")
if marker not in source:
    raise SystemExit(f"cannot find upstream insertion point: {marker}")

include = "#if defined(__x86_64__) || defined(__i386__)\n#include <immintrin.h>\n#endif\n"
if include not in source:
    anchor = '#include <stdio.h>  // for GGML_ASSERT\n'
    if anchor not in source:
        raise SystemExit("cannot find stable include insertion point")
    source = source.replace(anchor, anchor + include, 1)

helper = r"""
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
// Ronin experiment: keep upstream's one-row ABI and scheduler unchanged.
// This uses VNNI for the Q4_K x Q8_K integer dot, then the same affine
// minimum correction and per-block scale semantics as the upstream kernel.
__attribute__((target("avx2,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,fma")))
static float ggml_vec_dot_q4_K_q8_K_vnni(int n, const void * vx, const void * vy) {
    const block_q4_K * GGML_RESTRICT x = (const block_q4_K *) vx;
    const block_q8_K * GGML_RESTRICT y = (const block_q8_K *) vy;
    const int nb = n / QK_K;
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    __m512 scaled_acc = _mm512_setzero_ps();
    __m128 min_acc = _mm_setzero_ps();
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    for (int i = 0; i < nb; ++i) {
        uint32_t unpacked[4];
        memcpy(unpacked, x[i].scales, 12);
        unpacked[3] = ((unpacked[2] >> 4) & kmask2) |
                      (((unpacked[1] >> 6) & kmask3) << 4);
        const uint32_t upper = unpacked[1] & kmask1;
        unpacked[1] = (unpacked[2] & kmask2) |
                      (((unpacked[0] >> 6) & kmask3) << 4);
        unpacked[2] = upper;
        unpacked[0] &= kmask1;

        const __m256i scales_and_mins = _mm256_cvtepu8_epi16(
            _mm_set_epi32(unpacked[3], unpacked[2], unpacked[1], unpacked[0]));
        const uint8_t * scales = (const uint8_t *) unpacked;

        const __m256i q8_sums_256 = _mm256_loadu_si256(
            (const __m256i *) y[i].bsums);
        const __m128i q8_sums = _mm_hadd_epi16(
            _mm256_extracti128_si256(q8_sums_256, 0),
            _mm256_extracti128_si256(q8_sums_256, 1));
        const __m128i min_products = _mm_madd_epi16(
            _mm256_extracti128_si256(scales_and_mins, 1), q8_sums);

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = -y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);
        min_acc = _mm_fmadd_ps(_mm_set1_ps(dmin),
                               _mm_cvtepi32_ps(min_products), min_acc);

        __m512i block_dot = _mm512_setzero_si512();
        for (int pair = 0; pair < 4; ++pair) {
            const __m256i packed = _mm256_loadu_si256(
                (const __m256i *) (x[i].qs + pair * 32));
            const __m256i q4_low = _mm256_and_si256(packed, nibble_mask);
            const __m256i q4_high = _mm256_and_si256(
                _mm256_srli_epi16(packed, 4), nibble_mask);
            __m512i q4_values = _mm512_castsi256_si512(q4_low);
            q4_values = _mm512_inserti64x4(q4_values, q4_high, 1);
            const __m512i q8_values = _mm512_loadu_si512(
                (const void *) (y[i].qs + pair * 64));

            __m512i lane_scales = _mm512_set1_epi32((int) scales[pair * 2 + 1]);
            lane_scales = _mm512_mask_mov_epi32(
                lane_scales, 0x00ff, _mm512_set1_epi32((int) scales[pair * 2]));
            const __m512i dot = _mm512_dpbusd_epi32(
                _mm512_setzero_si512(), q4_values, q8_values);
            block_dot = _mm512_add_epi32(
                block_dot, _mm512_mullo_epi32(dot, lane_scales));
        }
        scaled_acc = _mm512_fmadd_ps(
            _mm512_set1_ps(d), _mm512_cvtepi32_ps(block_dot), scaled_acc);
    }

    float scaled_lanes[16];
    float min_lanes[4];
    _mm512_storeu_ps(scaled_lanes, scaled_acc);
    _mm_storeu_ps(min_lanes, min_acc);
    float result = 0.0f;
    for (int i = 0; i < 16; ++i) result += scaled_lanes[i];
    for (int i = 0; i < 4; ++i) result += min_lanes[i];
    return result;
}
#endif

"""
source = source.replace(marker, helper + marker, 1)

needle = """void ggml_vec_dot_q4_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);"""
replacement = """void ggml_vec_dot_q4_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    if (nrc == 1) {
        // Cache CPU feature detection: this dot function is called once per row.
        static int vnni_state = 0; // 0=unknown, 1=unavailable, 2=available
        int state = __atomic_load_n(&vnni_state, __ATOMIC_ACQUIRE);
        if (state == 0) {
            __builtin_cpu_init();
            const int detected =
                __builtin_cpu_supports("avx2") &&
                __builtin_cpu_supports("avx512f") &&
                __builtin_cpu_supports("avx512bw") &&
                __builtin_cpu_supports("avx512dq") &&
                __builtin_cpu_supports("avx512vl") &&
                __builtin_cpu_supports("avx512vnni") &&
                __builtin_cpu_supports("fma");
            int expected = 0;
            __atomic_compare_exchange_n(&vnni_state, &expected,
                detected ? 2 : 1, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
            state = __atomic_load_n(&vnni_state, __ATOMIC_ACQUIRE);
        }
        if (state == 2) {
            *s = ggml_vec_dot_q4_K_q8_K_vnni(n, vx, vy);
            return;
        }
    }
#endif
    assert(nrc == 1);"""
if needle not in source:
    raise SystemExit("cannot find exact upstream Q4_K dispatch insertion point")
source = source.replace(needle, replacement, 1)
path.write_text(source)
print(f"patched {path}: runtime VNNI path added; upstream AVX2/generic fallbacks retained")
