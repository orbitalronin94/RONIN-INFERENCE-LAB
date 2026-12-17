#include "ggml-common.h"
#include "ggml-cpu.h"
#include "ggml-cpu/quants.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern int32_t ronin_q8_0_quantize_ffi(const float *, uint8_t *);
extern float ronin_q8_0_dot_ffi(const uint8_t *, const uint8_t *);

_Static_assert(sizeof(block_q8_0) == 34, "Q8_0 block layout mismatch");

static uint32_t rng = 0x9e3779b9u;
static uint32_t next_u32(void) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}

int main(void) {
    ggml_cpu_init();
    const int samples = 4096;
    int quantize_mismatches = 0;
    int dot_mismatches = 0;
    float max_abs_error = 0.0f;

    for (int sample = 0; sample < samples; ++sample) {
        float x[32], y[32];
        for (int i = 0; i < 32; ++i) {
            x[i] = ((int32_t)next_u32() / 2147483648.0f) * 4.0f;
            y[i] = ((int32_t)next_u32() / 2147483648.0f) * 2.0f;
        }

        block_q8_0 ggml_x, ggml_y;
        uint8_t ronin_x[34], ronin_y[34];
        quantize_row_q8_0_generic(x, &ggml_x, 32);
        quantize_row_q8_0_generic(y, &ggml_y, 32);
        if (ronin_q8_0_quantize_ffi(x, ronin_x) != 0 ||
            ronin_q8_0_quantize_ffi(y, ronin_y) != 0) {
            fprintf(stderr, "Ronin Q8_0 quantizer FFI failed at sample %d\n", sample);
            return 2;
        }
        if (memcmp(&ggml_x, ronin_x, sizeof(ggml_x)) != 0 ||
            memcmp(&ggml_y, ronin_y, sizeof(ggml_y)) != 0) {
            ++quantize_mismatches;
        }

        float ggml_dot = 0.0f;
        ggml_vec_dot_q8_0_q8_0_generic(32, &ggml_dot, 0,
            &ggml_x, 0, &ggml_y, 0, 1);
        const float ronin_dot = ronin_q8_0_dot_ffi(ronin_x, ronin_y);
        const float error = fabsf(ggml_dot - ronin_dot);
        if (error > max_abs_error) max_abs_error = error;
        const float tolerance = 2.0e-6f * fmaxf(fabsf(ggml_dot), 1.0f);
        if (!isfinite(ronin_dot) || error > tolerance) ++dot_mismatches;
    }

    printf("benchmark=q8_0_compiled_ggml_differential_only\n");
    printf("samples=%d\n", samples);
    printf("quantize_mismatches=%d\n", quantize_mismatches);
    printf("dot_mismatches=%d\n", dot_mismatches);
    printf("max_absolute_dot_error=%.9g\n", max_abs_error);
    if (quantize_mismatches || dot_mismatches) {
        printf("parity=FAIL\n");
        return 1;
    }
    printf("parity=PASS\n");
    return 0;
}
