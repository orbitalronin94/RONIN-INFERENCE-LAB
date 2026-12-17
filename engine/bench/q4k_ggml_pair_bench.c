#include "ggml-common.h"
#include "ggml-quants.h"
#include "ggml-cpu/quants.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern float ronin_q4k_row_dot_q8k_ffi(const uint8_t * q4, const uint8_t * q8, size_t block_count);

_Static_assert(sizeof(block_q4_K) == 144, "unexpected GGML Q4_K layout");
_Static_assert(sizeof(block_q8_K) == 292, "unexpected GGML Q8_K layout");

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (double)ts.tv_sec * 1.0e9 + (double)ts.tv_nsec;
}

static int read_exact(const char * path, void * dst, size_t bytes) {
    FILE * f = fopen(path, "rb");
    if (!f) { perror(path); return 0; }
    size_t n = fread(dst, 1, bytes, f);
    int ok = n == bytes && fgetc(f) == EOF;
    fclose(f);
    if (!ok) fprintf(stderr, "unexpected file size: %s (wanted %zu bytes)\n", path, bytes);
    return ok;
}

static double median(double * values, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (values[j] < values[i]) {
                double tmp = values[i]; values[i] = values[j]; values[j] = tmp;
            }
        }
    }
    return values[n / 2];
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s q4k-row.bin input.f32 input_features\n", argv[0]);
        return 64;
    }
    const size_t k = (size_t)strtoull(argv[3], NULL, 10);
    if (!k || k % 256) return 65;
    const size_t blocks = k / 256;
    const size_t q4_bytes = blocks * sizeof(block_q4_K);
    const size_t q8_bytes = blocks * sizeof(block_q8_K);

    block_q4_K * weights = malloc(q4_bytes);
    float * input = malloc(k * sizeof(float));
    block_q8_K * activations = malloc(q8_bytes);
    if (!weights || !input || !activations) return 70;
    if (!read_exact(argv[1], weights, q4_bytes) || !read_exact(argv[2], input, k * sizeof(float))) return 66;

    // Both arms consume exactly the same canonical Q8_K activation blocks.
    quantize_row_q8_K_ref(input, activations, (int64_t)k);
    float ggml = 0.0f;
    ggml_vec_dot_q4_K_q8_K((int)k, &ggml, 0, weights, 0, activations, 0, 1);
    float ronin = ronin_q4k_row_dot_q8k_ffi((const uint8_t *)weights, (const uint8_t *)activations, blocks);
    float abs_error = fabsf(ggml - ronin);
    float tolerance = 5.0e-5f * fmaxf(fabsf(ggml), 1.0f);
    if (!isfinite(ggml) || !isfinite(ronin) || abs_error > tolerance) {
        fprintf(stderr, "parity failed: ggml=%.9g ronin=%.9g abs=%.9g tol=%.9g\n", ggml, ronin, abs_error, tolerance);
        return 2;
    }

    const int repetitions = 21;
    const int iterations = 2000;
    double ggml_ns[repetitions], ronin_ns[repetitions];
    volatile float sink = 0.0f;
    for (int warm = 0; warm < 100; ++warm) {
        ggml_vec_dot_q4_K_q8_K((int)k, &ggml, 0, weights, 0, activations, 0, 1);
        ronin = ronin_q4k_row_dot_q8k_ffi((const uint8_t *)weights, (const uint8_t *)activations, blocks);
        sink += ggml + ronin;
    }

    for (int rep = 0; rep < repetitions; ++rep) {
        int first_ggml = (rep % 2) == 0;
        for (int arm = 0; arm < 2; ++arm) {
            int run_ggml = arm == 0 ? first_ggml : !first_ggml;
            double start = now_ns();
            for (int i = 0; i < iterations; ++i) {
                float value;
                if (run_ggml) {
                    ggml_vec_dot_q4_K_q8_K((int)k, &value, 0, weights, 0, activations, 0, 1);
                } else {
                    value = ronin_q4k_row_dot_q8k_ffi((const uint8_t *)weights, (const uint8_t *)activations, blocks);
                }
                sink += value;
            }
            double elapsed = (now_ns() - start) / (double)iterations;
            if (run_ggml) ggml_ns[rep] = elapsed;
            else ronin_ns[rep] = elapsed;
        }
    }

    double ggml_median = median(ggml_ns, repetitions);
    double ronin_median = median(ronin_ns, repetitions);
    printf("benchmark=single_real_q4k_row_gemv_kernel_only\n");
    printf("reference=compiled_pinned_ggml_vec_dot_q4_K_q8_K\n");
    printf("upstream_commit=756aea708a097e27c1aa437c4f1a2059c592ab8a\n");
    printf("input_features=%zu\n", k);
    printf("q4k_blocks=%zu\n", blocks);
    printf("repetitions=%d\n", repetitions);
    printf("iterations_per_arm_per_repetition=%d\n", iterations);
    printf("ggml_median_ns=%.3f\n", ggml_median);
    printf("ronin_median_ns=%.3f\n", ronin_median);
    printf("speedup_ronin_over_ggml=%.6f\n", ggml_median / ronin_median);
    printf("absolute_output_error=%.9g\n", abs_error);
    printf("parity=PASS\n");
    printf("sink=%.9g\n", (float)sink);
    return 0;
}
