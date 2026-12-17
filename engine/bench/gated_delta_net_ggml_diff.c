#include "ggml.h"
#include "ggml-cpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int32_t ronin_gated_delta_net_step_ffi(
    const float *, const float *, const float *, const float *, size_t,
    float, float *, size_t, float *);

static float sig(int i, float a, float b) {
    return sinf((float)i * a) * 0.7f + cosf((float)i * b) * 0.2f;
}

static float max_error(const float *a, const float *b, int n) {
    float m = 0.0f;
    for (int i = 0; i < n; ++i) {
        float e = fabsf(a[i] - b[i]);
        if (e > m) m = e;
    }
    return m;
}

static int run_case(int vector_gate) {
    const int d = 8;
    const int gate_n = vector_gate ? d : 1;
    struct ggml_init_params p = {
        .mem_size = 8 * 1024 * 1024,
        .mem_buffer = NULL,
        .no_alloc = false,
    };
    struct ggml_context *ctx = ggml_init(p);
    if (!ctx) return 2;

    struct ggml_tensor *q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, 1, 1, 1);
    struct ggml_tensor *k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, 1, 1, 1);
    struct ggml_tensor *v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, 1, 1, 1);
    struct ggml_tensor *g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, gate_n, 1, 1, 1);
    struct ggml_tensor *beta = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, 1, 1);
    struct ggml_tensor *state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, d, 1, 1);
    float *qd = ggml_get_data_f32(q), *kd = ggml_get_data_f32(k);
    float *vd = ggml_get_data_f32(v), *gd = ggml_get_data_f32(g);
    float *bd = ggml_get_data_f32(beta), *sd = ggml_get_data_f32(state);
    float initial[d*d], ronin_state[d*d], ronin_out[d], ggml_state[d*d];

    for (int i = 0; i < d; ++i) {
        qd[i] = sig(i, 0.17f, 0.031f);
        kd[i] = sig(i, 0.11f, 0.047f);
        vd[i] = sig(i, 0.23f, 0.019f);
    }
    for (int i = 0; i < gate_n; ++i) gd[i] = vector_gate ? (-0.015f - 0.002f*i) : -0.037f;
    bd[0] = 0.63f;
    for (int i = 0; i < d*d; ++i) initial[i] = sig(i, 0.071f, 0.013f) * 0.1f;
    memcpy(sd, initial, sizeof(initial));
    memcpy(ronin_state, initial, sizeof(initial));

    struct ggml_tensor *out = ggml_gated_delta_net_ext(
        ctx, q, k, v, g, beta, state, NULL, NULL, NULL, NULL, false);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    enum ggml_status status = ggml_graph_compute_with_ctx(ctx, graph, 1);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "GGML GDN graph status=%d\n", (int)status);
        ggml_free(ctx);
        return 3;
    }

    int rc = ronin_gated_delta_net_step_ffi(
        qd, kd, vd, gd, (size_t)gate_n, bd[0], ronin_state, (size_t)d, ronin_out);
    if (rc != 0) {
        fprintf(stderr, "Ronin GDN FFI status=%d\n", rc);
        ggml_free(ctx);
        return 4;
    }

    const float *actual = ggml_get_data_f32(out);
    const int output_n = (int)(ggml_nelements(out));
    if (output_n < d + d*d) {
        fprintf(stderr, "unexpected GDN output elements=%d expected_at_least=%d\n",
                output_n, d + d*d);
        ggml_free(ctx);
        return 5;
    }
    memcpy(ggml_state, actual + d, sizeof(ggml_state));
    float output_error = max_error(ronin_out, actual, d);
    float state_error = max_error(ronin_state, ggml_state, d*d);
    printf("case=%s\noutput_max_abs_error=%.9g\nstate_max_abs_error=%.9g\n",
           vector_gate ? "vector_gate" : "scalar_gate", output_error, state_error);
    ggml_free(ctx);
    return (output_error > 2.0e-5f || state_error > 2.0e-5f) ? 1 : 0;
}

int main(void) {
    ggml_cpu_init();
    puts("benchmark=gated_delta_net_single_token_compiled_ggml_diff");
    int scalar = run_case(0);
    int vector = run_case(1);
    int fail = scalar || vector;
    puts(fail ? "parity=FAIL" : "parity=PASS");
    return fail ? 1 : 0;
}
