#!/usr/bin/env python3
"""Patch the pinned llama.cpp tree with the opt-in Q4_K V8 scale-only CPU path.

The upstream Q4_K vec_dot and scheduler ABI remain the fallback. The cache is
model-owned, bounded to 512 MiB, allocated only for host-resident Q4_K tensors,
and attached through ggml_tensor::extra.
"""
from pathlib import Path
import sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()

def edit(rel, old, new, label):
    path = root / rel
    source = path.read_text()
    if new in source:
        return
    if old not in source:
        raise SystemExit(f"{label}: insertion/replacement marker missing in {rel}")
    path.write_text(source.replace(old, new, 1))
    print(f"patched {rel}: {label}")

# 1) Public CPU helper used by llama.cpp's model loader to prepare the sidecar.
edit(
    "ggml/include/ggml-cpu.h",
    "    // Prepare the 16-byte-per-block Q4_K scale/min cache used by the CPU V8 dot path.
    GGML_BACKEND_API void ggml_cpu_q4k_scale_cache_prepare(const struct ggml_tensor * weights, struct ggml_tensor * cache);

    GGML_BACKEND_API void ggml_cpu_init(void);",
    "    GGML_BACKEND_API void ggml_cpu_q4k_scale_cache_prepare(const struct ggml_tensor * weights, struct ggml_tensor * cache);\n"
    "    GGML_BACKEND_API void ggml_cpu_init(void);",
    "declare scale-cache preparation API",
)

# 2) Build the 16-byte scale/min sidecar from canonical Q4_K GGUF bytes.
cpu_src = root / "ggml/src/ggml-cpu/ggml-cpu.c"
source = cpu_src.read_text()
prep_marker = "void ggml_cpu_init(void)"
prep_fn = r"""
void ggml_cpu_q4k_scale_cache_prepare(const struct ggml_tensor * weights, struct ggml_tensor * cache) {
    GGML_ASSERT(weights != NULL && cache != NULL);
    GGML_ASSERT(weights->type == GGML_TYPE_Q4_K);
    GGML_ASSERT(cache->type == GGML_TYPE_I8);
    GGML_ASSERT(weights->data != NULL && cache->data != NULL);
    const int64_t ne = ggml_nelements(weights);
    GGML_ASSERT(ne % QK_K == 0);
    const size_t n_blocks = (size_t) (ne / QK_K);
    GGML_ASSERT((size_t) ggml_nelements(cache) == n_blocks * 16);

    const block_q4_K * x = (const block_q4_K *) weights->data;
    uint8_t * out = (uint8_t *) cache->data;
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t * q = x[i].scales;
        uint8_t * dst = out + i * 16;
        for (int j = 0; j < 8; ++j) {
            if (j < 4) {
                dst[j]     = q[j] & 0x3f;
                dst[j + 8] = q[j + 4] & 0x3f;
            } else {
                dst[j]     = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
                dst[j + 8] = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
            }
        }
    }
}

"""
if "ggml_cpu_q4k_scale_cache_prepare(" not in source:
    if prep_marker not in source:
        raise SystemExit("cannot find ggml_cpu_init insertion point in ggml-cpu.c")
    cpu_src.write_text(source.replace(prep_marker, prep_fn + prep_marker, 1))
    print("patched ggml/src/ggml-cpu/ggml-cpu.c: scale-cache preparation helper")

# 3) AVX2 full-row kernel consuming original Q4_K bytes plus the scale-only cache.
quants_path = root / "ggml/src/ggml-cpu/arch/x86/quants.c"
source = quants_path.read_text()
kernel_marker = "void ggml_vec_dot_q5_K_q8_K("
kernel = r"""
float ggml_vec_dot_q4_K_q8_K_v8_scale_cache_row(
        int n, const void * vx, const void * vy, const uint8_t * scale_cache) {
    assert(n % QK_K == 0);
    const block_q4_K * GGML_RESTRICT x = (const block_q4_K *) vx;
    const block_q8_K * GGML_RESTRICT y = (const block_q8_K *) vy;
    const int nb = n / QK_K;
#if defined __AVX2__
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    __m256 acc = _mm256_setzero_ps();
    __m128 acc_m = _mm_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const uint8_t * sm = scale_cache + (size_t) i * 16;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(
            _mm_loadu_si128((const __m128i *) sm));
        const __m128i q8_sums_0 = _mm_loadu_si128((const __m128i *) &y[i].bsums[0]);
        const __m128i q8_sums_1 = _mm_loadu_si128((const __m128i *) &y[i].bsums[8]);
        const __m128i q8_sums = _mm_hadd_epi16(q8_sums_0, q8_sums_1);
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i min_products = _mm_madd_epi16(mins, q8_sums);

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = -y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);
        acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin),
                             _mm_cvtepi32_ps(min_products), acc_m);

        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_set_m128i(sc128, sc128);
        __m256i block_dot = _mm256_setzero_si256();

        for (int j = 0; j < QK_K/64; ++j) {
            const __m256i scale_l = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j + 0));
            const __m256i scale_h = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j + 1));

            const __m256i q4bits = _mm256_loadu_si256((const __m256i *) (x[i].qs + j*32));
            const __m256i q4l = _mm256_and_si256(q4bits, m4);
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

            const __m256i q8l = _mm256_loadu_si256((const __m256i *) (y[i].qs + j*64));
            const __m256i q8h = _mm256_loadu_si256((const __m256i *) (y[i].qs + j*64 + 32));
            __m256i p16l = _mm256_maddubs_epi16(q4l, q8l);
            __m256i p16h = _mm256_maddubs_epi16(q4h, q8h);
            p16l = _mm256_madd_epi16(scale_l, p16l);
            p16h = _mm256_madd_epi16(scale_h, p16h);
            block_dot = _mm256_add_epi32(block_dot, _mm256_add_epi32(p16l, p16h));
        }

        acc = _mm256_fmadd_ps(_mm256_set1_ps(d),
                              _mm256_cvtepi32_ps(block_dot), acc);
    }

    acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));
    return hsum_float_8(acc) + _mm_cvtss_f32(acc_m);
#else
    float result = 0.0f;
    ggml_vec_dot_q4_K_q8_K_generic(n, &result, sizeof(float),
        vx, sizeof(block_q4_K), vy, sizeof(block_q8_K), 1);
    return result;
#endif
}

"""
if "ggml_vec_dot_q4_K_q8_K_v8_scale_cache_row(" not in source:
    if kernel_marker not in source:
        raise SystemExit("cannot find Q5_K insertion point in x86 quants.c")
    quants_path.write_text(source.replace(kernel_marker, kernel + kernel_marker, 1))
    print("patched x86 quants.c: V8 scale-only AVX2 row kernel")

# 4) Route eligible CPU Q4_K rows through V8; retain upstream vec_dot otherwise.
cpu_src = root / "ggml/src/ggml-cpu/ggml-cpu.c"
source = cpu_src.read_text()
decl_marker = "#define GGML_CACHE_LINE  64"
decl = r"""
#if defined(__x86_64__) || defined(__i386__)
extern float ggml_vec_dot_q4_K_q8_K_v8_scale_cache_row(
    int n, const void * vx, const void * vy, const uint8_t * scale_cache);
#endif

"""
if "extern float ggml_vec_dot_q4_K_q8_K_v8_scale_cache_row" not in source:
    if decl_marker not in source:
        raise SystemExit("cannot find CPU declaration insertion point")
    source = source.replace(decl_marker, decl + decl_marker, 1)

needle = """    ggml_vec_dot_t const vec_dot      = type_traits_cpu[type].vec_dot;
    enum ggml_type const vec_dot_type = type_traits_cpu[type].vec_dot_type;
"""
replacement = needle + r"""
#if defined(__x86_64__) || defined(__i386__)
    const struct ggml_tensor * q4k_scale_cache =
        (const struct ggml_tensor *) src0->extra;
    const bool use_q4k_scale_cache =
        !params->use_ref &&
        type == GGML_TYPE_Q4_K &&
        num_rows_per_vec_dot == 1 &&
        q4k_scale_cache != NULL &&
        q4k_scale_cache->data != NULL &&
        ggml_cpu_has_avx2() &&
        ggml_cpu_has_fma();
#else
    const struct ggml_tensor * q4k_scale_cache = NULL;
    const bool use_q4k_scale_cache = false;
#endif
"""
if "const bool use_q4k_scale_cache" not in source:
    if needle not in source:
        raise SystemExit("cannot find vec_dot dispatch insertion point")
    source = source.replace(needle, replacement, 1)

call = """                    vec_dot(ne00, &tmp[(ir0 - iir0) * num_rows_per_vec_dot], (num_rows_per_vec_dot > 1 ? 16 : 0), src0_row + ir0 * nb01, (num_rows_per_vec_dot > 1 ? nb01 * nr0_split : 0), src1_col, (num_rows_per_vec_dot > 1 ? src1_col_stride : 0), num_rows_per_vec_dot);"""
call_replacement = r"""                    if (use_q4k_scale_cache) {
                        const char * weight_row = src0_row + ir0 * nb01;
                        const size_t row_index =
                            (size_t) (weight_row - (const char *) src0->data) / nb01;
                        const size_t blocks_per_row = (size_t) ne00 / QK_K;
                        const size_t total_rows = (size_t) ggml_nelements(src0) / (size_t) ne00;
                        if (row_index < total_rows) {
                            const uint8_t * scale_row = (const uint8_t *) q4k_scale_cache->data +
                                row_index * blocks_per_row * 16;
                            tmp[(ir0 - iir0) * num_rows_per_vec_dot] =
                                ggml_vec_dot_q4_K_q8_K_v8_scale_cache_row(
                                    (int) ne00, weight_row, src1_col, scale_row);
                        } else {
                            vec_dot(ne00, &tmp[(ir0 - iir0) * num_rows_per_vec_dot],
                                (num_rows_per_vec_dot > 1 ? 16 : 0), weight_row,
                                (num_rows_per_vec_dot > 1 ? nb01 * nr0_split : 0),
                                src1_col, (num_rows_per_vec_dot > 1 ? src1_col_stride : 0),
                                num_rows_per_vec_dot);
                        }
                    } else {
                        vec_dot(ne00, &tmp[(ir0 - iir0) * num_rows_per_vec_dot],
                            (num_rows_per_vec_dot > 1 ? 16 : 0), src0_row + ir0*nb01,
                            (num_rows_per_vec_dot > 1 ? nb01 * nr0_split : 0),
                            src1_col, (num_rows_per_vec_dot > 1 ? src1_col_stride : 0),
                            num_rows_per_vec_dot);
                    }"""
if "ggml_vec_dot_q4_K_q8_K_v8_scale_cache_row(" not in source:
    if call not in source:
        raise SystemExit("cannot find inner vec_dot call to replace")
    source = source.replace(call, call_replacement, 1)
cpu_src.write_text(source)
print("patched ggml-cpu.c: opt-in V8 dispatch with upstream fallback")

# 5) Allocate a bounded model-owned scale cache and attach it to CPU Q4_K weights.
model_path = root / "src/llama-model.cpp"
source = model_path.read_text()
include_marker = '#include "ggml-cpp.h"'
if '#include "ggml-cpu.h"' not in source:
    if include_marker not in source:
        raise SystemExit("cannot find llama-model.cpp include marker")
    source = source.replace(include_marker, include_marker + '\n#include "ggml-cpu.h"', 1)

load_marker = """    load_tensors_hadamard();

    return true;
}"""
load_replacement = r"""    load_tensors_hadamard();

    // Ronin V8: bounded, model-owned Q4_K scale-only sidecar.
    // Keep upstream as the default/fallback if ISA, memory or allocation gates fail.
    if (!ml.no_alloc && ggml_cpu_has_avx2() && ggml_cpu_has_fma()) {
        struct q4k_cache_target {
            ggml_tensor * weight;
            size_t bytes;
        };
        std::vector<q4k_cache_target> targets;
        size_t total_cache_bytes = 0;
        constexpr size_t max_q4k_cache_bytes = 512ull * 1024 * 1024;
        const size_t q4k_block_size = (size_t) ggml_blck_size(GGML_TYPE_Q4_K);

        for (auto & [ctx, bufs] : pimpl->ctxs_bufs) {
            GGML_UNUSED(bufs);
            for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
                if (t->type != GGML_TYPE_Q4_K || t->extra != nullptr ||
                    t->data == nullptr || t->buffer == nullptr ||
                    !ggml_backend_buffer_is_host(t->buffer) || !ggml_is_contiguous(t)) {
                    continue;
                }
                const size_t ne = (size_t) ggml_nelements(t);
                if (ne == 0 || ne % q4k_block_size != 0) {
                    continue;
                }
                const size_t bytes = (ne / q4k_block_size) * 16;
                if (bytes == 0 || total_cache_bytes > max_q4k_cache_bytes - bytes) {
                    total_cache_bytes = max_q4k_cache_bytes + 1;
                    break;
                }
                targets.push_back({t, bytes});
                total_cache_bytes += bytes;
            }
            if (total_cache_bytes > max_q4k_cache_bytes) {
                break;
            }
        }

        if (!targets.empty() && total_cache_bytes <= max_q4k_cache_bytes) {
            ggml_init_params cache_params;
            cache_params.mem_size = std::max<size_t>(4ull * 1024 * 1024, targets.size() * 1024 + 4096);
            cache_params.mem_buffer = nullptr;
            cache_params.no_alloc = true;
            ggml_context_ptr cache_ctx{ggml_init(cache_params)};
            if (cache_ctx) {
                std::vector<std::pair<ggml_tensor *, ggml_tensor *>> cache_tensors;
                cache_tensors.reserve(targets.size());
                for (const auto & target : targets) {
                    ggml_tensor * cache = ggml_new_tensor_1d(
                        cache_ctx.get(), GGML_TYPE_I8, (int64_t) target.bytes);
                    ggml_set_name(cache, "ronin_q4k_scale_cache");
                    cache_tensors.emplace_back(target.weight, cache);
                }
                ggml_backend_buffer_ptr cache_buf{
                    ggml_backend_alloc_ctx_tensors_from_buft(
                        cache_ctx.get(), ggml_backend_cpu_buffer_type())
                };
                if (cache_buf) {
                    for (const auto & entry : cache_tensors) {
                        ggml_cpu_q4k_scale_cache_prepare(entry.first, entry.second);
                    }
                    for (const auto & entry : cache_tensors) {
                        entry.first->extra = entry.second;
                    }
                    std::vector<ggml_backend_buffer_ptr> cache_bufs;
                    cache_bufs.emplace_back(std::move(cache_buf));
                    pimpl->ctxs_bufs.emplace_back(std::move(cache_ctx), std::move(cache_bufs));
                    LLAMA_LOG_INFO("%s: Q4_K V8 scale cache: %zu tensors, %.2f MiB (cap %.0f MiB)\n",
                        __func__, cache_tensors.size(), total_cache_bytes / 1048576.0,
                        max_q4k_cache_bytes / 1048576.0);
                } else {
                    LLAMA_LOG_WARN("%s: Q4_K V8 scale-cache allocation failed; using upstream kernels\n", __func__);
                }
            } else {
                LLAMA_LOG_WARN("%s: Q4_K V8 cache context allocation failed; using upstream kernels\n", __func__);
            }
        } else if (total_cache_bytes > max_q4k_cache_bytes) {
            LLAMA_LOG_INFO("%s: Q4_K V8 cache would exceed 512 MiB; using upstream kernels\n", __func__);
        }
    }

    return true;
}"""
if "Q4_K V8: bounded, model-owned" not in source:
    if load_marker not in source:
        raise SystemExit("cannot find llama_model::load_tensors end marker")
    source = source.replace(load_marker, load_replacement, 1)
model_path.write_text(source)
print("patched src/llama-model.cpp: bounded model-owned scale-cache lifecycle")

print("V8 scale-only upstream patch applied")
