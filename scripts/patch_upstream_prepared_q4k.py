#!/usr/bin/env python3
"""Patch pinned llama.cpp with a Q4_K prepared scale/min sidecar path.

The sidecar stores only 16 scale/min bytes per Q4_K block. Original quantized
payloads remain mmap-backed and are read in place. The normal upstream dot
kernel remains the fallback for tensors without a CPU sidecar.
"""
from pathlib import Path
import sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
def edit(rel, transform):
    path = root / rel
    text = path.read_text()
    updated = transform(text)
    if updated == text:
        raise SystemExit(f"patch made no change to {rel}")
    path.write_text(updated)
    print(f"patched {rel}")

# Public CPU helper used by the llama model loader to prepare the small sidecar.
def patch_cpu_header(text):
    anchor = "    GGML_BACKEND_API void ggml_cpu_init(void);"
    insert = """#if defined(__x86_64__) || defined(__i386__)
    // Prepared Q4_K sidecar: 8 scales + 8 mins per 256-value block.
    #define GGML_CPU_Q4K_PREPARED_META_BYTES_PER_BLOCK 16
    GGML_BACKEND_API bool ggml_cpu_q4k_prepared_available(void);
    GGML_BACKEND_API bool ggml_cpu_prepare_q4k_meta(const struct ggml_tensor * src, void * dst, size_t dst_size);
#endif

"""
    if "ggml_cpu_prepare_q4k_meta" in text:
        raise SystemExit("ggml-cpu.h already contains prepared Q4_K API")
    if anchor not in text:
        raise SystemExit("cannot find ggml_cpu_init declaration")
    return text.replace(anchor, insert + anchor, 1)
edit("ggml/include/ggml-cpu.h", patch_cpu_header)

# Internal dot declaration for the CPU scheduler.
def patch_quants_header(text):
    anchor = "void ggml_vec_dot_q4_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);"
    insert = """
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
void ggml_vec_dot_q4_K_q8_K_prepared_meta(int n, float * GGML_RESTRICT s,
    const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, const void * GGML_RESTRICT vmeta);
#endif"""
    if "ggml_vec_dot_q4_K_q8_K_prepared_meta" in text:
        raise SystemExit("prepared Q4_K dot declaration already present")
    if anchor not in text:
        raise SystemExit("cannot find Q4_K dot declaration")
    return text.replace(anchor, anchor + insert, 1)
edit("ggml/src/ggml-cpu/quants.h", patch_quants_header)

# Prepare only the 16-byte scale/min metadata; do not duplicate Q4 payload bytes.
def patch_x86_quants(text):
    include_anchor = '#include <stdio.h>  // for GGML_ASSERT\n'
    include = '#if defined(__x86_64__) || defined(__i386__)\n#include <immintrin.h>\n#include <stdatomic.h>\n#endif\n'
    if include not in text:
        if include_anchor not in text:
            raise SystemExit("cannot find x86 quants include anchor")
        text = text.replace(include_anchor, include_anchor + include, 1)

    prepare_anchor = "#define UNUSED GGML_UNUSED\n"
    prepare = r"""
#if defined(__x86_64__) || defined(__i386__)
bool ggml_cpu_prepare_q4k_meta(const struct ggml_tensor * src, void * dst, size_t dst_size) {
    if (src == NULL || dst == NULL || src->type != GGML_TYPE_Q4_K || src->data == NULL ||
        src->ne[0] <= 0 || src->ne[1] <= 0 || src->ne[2] != 1 || src->ne[3] != 1 ||
        src->ne[0] % QK_K != 0 || !ggml_is_contiguous(src)) {
        return false;
    }

    const size_t blocks_per_row = (size_t) (src->ne[0] / QK_K);
    const size_t total_blocks = blocks_per_row * (size_t) src->ne[1];
    if (total_blocks > SIZE_MAX / GGML_CPU_Q4K_PREPARED_META_BYTES_PER_BLOCK) {
        return false;
    }
    const size_t required = total_blocks * GGML_CPU_Q4K_PREPARED_META_BYTES_PER_BLOCK;
    if (dst_size < required) {
        return false;
    }

    const block_q4_K * x = (const block_q4_K *) src->data;
    uint8_t * meta = (uint8_t *) dst;
    for (size_t i = 0; i < total_blocks; ++i) {
        const uint8_t * scales = x[i].scales;
        uint8_t * out = meta + i * GGML_CPU_Q4K_PREPARED_META_BYTES_PER_BLOCK;
        for (int j = 0; j < 4; ++j) {
            out[j]     = scales[j]     & 0x3f;
            out[j + 8] = scales[j + 4] & 0x3f;
        }
        for (int j = 4; j < 8; ++j) {
            out[j]     = (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4);
            out[j + 8] = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        }
    }
    return true;
}
#endif
"""
    if "ggml_cpu_prepare_q4k_meta" not in text:
        if prepare_anchor not in text:
            raise SystemExit("cannot find x86 quants preparation insertion point")
        text = text.replace(prepare_anchor, prepare_anchor + prepare, 1)

    dot = r"""
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
__attribute__((target("avx2,fma,f16c")))
void ggml_vec_dot_q4_K_q8_K_prepared_meta(
        int n, float * GGML_RESTRICT s,
        const void * GGML_RESTRICT vx,
        const void * GGML_RESTRICT vy,
        const void * GGML_RESTRICT vmeta) {
    static atomic_flag ronin_q4k_hit_logged = ATOMIC_FLAG_INIT;
    if (!atomic_flag_test_and_set_explicit(&ronin_q4k_hit_logged, memory_order_relaxed)) {
        fprintf(stderr, "RONIN_Q4K_PREPARED_DOT_HIT n=%d\n", n);
    }
    static const uint8_t shuffle_masks[8][32] = {
        { 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1 },
        { 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3 },
        { 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5 },
        { 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7 },
        { 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9 },
        { 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11 },
        { 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13 },
        { 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15 }
    };
    const block_q4_K * GGML_RESTRICT x = (const block_q4_K *) vx;
    const block_q8_K * GGML_RESTRICT y = (const block_q8_K *) vy;
    const uint8_t * GGML_RESTRICT meta = (const uint8_t *) vmeta;
    const int nb = n / QK_K;
    const __m256i q4_mask = _mm256_set1_epi8(0x0f);
    __m256 scaled_acc = _mm256_setzero_ps();
    __m128 min_acc = _mm_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const uint8_t * block_meta = meta + (size_t) i * GGML_CPU_Q4K_PREPARED_META_BYTES_PER_BLOCK;
        const __m128i scale_min_bytes = _mm_loadu_si128((const __m128i *) block_meta);
        const __m256i scales_and_mins = _mm256_cvtepu8_epi16(scale_min_bytes);
        const __m128i scales_bytes = _mm256_extracti128_si256(scales_and_mins, 0);
        const __m256i scales = MM256_SET_M128I(scales_bytes, scales_bytes);

        const __m256i q8_sums_256 = _mm256_loadu_si256((const __m256i *) y[i].bsums);
        const __m128i q8_sums = _mm_hadd_epi16(
            _mm256_extracti128_si256(q8_sums_256, 0),
            _mm256_extracti128_si256(q8_sums_256, 1));
        const __m128i min_products = _mm_madd_epi16(
            _mm256_extracti128_si256(scales_and_mins, 1), q8_sums);

        const float d = y[i].d * _cvtsh_ss(x[i].d);
        const float dmin = -y[i].d * _cvtsh_ss(x[i].dmin);
        min_acc = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(min_products), min_acc);

        __m256i block_dot = _mm256_setzero_si256();
        for (int pair = 0; pair < 4; ++pair) {
            const __m256i packed = _mm256_loadu_si256((const __m256i *) (x[i].qs + pair * 32));
            const __m256i q4_low = _mm256_and_si256(packed, q4_mask);
            const __m256i q4_high = _mm256_and_si256(_mm256_srli_epi16(packed, 4), q4_mask);
            const __m256i q8_low = _mm256_loadu_si256((const __m256i *) (y[i].qs + pair * 64));
            const __m256i q8_high = _mm256_loadu_si256((const __m256i *) (y[i].qs + pair * 64 + 32));
            const __m256i dot_low = _mm256_maddubs_epi16(q4_low, q8_low);
            const __m256i dot_high = _mm256_maddubs_epi16(q4_high, q8_high);
            const __m256i mask_low = _mm256_loadu_si256((const __m256i *) shuffle_masks[2 * pair]);
            const __m256i mask_high = _mm256_loadu_si256((const __m256i *) shuffle_masks[2 * pair + 1]);
            const __m256i scale_low = _mm256_shuffle_epi8(scales, mask_low);
            const __m256i scale_high = _mm256_shuffle_epi8(scales, mask_high);
            const __m256i scaled_low = _mm256_madd_epi16(dot_low, scale_low);
            const __m256i scaled_high = _mm256_madd_epi16(dot_high, scale_high);
            block_dot = _mm256_add_epi32(block_dot, _mm256_add_epi32(scaled_low, scaled_high));
        }
        // Match pinned upstream AVX2 Q4_K dot accumulation exactly.
        scaled_acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(block_dot), scaled_acc);
    }

    // Use the same horizontal reduction helper and association as upstream.
    const float scaled_sum = hsum_float_8(scaled_acc);
    __m128 min_sum = _mm_add_ps(min_acc, _mm_movehl_ps(min_acc, min_acc));
    min_sum = _mm_add_ss(min_sum, _mm_shuffle_ps(min_sum, min_sum, 1));
    *s = scaled_sum + _mm_cvtss_f32(min_sum);

    // Differentially compare the first 64 real runtime rows against the
    // pinned upstream AVX2 implementation using identical Q4_K/Q8_K inputs.
    // This is intentionally a bounded diagnostic, not part of steady-state timing.
    static atomic_int ronin_q4k_diff_samples = 0;
    const int diff_sample = atomic_fetch_add_explicit(&ronin_q4k_diff_samples, 1, memory_order_relaxed);
    if (diff_sample < 64) {
        float upstream_result = 0.0f;
        ggml_vec_dot_q4_K_q8_K(n, &upstream_result, 0, vx, 0, vy, 0, 1);
        float abs_delta = *s - upstream_result;
        if (abs_delta < 0.0f) abs_delta = -abs_delta;
        fprintf(stderr,
            "RONIN_Q4K_DOT_DIFF sample=%d n=%d blocks=%d upstream=%.9g prepared=%.9g abs_delta=%.9g exact=%d\\n",
            diff_sample, n, n / QK_K, upstream_result, *s, abs_delta,
            memcmp(s, &upstream_result, sizeof(float)) == 0);
    }
}
#endif
"""
    if "ggml_vec_dot_q4_K_q8_K_prepared_meta" not in text:
        text = text + "\n" + dot
    return text
edit("ggml/src/ggml-cpu/arch/x86/quants.c", patch_x86_quants)

# Route only Q4_K CPU matmuls with an attached prepared sidecar through the
# prepared dot. All other shapes/types retain the original upstream vec_dot.
def patch_scheduler(text):
    include_anchor = '#include "ggml-backend.h"\n'
    if '#include "ggml-cpu.h"' not in text:
        if include_anchor not in text:
            raise SystemExit("cannot find ggml-cpu.c include anchor")
        text = text.replace(include_anchor, include_anchor + '#include "ggml-cpu.h"\n', 1)

    availability_anchor = '#include "ggml-cpu.h"\n'
    availability = """#if defined(__x86_64__) || defined(__i386__)
bool ggml_cpu_q4k_prepared_available(void) {
#if defined(__GNUC__) || defined(__clang__)
    return true;
#else
    return false;
#endif
}
#endif

"""
    if "bool ggml_cpu_q4k_prepared_available(void)" not in text:
        text = text.replace(availability_anchor, availability_anchor + availability, 1)

    needle = """                for (int64_t ir0 = iir0; ir0 < iir0 + blck_0_split && ir0 < ir0_end_split; ++ir0) {
                    vec_dot(ne00, &tmp[(ir0 - iir0) * num_rows_per_vec_dot], (num_rows_per_vec_dot > 1 ? 16 : 0), src0_row + ir0 * nb01, (num_rows_per_vec_dot > 1 ? nb01 * nr0_split : 0), src1_col, (num_rows_per_vec_dot > 1 ? src1_col_stride : 0), num_rows_per_vec_dot);
                }"""
    replacement = """                for (int64_t ir0 = iir0; ir0 < iir0 + blck_0_split && ir0 < ir0_end_split; ++ir0) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
                    const struct ggml_tensor * q4k_meta = (const struct ggml_tensor *) src0->extra;
                    if (type == GGML_TYPE_Q4_K && num_rows_per_vec_dot == 1 &&
                        q4k_meta != NULL && q4k_meta->type == GGML_TYPE_I8 && q4k_meta->data != NULL) {
                        const size_t blocks_per_row = (size_t) (ne00 / QK_K);
                        const size_t meta_stride = blocks_per_row * GGML_CPU_Q4K_PREPARED_META_BYTES_PER_BLOCK;
                        const size_t meta_required = meta_stride * (size_t) ne01;
                        if ((size_t) q4k_meta->ne[0] >= meta_required) {
                            const void * meta_row = (const char *) q4k_meta->data + (size_t) ir0 * meta_stride;
                            ggml_vec_dot_q4_K_q8_K_prepared_meta(ne00,
                                &tmp[(ir0 - iir0) * num_rows_per_vec_dot],
                                src0_row + ir0 * nb01, src1_col, meta_row);
                        } else {
                            vec_dot(ne00, &tmp[(ir0 - iir0) * num_rows_per_vec_dot], (num_rows_per_vec_dot > 1 ? 16 : 0), src0_row + ir0 * nb01, (num_rows_per_vec_dot > 1 ? nb01 * nr0_split : 0), src1_col, (num_rows_per_vec_dot > 1 ? src1_col_stride : 0), num_rows_per_vec_dot);
                        }
                    } else
#endif
                    {
                        vec_dot(ne00, &tmp[(ir0 - iir0) * num_rows_per_vec_dot], (num_rows_per_vec_dot > 1 ? 16 : 0), src0_row + ir0 * nb01, (num_rows_per_vec_dot > 1 ? nb01 * nr0_split : 0), src1_col, (num_rows_per_vec_dot > 1 ? src1_col_stride : 0), num_rows_per_vec_dot);
                    }
                }"""
    if needle not in text:
        raise SystemExit("cannot find mul_mat row-dot loop")
    if "ggml_vec_dot_q4_K_q8_K_prepared_meta" in text:
        raise SystemExit("scheduler prepared Q4_K branch already exists")
    return text.replace(needle, replacement, 1)
edit("ggml/src/ggml-cpu/ggml-cpu.c", patch_scheduler)

# Experimental A/B: keep Q4_K weights in canonical block layout on AVX2 so
# the single-row prepared dot can own the decode path. Other types and ISAs
# retain upstream repacking. This isolates the metadata kernel from the
# CPU_REPACK tensor_traits path, which owns tensor->extra for 97/98 tensors.
def patch_repack_q4k(text):
    anchor = "static const ggml::cpu::tensor_traits * ggml_repack_get_optimal_repack_type(const struct ggml_tensor * cur) {"
    replacement = anchor + """
    // Ronin experiment: preserve canonical Q4_K blocks for prepared GEMV.
    if (cur->type == GGML_TYPE_Q4_K && ggml_cpu_has_avx2()) {
        return nullptr;
    }
"""
    if "Ronin experiment: preserve canonical Q4_K blocks" in text:
        raise SystemExit("Q4_K repack bypass already present")
    if anchor not in text:
        raise SystemExit("cannot find CPU repack selector")
    return text.replace(anchor, replacement, 1)
edit("ggml/src/ggml-cpu/repack.cpp", patch_repack_q4k)

# Allocate a lifetime-managed CPU sidecar in the model's existing context/buffer
# owner. The sidecar is metadata only (16 bytes/block), not a copy of Q4 payloads.
def patch_model_loader(text):
    include_anchor = '#include "ggml-cpp.h"\n'
    if '#include "ggml-cpu.h"' not in text:
        if include_anchor not in text:
            raise SystemExit("cannot find llama-model.cpp ggml-cpp include")
        text = text.replace(include_anchor, include_anchor + '#include "ggml-cpu.h"\n', 1)
    if "#include <chrono>" not in text:
        text = text.replace("#include <cmath>\n", "#include <cmath>\n#include <chrono>\n", 1)

    anchor = """    load_tensors_hadamard();

    return true;"""
    insert = r"""    load_tensors_hadamard();

#if defined(__x86_64__) || defined(__i386__)
    fprintf(stderr, "RONIN_Q4K_LOADER_ENTER n_gpu_layers=%d available=%d avx2=%d fma=%d f16c=%d\n",
        n_gpu_layers, ggml_cpu_q4k_prepared_available(), ggml_cpu_has_avx2(),
        ggml_cpu_has_fma(), ggml_cpu_has_f16c());
    fflush(stderr);
    if (n_gpu_layers == 0 && ggml_cpu_q4k_prepared_available() &&
        ggml_cpu_has_avx2() && ggml_cpu_has_fma() && ggml_cpu_has_f16c()) {
        std::vector<ggml_tensor *> q4k_sources;
        fprintf(stderr, "RONIN_Q4K_ELIGIBILITY n_gpu_layers=%d available=%d avx2=%d fma=%d f16c=%d tensors=%zu\n",
            n_gpu_layers, ggml_cpu_q4k_prepared_available(), ggml_cpu_has_avx2(),
            ggml_cpu_has_fma(), ggml_cpu_has_f16c(), tensors_by_name.size());
        fflush(stderr);
        q4k_sources.reserve(tensors_by_name.size());
        size_t q4k_seen = 0, q4k_skip_data = 0, q4k_skip_extra = 0;
        size_t q4k_skip_shape = 0, q4k_skip_layout = 0, q4k_skip_buffer = 0;
        size_t q4k_skip_nonhost = 0;
        for (const auto & item : tensors_by_name) {
            ggml_tensor * t = item.second;
            if (t == nullptr || t->type != GGML_TYPE_Q4_K) continue;
            ++q4k_seen;
            if (t->data == nullptr) { ++q4k_skip_data; continue; }
            if (t->extra != nullptr) { ++q4k_skip_extra; continue; }
            if (t->ne[0] <= 0 || t->ne[1] <= 0 || t->ne[2] != 1 || t->ne[3] != 1 ||
                t->ne[0] % ggml_blck_size(GGML_TYPE_Q4_K) != 0) { ++q4k_skip_shape; continue; }
            if (!ggml_is_contiguous(t)) { ++q4k_skip_layout; continue; }
            if (t->buffer == nullptr) { ++q4k_skip_buffer; continue; }
            if (!ggml_backend_buffer_is_host(t->buffer)) { ++q4k_skip_nonhost; continue; }
            q4k_sources.push_back(t);
        }
        fprintf(stderr, "RONIN_Q4K_AUDIT seen=%zu eligible=%zu skip_data=%zu skip_extra=%zu skip_shape=%zu skip_layout=%zu skip_buffer=%zu skip_nonhost=%zu\n",
            q4k_seen, q4k_sources.size(), q4k_skip_data, q4k_skip_extra, q4k_skip_shape,
            q4k_skip_layout, q4k_skip_buffer, q4k_skip_nonhost);
        fflush(stderr);

        if (!q4k_sources.empty()) {
            const auto prepare_start = std::chrono::steady_clock::now();
            ggml_init_params meta_params = {};
            meta_params.mem_size = ggml_tensor_overhead() * q4k_sources.size() + 4096;
            meta_params.mem_buffer = nullptr;
            meta_params.no_alloc = true;
            ggml_context_ptr meta_ctx(ggml_init(meta_params));
            if (!meta_ctx) {
                LLAMA_LOG_WARN("%s: could not allocate Q4_K metadata context; using upstream kernels\n", __func__);
            } else {
                struct q4k_meta_record {
                    ggml_tensor * source;
                    ggml_tensor * metadata;
                    bool prepared;
                };
                std::vector<q4k_meta_record> records;
                records.reserve(q4k_sources.size());
                for (ggml_tensor * source : q4k_sources) {
                    const size_t blocks_per_row = (size_t) (source->ne[0] / ggml_blck_size(GGML_TYPE_Q4_K));
                    const size_t total_blocks = blocks_per_row * (size_t) source->ne[1];
                    if (total_blocks > SIZE_MAX / GGML_CPU_Q4K_PREPARED_META_BYTES_PER_BLOCK) {
                        continue;
                    }
                    const size_t meta_bytes = total_blocks * GGML_CPU_Q4K_PREPARED_META_BYTES_PER_BLOCK;
                    if (meta_bytes == 0 || meta_bytes > (size_t) INT64_MAX) {
                        continue;
                    }
                    ggml_tensor * metadata = ggml_new_tensor_1d(meta_ctx.get(), GGML_TYPE_I8, (int64_t) meta_bytes);
                    ggml_set_name(metadata, "ronin_q4k_meta");
                    records.push_back({ source, metadata, false });
                }

                ggml_backend_buffer_ptr meta_buffer {
                    ggml_backend_alloc_ctx_tensors_from_buft(meta_ctx.get(), ggml_backend_cpu_buffer_type())
                };
                if (!records.empty() && meta_buffer) {
                    ggml_backend_buffer_set_usage(meta_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    size_t prepared_count = 0;
                    size_t prepared_bytes = 0;
                    for (q4k_meta_record & record : records) {
                        const size_t bytes = (size_t) record.metadata->ne[0];
                        record.prepared = ggml_cpu_prepare_q4k_meta(record.source, record.metadata->data, bytes);
                        if (record.prepared) {
                            ++prepared_count;
                            prepared_bytes += bytes;
                        }
                    }
                    fprintf(stderr, "RONIN_Q4K_PREP_ATTEMPT attempted=%zu prepared=%zu bytes=%zu\n",
                        records.size(), prepared_count, prepared_bytes);
                    fflush(stderr);
                    if (prepared_count > 0) {
                        std::vector<ggml_backend_buffer_ptr> meta_buffers;
                        meta_buffers.emplace_back(std::move(meta_buffer));
                        pimpl->ctxs_bufs.emplace_back(std::move(meta_ctx), std::move(meta_buffers));
                        for (const q4k_meta_record & record : records) {
                            if (record.prepared) {
                                record.source->extra = record.metadata;
                            }
                        }
                        const double prepare_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - prepare_start).count();
                        fprintf(stderr, "RONIN_Q4K_PREPARED count=%zu bytes=%zu mib=%.2f ms=%.2f\n",
                            prepared_count, prepared_bytes, prepared_bytes / (1024.0 * 1024.0), prepare_ms);
                        fflush(stderr);
                    }
                } else {
                    LLAMA_LOG_WARN("%s: could not allocate Q4_K metadata buffer; using upstream kernels\n", __func__);
                }
            }
        }
    }
#endif

    return true;"""
    if anchor not in text:
        raise SystemExit("cannot find load_tensors_hadamard return anchor")
    if "prepared %zu Q4_K scale/min sidecars" in text:
        raise SystemExit("model loader Q4_K sidecar code already exists")
    return text.replace(anchor, insert, 1)
edit("src/llama-model.cpp", patch_model_loader)

print("Prepared Q4_K metadata sidecar patch applied.")
