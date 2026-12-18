//! Scalar Q4_K x Q8_K block dot product and correctness oracle.
use crate::formats::{BlockQ4K, BlockQ8K};

#[inline(always)]
pub fn fp16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exponent = u32::from((h >> 10) & 0x1f);
    let mantissa = u32::from(h & 0x03ff);
    let bits = match exponent {
        0 if mantissa == 0 => sign,
        0 => {
            let mut m = mantissa;
            let mut e: i32 = -14;
            while (m & 0x400) == 0 { m <<= 1; e -= 1; }
            m &= 0x3ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
        31 => sign | 0x7f80_0000 | (mantissa << 13),
        _ => sign | ((exponent + 112) << 23) | (mantissa << 13),
    };
    f32::from_bits(bits)
}

/// Convert F32 to IEEE-754 binary16 using round-to-nearest, ties-to-even.
pub fn f32_to_fp16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ff_ff;

    if exponent == 0xff {
        if mantissa == 0 {
            return sign | 0x7c00;
        }
        let payload = ((mantissa >> 13) as u16).max(1);
        return sign | 0x7c00 | payload;
    }

    let half_exponent = exponent - 127 + 15;
    if half_exponent >= 31 {
        return sign | 0x7c00;
    }
    if half_exponent <= 0 {
        if half_exponent < -10 {
            return sign;
        }
        let significand = mantissa | 0x80_00_00;
        let shift = (14 - half_exponent) as u32;
        let round_bit = 1u32 << (shift - 1);
        let rounded = significand + round_bit - 1 + ((significand >> shift) & 1);
        return sign | (rounded >> shift) as u16;
    }

    let rounded = mantissa + 0x0fff + ((mantissa >> 13) & 1);
    let mut exponent = half_exponent;
    let mut rounded_mantissa = rounded;
    if rounded_mantissa & 0x80_00_00 != 0 {
        exponent += 1;
        rounded_mantissa = 0;
        if exponent >= 31 {
            return sign | 0x7c00;
        }
    }
    sign | ((exponent as u16) << 10) | ((rounded_mantissa >> 13) as u16 & 0x03ff)
}

#[inline]
pub fn unpack_scale_min(scales: &[u8; 12], group: usize) -> (u8, u8) {
    assert!(group < 8);
    if group < 4 {
        (scales[group] & 0x3f, scales[group + 4] & 0x3f)
    } else {
        ((scales[group + 4] & 0x0f) | ((scales[group - 4] >> 6) << 4),
         (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4))
    }
}

fn read_q4k_block(bytes: &[u8]) -> Result<BlockQ4K, String> {
    if bytes.len() != 144 { return Err("invalid Q4_K block byte length".into()); }
    let mut scales = [0u8; 12];
    scales.copy_from_slice(&bytes[4..16]);
    let mut qs = [0u8; 128];
    qs.copy_from_slice(&bytes[16..144]);
    Ok(BlockQ4K {
        d: u16::from_le_bytes([bytes[0], bytes[1]]),
        dmin: u16::from_le_bytes([bytes[2], bytes[3]]),
        scales,
        qs,
    })
}

// H02-seeded tournament controls: keep the selected worker/threshold pair fixed per process.
// Read per-process tuning once so environment lookup never enters the GEMV hot path.
fn q4k_parallel_config() -> (usize, usize) {
    use std::sync::OnceLock;
    static CONFIG: OnceLock<(usize, usize)> = OnceLock::new();
    *CONFIG.get_or_init(|| {
        let workers = std::env::var("RONIN_Q4K_WORKERS").ok()
            .and_then(|v| v.parse::<usize>().ok()).unwrap_or(2).clamp(1, 4);
        let min_rows = std::env::var("RONIN_Q4K_MIN_ROWS").ok()
            .and_then(|v| v.parse::<usize>().ok()).unwrap_or(1024);
        (workers, min_rows)
    })
}

fn q4k_gemv_into(
    tensor: &[u8],
    dimensions: &[u64],
    input: &[f32],
    output: &mut [f32],
    reference: bool,
) -> Result<(), String> {
    if dimensions.len() != 2 { return Err("Q4_K GEMV requires a 2D tensor".into()); }
    let k = usize::try_from(dimensions[0]).map_err(|_| "input dimension exceeds address space")?;
    let rows = usize::try_from(dimensions[1]).map_err(|_| "output dimension exceeds address space")?;
    if k == 0 || !k.is_multiple_of(256) { return Err("Q4_K GEMV input dimension must be a positive multiple of 256".into()); }
    if input.len() != k { return Err("Q4_K GEMV input length does not match tensor".into()); }
    if output.len() != rows { return Err("Q4_K GEMV output length does not match tensor".into()); }
    let blocks_per_row = k / 256;
    let expected = rows.checked_mul(blocks_per_row).and_then(|v| v.checked_mul(144))
        .ok_or_else(|| "Q4_K GEMV tensor byte count overflow".to_string())?;
    if tensor.len() != expected { return Err("Q4_K GEMV tensor byte length mismatch".into()); }

    let profile_enabled = crate::profile::enabled();
    let quantize_start = profile_enabled.then(std::time::Instant::now);
    let mut activations = Vec::with_capacity(blocks_per_row);
    for chunk in input.chunks(256) {
        let values: &[f32; 256] = chunk.try_into().map_err(|_| "invalid activation block")?;
        activations.push(quantize_q8k_block(values));
    }
    if let Some(start) = quantize_start { crate::profile::record(crate::profile::Q4K_QUANTIZE, start.elapsed()); }
    output.fill(0.0);
    let kernel_start = profile_enabled.then(std::time::Instant::now);

    #[cfg(target_arch = "x86_64")]
    if !reference {
        // Resolve SIMD capability once per GEMV, not once per output row. AVX-512 is preferred only after full feature validation.
        let simd_kind = q4k_simd_kind();
        if simd_kind != 0 {
            let (worker_limit, min_rows) = q4k_parallel_config();
            let workers = std::thread::available_parallelism()
                .map(|count| count.get())
                .unwrap_or(1)
                .min(worker_limit)
                .min(rows);
            if workers > 1 && rows >= min_rows {
                // GEMV output rows are independent. Split them across the same
                // four CPU workers used by the paired llama.cpp benchmark.
                let rows_per_worker = rows.div_ceil(workers);
                std::thread::scope(|scope| {
                    for (worker_index, output_chunk) in output.chunks_mut(rows_per_worker).enumerate() {
                        let weights = tensor;
                        let q8 = &activations[..];
                        let first_row = worker_index * rows_per_worker;
                        scope.spawn(move || {
                            let activation_bytes = q8.as_ptr().cast::<u8>();
                            for (local_row, result) in output_chunk.iter_mut().enumerate() {
                                let row_start = (first_row + local_row) * blocks_per_row * 144;
                                // SAFETY: tensor and activation lengths were validated above;
                                // each worker writes a disjoint output-row range.
                                *result = unsafe {
                                    if simd_kind == 2 {
                                        q4k_row_dot_avx512vnni(weights.as_ptr().add(row_start), activation_bytes, blocks_per_row)
                                    } else {
                                        q4k_row_dot_avx2(weights.as_ptr().add(row_start), activation_bytes, blocks_per_row)
                                    }
                                };
                            }
                        });
                    }
                });
                if let Some(start) = kernel_start {
                    let elapsed = start.elapsed();
                    crate::profile::record(crate::profile::Q4K_PARALLEL_WALL, elapsed);
                    crate::profile::record(crate::profile::Q4K_KERNEL, elapsed);
                }
            } else {
                let activation_bytes = activations.as_ptr().cast::<u8>();
                for (row, result) in output.iter_mut().enumerate() {
                    let row_start = row * blocks_per_row * 144;
                    // SAFETY: tensor and activation lengths were validated above.
                    *result = unsafe {
                        if simd_kind == 2 {
                            q4k_row_dot_avx512vnni(tensor.as_ptr().add(row_start), activation_bytes, blocks_per_row)
                        } else {
                            q4k_row_dot_avx2(tensor.as_ptr().add(row_start), activation_bytes, blocks_per_row)
                        }
                    };
                }
            }
            if let Some(start) = kernel_start { crate::profile::record(crate::profile::Q4K_KERNEL, start.elapsed()); }
            return Ok(());
        }
    }

    for (row, result) in output.iter_mut().enumerate() {
        let row_start = row * blocks_per_row * 144;
        for (block_index, activation) in activations.iter().enumerate() {
            let start = row_start + block_index * 144;
            let weight = read_q4k_block(&tensor[start..start + 144])?;
            let dot = if reference {
                dot_q4k_q8k_ggml_reference(&weight, activation)
            } else {
                dot_q4k_q8k_scalar(&weight, activation)
            };
            *result += dot;
        }
    }
    if let Some(start) = kernel_start { crate::profile::record(crate::profile::Q4K_KERNEL, start.elapsed()); }
    Ok(())
}

fn q4k_gemv_impl(
    tensor: &[u8],
    dimensions: &[u64],
    input: &[f32],
    reference: bool,
) -> Result<Vec<f32>, String> {
    if dimensions.len() != 2 { return Err("Q4_K GEMV requires a 2D tensor".into()); }
    let rows = usize::try_from(dimensions[1]).map_err(|_| "output dimension exceeds address space")?;
    let mut output = vec![0.0f32; rows];
    q4k_gemv_into(tensor, dimensions, input, &mut output, reference)?;
    Ok(output)
}

/// Row-major Q4_K matrix-vector projection using Ronin's scalar block kernel.
/// GGUF dimensions are [input_features, output_features].
pub fn q4k_gemv_f32(tensor: &[u8], dimensions: &[u64], input: &[f32]) -> Result<Vec<f32>, String> {
    q4k_gemv_impl(tensor, dimensions, input, false)
}

/// Dequantize one row from a row-major Q4_K matrix.
///
/// GGUF dimensions are [input_features, output_rows]. This is used for token
/// embedding lookup, where the token ID selects one quantized row.
pub fn q4k_dequantize_row(
    tensor: &[u8],
    dimensions: &[u64],
    row: usize,
) -> Result<Vec<f32>, String> {
    if dimensions.len() != 2 {
        return Err("Q4_K row dequantization requires a 2D tensor".into());
    }
    let width = usize::try_from(dimensions[0])
        .map_err(|_| "Q4_K row width exceeds address space")?;
    let rows = usize::try_from(dimensions[1])
        .map_err(|_| "Q4_K row count exceeds address space")?;
    if width == 0 || !width.is_multiple_of(256) {
        return Err("Q4_K row width must be a positive multiple of 256".into());
    }
    if row >= rows {
        return Err(format!("Q4_K row {row} is outside row count {rows}"));
    }
    let blocks_per_row = width / 256;
    let expected_bytes = rows.checked_mul(blocks_per_row)
        .and_then(|value| value.checked_mul(144))
        .ok_or_else(|| "Q4_K row tensor byte count overflow".to_string())?;
    if tensor.len() != expected_bytes {
        return Err("Q4_K row tensor byte length mismatch".into());
    }

    let mut output = Vec::with_capacity(width);
    let row_start = row * blocks_per_row * 144;
    for block_index in 0..blocks_per_row {
        let start = row_start + block_index * 144;
        let block = read_q4k_block(&tensor[start..start + 144])?;
        let d = fp16_to_f32(block.d);
        let dmin = fp16_to_f32(block.dmin);
        for group in 0..8 {
            let (scale, min) = unpack_scale_min(&block.scales, group);
            for lane in 0..32 {
                let packed = block.qs[(group / 2) * 32 + lane];
                let quantized = if group % 2 == 0 { packed & 0x0f } else { packed >> 4 };
                output.push(d * f32::from(scale) * f32::from(quantized)
                    - dmin * f32::from(min));
            }
        }
    }
    Ok(output)
}

#[cfg(test)]
mod row_dequantization_tests {
    use super::*;

    fn synthetic_row() -> Vec<u8> {
        let mut bytes = vec![0u8; 144];
        bytes[0..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1
        bytes[2..4].copy_from_slice(&0x3800u16.to_le_bytes()); // dmin = 0.5
        bytes[4..8].fill(1); // scales for groups 0..3
        bytes[8..12].fill(2); // mins for groups 0..3
        bytes[12..16].fill(0x21); // scale=1, min=2 for groups 4..7
        bytes[16..144].fill(0x43); // low nibble 3, high nibble 4
        bytes
    }

    #[test]
    fn f32_fp16_round_trip_matches_ieee_binary16() {
        for (input, expected) in [
            (0.0f32, 0x0000u16),
            (-0.0f32, 0x8000u16),
            (1.0f32, 0x3c00u16),
            (-2.0f32, 0xc000u16),
            (0.5f32, 0x3800u16),
        ] {
            assert_eq!(f32_to_fp16(input), expected);
            assert_eq!(fp16_to_f32(expected), input);
        }
        let subnormal = f32_to_fp16(5.960_464_5e-8);
        assert_eq!(subnormal, 1);
        assert_eq!(fp16_to_f32(subnormal), 5.960_464_5e-8);
    }

    #[test]
    fn dequantizes_q4k_row_in_group_order() {
        let values = q4k_dequantize_row(&synthetic_row(), &[256, 1], 0).unwrap();
        assert_eq!(values.len(), 256);
        for group in 0..8 {
            let expected = if group % 2 == 0 { 2.0 } else { 3.0 };
            assert!(values[group * 32..(group + 1) * 32]
                .iter().all(|&value| value == expected));
        }
    }

    #[test]
    fn rejects_invalid_q4k_embedding_row_requests() {
        let bytes = synthetic_row();
        assert!(q4k_dequantize_row(&bytes, &[256, 1], 1).unwrap_err().contains("outside"));
        assert!(q4k_dequantize_row(&bytes, &[255, 1], 0).unwrap_err().contains("multiple"));
        assert!(q4k_dequantize_row(&bytes[..143], &[256, 1], 0).unwrap_err().contains("byte length"));
    }
}

/// Same projection using the pinned GGML generic scalar accumulation order.
pub fn q4k_gemv_ggml_reference(tensor: &[u8], dimensions: &[u64], input: &[f32]) -> Result<Vec<f32>, String> {
    q4k_gemv_impl(tensor, dimensions, input, true)
}

/// Full row-major Q4_K matrix-vector projection through the native SIMD path.
///
/// # Safety
/// `tensor` must reference rows*(k/256)*144 bytes, `input` k floats,
/// and `output` rows writable floats. Dimensions must be valid Q4_K GEMV shapes.
#[no_mangle]
pub unsafe extern "C" fn ronin_q4k_gemv_ffi(
    tensor: *const u8, k: usize, rows: usize, input: *const f32, output: *mut f32,
) -> i32 {
    if tensor.is_null() || input.is_null() || output.is_null() || k == 0 || rows == 0 || !k.is_multiple_of(256) {
        return -1;
    }
    let Some(tensor_len) = rows.checked_mul(k / 256).and_then(|n| n.checked_mul(144)) else { return -1; };
    let weights = unsafe { std::slice::from_raw_parts(tensor, tensor_len) };
    let activations = unsafe { std::slice::from_raw_parts(input, k) };
    let destination = unsafe { std::slice::from_raw_parts_mut(output, rows) };
    match q4k_gemv_into(weights, &[k as u64, rows as u64], activations, destination, false) {
        Ok(()) => 0,
        Err(_) => -2,
    }
}

/// Quantizes one 256-float activation block using the pinned GGML Q8_K
/// reference rule (nearest-even, signed scale -127/max, canonical 16-value bsums).
pub fn quantize_q8k_block(input: &[f32; 256]) -> BlockQ8K {
    let mut max_value = 0.0f32;
    let mut signed_max = 0.0f32;
    for &value in input {
        let abs = value.abs();
        if abs > max_value {
            max_value = abs;
            signed_max = value;
        }
    }

    let mut block = BlockQ8K { d: 0.0, qs: [0; 256], bsums: [0; 16] };
    if max_value == 0.0 {
        return block;
    }
    let inverse_scale = -127.0 / signed_max;
    for (q, &value) in block.qs.iter_mut().zip(input.iter()) {
        let quantized = (inverse_scale * value).round_ties_even() as i32;
        *q = quantized.min(127) as i8;
    }
    for group in 0..16 {
        let sum: i32 = block.qs[group * 16..group * 16 + 16]
            .iter().map(|&v| i32::from(v)).sum();
        block.bsums[group] = sum as i16;
    }
    block.d = 1.0 / inverse_scale;
    block
}

/// Independent scalar reference following the pinned GGML generic Q4_K × Q8_K
/// accumulation order (ggml/src/ggml-cpu/quants.c at 756aea708a097e27c1aa437c4f1a2059c592ab8a).
pub fn dot_q4k_q8k_ggml_reference(x: &BlockQ4K, y: &BlockQ8K) -> f32 {
    let mut unpacked = [0i8; 256];
    for j in 0..4 {
        for lane in 0..32 {
            let packed = x.qs[j * 32 + lane];
            unpacked[j * 64 + lane] = (packed & 0x0f) as i8;
            unpacked[j * 64 + lane + 32] = (packed >> 4) as i8;
        }
    }

    let mut scales = [0u8; 8];
    let mut mins = [0u8; 8];
    for group in 0..8 {
        let (scale, min) = unpack_scale_min(&x.scales, group);
        scales[group] = scale;
        mins[group] = min;
    }

    let mut accum = [0i32; 8];
    let mut q = 0usize;
    let mut a = 0usize;
    for &scale_byte in &scales {
        let scale = i32::from(scale_byte);
        for _ in 0..4 {
            for lane in 0..8 {
                accum[lane] += scale
                    * i32::from(y.qs[q + lane])
                    * i32::from(unpacked[a + lane]);
            }
            q += 8;
            a += 8;
        }
    }

    let mut min_correction = 0i32;
    for j in 0..16 {
        min_correction += i32::from(y.bsums[j]) * i32::from(mins[j / 2]);
    }
    let d = fp16_to_f32(x.d) * y.d;
    let dmin = fp16_to_f32(x.dmin) * y.d;
    let mut result = -dmin * min_correction as f32;
    for value in accum {
        result += d * value as f32;
    }
    result
}

/// Computes one 256-element quantized block dot product. Q8_K bsums must be
/// the canonical sums of each consecutive 16-value group.
pub fn dot_q4k_q8k_scalar(x: &BlockQ4K, y: &BlockQ8K) -> f32 {
    let mut sum_scaled = 0i64;
    let mut sum_min = 0i64;
    for group in 0..8 {
        let (scale, min) = unpack_scale_min(&x.scales, group);
        let packed_group = (group / 2) * 32;
        let activation_group = group * 32;
        let mut dot = 0i64;
        for i in 0..32 {
            let packed = x.qs[packed_group + i];
            let q4 = if group & 1 == 0 { packed & 0x0f } else { packed >> 4 };
            dot += i64::from(q4) * i64::from(y.qs[activation_group + i]);
        }
        let q8_sum = i64::from(y.bsums[group * 2]) + i64::from(y.bsums[group * 2 + 1]);
        sum_scaled += i64::from(scale) * dot;
        sum_min += i64::from(min) * q8_sum;
    }
    let d = y.d * fp16_to_f32(x.d);
    let dmin = -y.d * fp16_to_f32(x.dmin);
    d * sum_scaled as f32 + dmin * sum_min as f32
}

/// C ABI for the paired GGML kernel harness. The pointers must each reference
/// one complete canonical Q4_K (144-byte) and Q8_K (292-byte) block.
///
/// # Safety
/// Both pointers must be non-null and readable for the documented block size.
#[no_mangle]
pub unsafe extern "C" fn ronin_q4k_dot_q8k_ffi(q4: *const u8, q8: *const u8) -> f32 {
    if q4.is_null() || q8.is_null() {
        return f32::NAN;
    }
    let q4_bytes = unsafe { std::slice::from_raw_parts(q4, 144) };
    let q8_bytes = unsafe { std::slice::from_raw_parts(q8, 292) };
    let mut scales = [0u8; 12];
    scales.copy_from_slice(&q4_bytes[4..16]);
    let mut qs = [0u8; 128];
    qs.copy_from_slice(&q4_bytes[16..144]);
    let x = BlockQ4K {
        d: u16::from_le_bytes([q4_bytes[0], q4_bytes[1]]),
        dmin: u16::from_le_bytes([q4_bytes[2], q4_bytes[3]]),
        scales,
        qs,
    };
    let d = f32::from_le_bytes(q8_bytes[0..4].try_into().unwrap());
    let mut q8_values = [0i8; 256];
    for (out, &byte) in q8_values.iter_mut().zip(&q8_bytes[4..260]) {
        *out = byte as i8;
    }
    let mut bsums = [0i16; 16];
    for (i, out) in bsums.iter_mut().enumerate() {
        let start = 260 + i * 2;
        *out = i16::from_le_bytes([q8_bytes[start], q8_bytes[start + 1]]);
    }
    let y = BlockQ8K { d, qs: q8_values, bsums };
    dot_q4k_q8k_scalar(&x, &y)
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512vnni,fma,f16c")]
unsafe fn q4k_row_dot_avx512vnni(q4: *const u8, q8: *const u8, blocks: usize) -> f32 {
    use std::arch::x86_64::*;
    let mask = _mm256_set1_epi8(0x0f);
    let mut acc = _mm256_setzero_ps();
    let mut acc_m = _mm_setzero_ps();
    for block in 0..blocks {
        let w = unsafe { q4.add(block * 144) };
        let a = unsafe { q8.add(block * 292) };
        let packed_scales = u32::from_le_bytes(unsafe { [*w, *w.add(1), *w.add(2), *w.add(3)] });
            let half_scales = _mm_cvtph_ps(_mm_cvtsi32_si128(packed_scales as i32));
            let d_scale = _mm_cvtss_f32(half_scales);
            let dmin_scale = _mm_cvtss_f32(_mm_shuffle_ps(half_scales, half_scales, 0x55));
            let activation_scale = unsafe {
                f32::from_le_bytes([*a, *a.add(1), *a.add(2), *a.add(3)])
            };
        // Unpack all eight scale/min fields in the same packed-u32 order as
        // GGML, then compute the min correction with one vector reduction.
        let mut packed = [0u32; 4];
        for (i, slot) in packed.iter_mut().take(3).enumerate() {
            let offset = 4 + i * 4;
            *slot = u32::from_le_bytes(unsafe {
                [*w.add(offset), *w.add(offset+1), *w.add(offset+2), *w.add(offset+3)]
            });
        }
        packed[3] = ((packed[2] >> 4) & 0x0f0f_0f0f)
            | (((packed[1] >> 6) & 0x0303_0303) << 4);
        let aux = packed[1] & 0x3f3f_3f3f;
        packed[1] = (packed[2] & 0x0f0f_0f0f)
            | (((packed[0] >> 6) & 0x0303_0303) << 4);
        packed[2] = aux;
        packed[0] &= 0x3f3f_3f3f;

        let mut scales = [0i16; 8];
        for (group, slot) in scales.iter_mut().enumerate() {
            *slot = ((packed[group / 4] >> ((group % 4) * 8)) & 0xff) as i16;
        }
        let all_fields = _mm256_cvtepu8_epi16(_mm_set_epi32(
            packed[3] as i32, packed[2] as i32, packed[1] as i32, packed[0] as i32));
        let mins = _mm256_extracti128_si256(all_fields, 1);
        let q8_sums = unsafe { _mm256_loadu_si256(a.add(260).cast()) };
        let paired_sums = _mm_hadd_epi16(
            _mm256_castsi256_si128(q8_sums),
            _mm256_extracti128_si256(q8_sums, 1));
        let min_products = _mm_madd_epi16(mins, paired_sums);
        let dmin = -activation_scale * dmin_scale;
        acc_m = _mm_fmadd_ps(
            _mm_set1_ps(dmin), _mm_cvtepi32_ps(min_products), acc_m);

        let mut sumi = _mm256_setzero_si256();
        for chunk in 0..4 {
            let packed = unsafe { _mm256_loadu_si256(w.add(16 + chunk*32).cast()) };
            let q4l = _mm256_and_si256(packed, mask);
            let q4h = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask);
            let q8l = unsafe { _mm256_loadu_si256(a.add(4 + chunk*64).cast()) };
            let q8h = unsafe { _mm256_loadu_si256(a.add(36 + chunk*64).cast()) };
            let dotl = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q4l, q8l);
            let doth = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q4h, q8h);
            let pl = _mm256_mullo_epi32(_mm256_set1_epi32(i32::from(scales[chunk*2])), dotl);
            let ph = _mm256_mullo_epi32(_mm256_set1_epi32(i32::from(scales[chunk*2+1])), doth);
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(pl, ph));
        }
        let d = activation_scale * d_scale;
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    let low = _mm256_castps256_ps128(acc);
    let high = _mm256_extractf128_ps(acc, 1);
    let pair = _mm_add_ps(low, high);
    let quad = _mm_add_ps(pair, _mm_movehl_ps(pair, pair));
    let total = _mm_add_ss(quad, _mm_shuffle_ps(quad, quad, 0x55));
    let min_pair = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    let min_total = _mm_add_ss(min_pair, _mm_movehdup_ps(min_pair));
    _mm_cvtss_f32(total) + _mm_cvtss_f32(min_total)
}

#[no_mangle]
pub extern "C" fn ronin_q4k_simd_kind_ffi() -> u8 {
    q4k_simd_kind()
}

fn q4k_simd_kind() -> u8 {
    #[cfg(target_arch = "x86_64")]
    {
        // Test the complete target-feature set before entering either unsafe kernel.
        // AVX-512 VNNI is preferred only when every feature declared on the
        // function is available; AVX2 remains the portable x86 fallback.
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            2
        } else if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            1
        } else {
            0
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    { 0 }
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q4k_row_dot_avx2(q4: *const u8, q8: *const u8, blocks: usize) -> f32 {
    use std::arch::x86_64::*;
    let mask = _mm256_set1_epi8(0x0f);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut min0 = _mm_setzero_ps();
    let mut min1 = _mm_setzero_ps();
    let mut min2 = _mm_setzero_ps();
    let mut min3 = _mm_setzero_ps();

    macro_rules! process_block {
        ($index:expr, $acc:ident, $min_acc:ident) => {{
            let w = unsafe { q4.add($index * 144) };
            let a = unsafe { q8.add($index * 292) };
            let packed_scales = u32::from_le_bytes(unsafe { [*w, *w.add(1), *w.add(2), *w.add(3)] });
            let half_scales = _mm_cvtph_ps(_mm_cvtsi32_si128(packed_scales as i32));
            let d_scale = _mm_cvtss_f32(half_scales);
            let dmin_scale = _mm_cvtss_f32(_mm_shuffle_ps(half_scales, half_scales, 0x55));
            let activation_scale = unsafe {
                f32::from_le_bytes([*a, *a.add(1), *a.add(2), *a.add(3)])
            };
            let mut packed = [0u32; 4];
            for (i, slot) in packed.iter_mut().take(3).enumerate() {
                let offset = 4 + i * 4;
                *slot = u32::from_le_bytes(unsafe {
                    [*w.add(offset), *w.add(offset+1), *w.add(offset+2), *w.add(offset+3)]
                });
            }
            packed[3] = ((packed[2] >> 4) & 0x0f0f_0f0f)
                | (((packed[1] >> 6) & 0x0303_0303) << 4);
            let aux = packed[1] & 0x3f3f_3f3f;
            packed[1] = (packed[2] & 0x0f0f_0f0f)
                | (((packed[0] >> 6) & 0x0303_0303) << 4);
            packed[2] = aux;
            packed[0] &= 0x3f3f_3f3f;

            let mut scales = [0i16; 8];
            for (group, slot) in scales.iter_mut().enumerate() {
                *slot = ((packed[group / 4] >> ((group % 4) * 8)) & 0xff) as i16;
            }
            let all_fields = _mm256_cvtepu8_epi16(_mm_set_epi32(
                packed[3] as i32, packed[2] as i32, packed[1] as i32, packed[0] as i32));
            let mins = _mm256_extracti128_si256(all_fields, 1);
            let q8_sums = unsafe { _mm256_loadu_si256(a.add(260).cast()) };
            let paired_sums = _mm_hadd_epi16(
                _mm256_castsi256_si128(q8_sums),
                _mm256_extracti128_si256(q8_sums, 1));
            let min_products = _mm_madd_epi16(mins, paired_sums);
            let dmin = -activation_scale * dmin_scale;
            $min_acc = _mm_fmadd_ps(
                _mm_set1_ps(dmin), _mm_cvtepi32_ps(min_products), $min_acc);

            let mut sumi = _mm256_setzero_si256();
            for chunk in 0..4 {
                let packed_q4 = unsafe { _mm256_loadu_si256(w.add(16 + chunk*32).cast()) };
                let q4l = _mm256_and_si256(packed_q4, mask);
                let q4h = _mm256_and_si256(_mm256_srli_epi16(packed_q4, 4), mask);
                let q8l = unsafe { _mm256_loadu_si256(a.add(4 + chunk*64).cast()) };
                let q8h = unsafe { _mm256_loadu_si256(a.add(36 + chunk*64).cast()) };
                let p16l = _mm256_maddubs_epi16(q4l, q8l);
                let p16h = _mm256_maddubs_epi16(q4h, q8h);
                let pl = _mm256_madd_epi16(_mm256_set1_epi16(scales[chunk*2]), p16l);
                let ph = _mm256_madd_epi16(_mm256_set1_epi16(scales[chunk*2+1]), p16h);
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(pl, ph));
            }
            let d = activation_scale * d_scale;
            $acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), $acc);
        }};
    }

    let mut base = 0usize;
    while base + 4 <= blocks {
        process_block!(base, acc0, min0);
        process_block!(base + 1, acc1, min1);
        process_block!(base + 2, acc2, min2);
        process_block!(base + 3, acc3, min3);
        base += 4;
    }
    while base < blocks {
        process_block!(base, acc0, min0);
        base += 1;
    }

    let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    let low = _mm256_castps256_ps128(acc);
    let high = _mm256_extractf128_ps(acc, 1);
    let pair = _mm_add_ps(low, high);
    let quad = _mm_add_ps(pair, _mm_movehl_ps(pair, pair));
    let total = _mm_add_ss(quad, _mm_shuffle_ps(quad, quad, 0x55));
    let min_acc = _mm_add_ps(_mm_add_ps(min0, min1), _mm_add_ps(min2, min3));
    let min_pair = _mm_add_ps(min_acc, _mm_movehl_ps(min_acc, min_acc));
    let min_total = _mm_add_ss(min_pair, _mm_movehdup_ps(min_pair));
    _mm_cvtss_f32(total) + _mm_cvtss_f32(min_total)
}

/// Row-level C ABI used to compare one Ronin projection against GGML in-place.
///
/// # Safety
/// `q4` must reference `block_count * 144` readable bytes and `q8` must
/// reference `block_count * 292` readable bytes. Both must be correctly sized
/// canonical block sequences.
#[no_mangle]
pub unsafe extern "C" fn ronin_q4k_row_dot_q8k_ffi(
    q4: *const u8,
    q8: *const u8,
    block_count: usize,
) -> f32 {
    if q4.is_null() || q8.is_null() || block_count == 0 {
        return f32::NAN;
    }
    let Some(q4_len) = block_count.checked_mul(144) else { return f32::NAN; };
    let Some(q8_len) = block_count.checked_mul(292) else { return f32::NAN; };
    let q4_bytes = unsafe { std::slice::from_raw_parts(q4, q4_len) };
    let q8_bytes = unsafe { std::slice::from_raw_parts(q8, q8_len) };

    // Dispatch once per 256-value block, not once per 32-value group.
    // The previous experiment performed eight feature checks and eight
    // target-feature function calls for every Q4_K block.
    #[cfg(target_arch = "x86_64")]
    match q4k_simd_kind() {
        2 => return unsafe { q4k_row_dot_avx512vnni(q4_bytes.as_ptr(), q8_bytes.as_ptr(), block_count) },
        1 => return unsafe { q4k_row_dot_avx2(q4_bytes.as_ptr(), q8_bytes.as_ptr(), block_count) },
        _ => {}
    }
    let mut result = 0.0f32;
    for block in 0..block_count {
        let w = &q4_bytes[block * 144..(block + 1) * 144];
        let a = &q8_bytes[block * 292..(block + 1) * 292];
        let d_bits = u16::from_le_bytes([w[0], w[1]]);
        let dmin_bits = u16::from_le_bytes([w[2], w[3]]);
        let activation_scale = f32::from_le_bytes(a[0..4].try_into().unwrap());
        let d = fp16_to_f32(d_bits) * activation_scale;
        let dmin = fp16_to_f32(dmin_bits) * activation_scale;
        let mut scaled_sum = 0i32;
        let mut min_sum = 0i32;
        for group in 0..8 {
            let (scale, min) = if group < 4 {
                (w[4 + group] & 0x3f, w[8 + group] & 0x3f)
            } else {
                let hi = group - 4;
                ((w[12 + hi] & 0x0f) | ((w[4 + hi] >> 6) << 4),
                 (w[12 + hi] >> 4) | ((w[8 + hi] >> 6) << 4))
            };
            let packed_start = 16 + (group / 2) * 32;
            let activation_start = 4 + group * 32;
            let mut dot = 0i32;
            for lane in 0..32 {
                let packed = w[packed_start + lane];
                let q4_value = if group & 1 == 0 { packed & 0x0f } else { packed >> 4 };
                dot += i32::from(q4_value) * i32::from(a[activation_start + lane] as i8);
            }
            scaled_sum += i32::from(scale) * dot;

            let bsum0_offset = 260 + group * 4;
            let bsum0 = i16::from_le_bytes([a[bsum0_offset], a[bsum0_offset + 1]]);
            let bsum1 = i16::from_le_bytes([a[bsum0_offset + 2], a[bsum0_offset + 3]]);
            min_sum += i32::from(min) * (i32::from(bsum0) + i32::from(bsum1));
        }
        result += d * scaled_sum as f32 - dmin * min_sum as f32;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    // Independent reconstruction of GGML's packed u32 scale/min bitfields.
    fn reference_unpack(q: &[u8; 12]) -> ([u8; 8], [u8; 8]) {
        let mut w = [0u32; 3];
        for i in 0..12 { w[i / 4] |= u32::from(q[i]) << ((i % 4) * 8); }
        const M6: u32 = 0x3f3f_3f3f;
        const M4: u32 = 0x0f0f_0f0f;
        const M2: u32 = 0x0303_0303;
        let s0 = w[0] & M6;
        let s1 = (w[2] & M4) | (((w[0] >> 6) & M2) << 4);
        let m0 = w[1] & M6;
        let m1 = ((w[2] >> 4) & M4) | (((w[1] >> 6) & M2) << 4);
        let mut scales = [0u8; 8];
        let mut mins = [0u8; 8];
        for j in 0..4 {
            scales[j] = (s0 >> (j * 8)) as u8;
            scales[j + 4] = (s1 >> (j * 8)) as u8;
            mins[j] = (m0 >> (j * 8)) as u8;
            mins[j + 4] = (m1 >> (j * 8)) as u8;
        }
        (scales, mins)
    }

    fn reference_dot(x: &BlockQ4K, y: &BlockQ8K) -> f32 {
        let (scales, mins) = reference_unpack(&x.scales);
        let mut unpacked = [0u8; 256];
        for chunk in 0..4 {
            for i in 0..32 {
                let b = x.qs[chunk * 32 + i];
                unpacked[chunk * 64 + i] = b & 0x0f;
                unpacked[chunk * 64 + i + 32] = b >> 4;
            }
        }
        let mut min_sum = 0i64;
        for i in 0..16 { min_sum += i64::from(y.bsums[i]) * i64::from(mins[i / 2]); }
        let mut scaled_sum = 0i64;
        for group in 0..8 {
            let mut dot = 0i64;
            for i in 0..32 {
                dot += i64::from(y.qs[group * 32 + i]) * i64::from(unpacked[group * 32 + i]);
            }
            scaled_sum += i64::from(scales[group]) * dot;
        }
        fp16_to_f32(x.d) * y.d * scaled_sum as f32
            - fp16_to_f32(x.dmin) * y.d * min_sum as f32
    }

    fn next(state: &mut u64) -> u32 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state >> 16) as u32
    }

    #[test]
    fn fp16_conversion_covers_zero_subnormal_normal_and_special_values() {
        assert_eq!(fp16_to_f32(0x0000), 0.0);
        assert_eq!(fp16_to_f32(0x8000), -0.0);
        assert_eq!(fp16_to_f32(0x3c00), 1.0);
        assert_eq!(fp16_to_f32(0xbc00), -1.0);
        assert_eq!(fp16_to_f32(0x7c00), f32::INFINITY);
        assert!(fp16_to_f32(0x7e00).is_nan());
        assert_eq!(fp16_to_f32(0x0001), 2f32.powi(-24));
    }

    #[test]
    fn q8k_quantizer_matches_pinned_ggml_nearest_even_rule() {
        let mut state = 0x9182_72a1_0f44_aa31u64;
        for _ in 0..256 {
            let mut input = [0.0f32; 256];
            for value in &mut input {
                *value = ((next(&mut state) as i32 as f32) / 2147483648.0) * 3.0;
            }
            let actual = quantize_q8k_block(&input);
            let max = input.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            if max == 0.0 {
                assert_eq!(actual.d, 0.0);
                assert!(actual.qs.iter().all(|&q| q == 0));
                continue;
            }
            let signed_max = input.iter().copied().find(|value| value.abs() == max).unwrap();
            let inverse_scale = -127.0 / signed_max;
            for i in 0..256 {
                let expected = (inverse_scale * input[i]).round_ties_even() as i32;
                assert_eq!(i32::from(actual.qs[i]), expected.min(127));
            }
            for group in 0..16 {
                let expected: i32 = actual.qs[group * 16..group * 16 + 16]
                    .iter().map(|&q| i32::from(q)).sum();
                assert_eq!(i32::from(actual.bsums[group]), expected);
            }
            assert_eq!(actual.d, 1.0 / inverse_scale);
        }
    }

    #[test]
    fn q4k_gemv_matches_pinned_ggml_order_for_two_rows() {
        let mut state = 0x7733_5511_2299_bbaau64;
        let blocks_per_row = 10usize;
        let mut tensor = Vec::new();
        for _row in 0..2 {
            for _block in 0..blocks_per_row {
                let mut block = BlockQ4K { d: 0x2c00, dmin: 0x2800, scales: [0; 12], qs: [0; 128] };
                for value in &mut block.scales { *value = next(&mut state) as u8; }
                for value in &mut block.qs { *value = next(&mut state) as u8; }
                tensor.extend_from_slice(&block.d.to_le_bytes());
                tensor.extend_from_slice(&block.dmin.to_le_bytes());
                tensor.extend_from_slice(&block.scales);
                tensor.extend_from_slice(&block.qs);
            }
        }
        let k = blocks_per_row * 256;
        let input: Vec<f32> = (0..k).map(|i| ((i as f32 * 0.071).sin() * 1.7) + (i as f32 * 0.0003)).collect();
        let actual = q4k_gemv_f32(&tensor, &[k as u64, 2], &input).unwrap();
        let expected = q4k_gemv_ggml_reference(&tensor, &[k as u64, 2], &input).unwrap();
        assert_eq!(actual.len(), 2);
        for row in 0..2 {
            let tolerance = 3.0e-5 * expected[row].abs().max(1.0);
            assert!((actual[row] - expected[row]).abs() <= tolerance,
                "row {row}: expected={} actual={}", expected[row], actual[row]);
        }
        assert!(q4k_gemv_f32(&tensor, &[255, 2], &input).is_err());
    }

    #[test]
    fn scalar_matches_independent_reference_on_10000_random_blocks() {
        let mut state = 0x51a7_e202_612du64;
        for case in 0..10_000 {
            let mut x = BlockQ4K { d: 0x2c00, dmin: 0x2800, scales: [0; 12], qs: [0; 128] };
            let mut y = BlockQ8K { d: 0.015625, qs: [0; 256], bsums: [0; 16] };
            x.d = (next(&mut state) & 0x7bff) as u16;
            x.dmin = (next(&mut state) & 0x7bff) as u16;
            for v in &mut x.scales { *v = next(&mut state) as u8; }
            for v in &mut x.qs { *v = next(&mut state) as u8; }
            for v in &mut y.qs { *v = ((next(&mut state) % 255) as i16 - 127) as i8; }
            for group in 0..16 {
                let sum: i32 = y.qs[group * 16..group * 16 + 16]
                    .iter().map(|&v| i32::from(v)).sum();
                y.bsums[group] = sum as i16;
            }
            if case == 0 {
                x.d = 0;
                x.dmin = 0x7bff;
                x.scales = [0; 12];
                x.qs = [0; 128];
            }
            let expected = reference_dot(&x, &y);
            let actual = dot_q4k_q8k_scalar(&x, &y);
            let tolerance = 2.0e-5 * expected.abs().max(1.0);
            assert!(expected.is_finite() && actual.is_finite() && (expected - actual).abs() <= tolerance,
                "case {case}: expected={expected} actual={actual} diff={}", (expected - actual).abs());
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_fma_block_kernel_matches_scalar_on_random_blocks() {
        if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("fma") {
            return;
        }
        let mut state = 0x8c31_74a9_2de0_551bu64;
        for case in 0..4096 {
            let mut x = BlockQ4K { d: 0x2c00, dmin: 0x2800, scales: [0; 12], qs: [0; 128] };
            for v in &mut x.scales { *v = next(&mut state) as u8; }
            for v in &mut x.qs { *v = next(&mut state) as u8; }
            let mut y = BlockQ8K { d: 0.015625, qs: [0; 256], bsums: [0; 16] };
            for v in &mut y.qs { *v = ((next(&mut state) % 255) as i16 - 127) as i8; }
            for group in 0..16 {
                let sum: i32 = y.qs[group * 16..group * 16 + 16]
                    .iter().map(|&v| i32::from(v)).sum();
                y.bsums[group] = sum as i16;
            }

            let mut q4_bytes = Vec::with_capacity(144);
            q4_bytes.extend_from_slice(&x.d.to_le_bytes());
            q4_bytes.extend_from_slice(&x.dmin.to_le_bytes());
            q4_bytes.extend_from_slice(&x.scales);
            q4_bytes.extend_from_slice(&x.qs);
            let mut q8_bytes = Vec::with_capacity(292);
            q8_bytes.extend_from_slice(&y.d.to_le_bytes());
            q8_bytes.extend(y.qs.iter().map(|&v| v as u8));
            for value in y.bsums { q8_bytes.extend_from_slice(&value.to_le_bytes()); }

            let expected = dot_q4k_q8k_scalar(&x, &y);
            let actual = unsafe { q4k_row_dot_avx2(q4_bytes.as_ptr(), q8_bytes.as_ptr(), 1) };
            let tolerance = 3.0e-5 * expected.abs().max(1.0);
            assert!((actual - expected).abs() <= tolerance,
                "case {case}: expected={expected} actual={actual} diff={}", (actual - expected).abs());
        }
    }

}




/// Compatibility C ABI for parallel full-row Q4_K GEMV.
///
/// The implementation deliberately delegates to the canonical validated GEMV
/// path so quantization, SIMD dispatch, scheduling policy and error handling
/// cannot drift between two independently maintained kernels. The legacy
/// `threads` argument is validated for ABI compatibility; worker policy is
/// controlled by RONIN_Q4K_WORKERS / RONIN_Q4K_MIN_ROWS.
///
/// # Safety
/// `tensor` must reference `rows * (k / 256) * 144` readable bytes,
/// `input` must reference `k` readable floats, and `output` must reference
/// `rows` writable floats. All regions must remain valid for the duration.
#[no_mangle]
pub unsafe extern "C" fn ronin_q4k_gemv_parallel_ffi(
    tensor: *const u8, k: usize, rows: usize, input: *const f32,
    output: *mut f32, threads: usize,
) -> i32 {
    if tensor.is_null() || input.is_null() || output.is_null()
        || k == 0 || rows == 0 || threads == 0 || !k.is_multiple_of(256) {
        return -1;
    }
    let Some(tensor_len) = rows.checked_mul(k / 256).and_then(|n| n.checked_mul(144)) else {
        return -1;
    };
    let weights = unsafe { std::slice::from_raw_parts(tensor, tensor_len) };
    let activations = unsafe { std::slice::from_raw_parts(input, k) };
    let destination = unsafe { std::slice::from_raw_parts_mut(output, rows) };
    match q4k_gemv_into(weights, &[k as u64, rows as u64], activations, destination, false) {
        Ok(()) => 0,
        Err(_) => -2,
    }
}


#[cfg(all(test, target_arch = "x86_64"))]
mod simd_dispatch_tests {
    use super::q4k_simd_kind;

    #[test]
    fn dispatch_selects_only_features_supported_by_the_host() {
        let kind = q4k_simd_kind();
        assert!(kind <= 2, "unknown Q4_K SIMD dispatch kind {kind}");
        if kind == 2 {
            assert!(std::is_x86_feature_detected!("avx512f"));
            assert!(std::is_x86_feature_detected!("avx512vl"));
            assert!(std::is_x86_feature_detected!("avx512vnni"));
            assert!(std::is_x86_feature_detected!("fma"));
            assert!(std::is_x86_feature_detected!("f16c"));
        } else if kind == 1 {
            assert!(std::is_x86_feature_detected!("avx2"));
            assert!(std::is_x86_feature_detected!("fma"));
            assert!(std::is_x86_feature_detected!("f16c"));
        }
    }
}
