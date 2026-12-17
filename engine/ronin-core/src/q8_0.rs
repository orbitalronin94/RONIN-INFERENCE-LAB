//! Q8_0 weight support for the native Qwen3.5 projection path.
//!
//! GGML Q8_0 stores one fp16 scale followed by 32 signed int8 values.
//! Activations are quantized per 32-value block with the canonical
//! max-absolute-value / 127 scale and round-to-nearest integer rule.

use crate::q4k::fp16_to_f32;

pub const QK8_0: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ8_0 {
    pub d: u16,
    pub qs: [i8; QK8_0],
}

impl BlockQ8_0 {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() != Q8_0_BLOCK_BYTES {
            return Err("invalid Q8_0 block byte length".into());
        }
        let mut qs = [0i8; QK8_0];
        for (out, &value) in qs.iter_mut().zip(&bytes[2..]) {
            *out = value as i8;
        }
        Ok(Self {
            d: u16::from_le_bytes([bytes[0], bytes[1]]),
            qs,
        })
    }

    pub fn write_bytes(&self, out: &mut [u8]) -> Result<(), String> {
        if out.len() != Q8_0_BLOCK_BYTES {
            return Err("invalid Q8_0 output byte length".into());
        }
        out[..2].copy_from_slice(&self.d.to_le_bytes());
        for (dst, &value) in out[2..].iter_mut().zip(&self.qs) {
            *dst = value as u8;
        }
        Ok(())
    }
}

/// Quantize 32 activations into the canonical GGML Q8_0 representation.
pub fn quantize_q8_0(input: &[f32; QK8_0]) -> BlockQ8_0 {
    let mut amax = 0.0f32;
    for &value in input {
        amax = amax.max(value.abs());
    }
    if amax == 0.0 {
        return BlockQ8_0 { d: 0, qs: [0; QK8_0] };
    }

    // GGML Q8_0 uses a positive scale: d = absmax / 127, then
    // rounds each value * (1 / d) to the nearest integer (ties away).
    let d = amax / 127.0;
    let inverse_scale = 1.0 / d;
    let mut qs = [0i8; QK8_0];
    for (out, &value) in qs.iter_mut().zip(input) {
        let q = (inverse_scale * value).round() as i32;
        *out = q.clamp(-127, 127) as i8;
    }
    BlockQ8_0 { d: f32_to_fp16(d), qs }
}

/// Dot product between two Q8_0 blocks, accumulating integer products first.
#[inline]
pub fn dot_q8_0(x: &BlockQ8_0, y: &BlockQ8_0) -> f32 {
    let mut sum = 0i32;
    for i in 0..QK8_0 {
        sum += i32::from(x.qs[i]) * i32::from(y.qs[i]);
    }
    fp16_to_f32(x.d) * fp16_to_f32(y.d) * sum as f32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q8_0_avx2(x: &BlockQ8_0, y: &BlockQ8_0) -> f32 {
    use std::arch::x86_64::*;
    let qx = unsafe { _mm256_loadu_si256(x.qs.as_ptr().cast()) };
    let qy = unsafe { _mm256_loadu_si256(y.qs.as_ptr().cast()) };
    // Match GGML's AVX2 signed-byte dot: abs(x), sign(y) by x, pairwise
    // unsigned×signed multiply-add, then pairwise i16→i32 accumulation.
    let ax = _mm256_sign_epi8(qx, qx);
    let sy = _mm256_sign_epi8(qy, qx);
    let products = _mm256_maddubs_epi16(ax, sy);
    let sums = _mm256_madd_epi16(_mm256_set1_epi16(1), products);
    let scale = fp16_to_f32(x.d) * fp16_to_f32(y.d);
    let scaled = _mm256_mul_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(sums));
    let low = _mm256_castps256_ps128(scaled);
    let high = _mm256_extractf128_ps(scaled, 1);
    let pair = _mm_add_ps(low, high);
    let quad = _mm_add_ps(pair, _mm_movehl_ps(pair, pair));
    let total = _mm_add_ss(quad, _mm_movehdup_ps(quad));
    _mm_cvtss_f32(total)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q8_0_bytes_avx2(x: *const u8, y: *const u8) -> f32 {
    use std::arch::x86_64::*;
    let xd = u16::from_le_bytes(unsafe { [*x, *x.add(1)] });
    let yd = u16::from_le_bytes(unsafe { [*y, *y.add(1)] });
    let qx = unsafe { _mm256_loadu_si256(x.add(2).cast()) };
    let qy = unsafe { _mm256_loadu_si256(y.add(2).cast()) };
    let ax = _mm256_sign_epi8(qx, qx);
    let sy = _mm256_sign_epi8(qy, qx);
    let products = _mm256_maddubs_epi16(ax, sy);
    let sums = _mm256_madd_epi16(_mm256_set1_epi16(1), products);
    let scale = fp16_to_f32(xd) * fp16_to_f32(yd);
    let scaled = _mm256_mul_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(sums));
    let low = _mm256_castps256_ps128(scaled);
    let high = _mm256_extractf128_ps(scaled, 1);
    let pair = _mm_add_ps(low, high);
    let quad = _mm_add_ps(pair, _mm_movehl_ps(pair, pair));
    let total = _mm_add_ss(quad, _mm_movehdup_ps(quad));
    _mm_cvtss_f32(total)
}

/// Dispatch once per block to AVX2 when the host supports it; scalar remains
/// the portable reference and fallback.
#[inline]
pub fn dot_q8_0_dispatch(x: &BlockQ8_0, y: &BlockQ8_0) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime feature detection gates the AVX2 implementation.
        return unsafe { dot_q8_0_avx2(x, y) };
    }
    dot_q8_0(x, y)
}

#[cfg(target_arch = "x86_64")]
fn has_avx512_vnni() -> bool {
    if !std::is_x86_feature_detected!("avx512f")
        || !std::is_x86_feature_detected!("avx512vl") {
        return false;
    }
    // CPUID.(EAX=7, ECX=0):ECX[11] advertises AVX-512 VNNI.
    std::arch::x86_64::__cpuid_count(7, 0).ecx & (1 << 11) != 0
}

#[cfg(target_arch = "x86_64")]
fn has_avx_vnni() -> bool {
    if !std::is_x86_feature_detected!("avx2") {
        return false;
    }
    // CPUID.(EAX=7, ECX=1):EAX[4] advertises AVX-VNNI.
    std::arch::x86_64::__cpuid_count(7, 1).eax & (1 << 4) != 0
}

#[inline]
fn q8_0_simd_kind() -> u8 {
    #[cfg(target_arch = "x86_64")]
    {
        static KIND: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        *KIND.get_or_init(|| {
            if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("fma") {
                0
            } else if has_avx512_vnni() {
                3
            } else if has_avx_vnni() {
                2
            } else {
                1
            }
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    { 0 }
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512vnni,fma")]
unsafe fn dot_q8_0_row_avx512vnni(x: *const u8, y: *const u8, blocks: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut base = 0usize;
    while base + 4 <= blocks {

        let block = base;
        let xb = unsafe { x.add(block * Q8_0_BLOCK_BYTES) };
        let yb = unsafe { y.add(block * Q8_0_BLOCK_BYTES) };
        let xd = u16::from_le_bytes(unsafe { [*xb, *xb.add(1)] });
        let yd = u16::from_le_bytes(unsafe { [*yb, *yb.add(1)] });
        let qx = unsafe { _mm256_loadu_si256(xb.add(2).cast()) };
        let qy = unsafe { _mm256_loadu_si256(yb.add(2).cast()) };
        let ax = _mm256_sign_epi8(qx, qx);
        let sy = _mm256_sign_epi8(qy, qx);
        let mut sums = _mm256_setzero_si256();
        unsafe {
            core::arch::asm!(
                "vpdpbusd {acc}, {lhs}, {rhs}",
                acc = inout(ymm_reg) sums,
                lhs = in(ymm_reg) ax,
                rhs = in(ymm_reg) sy,
                options(nomem, nostack)
            );
        }
        let scale = fp16_to_f32(xd) * fp16_to_f32(yd);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(sums), acc0);

        let block = base + 1;
        let xb = unsafe { x.add(block * Q8_0_BLOCK_BYTES) };
        let yb = unsafe { y.add(block * Q8_0_BLOCK_BYTES) };
        let xd = u16::from_le_bytes(unsafe { [*xb, *xb.add(1)] });
        let yd = u16::from_le_bytes(unsafe { [*yb, *yb.add(1)] });
        let qx = unsafe { _mm256_loadu_si256(xb.add(2).cast()) };
        let qy = unsafe { _mm256_loadu_si256(yb.add(2).cast()) };
        let ax = _mm256_sign_epi8(qx, qx);
        let sy = _mm256_sign_epi8(qy, qx);
        let mut sums = _mm256_setzero_si256();
        unsafe {
            core::arch::asm!(
                "vpdpbusd {acc}, {lhs}, {rhs}",
                acc = inout(ymm_reg) sums,
                lhs = in(ymm_reg) ax,
                rhs = in(ymm_reg) sy,
                options(nomem, nostack)
            );
        }
        let scale = fp16_to_f32(xd) * fp16_to_f32(yd);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(sums), acc1);

        let block = base + 2;
        let xb = unsafe { x.add(block * Q8_0_BLOCK_BYTES) };
        let yb = unsafe { y.add(block * Q8_0_BLOCK_BYTES) };
        let xd = u16::from_le_bytes(unsafe { [*xb, *xb.add(1)] });
        let yd = u16::from_le_bytes(unsafe { [*yb, *yb.add(1)] });
        let qx = unsafe { _mm256_loadu_si256(xb.add(2).cast()) };
        let qy = unsafe { _mm256_loadu_si256(yb.add(2).cast()) };
        let ax = _mm256_sign_epi8(qx, qx);
        let sy = _mm256_sign_epi8(qy, qx);
        let mut sums = _mm256_setzero_si256();
        unsafe {
            core::arch::asm!(
                "vpdpbusd {acc}, {lhs}, {rhs}",
                acc = inout(ymm_reg) sums,
                lhs = in(ymm_reg) ax,
                rhs = in(ymm_reg) sy,
                options(nomem, nostack)
            );
        }
        let scale = fp16_to_f32(xd) * fp16_to_f32(yd);
        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(sums), acc2);

        let block = base + 3;
        let xb = unsafe { x.add(block * Q8_0_BLOCK_BYTES) };
        let yb = unsafe { y.add(block * Q8_0_BLOCK_BYTES) };
        let xd = u16::from_le_bytes(unsafe { [*xb, *xb.add(1)] });
        let yd = u16::from_le_bytes(unsafe { [*yb, *yb.add(1)] });
        let qx = unsafe { _mm256_loadu_si256(xb.add(2).cast()) };
        let qy = unsafe { _mm256_loadu_si256(yb.add(2).cast()) };
        let ax = _mm256_sign_epi8(qx, qx);
        let sy = _mm256_sign_epi8(qy, qx);
        let mut sums = _mm256_setzero_si256();
        unsafe {
            core::arch::asm!(
                "vpdpbusd {acc}, {lhs}, {rhs}",
                acc = inout(ymm_reg) sums,
                lhs = in(ymm_reg) ax,
                rhs = in(ymm_reg) sy,
                options(nomem, nostack)
            );
        }
        let scale = fp16_to_f32(xd) * fp16_to_f32(yd);
        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(sums), acc3);
        base += 4;
    }
    while base < blocks {

        let block = base;
        let xb = unsafe { x.add(block * Q8_0_BLOCK_BYTES) };
        let yb = unsafe { y.add(block * Q8_0_BLOCK_BYTES) };
        let xd = u16::from_le_bytes(unsafe { [*xb, *xb.add(1)] });
        let yd = u16::from_le_bytes(unsafe { [*yb, *yb.add(1)] });
        let qx = unsafe { _mm256_loadu_si256(xb.add(2).cast()) };
        let qy = unsafe { _mm256_loadu_si256(yb.add(2).cast()) };
        let ax = _mm256_sign_epi8(qx, qx);
        let sy = _mm256_sign_epi8(qy, qx);
        let mut sums = _mm256_setzero_si256();
        unsafe {
            core::arch::asm!(
                "vpdpbusd {acc}, {lhs}, {rhs}",
                acc = inout(ymm_reg) sums,
                lhs = in(ymm_reg) ax,
                rhs = in(ymm_reg) sy,
                options(nomem, nostack)
            );
        }
        let scale = fp16_to_f32(xd) * fp16_to_f32(yd);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(sums), acc0);
        base += 1;
    }
    let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    let low = _mm256_castps256_ps128(acc);
    let high = _mm256_extractf128_ps(acc, 1);
    let pair = _mm_add_ps(low, high);
    let quad = _mm_add_ps(pair, _mm_movehl_ps(pair, pair));
    let total = _mm_add_ss(quad, _mm_movehdup_ps(quad));
    _mm_cvtss_f32(total)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_0_row_avxvnni(x: *const u8, y: *const u8, blocks: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut base = 0usize;
    while base + 4 <= blocks {

        let block = base;
        let xb = unsafe { x.add(block * Q8_0_BLOCK_BYTES) };
        let yb = unsafe { y.add(block * Q8_0_BLOCK_BYTES) };
        let xd = u16::from_le_bytes(unsafe { [*xb, *xb.add(1)] });
        let yd = u16::from_le_bytes(unsafe { [*yb, *yb.add(1)] });
        let qx = unsafe { _mm256_loadu_si256(xb.add(2).cast()) };
        let qy = unsafe { _mm256_loadu_si256(yb.add(2).cast()) };
        let ax = _mm256_sign_epi8(qx, qx);
        let sy = _mm256_sign_epi8(qy, qx);
        let mut sums = _mm256_setzero_si256();
        unsafe {
            core::arch::asm!(
                "vpdpbusd {acc}, {lhs}, {rhs}",
                acc = inout(ymm_reg) sums,
                lhs = in(ymm_reg) ax,
                rhs = in(ymm_reg) sy,
                options(nomem, nostack)
            );
        }
        let scale = fp16_to_f32(xd) * fp16_to_f32(yd);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(sums), acc0);

        let block = base + 1;
        let xb = unsafe { x.add(block * Q8_0_BLOCK_BYTES) };
        let yb = unsafe { y.add(block * Q8_0_BLOCK_BYTES) };
        let xd = u16::from_le_bytes(unsafe { [*xb, *xb.add(1)] });
        let yd = u16::from_le_bytes(unsafe { [*yb, *yb.add(1)] });
        let qx = unsafe { _mm256_loadu_si256(xb.add(2).cast()) };
        let qy = unsafe { _mm256_loadu_si256(yb.add(2).cast()) };
        let ax = _mm256_sign_epi8(qx, qx);
        let sy = _mm256_sign_epi8(qy, qx);
        let mut sums = _mm256_setzero_si256();
        unsafe {
            core::arch::asm!(
                "vpdpbusd {acc}, {lhs}, {rhs}",
                acc = inout(ymm_reg) sums,
                lhs = in(ymm_reg) ax,
                rhs = in(ymm_reg) sy,
                options(nomem, nostack)
            );
        }
        let scale = fp16_to_f32(xd) * fp16_to_f32(yd);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(sums), acc1);

        let block = base + 2;
        let xb = unsafe { x.add(block * Q8_0_BLOCK_BYTES) };
        let yb = unsafe { y.add(block * Q8_0_BLOCK_BYTES) };
        let xd = u16::from_le_bytes(unsafe { [*xb, *xb.add(1)] });
        let yd = u16::from_le_bytes(unsafe { [*yb, *yb.add(1)] });
        let qx = unsafe { _mm256_loadu_si256(xb.add(2).cast()) };
        let qy = unsafe { _mm256_loadu_si256(yb.add(2).cast()) };
        let ax = _mm256_sign_epi8(qx, qx);
        let sy = _mm256_sign_epi8(qy, qx);
        let mut sums = _mm256_setzero_si256();
        unsafe {
            core::arch::asm!(
                "vpdpbusd {acc}, {lhs}, {rhs}",
                acc = inout(ymm_reg) sums,
                lhs = in(ymm_reg) ax,
                rhs = in(ymm_reg) sy,
                options(nomem, nostack)
            );
        }
        let scale = fp16_to_f32(xd) * fp16_to_f32(yd);
        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(sums), acc2);

        let block = base + 3;
        let xb = unsafe { x.add(block * Q8_0_BLOCK_BYTES) };
        let yb = unsafe { y.add(block * Q8_0_BLOCK_BYTES) };
        let xd = u16::from_le_bytes(unsafe { [*xb, *xb.add(1)] });
        let yd = u16::from_le_bytes(unsafe { [*yb, *yb.add(1)] });
        let qx = unsafe { _mm256_loadu_si256(xb.add(2).cast()) };
        let qy = unsafe { _mm256_loadu_si256(yb.add(2).cast()) };
        let ax = _mm256_sign_epi8(qx, qx);
        let sy = _mm256_sign_epi8(qy, qx);
        let mut sums = _mm256_setzero_si256();
        unsafe {
            core::arch::asm!(
                "vpdpbusd {acc}, {lhs}, {rhs}",
                acc = inout(ymm_reg) sums,
                lhs = in(ymm_reg) ax,
                rhs = in(ymm_reg) sy,
                options(nomem, nostack)
            );
        }
        let scale = fp16_to_f32(xd) * fp16_to_f32(yd);
        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(sums), acc3);
        base += 4;
    }
    while base < blocks {

        let block = base;
        let xb = unsafe { x.add(block * Q8_0_BLOCK_BYTES) };
        let yb = unsafe { y.add(block * Q8_0_BLOCK_BYTES) };
        let xd = u16::from_le_bytes(unsafe { [*xb, *xb.add(1)] });
        let yd = u16::from_le_bytes(unsafe { [*yb, *yb.add(1)] });
        let qx = unsafe { _mm256_loadu_si256(xb.add(2).cast()) };
        let qy = unsafe { _mm256_loadu_si256(yb.add(2).cast()) };
        let ax = _mm256_sign_epi8(qx, qx);
        let sy = _mm256_sign_epi8(qy, qx);
        let mut sums = _mm256_setzero_si256();
        unsafe {
            core::arch::asm!(
                "vpdpbusd {acc}, {lhs}, {rhs}",
                acc = inout(ymm_reg) sums,
                lhs = in(ymm_reg) ax,
                rhs = in(ymm_reg) sy,
                options(nomem, nostack)
            );
        }
        let scale = fp16_to_f32(xd) * fp16_to_f32(yd);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(sums), acc0);
        base += 1;
    }
    let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    let low = _mm256_castps256_ps128(acc);
    let high = _mm256_extractf128_ps(acc, 1);
    let pair = _mm_add_ps(low, high);
    let quad = _mm_add_ps(pair, _mm_movehl_ps(pair, pair));
    let total = _mm_add_ss(quad, _mm_movehdup_ps(quad));
    _mm_cvtss_f32(total)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_0_row_avx2(x: *const u8, y: *const u8, blocks: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut base = 0usize;
    while base + 4 <= blocks {

        let block = base;
        let xb = unsafe { x.add(block * Q8_0_BLOCK_BYTES) };
        let yb = unsafe { y.add(block * Q8_0_BLOCK_BYTES) };
        let xd = u16::from_le_bytes(unsafe { [*xb, *xb.add(1)] });
        let yd = u16::from_le_bytes(unsafe { [*yb, *yb.add(1)] });
        let qx = unsafe { _mm256_loadu_si256(xb.add(2).cast()) };
        let qy = unsafe { _mm256_loadu_si256(yb.add(2).cast()) };
        let ax = _mm256_sign_epi8(qx, qx);
        let sy = _mm256_sign_epi8(qy, qx);
        let products = _mm256_maddubs_epi16(ax, sy);
        let sums = _mm256_madd_epi16(_mm256_set1_epi16(1), products);
        let scale = fp16_to_f32(xd) * fp16_to_f32(yd);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(sums), acc0);

        let block = base + 1;
        let xb = unsafe { x.add(block * Q8_0_BLOCK_BYTES) };
        let yb = unsafe { y.add(block * Q8_0_BLOCK_BYTES) };
        let xd = u16::from_le_bytes(unsafe { [*xb, *xb.add(1)] });
        let yd = u16::from_le_bytes(unsafe { [*yb, *yb.add(1)] });
        let qx = unsafe { _mm256_loadu_si256(xb.add(2).cast()) };
        let qy = unsafe { _mm256_loadu_si256(yb.add(2).cast()) };
        let ax = _mm256_sign_epi8(qx, qx);
        let sy = _mm256_sign_epi8(qy, qx);
        let products = _mm256_maddubs_epi16(ax, sy);
        let sums = _mm256_madd_epi16(_mm256_set1_epi16(1), products);
        let scale = fp16_to_f32(xd) * fp16_to_f32(yd);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(sums), acc1);

        let block = base + 2;
        let xb = unsafe { x.add(block * Q8_0_BLOCK_BYTES) };
        let yb = unsafe { y.add(block * Q8_0_BLOCK_BYTES) };
        let xd = u16::from_le_bytes(unsafe { [*xb, *xb.add(1)] });
        let yd = u16::from_le_bytes(unsafe { [*yb, *yb.add(1)] });
        let qx = unsafe { _mm256_loadu_si256(xb.add(2).cast()) };
        let qy = unsafe { _mm256_loadu_si256(yb.add(2).cast()) };
        let ax = _mm256_sign_epi8(qx, qx);
        let sy = _mm256_sign_epi8(qy, qx);
        let products = _mm256_maddubs_epi16(ax, sy);
        let sums = _mm256_madd_epi16(_mm256_set1_epi16(1), products);
        let scale = fp16_to_f32(xd) * fp16_to_f32(yd);
        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(sums), acc2);

        let block = base + 3;
        let xb = unsafe { x.add(block * Q8_0_BLOCK_BYTES) };
        let yb = unsafe { y.add(block * Q8_0_BLOCK_BYTES) };
        let xd = u16::from_le_bytes(unsafe { [*xb, *xb.add(1)] });
        let yd = u16::from_le_bytes(unsafe { [*yb, *yb.add(1)] });
        let qx = unsafe { _mm256_loadu_si256(xb.add(2).cast()) };
        let qy = unsafe { _mm256_loadu_si256(yb.add(2).cast()) };
        let ax = _mm256_sign_epi8(qx, qx);
        let sy = _mm256_sign_epi8(qy, qx);
        let products = _mm256_maddubs_epi16(ax, sy);
        let sums = _mm256_madd_epi16(_mm256_set1_epi16(1), products);
        let scale = fp16_to_f32(xd) * fp16_to_f32(yd);
        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(sums), acc3);
        base += 4;
    }
    while base < blocks {

        let block = base;
        let xb = unsafe { x.add(block * Q8_0_BLOCK_BYTES) };
        let yb = unsafe { y.add(block * Q8_0_BLOCK_BYTES) };
        let xd = u16::from_le_bytes(unsafe { [*xb, *xb.add(1)] });
        let yd = u16::from_le_bytes(unsafe { [*yb, *yb.add(1)] });
        let qx = unsafe { _mm256_loadu_si256(xb.add(2).cast()) };
        let qy = unsafe { _mm256_loadu_si256(yb.add(2).cast()) };
        let ax = _mm256_sign_epi8(qx, qx);
        let sy = _mm256_sign_epi8(qy, qx);
        let products = _mm256_maddubs_epi16(ax, sy);
        let sums = _mm256_madd_epi16(_mm256_set1_epi16(1), products);
        let scale = fp16_to_f32(xd) * fp16_to_f32(yd);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(sums), acc0);
        base += 1;
    }
    let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    let low = _mm256_castps256_ps128(acc);
    let high = _mm256_extractf128_ps(acc, 1);
    let pair = _mm_add_ps(low, high);
    let quad = _mm_add_ps(pair, _mm_movehl_ps(pair, pair));
    let total = _mm_add_ss(quad, _mm_movehdup_ps(quad));
    _mm_cvtss_f32(total)
}

fn dot_q8_0_row_bytes_with_kind(
    weights: &[u8],
    activations: &[[u8; Q8_0_BLOCK_BYTES]],
    simd_kind: u8,
) -> f32 {
    let Some(expected) = activations.len().checked_mul(Q8_0_BLOCK_BYTES) else { return f32::NAN; };
    if weights.len() != expected || activations.is_empty() { return f32::NAN; }
    #[cfg(target_arch = "x86_64")]
    if simd_kind != 0 {
        // SAFETY: exact block-aligned slices and cached CPUID/OS-state dispatch.
        let x = weights.as_ptr();
        let y = activations.as_ptr().cast();
        return unsafe {
            match simd_kind {
                3 => dot_q8_0_row_avx512vnni(x, y, activations.len()),
                2 => dot_q8_0_row_avxvnni(x, y, activations.len()),
                _ => dot_q8_0_row_avx2(x, y, activations.len()),
            }
        };
    }
    let mut result = 0.0f32;
    for (block, activation) in activations.iter().enumerate() {
        let start = block * Q8_0_BLOCK_BYTES;
        result += dot_q8_0_bytes(&weights[start..start + Q8_0_BLOCK_BYTES], activation);
    }
    result
}

fn dot_q8_0_row_bytes(weights: &[u8], activations: &[[u8; Q8_0_BLOCK_BYTES]]) -> f32 {
    dot_q8_0_row_bytes_with_kind(weights, activations, q8_0_simd_kind())
}

/// # Safety
/// Both pointers must reference at least block_count * 34 readable bytes.
#[no_mangle]
pub unsafe extern "C" fn ronin_q8_0_row_dot_ffi(
    weights: *const u8, activations: *const u8, block_count: usize,
) -> f32 {
    if weights.is_null() || activations.is_null() || block_count == 0
        || block_count.checked_mul(Q8_0_BLOCK_BYTES).is_none() {
        return f32::NAN;
    }
    #[cfg(target_arch = "x86_64")]
    match q8_0_simd_kind() {
        3 => return unsafe { dot_q8_0_row_avx512vnni(weights, activations, block_count) },
        2 => return unsafe { dot_q8_0_row_avxvnni(weights, activations, block_count) },
        1 => return unsafe { dot_q8_0_row_avx2(weights, activations, block_count) },
        _ => {}
    }
    let mut result = 0.0f32;
    for block in 0..block_count {
        let offset = block * Q8_0_BLOCK_BYTES;
        let x = unsafe { std::slice::from_raw_parts(weights.add(offset), Q8_0_BLOCK_BYTES) };
        let y = unsafe { std::slice::from_raw_parts(activations.add(offset), Q8_0_BLOCK_BYTES) };
        result += dot_q8_0_bytes(x, y);
    }
    result
}

/// Row-major Q8_0 matrix-vector projection over GGUF tensor bytes.
/// GGUF dimensions are [input_features, output_features].
pub fn q8_0_gemv_f32(
    tensor: &[u8],
    dimensions: &[u64],
    input: &[f32],
) -> Result<Vec<f32>, String> {
    if dimensions.len() != 2 {
        return Err("Q8_0 GEMV requires a 2D tensor".into());
    }
    let k = usize::try_from(dimensions[0])
        .map_err(|_| "input dimension exceeds address space")?;
    let rows = usize::try_from(dimensions[1])
        .map_err(|_| "output dimension exceeds address space")?;
    if k == 0 || !k.is_multiple_of(QK8_0) {
        return Err("Q8_0 GEMV input dimension must be a positive multiple of 32".into());
    }
    if input.len() != k {
        return Err("Q8_0 GEMV input length does not match tensor".into());
    }
    let blocks_per_row = k / QK8_0;
    let expected = rows.checked_mul(blocks_per_row)
        .and_then(|v| v.checked_mul(Q8_0_BLOCK_BYTES))
        .ok_or_else(|| "Q8_0 GEMV tensor byte count overflow".to_string())?;
    if tensor.len() != expected {
        return Err("Q8_0 GEMV tensor byte length mismatch".into());
    }

    let (input_blocks, remainder) = input.as_chunks::<QK8_0>();
    if !remainder.is_empty() {
        return Err("Q8_0 GEMV activation tail is not block-aligned".into());
    }
    let mut activations = Vec::with_capacity(input_blocks.len());
    for values in input_blocks {
        let block = quantize_q8_0(values);
        let mut bytes = [0u8; Q8_0_BLOCK_BYTES];
        block.write_bytes(&mut bytes)?;
        activations.push(bytes);
    }

    let row_bytes = blocks_per_row * Q8_0_BLOCK_BYTES;
    let mut output = vec![0.0f32; rows];
    // Resolve CPUID once per GEMV rather than once per output row.
    let simd_kind = q8_0_simd_kind();
    for (row, result) in output.iter_mut().enumerate() {
        let row_start = row * row_bytes;
        *result = dot_q8_0_row_bytes_with_kind(
            &tensor[row_start..row_start + row_bytes], &activations, simd_kind);
    }
    Ok(output)
}

fn f32_to_fp16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x7f_ffff;

    if exponent <= 0 {
        if exponent < -10 {
            return sign;
        }
        let mantissa = mantissa | 0x80_0000;
        let shift = 14 - exponent;
        let rounded = (mantissa + (1 << (shift - 1)) - 1 + ((mantissa >> shift) & 1)) >> shift;
        return sign | rounded as u16;
    }
    if exponent >= 31 {
        return sign | 0x7c00;
    }
    let rounded = mantissa + 0x0fff + ((mantissa >> 13) & 1);
    if rounded & 0x80_0000 != 0 {
        let next_exp = exponent + 1;
        if next_exp >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((exponent as u16) << 10) | ((rounded >> 13) as u16)
}

fn dot_q8_0_bytes(x: &[u8], y: &[u8]) -> f32 {
    if x.len() != Q8_0_BLOCK_BYTES || y.len() != Q8_0_BLOCK_BYTES {
        return f32::NAN;
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: both slices have been checked to contain one full block.
        return unsafe { dot_q8_0_bytes_avx2(x.as_ptr(), y.as_ptr()) };
    }
    let Ok(x) = BlockQ8_0::from_bytes(x) else { return f32::NAN; };
    let Ok(y) = BlockQ8_0::from_bytes(y) else { return f32::NAN; };
    dot_q8_0(&x, &y)
}

/// C ABI for differential testing against the pinned compiled GGML Q8_0 path.
///
/// # Safety
/// `input` must reference 32 readable f32 values and `output` 34 writable bytes.
#[no_mangle]
pub unsafe extern "C" fn ronin_q8_0_quantize_ffi(input: *const f32, output: *mut u8) -> i32 {
    if input.is_null() || output.is_null() {
        return -1;
    }
    let values = unsafe { std::slice::from_raw_parts(input, QK8_0) };
    let block_values: &[f32; QK8_0] = match values.try_into() {
        Ok(values) => values,
        Err(_) => return -2,
    };
    let block = quantize_q8_0(block_values);
    let output = unsafe { std::slice::from_raw_parts_mut(output, Q8_0_BLOCK_BYTES) };
    match block.write_bytes(output) {
        Ok(()) => 0,
        Err(_) => -3,
    }
}

/// # Safety
/// Both pointers must reference one complete canonical 34-byte Q8_0 block.
#[no_mangle]
pub unsafe extern "C" fn ronin_q8_0_dot_ffi(x: *const u8, y: *const u8) -> f32 {
    if x.is_null() || y.is_null() {
        return f32::NAN;
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: the C ABI contract requires two complete 34-byte blocks.
        return unsafe { dot_q8_0_bytes_avx2(x, y) };
    }
    let x_bytes = unsafe { std::slice::from_raw_parts(x, Q8_0_BLOCK_BYTES) };
    let y_bytes = unsafe { std::slice::from_raw_parts(y, Q8_0_BLOCK_BYTES) };
    let x = match BlockQ8_0::from_bytes(x_bytes) { Ok(block) => block, Err(_) => return f32::NAN };
    let y = match BlockQ8_0::from_bytes(y_bytes) { Ok(block) => block, Err(_) => return f32::NAN };
    dot_q8_0(&x, &y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_layout_is_canonical() {
        assert_eq!(core::mem::size_of::<BlockQ8_0>(), Q8_0_BLOCK_BYTES);
    }

    #[test]
    fn quantizer_round_trips_scale_and_clamps() {
        let input = core::array::from_fn(|i| (i as f32 - 15.5) * 0.37);
        let block = quantize_q8_0(&input);
        assert!(fp16_to_f32(block.d) > 0.0);
        assert!(block.qs.iter().all(|&q| (-127..=127).contains(&q)));
        let reconstructed = fp16_to_f32(block.d) * f32::from(block.qs[31]);
        assert!((reconstructed - input[31]).abs() < 0.02);
    }

    #[test]
    fn zero_block_is_exact_zero() {
        let block = quantize_q8_0(&[0.0; QK8_0]);
        assert_eq!(block.d, 0);
        assert_eq!(block.qs, [0; QK8_0]);
    }

    #[test]
    fn q8_0_dot_matches_explicit_dequantization() {
        let a = core::array::from_fn(|i| (i as f32 * 0.17).sin());
        let b = core::array::from_fn(|i| (i as f32 * 0.11).cos());
        let qa = quantize_q8_0(&a);
        let qb = quantize_q8_0(&b);
        let actual = dot_q8_0(&qa, &qb);
        let da = fp16_to_f32(qa.d);
        let db = fp16_to_f32(qb.d);
        let expected: f32 = (0..QK8_0)
            .map(|i| (da * f32::from(qa.qs[i])) * (db * f32::from(qb.qs[i])))
            .sum();
        assert!((actual - expected).abs() <= 2.0e-5 * expected.abs().max(1.0));
    }

    #[test]
    fn avx2_dispatch_matches_scalar_q8_dot() {
        let a = core::array::from_fn(|i| (i as f32 * 0.173).sin() * 2.0);
        let b = core::array::from_fn(|i| (i as f32 * 0.119).cos() * 3.0);
        let qa = quantize_q8_0(&a);
        let qb = quantize_q8_0(&b);
        let scalar = dot_q8_0(&qa, &qb);
        let dispatched = dot_q8_0_dispatch(&qa, &qb);
        assert!((scalar - dispatched).abs() <= 2.0e-6 * scalar.abs().max(1.0));
    }

    #[test]
    fn gemv_validates_shape_and_runs_multiple_rows() {
        let mut tensor = Vec::new();
        for row in 0..2 {
            for block in 0..2 {
                let values = core::array::from_fn(|i| {
                    ((row * 64 + block * 32 + i) as f32 * 0.031).sin()
                });
                let q = quantize_q8_0(&values);
                let mut bytes = [0u8; Q8_0_BLOCK_BYTES];
                q.write_bytes(&mut bytes).unwrap();
                tensor.extend_from_slice(&bytes);
            }
        }
        let input: Vec<f32> = (0..64).map(|i| (i as f32 * 0.071).cos()).collect();
        let out = q8_0_gemv_f32(&tensor, &[64, 2], &input).unwrap();
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(q8_0_gemv_f32(&tensor, &[63, 2], &input).is_err());
    }
}
