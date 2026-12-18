//! Q8_0 weight support for the native Qwen3.5 projection path.
//!
//! GGML Q8_0 stores one fp16 scale followed by 32 signed int8 values.
//! Activations are quantized per 32-value block with the canonical
//! max-absolute-value / 127 scale and round-to-nearest integer rule.

use crate::q4k::fp16_to_f32;

pub const QK8_0: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// Quantized activations reusable by multiple projections that share one input.
#[derive(Clone, Debug)]
pub struct Q8_0Activations {
    blocks: Vec<[u8; Q8_0_BLOCK_BYTES]>,
}

impl Q8_0Activations {
    pub fn from_f32(input: &[f32]) -> Result<Self, String> {
        if input.is_empty() || !input.len().is_multiple_of(QK8_0) {
            return Err("Q8_0 activation length must be a positive multiple of 32".into());
        }
        let profile_enabled = crate::profile::enabled();
        let quantize_start = profile_enabled.then(std::time::Instant::now);
        let (input_blocks, remainder) = input.as_chunks::<QK8_0>();
        if !remainder.is_empty() {
            return Err("Q8_0 activation tail is not block-aligned".into());
        }
        let mut blocks = Vec::with_capacity(input_blocks.len());
        for values in input_blocks {
            let block = quantize_q8_0(values);
            let mut bytes = [0u8; Q8_0_BLOCK_BYTES];
            block.write_bytes(&mut bytes)?;
            blocks.push(bytes);
        }
        if let Some(start) = quantize_start {
            crate::profile::record(crate::profile::Q8_QUANTIZE, start.elapsed());
        }
        Ok(Self { blocks })
    }

    pub fn len(&self) -> usize {
        self.blocks.len() * QK8_0
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }
}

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

#[no_mangle]
pub extern "C" fn ronin_q8_0_simd_kind_ffi() -> u8 {
    q8_0_simd_kind()
}

fn q8_0_simd_kind() -> u8 {
    use std::sync::OnceLock;
    static KIND: OnceLock<u8> = OnceLock::new();
    *KIND.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            let avx2 = std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c");
            let avxvnni = avx2 && std::is_x86_feature_detected!("avxvnni");
            let avx512vnni = avx2
                && std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512vl")
                && std::is_x86_feature_detected!("avx512vnni");
            match std::env::var("RONIN_Q8_SIMD").as_deref() {
                Ok("scalar") => 0,
                Ok("avx2") => if avx2 { 1 } else { 0 },
                Ok("avxvnni") => if avxvnni { 2 } else if avx2 { 1 } else { 0 },
                Ok("avx512") => if avx512vnni { 3 } else if avxvnni { 2 } else if avx2 { 1 } else { 0 },
                _ => if avx512vnni { 3 } else if avxvnni { 2 } else if avx2 { 1 } else { 0 },
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        { 0 }
    })
}

fn q8_0_parallel_config() -> (usize, usize) {
    use std::sync::OnceLock;
    static CONFIG: OnceLock<(usize, usize)> = OnceLock::new();
    *CONFIG.get_or_init(|| {
        let workers = std::env::var("RONIN_Q8_WORKERS").ok()
            .and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).clamp(1, 4);
        let min_rows = std::env::var("RONIN_Q8_MIN_ROWS").ok()
            .and_then(|v| v.parse::<usize>().ok()).unwrap_or(1024);
        (workers, min_rows)
    })
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512vnni,fma,f16c")]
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
        let qx = unsafe { _mm256_loadu_si256(xb.add(2).cast()) };
        let qy = unsafe { _mm256_loadu_si256(yb.add(2).cast()) };
        let ax = _mm256_sign_epi8(qx, qx);
        let sy = _mm256_sign_epi8(qy, qx);
        let sums = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ax, sy);
        let packed_scales = u32::from_le_bytes(unsafe { [*xb, *xb.add(1), *yb, *yb.add(1)] });
        let half_scales = _mm_cvtph_ps(_mm_cvtsi32_si128(packed_scales as i32));
        let scale_x = _mm_cvtss_f32(half_scales);
        let scale_y = _mm_cvtss_f32(_mm_shuffle_ps(half_scales, half_scales, 0x55));
        let scale = scale_x * scale_y;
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
        let sums = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ax, sy);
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
        let sums = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ax, sy);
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
        let sums = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ax, sy);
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
        let sums = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ax, sy);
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
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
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
        let qx = unsafe { _mm256_loadu_si256(xb.add(2).cast()) };
        let qy = unsafe { _mm256_loadu_si256(yb.add(2).cast()) };
        let ax = _mm256_sign_epi8(qx, qx);
        let sy = _mm256_sign_epi8(qy, qx);
        let sums = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ax, sy);
        let packed_scales = u32::from_le_bytes(unsafe { [*xb, *xb.add(1), *yb, *yb.add(1)] });
        let half_scales = _mm_cvtph_ps(_mm_cvtsi32_si128(packed_scales as i32));
        let scale_x = _mm_cvtss_f32(half_scales);
        let scale_y = _mm_cvtss_f32(_mm_shuffle_ps(half_scales, half_scales, 0x55));
        let scale = scale_x * scale_y;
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
        let sums = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ax, sy);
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
        let sums = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ax, sy);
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
        let sums = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ax, sy);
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
        let sums = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ax, sy);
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

    macro_rules! process_block {
        ($block:expr, $acc:ident) => {{
            let xb = unsafe { x.add($block * Q8_0_BLOCK_BYTES) };
            let yb = unsafe { y.add($block * Q8_0_BLOCK_BYTES) };
            let qx = unsafe { _mm256_loadu_si256(xb.add(2).cast()) };
            let qy = unsafe { _mm256_loadu_si256(yb.add(2).cast()) };
            let ax = _mm256_sign_epi8(qx, qx);
            let sy = _mm256_sign_epi8(qy, qx);
            let products = _mm256_maddubs_epi16(ax, sy);
            let sums = _mm256_madd_epi16(_mm256_set1_epi16(1), products);
            let packed_scales = u32::from_le_bytes(unsafe { [*xb, *xb.add(1), *yb, *yb.add(1)] });
            let half_scales = _mm_cvtph_ps(_mm_cvtsi32_si128(packed_scales as i32));
            let scale_x = _mm_cvtss_f32(half_scales);
            let scale_y = _mm_cvtss_f32(_mm_shuffle_ps(half_scales, half_scales, 0x55));
            let scale = scale_x * scale_y;
            $acc = _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(sums), $acc);
        }};
    }

    let mut base = 0usize;
    while base + 4 <= blocks {
        process_block!(base, acc0);
        process_block!(base + 1, acc1);
        process_block!(base + 2, acc2);
        process_block!(base + 3, acc3);
        base += 4;
    }
    while base < blocks {
        process_block!(base, acc0);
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
    let activations = Q8_0Activations::from_f32(input)?;
    q8_0_gemv_prequantized(tensor, dimensions, &activations)
}

/// Q8_0 GEMV using an activation buffer that can be shared by sibling projections.
pub fn q8_0_gemv_prequantized(
    tensor: &[u8],
    dimensions: &[u64],
    activations: &Q8_0Activations,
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
    if activations.len() != k {
        return Err("Q8_0 GEMV activation length does not match tensor".into());
    }
    let blocks_per_row = k / QK8_0;
    let expected = rows.checked_mul(blocks_per_row)
        .and_then(|v| v.checked_mul(Q8_0_BLOCK_BYTES))
        .ok_or_else(|| "Q8_0 GEMV tensor byte count overflow".to_string())?;
    if tensor.len() != expected {
        return Err("Q8_0 GEMV tensor byte length mismatch".into());
    }

    let row_bytes = blocks_per_row * Q8_0_BLOCK_BYTES;
    let mut output = vec![0.0f32; rows];
    let simd_kind = q8_0_simd_kind();
    let (worker_limit, min_rows) = q8_0_parallel_config();
    let workers = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1)
        .min(worker_limit)
        .min(rows);
    let profile_enabled = crate::profile::enabled();
    let kernel_start = profile_enabled.then(std::time::Instant::now);
    if workers > 1 && rows >= min_rows {
        let rows_per_worker = rows.div_ceil(workers);
        std::thread::scope(|scope| {
            for (worker_index, output_chunk) in output.chunks_mut(rows_per_worker).enumerate() {
                let weights = tensor;
                let activation_blocks = &activations.blocks;
                let first_row = worker_index * rows_per_worker;
                scope.spawn(move || {
                    for (local_row, result) in output_chunk.iter_mut().enumerate() {
                        let row_start = (first_row + local_row) * row_bytes;
                        *result = dot_q8_0_row_bytes_with_kind(
                            &weights[row_start..row_start + row_bytes],
                            activation_blocks,
                            simd_kind,
                        );
                    }
                });
            }
        });
    } else {
        for (row, result) in output.iter_mut().enumerate() {
            let row_start = row * row_bytes;
            *result = dot_q8_0_row_bytes_with_kind(
                &tensor[row_start..row_start + row_bytes], &activations.blocks, simd_kind);
        }
    }
    if let Some(start) = kernel_start {
        crate::profile::record(crate::profile::Q8_KERNEL, start.elapsed());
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
    fn prequantized_gemv_matches_regular_gemv() {
        let mut tensor = Vec::new();
        for row in 0..3 {
            for block in 0..2 {
                let values = core::array::from_fn(|i| {
                    ((row * 64 + block * 32 + i) as f32 * 0.047).cos()
                });
                let q = quantize_q8_0(&values);
                let mut bytes = [0u8; Q8_0_BLOCK_BYTES];
                q.write_bytes(&mut bytes).unwrap();
                tensor.extend_from_slice(&bytes);
            }
        }
        let input: Vec<f32> = (0..64).map(|i| (i as f32 * 0.083).sin()).collect();
        let activations = Q8_0Activations::from_f32(&input).unwrap();
        let regular = q8_0_gemv_f32(&tensor, &[64, 3], &input).unwrap();
        let reused = q8_0_gemv_prequantized(&tensor, &[64, 3], &activations).unwrap();
        assert_eq!(regular, reused);
    }

    #[test]
    fn prequantized_gemv_rejects_mismatched_activation_width() {
        let activations = Q8_0Activations::from_f32(&[0.0; 32]).unwrap();
        assert!(q8_0_gemv_prequantized(&[], &[64, 1], &activations).is_err());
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
