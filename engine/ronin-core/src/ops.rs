//! Scalar f32 transformer operators used by the Qwen3.5 execution path.
//!
//! These deliberately simple implementations are correctness baselines. They
//! are not SIMD-optimized and must be compared with the pinned GGML graph before
//! being used as a model-parity claim.

/// Root-mean-square normalization with one learned scale per feature.
///
/// Pinned GGML accumulates squares in ggml_float (f64 on the CPU reference
/// path), rounds the mean to f32, computes the f32 scale, then applies
/// (x * scale) * weight. Preserve that sequence for differential parity.
pub fn rms_norm(input: &[f32], weight: &[f32], epsilon: f32) -> Result<Vec<f32>, String> {
    if input.is_empty() { return Err("RMSNorm input must not be empty".into()); }
    if input.len() != weight.len() { return Err("RMSNorm input and weight lengths must match".into()); }
    if !epsilon.is_finite() || epsilon <= 0.0 { return Err("RMSNorm epsilon must be finite and positive".into()); }
    let profile_start = crate::profile::enabled().then(std::time::Instant::now);
    let mut sum_squares = 0.0f64;
    for &value in input { sum_squares += f64::from(value * value); }
    let mean_square = (sum_squares / input.len() as f64) as f32;
    let scale = 1.0f32 / (mean_square + epsilon).sqrt();
    let output = input.iter().zip(weight).map(|(&x, &w)| (x * scale) * w).collect();
    if let Some(start) = profile_start { crate::profile::record(crate::profile::RMS_NORM, start.elapsed()); }
    Ok(output)
}

/// Elementwise SiLU, x * sigmoid(x).
#[inline]
pub fn silu(value: f32) -> f32 { value / (1.0 + (-value).exp()) }

/// Stable sigmoid used by the Qwen3.5 attention and DeltaNet gates.
#[inline]
pub fn sigmoid(value: f32) -> f32 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}

/// Numerically stable softplus, log(1 + exp(x)).
#[inline]
pub fn softplus(value: f32) -> f32 {
    if value > 20.0 {
        value
    } else if value < -20.0 {
        value.exp()
    } else {
        value.exp().ln_1p()
    }
}

/// Qwen3.5 Gated-DeltaNet L2 normalization.
///
/// This mirrors upstream `build_gdn_l2_norm`: RMSNorm with epsilon/n,
/// followed by multiplication by 1/sqrt(n).
pub fn gdn_l2_norm(input: &[f32], epsilon: f32) -> Result<Vec<f32>, String> {
    if input.is_empty() { return Err("GDN L2 norm input must not be empty".into()); }
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err("GDN L2 norm epsilon must be finite and positive".into());
    }
    let mut sum_squares = 0.0f64;
    for &value in input { sum_squares += f64::from(value * value); }
    let n = input.len() as f32;
    let mean_square = (sum_squares / f64::from(n)) as f32;
    let rms_scale = 1.0f32 / (mean_square + epsilon / n).sqrt();
    let l2_scale = 1.0f32 / n.sqrt();
    Ok(input.iter().map(|&value| (value * rms_scale) * l2_scale).collect())
}

/// RMSNorm followed by SiLU gating, as used on Qwen3.5 DeltaNet output.
pub fn gated_rms_norm(
    input: &[f32],
    weight: &[f32],
    gate: &[f32],
    epsilon: f32,
) -> Result<Vec<f32>, String> {
    if input.len() != gate.len() {
        return Err("gated RMSNorm input and gate lengths must match".into());
    }
    let normalized = rms_norm(input, weight, epsilon)?;
    Ok(normalized.iter().zip(gate).map(|(&value, &gate)| value * silu(gate)).collect())
}

/// SwiGLU activation: SiLU(gate) multiplied elementwise by up.
pub fn swiglu(gate: &[f32], up: &[f32]) -> Result<Vec<f32>, String> {
    if gate.len() != up.len() { return Err("SwiGLU gate and up lengths must match".into()); }
    let profile_start = crate::profile::enabled().then(std::time::Instant::now);
    let output = gate.iter().zip(up).map(|(&g, &u)| silu(g) * u).collect();
    if let Some(start) = profile_start { crate::profile::record(crate::profile::SWIGLU, start.elapsed()); }
    Ok(output)
}

/// Elementwise residual addition.
pub fn residual_add(left: &[f32], right: &[f32]) -> Result<Vec<f32>, String> {
    if left.len() != right.len() { return Err("residual input lengths must match".into()); }
    Ok(left.iter().zip(right).map(|(&a, &b)| a + b).collect())
}

/// # Safety
/// All pointers must reference len readable f32s; output must reference len writable f32s.
#[no_mangle]
pub unsafe extern "C" fn ronin_rms_norm_ffi(input: *const f32, weight: *const f32, output: *mut f32, len: usize, epsilon: f32) -> i32 {
    if input.is_null() || weight.is_null() || output.is_null() || len == 0 { return -1; }
    let x = unsafe { std::slice::from_raw_parts(input, len) };
    let w = unsafe { std::slice::from_raw_parts(weight, len) };
    let out = unsafe { std::slice::from_raw_parts_mut(output, len) };
    match rms_norm(x, w, epsilon) {
        Ok(values) => { out.copy_from_slice(&values); 0 }
        Err(_) => -2,
    }
}

/// # Safety
/// All pointers must reference len readable/writable f32s as appropriate.
#[no_mangle]
pub unsafe extern "C" fn ronin_silu_ffi(input: *const f32, output: *mut f32, len: usize) -> i32 {
    if input.is_null() || output.is_null() || len == 0 { return -1; }
    let x = unsafe { std::slice::from_raw_parts(input, len) };
    let out = unsafe { std::slice::from_raw_parts_mut(output, len) };
    for (dst, &value) in out.iter_mut().zip(x) { *dst = silu(value); }
    0
}

/// # Safety
/// All pointers must reference len readable/writable f32s as appropriate.
#[no_mangle]
pub unsafe extern "C" fn ronin_swiglu_ffi(gate: *const f32, up: *const f32, output: *mut f32, len: usize) -> i32 {
    if gate.is_null() || up.is_null() || output.is_null() || len == 0 { return -1; }
    let g = unsafe { std::slice::from_raw_parts(gate, len) };
    let u = unsafe { std::slice::from_raw_parts(up, len) };
    let out = unsafe { std::slice::from_raw_parts_mut(output, len) };
    for ((dst, &gv), &uv) in out.iter_mut().zip(g).zip(u) { *dst = silu(gv) * uv; }
    0
}

/// # Safety
/// All pointers must reference len readable/writable f32s as appropriate.
#[no_mangle]
pub unsafe extern "C" fn ronin_residual_add_ffi(left: *const f32, right: *const f32, output: *mut f32, len: usize) -> i32 {
    if left.is_null() || right.is_null() || output.is_null() || len == 0 { return -1; }
    let a = unsafe { std::slice::from_raw_parts(left, len) };
    let b = unsafe { std::slice::from_raw_parts(right, len) };
    let out = unsafe { std::slice::from_raw_parts_mut(output, len) };
    for ((dst, &av), &bv) in out.iter_mut().zip(a).zip(b) { *dst = av + bv; }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rms_norm_matches_scalar_definition() {
        let input = [1.0, -2.0, 3.0, -4.0]; let weight = [0.5, 1.0, 1.5, 2.0];
        let actual = rms_norm(&input, &weight, 1.0e-6).unwrap();
        let sum = input.iter().map(|&x| f64::from(x*x)).sum::<f64>();
        let scale = 1.0f32 / ((sum / input.len() as f64) as f32 + 1.0e-6).sqrt();
        let expected = [(1.0f32*scale)*0.5, (-2.0f32*scale), (3.0f32*scale)*1.5, (-4.0f32*scale)*2.0];
        for (a,e) in actual.iter().zip(expected) { assert!((a-e).abs() <= 1.0e-7); }
    }
    #[test]
    fn rms_norm_matches_pinned_ggml_accumulation_order_at_qwen_hidden_size() {
        let input: Vec<f32> = (0..2560).map(|i| (i as f32*0.0137).sin()*2.1 + (i as f32*0.0031).cos()*0.4).collect();
        let weight: Vec<f32> = (0..2560).map(|i| 0.75 + (i as f32*0.001).sin()*0.2).collect();
        let mut sum=0.0f64; for &x in &input { sum += f64::from(x*x); }
        let scale=1.0f32 / ((sum/input.len() as f64) as f32 + 1.0e-6).sqrt();
        let expected: Vec<f32> = input.iter().zip(&weight).map(|(&x,&w)| x*scale*w).collect();
        assert_eq!(rms_norm(&input,&weight,1.0e-6).unwrap(),expected);
    }
    #[test]
    fn rms_norm_rejects_invalid_shapes_and_epsilon() {
        assert!(rms_norm(&[],&[],1.0e-6).is_err()); assert!(rms_norm(&[1.0],&[],1.0e-6).is_err());
        assert!(rms_norm(&[1.0],&[1.0],0.0).is_err()); assert!(rms_norm(&[1.0],&[1.0],f32::NAN).is_err());
    }
    #[test]
    fn sigmoid_and_softplus_cover_extreme_values() {
        assert_eq!(sigmoid(0.0), 0.5);
        assert!(sigmoid(100.0) > 0.999);
        assert!(sigmoid(-100.0) < 1.0e-20);
        assert_eq!(softplus(30.0), 30.0);
        assert!(softplus(-100.0) >= 0.0);
        assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1.0e-7);
    }

    #[test]
    fn gdn_l2_norm_matches_vector_norm_definition() {
        let input = [3.0, 4.0];
        let actual = gdn_l2_norm(&input, 1.0e-6).unwrap();
        let denominator = (25.0f32 + 1.0e-6).sqrt();
        assert!((actual[0] - 3.0 / denominator).abs() < 1.0e-7);
        assert!((actual[1] - 4.0 / denominator).abs() < 1.0e-7);
        assert!(gdn_l2_norm(&[], 1.0e-6).is_err());
    }

    #[test]
    fn gated_rms_norm_matches_norm_times_silu_gate() {
        let input = [1.0, -2.0, 3.0];
        let weight = [0.5, 1.0, 1.5];
        let gate = [-1.0, 0.0, 2.0];
        let actual = gated_rms_norm(&input, &weight, &gate, 1.0e-6).unwrap();
        let normalized = rms_norm(&input, &weight, 1.0e-6).unwrap();
        for index in 0..input.len() {
            assert!((actual[index] - normalized[index] * silu(gate[index])).abs() < 1.0e-7);
        }
        assert!(gated_rms_norm(&input, &weight, &gate[..2], 1.0e-6).is_err());
    }

    #[test]
    fn swiglu_matches_silu_times_up() {
        let gate=[-2.0,0.0,1.0,4.0]; let up=[3.0,-1.0,2.0,0.5]; let actual=swiglu(&gate,&up).unwrap();
        for i in 0..gate.len() { assert!((actual[i] - (gate[i]/(1.0+(-gate[i]).exp()))*up[i]).abs()<1.0e-7); }
        assert!(swiglu(&[1.0],&[]).is_err());
    }
    #[test]
    fn residual_add_is_elementwise_and_checks_shape() {
        assert_eq!(residual_add(&[1.0,-2.0],&[3.0,4.0]).unwrap(),vec![4.0,2.0]);
        assert!(residual_add(&[1.0],&[1.0,2.0]).is_err());
    }
}
